"""Configuration for the web service, deliberately separate from the bot's.

`lyvure.config.Settings` is not imported here, and that is the point. The bot
process and this one are different containers with different secrets and
different failure modes: the bot needs DISCORD_TOKEN, an LLM key and a
writable database path; this service needs an OAuth2 client secret and
nothing else the bot has. Sharing one Settings class would mean every
deployment of either service had to satisfy the other's required fields, and
a web container would be handed credentials it has no use for -- the opposite
of the container isolation this sub-phase exists to establish.

Every variable is read with a ``LYVURE_WEB_`` prefix so that mounting the
bot's own ``.env`` into this container by accident configures nothing rather
than configuring something subtly wrong.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from typing import Final, Literal, TextIO
from urllib.parse import urlparse

from dotenv.parser import parse_stream
from pydantic import (
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from lyvure_web.price_plans import PriceCatalog, PriceConfigurationError, build_catalog

ENV_EXAMPLE_HINT = "Copy web/.env.example to web/.env and fill in the required values."

# Exactly the three values Starlette's set_cookie accepts. Declared as the
# config field's type rather than checked in a validator body, so the value
# reaches set_cookie without a cast and a fourth spelling cannot be introduced
# without the type system noticing.
SameSitePolicy = Literal["lax", "strict", "none"]

# The Stripe key prefixes this service recognises. Only the test-mode pair is
# accepted unless LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE is set: Phase 4c is built and
# verified against Stripe's test mode exclusively, and going live is the
# operator's own separate, deliberate step -- a flag they set, never a key
# pasted into the wrong line.
STRIPE_TEST_KEY_PREFIXES = ("sk_test_", "rk_test_")
STRIPE_LIVE_KEY_PREFIXES = ("sk_live_", "rk_live_")

# The shortest shared secret accepted for the bot's internal billing API --
# the same floor the bot itself enforces (lyvure.config).
MIN_BOT_INTERNAL_API_SECRET_LENGTH = 32

# Stripe object IDs and secrets are ASCII letters, digits and underscores. A
# value carrying anything else is a copy-paste accident (a quote, a space, a
# newline), and one that would travel into a header or a form body.
_STRIPE_TOKEN_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)

# Discord's own documented ceiling for GET /users/@me/guilds. Used as the page
# size for every guild listing so the common case (a bot in fewer than 200
# guilds, a user in fewer than 200 guilds) costs exactly one request against a
# route Discord rate-limits tightly.
DISCORD_GUILD_PAGE_SIZE = 200

# The most addresses LYVURE_WEB_TRUSTED_PROXY_ADDRESSES may name. The deployed
# chain has exactly one hop in front of this service (the frontend container);
# a list long enough to need more than this is a configuration that has stopped
# meaning "the frontend" and started meaning "a network".
MAX_TRUSTED_PROXY_ADDRESSES: Final[int] = 8

# Upper bounds on every rate-limit setting. Not policy -- the defaults are --
# but a ceiling that keeps a typo (an extra zero, a per-second figure pasted
# into a per-minute field) from silently switching a limit off.
MAX_RATE_LIMIT_BURST: Final[int] = 10_000
MAX_RATE_LIMIT_PER_MINUTE: Final[float] = 60_000.0
MAX_RATE_LIMIT_TRACKED_CLIENTS: Final[int] = 1_000_000


class WebConfigurationError(Exception):
    """Raised when the web service's configuration is missing or invalid.

    Mirrors lyvure.config.ConfigurationError's role in the bot process: one
    application-specific exception the entry point can catch to print an
    actionable message, instead of a pydantic error structure surfacing
    through uvicorn's startup traceback.
    """


def _require_absolute_http_url(value: str, field_name: str) -> str:
    """Reject anything that is not an absolute http(s) URL with a host.

    Applied to both configured URLs because a relative or scheme-less value
    fails in two different unhelpful ways -- Discord rejects the authorize
    request for redirect_uri, and the browser resolves a scheme-less redirect
    against our own origin for the post-login target -- neither of which
    points at the actual typo.
    """
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"{field_name} must be an absolute http(s) URL including a host. " + ENV_EXAMPLE_HINT
        )
    return value


def _require_non_blank(value: str, field_name: str) -> str:
    """Reject a blank required value, naming the variable and never echoing the value."""
    if not value.strip():
        raise ValueError(
            f"{field_name.upper()} is required (set LYVURE_WEB_{field_name.upper()}). "
            + ENV_EXAMPLE_HINT
        )
    return value.strip()


def _require_stripe_token(value: str, *, field_name: str, prefixes: tuple[str, ...]) -> str:
    """Reject a Stripe credential or ID with the wrong prefix or a stray character.

    The value itself is never echoed into the error: a secret key pasted into
    the wrong variable must not end up in a startup log line.
    """
    matched = next((prefix for prefix in prefixes if value.startswith(prefix)), None)
    if matched is None or len(value) == len(matched) or len(value) > 255:
        raise ValueError(
            f"{field_name} must be one of {', '.join(prefixes)} followed by the rest of the value. "
            + ENV_EXAMPLE_HINT
        )
    if not set(value) <= _STRIPE_TOKEN_CHARACTERS:
        raise ValueError(
            f"{field_name} contains characters a Stripe value never has (check for quotes, "
            "spaces or a trailing newline). " + ENV_EXAMPLE_HINT
        )
    return value


def parse_trusted_proxy_addresses(value: str) -> frozenset[IPv4Address | IPv6Address]:
    """Parse a comma-separated list of proxy addresses into the set the middleware trusts.

    Parameters
    ----------
    value
        Comma-separated IPv4 or IPv6 addresses; blank entries are ignored, so an
        empty string means "trust no proxy".

    Returns
    -------
    frozenset[IPv4Address | IPv6Address]
        The addresses, with IPv4-mapped IPv6 forms folded to plain IPv4 so the
        comparison against a connection's peer cannot miss on spelling.

    Raises
    ------
    ValueError
        For an entry that is not a single address (a hostname, a network, a
        port), for the unspecified address, or for more than
        MAX_TRUSTED_PROXY_ADDRESSES entries.

    Notes
    -----
    Single addresses only, deliberately. A network would make every host on it
    a party that may choose the client address this service logs and
    rate-limits by -- on a Docker bridge that includes the gateway, i.e. every
    process on the host. The deployment pins the frontend container's address
    instead (web/docker-compose.yml), and this is where that pin is enforced.
    """
    entries = [entry.strip() for entry in value.split(",") if entry.strip()]
    if len(entries) > MAX_TRUSTED_PROXY_ADDRESSES:
        raise ValueError(
            f"TRUSTED_PROXY_ADDRESSES may name at most {MAX_TRUSTED_PROXY_ADDRESSES} addresses."
        )
    addresses: set[IPv4Address | IPv6Address] = set()
    for entry in entries:
        try:
            address = ip_address(entry)
        except ValueError:
            raise ValueError(
                "TRUSTED_PROXY_ADDRESSES must be single IP addresses separated by commas "
                "(no hostnames, networks or ports)."
            ) from None
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if address.is_unspecified:
            raise ValueError(
                "TRUSTED_PROXY_ADDRESSES must not contain the unspecified address; "
                "it would mean trusting a forwarding header from anyone."
            )
        addresses.add(address)
    return frozenset(addresses)


# Compose, Next and the server entrypoint read these case-sensitively.
_EXTERNAL_KEYS: Final = frozenset(
    {"LYVURE_WEB_HOST", "LYVURE_WEB_PORT", "LYVURE_WEB_FRONTEND_PORT", "LYVURE_WEB_BACKEND_ORIGIN"}
)


def _dotenv_names(stream: TextIO) -> Iterator[str]:
    """Inspect bindings before duplicates disappear, without exposing raw input."""
    for binding in parse_stream(stream):
        if binding.error:
            raise WebConfigurationError("Malformed web environment file. Check web/.env.example.")
        if binding.key is not None:
            if binding.value is None and binding.key.upper().startswith("LYVURE_WEB_"):
                raise WebConfigurationError("Missing assignment for a LYVURE_WEB_ key.")
            yield binding.key


def _check_web_names(names: Iterable[str], allowed: set[str]) -> None:
    """Fail closed before settings can silently discard stale or misspelled keys."""
    seen: set[str] = set()
    for name in names:
        key = name.upper()
        if key.startswith("AURA_WEB_"):
            raise WebConfigurationError(
                "Replace every AURA_WEB_ key with LYVURE_WEB_ before startup."
            )
        if not key.startswith("LYVURE_WEB_"):
            continue
        if key in _EXTERNAL_KEYS and name != key:
            raise WebConfigurationError("Use uppercase LYVURE_WEB_ names for external settings.")
        if key not in allowed:
            raise WebConfigurationError("Unknown LYVURE_WEB_ key. Check web/.env.example.")
        if key in seen:
            raise WebConfigurationError("Duplicate LYVURE_WEB_ key in one configuration source.")
        seen.add(key)


class WebSettings(BaseSettings):
    """Typed, validated configuration for the OAuth2 web backend."""

    model_config = SettingsConfigDict(
        env_prefix="LYVURE_WEB_",
        env_file="web/.env",
        env_file_encoding="utf-8",
        extra="ignore",
        # A refused value is never echoed into the error. Pydantic's default is
        # to include `input_value` -- and for a model-level validator, every
        # input at once -- so without this a single `logger.exception` around
        # settings loading would write the Stripe key, the webhook secret and
        # the bot token into a log line.
        hide_input_in_errors=True,
    )

    # No defaults on the three credentials: a blank value and a missing one
    # must be indistinguishable failures, both caught by the validator below,
    # rather than one of them starting a service that 401s on every login.
    #
    # Every secret in this class is a SecretStr (Phase 4c audit, F-10): its repr
    # and str are masked, so printing these settings -- or the ServiceContext
    # that holds them -- cannot leak one. The plain value is read with
    # .get_secret_value() only where a request is actually authenticated with it.
    discord_client_id: str = Field(default="", validate_default=True)
    discord_client_secret: SecretStr = Field(default="", validate_default=True)
    # The bot's own token, used for exactly one read-only question: which
    # guilds is Lyvure actually in. See lyvure_web.discord_api.DiscordClient.
    # fetch_bot_guild_ids for why that question is asked of Discord rather
    # than of Lyvure's database, and web/README.md for the blast-radius
    # trade-off this choice accepts.
    discord_bot_token: SecretStr = Field(default="", validate_default=True)

    # Must byte-for-byte match one of the redirect URIs registered on the
    # Discord application, and is sent twice (authorize, then token exchange)
    # because Discord verifies it on both legs.
    oauth_redirect_uri: str = "http://localhost:3000/api/auth/callback"
    # Where the browser is sent after a successful callback. Config-only, and
    # deliberately NOT overridable by a query parameter: letting the caller
    # choose the post-login destination is the textbook open-redirect hole in
    # an OAuth callback, and there is no 4b feature that needs it.
    post_login_redirect_url: str = "http://localhost:3000/"

    session_cookie_name: str = "lyvure_session"
    oauth_state_cookie_name: str = "lyvure_oauth_state"
    # Secure by default. http://localhost is a trustworthy origin in current
    # browsers, so Secure cookies work in local development without loosening
    # this; it exists as a switch only for a plain-HTTP host that is not
    # localhost, which should be a conscious act rather than a default.
    session_cookie_secure: bool = True
    # Lax, not Strict: the OAuth callback is a top-level cross-site navigation
    # from discord.com, and Strict would withhold the state cookie exactly
    # there -- breaking the CSRF check it exists to perform. Lax still blocks
    # the cross-site sub-requests that CSRF actually rides on.
    session_cookie_samesite: SameSitePolicy = "lax"

    session_ttl_seconds: int = Field(default=7 * 24 * 3600, gt=0)
    oauth_state_ttl_seconds: int = Field(default=600, gt=0)
    # Both stores are in-memory and grow on unauthenticated input (anyone can
    # hit /api/auth/login), so both need a ceiling. See lyvure_web.sessions for
    # the eviction order these bounds trigger.
    max_sessions: int = Field(default=10_000, gt=0)
    max_pending_states: int = Field(default=10_000, gt=0)

    discord_api_base: str = "https://discord.com/api/v10"
    http_timeout_seconds: float = Field(default=10.0, gt=0)
    # How long the bot's guild-membership list is reused before refetching.
    # /users/@me/guilds is the route Discord rate-limits hardest for dashboard
    # workloads, and bot membership changes on human timescales, so a short
    # cache costs nothing in freshness and removes one Discord round trip from
    # every page load.
    bot_guilds_cache_ttl_seconds: float = Field(default=60.0, gt=0)
    # How far past the TTL a cached list may still be served when a refresh
    # fails. Serving a five-minute-old membership list through a Discord
    # hiccup is strictly better than showing a logged-in user an error page;
    # past that the list is dropped and the request fails closed rather than
    # answering from something stale enough to be wrong.
    bot_guilds_stale_tolerance_seconds: float = Field(default=300.0, ge=0)
    # How long one user's own guild list is reused. Discord's per-user bucket
    # on /users/@me/guilds refused the second call of a single page load in
    # production, so a page load must cost one call, not one per endpoint.
    # Short, because it is also what decides who may act for which guild: a
    # user who loses Manage Server keeps this view for at most this long (plus
    # the tolerance below, and only while Discord is failing).
    user_guilds_cache_ttl_seconds: float = Field(default=30.0, gt=0)
    # How far past that TTL a user's list may still be served when Discord
    # fails or rate-limits the refresh. A rejected token is never bridged.
    user_guilds_stale_tolerance_seconds: float = Field(default=60.0, ge=0)
    # Candidate review still uses this age limit. Setup and billing require
    # a new lookup, possibly shared with another request still in flight.
    setup_write_permission_max_age_seconds: float = Field(default=5.0, gt=0, le=30.0)

    # --- Stripe (Phase 4c) ---------------------------------------------------
    # The API key this service calls Stripe with. A restricted key (rk_) with
    # only the permissions listed in web/.env.example is recommended over a
    # full secret key (sk_). Never sent to the browser, never logged.
    stripe_secret_key: SecretStr = Field(default="", validate_default=True)
    # The signing secret of the webhook endpoint (whsec_...). Every webhook
    # request is verified against it before its body is read as an event.
    stripe_webhook_secret: SecretStr = Field(default="", validate_default=True)
    # The recurring Price a Pro subscription is created for (Phase 4c form).
    # Config-only: the browser chooses a guild, never what it is charged.
    # Optional since Stufe 6b: LYVURE_WEB_STRIPE_PRICES replaces it, and a
    # deployment with only this set sells Pro monthly exactly as before.
    stripe_price_id: str = ""
    # Stufe 6b: every Price ID with its plan and interval --
    # "pro:month=price_...,pro:year=price_...,pro_plus:month=price_...,
    # pro_plus:year=price_..." (all four). See lyvure_web.price_plans.
    stripe_prices: str = ""
    # The prepared founder offer: Pro only ("pro:month=price_..." and/or
    # "pro:year=price_..."), sold to new subscriptions until FOUNDER_UNTIL (an
    # ISO 8601 instant with an offset). Both empty -- the default -- is no
    # founder price at all; only one of them set refuses the start.
    stripe_founder_prices: str = ""
    founder_until: str = ""
    # Off by default, and refused at startup when a live key is configured
    # without it. See STRIPE_LIVE_KEY_PREFIXES above for why.
    stripe_allow_live_mode: bool = False
    # The customer portal configuration (bpc_...) every portal session is
    # opened with. Optional: without it Stripe uses the account's default
    # configuration. Either way, the portal can do no harm to what a guild is
    # entitled to -- a subscription moved off the Pro price or to quantity 0
    # stops granting Pro (lyvure_web.stripe_api, on_pro_price) -- so a missing or
    # permissive configuration costs the customer, never the operator. Setting
    # it pins the portal's powers in code instead of in dashboard state: create
    # one with plan switching and quantity changes disabled (web/README.md).
    stripe_portal_configuration_id: str | None = None
    stripe_api_base: str = "https://api.stripe.com"
    # How long the prices read from Stripe are reused, and how old they may
    # get while Stripe cannot be read before nothing can be bought.
    stripe_price_cache_ttl_seconds: float = Field(default=300.0, ge=10.0, le=3600.0)
    stripe_price_max_age_seconds: float = Field(default=900.0, ge=10.0, le=24 * 3600.0)
    # The hosted expiry also bounds the per-guild checkout lease. Rounding
    # to the next ten-minute boundary must stay within Stripe's 24 hours.
    checkout_session_minutes: int = Field(default=30, ge=30, le=1430)
    # Compatibility only. The bot owns active leases and never evicts a live entry.
    checkout_intent_max_entries: int = Field(default=10_000, ge=1, le=1_000_000)

    # Where Stripe sends the browser back to. Config-only for the same reason
    # post_login_redirect_url is: a caller-chosen return target is an open
    # redirect with a payment page in the middle of it.
    checkout_success_url: str = "http://localhost:3000/?checkout=success"
    checkout_cancel_url: str = "http://localhost:3000/?checkout=cancelled"
    billing_portal_return_url: str = "http://localhost:3000/"

    # How often every subscription is re-fetched from Stripe and pushed to the
    # bot, independent of webhooks. Stripe retries an undelivered webhook for
    # three days in live mode and a few hours in a sandbox; an event lost past
    # that would otherwise leave a paying guild on Free until its next
    # renewal. Six hours bounds that to well inside one renewal grace period.
    stripe_reconcile_interval_seconds: float = Field(
        default=6 * 3600.0, ge=60.0, le=7 * 24 * 3600.0
    )

    # --- The bot's internal billing API (Phase 4c) --------------------------
    # This service never opens Lyvure's database (see web/README.md); it hands
    # subscription snapshots to the bot process, which stays the only writer.
    bot_internal_api_url: str = Field(default="", validate_default=True)
    bot_internal_api_secret: SecretStr = Field(default="", validate_default=True)

    # --- The client address and rate limiting (web deployment) ---------------
    # The addresses whose X-Forwarded-For this service believes: in the deployed
    # compose project exactly one, the frontend container's pinned address (set
    # there, under `environment:`, next to the pin itself). Empty -- the default
    # -- trusts no forwarding header at all, so a run without that topology
    # keys every limit by the connection's own peer. See lyvure_web.client_address.
    trusted_proxy_addresses: str = ""

    # Per-client token buckets (lyvure_web.rate_limit). Each pair is a burst --
    # how many requests may arrive at once -- and the sustained rate the bucket
    # refills at. The reasoning behind each default is in web/.env.example.
    rate_limit_auth_burst: int = Field(default=20, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_auth_per_minute: float = Field(default=10.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    rate_limit_billing_burst: int = Field(default=6, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_billing_per_minute: float = Field(default=2.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    rate_limit_webhook_burst: int = Field(default=60, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_webhook_per_minute: float = Field(default=60.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    rate_limit_global_burst: int = Field(default=60, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_global_per_minute: float = Field(default=60.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    # Changing a server's setup (POST /api/setup/guilds/{id}/apply), limited
    # per signed-in user AND per server, on top of the per-address global
    # bucket: each apply is a fresh Discord permission check, a member lookup
    # by the bot and up to a few hundred database writes, and a person makes a
    # handful. The per-server limit holds however many admins or sessions act
    # for one server. Memory is bounded by rate_limit_max_tracked_clients.
    rate_limit_setup_user_burst: int = Field(default=10, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_setup_user_per_minute: float = Field(default=4.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    rate_limit_setup_guild_burst: int = Field(default=10, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_setup_guild_per_minute: float = Field(
        default=4.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    # Reading a server's setup (GET /api/setup/guilds/{id}) per signed-in
    # user: each read is a member lookup the bot makes against Discord. The
    # overview reads up to 12 servers at once, so the burst allows that twice.
    rate_limit_setup_read_burst: int = Field(default=30, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_setup_read_per_minute: float = Field(
        default=30.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    # Reading a server's knowledge (facts, a fact, candidates, the data page)
    # per signed-in user: each read is a member lookup the bot makes against
    # Discord. Paging, filtering and searching a list are a few reads a
    # minute; the burst covers opening the four views quickly.
    rate_limit_knowledge_read_burst: int = Field(default=30, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_knowledge_read_per_minute: float = Field(
        default=30.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    # Confirming or discarding a candidate, per signed-in user and per server.
    # Working through a queue is one decision every few seconds at most, each
    # a fresh Discord check and a member lookup by the bot.
    rate_limit_review_user_burst: int = Field(default=20, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_review_user_per_minute: float = Field(
        default=10.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    rate_limit_review_guild_burst: int = Field(default=30, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_review_guild_per_minute: float = Field(
        default=15.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    # Changing a plan (upgrade, planning or taking back a downgrade), per
    # signed-in user and per server: each is a fresh Discord check and up to
    # three Stripe writes, and a person makes one or two. Low on purpose: a
    # quick back and forth between plans is exactly what is limited.
    rate_limit_plan_change_user_burst: int = Field(default=4, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_plan_change_user_per_minute: float = Field(
        default=1.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    rate_limit_plan_change_guild_burst: int = Field(default=6, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_plan_change_guild_per_minute: float = Field(
        default=2.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    # Reading one server's plan page, per signed-in user: a bot read, and for
    # the payer one Stripe read of the subscription and its schedule.
    rate_limit_plan_read_burst: int = Field(default=20, ge=1, le=MAX_RATE_LIMIT_BURST)
    rate_limit_plan_read_per_minute: float = Field(default=20.0, gt=0, le=MAX_RATE_LIMIT_PER_MINUTE)
    # How many distinct clients each bucket remembers before forgetting the
    # least recently seen. The limiter's memory is bounded by this, not by
    # traffic: about 270 bytes per remembered client, so roughly 11 MB at the
    # default with all four buckets full (measured with tracemalloc).
    rate_limit_max_tracked_clients: int = Field(
        default=10_000, ge=1, le=MAX_RATE_LIMIT_TRACKED_CLIENTS
    )

    log_level: str = "INFO"

    _price_catalog: PriceCatalog | None = PrivateAttr(default=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Check each source before merging. Process overrides of valid file keys are intentional."""
        allowed = {f"LYVURE_WEB_{name.upper()}" for name in cls.model_fields} | _EXTERNAL_KEYS
        _check_web_names(os.environ, allowed)
        if isinstance(dotenv_settings, DotEnvSettingsSource) and dotenv_settings.env_file:
            files = dotenv_settings.env_file
            paths = [files] if isinstance(files, (str, os.PathLike)) else files
            for file in paths:
                path = Path(file).expanduser()
                if path.is_file():
                    # dotenv_values collapses duplicates before Pydantic sees them.
                    with path.open(encoding=dotenv_settings.env_file_encoding) as stream:
                        _check_web_names(_dotenv_names(stream), allowed)
        return init_settings, env_settings, dotenv_settings, file_secret_settings

    @field_validator("log_level")
    @classmethod
    def _level(cls, value: str) -> str:
        """Reject unknown levels before a logging library can echo their input."""
        level = value.strip().upper()
        if level not in logging.getLevelNamesMapping():
            raise ValueError("LYVURE_WEB_LOG_LEVEL must name a logging level.")
        return level

    @field_validator("discord_client_id", "bot_internal_api_url")
    @classmethod
    def _reject_blank_required_values(cls, value: str, info: object) -> str:
        return _require_non_blank(value, getattr(info, "field_name", "value"))

    @field_validator(
        "discord_client_secret",
        "discord_bot_token",
        "stripe_secret_key",
        "stripe_webhook_secret",
        "bot_internal_api_secret",
    )
    @classmethod
    def _reject_blank_secrets(cls, value: SecretStr, info: object) -> SecretStr:
        return SecretStr(
            _require_non_blank(value.get_secret_value(), getattr(info, "field_name", "secret"))
        )

    @field_validator("stripe_portal_configuration_id", mode="before")
    @classmethod
    def _blank_portal_configuration_means_unset(cls, value: object) -> object:
        """Treat `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID=` left blank as unset."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("stripe_portal_configuration_id")
    @classmethod
    def _stripe_portal_configuration_id_shape(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_stripe_token(
            value, field_name="STRIPE_PORTAL_CONFIGURATION_ID", prefixes=("bpc_",)
        )

    @field_validator("discord_client_id")
    @classmethod
    def _client_id_is_a_snowflake(cls, value: str) -> str:
        """Reject a client ID that is not a bare snowflake.

        It is interpolated into the authorize URL the browser is redirected
        to; a value carrying a ``&`` or ``#`` would silently become extra
        query parameters on that URL rather than a wrong client ID, which is
        a far harder thing to diagnose from the Discord error page.
        """
        if not value.isdigit():
            raise ValueError(
                "DISCORD_CLIENT_ID must be a numeric Discord snowflake. " + ENV_EXAMPLE_HINT
            )
        return value

    @field_validator("oauth_redirect_uri")
    @classmethod
    def _redirect_uri_is_absolute(cls, value: str) -> str:
        return _require_absolute_http_url(value, "OAUTH_REDIRECT_URI")

    @field_validator("post_login_redirect_url")
    @classmethod
    def _post_login_url_is_absolute(cls, value: str) -> str:
        return _require_absolute_http_url(value, "POST_LOGIN_REDIRECT_URL")

    @field_validator("discord_api_base")
    @classmethod
    def _api_base_is_absolute(cls, value: str) -> str:
        """Validate and normalise the API base, trailing slash included.

        Every call site builds its URL as ``f"{api_base}/oauth2/token"``; a
        configured trailing slash would produce a double slash that Discord
        answers with a 404 rather than a useful error.
        """
        _require_absolute_http_url(value, "DISCORD_API_BASE")
        return value.rstrip("/")

    @field_validator("session_cookie_samesite", mode="before")
    @classmethod
    def _normalise_samesite(cls, value: object) -> object:
        """Lower-case and trim before the Literal above decides.

        Runs in "before" mode so `SAMESITE=Lax` from a .env is accepted and
        normalised, while anything outside the three legal values is still
        rejected by the type rather than by a hand-written membership check --
        which is what lets the value be passed straight to Starlette's
        set_cookie, whose own parameter is that same Literal.
        """
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("stripe_secret_key")
    @classmethod
    def _stripe_secret_key_shape(cls, value: SecretStr) -> SecretStr:
        _require_stripe_token(
            value.get_secret_value(),
            field_name="STRIPE_SECRET_KEY",
            prefixes=STRIPE_TEST_KEY_PREFIXES + STRIPE_LIVE_KEY_PREFIXES,
        )
        return value

    @field_validator("stripe_webhook_secret")
    @classmethod
    def _stripe_webhook_secret_shape(cls, value: SecretStr) -> SecretStr:
        _require_stripe_token(
            value.get_secret_value(), field_name="STRIPE_WEBHOOK_SECRET", prefixes=("whsec_",)
        )
        return value

    @field_validator("stripe_price_id")
    @classmethod
    def _stripe_price_id_shape(cls, value: str) -> str:
        if not value.strip():
            return ""
        return _require_stripe_token(
            value.strip(), field_name="STRIPE_PRICE_ID", prefixes=("price_",)
        )

    @model_validator(mode="after")
    def _prices_form_one_catalog(self) -> WebSettings:
        """Build the price catalog once, refusing every contradiction (lyvure_web.price_plans)."""
        try:
            self._price_catalog = build_catalog(
                prices=self.stripe_prices,
                founder_prices=self.stripe_founder_prices,
                founder_until=self.founder_until,
                legacy_price_id=self.stripe_price_id,
            )
        except PriceConfigurationError as exc:
            raise ValueError(f"{exc} {ENV_EXAMPLE_HINT}") from None
        return self

    @property
    def price_catalog(self) -> PriceCatalog:
        """Return the configured prices: which Price ID is which plan and interval.

        Returns
        -------
        PriceCatalog
            Built and checked at construction, so this never raises.
        """
        assert self._price_catalog is not None
        return self._price_catalog

    @field_validator("checkout_success_url")
    @classmethod
    def _checkout_success_url_is_absolute(cls, value: str) -> str:
        return _require_absolute_http_url(value, "CHECKOUT_SUCCESS_URL")

    @field_validator("checkout_cancel_url")
    @classmethod
    def _checkout_cancel_url_is_absolute(cls, value: str) -> str:
        return _require_absolute_http_url(value, "CHECKOUT_CANCEL_URL")

    @field_validator("billing_portal_return_url")
    @classmethod
    def _portal_return_url_is_absolute(cls, value: str) -> str:
        return _require_absolute_http_url(value, "BILLING_PORTAL_RETURN_URL")

    @field_validator("stripe_api_base")
    @classmethod
    def _stripe_api_base_is_absolute(cls, value: str) -> str:
        _require_absolute_http_url(value, "STRIPE_API_BASE")
        return value.rstrip("/")

    @field_validator("bot_internal_api_url")
    @classmethod
    def _bot_internal_api_url_is_absolute(cls, value: str) -> str:
        _require_absolute_http_url(value, "BOT_INTERNAL_API_URL")
        return value.rstrip("/")

    @field_validator("bot_internal_api_secret")
    @classmethod
    def _bot_internal_api_secret_is_strong(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if len(raw) < MIN_BOT_INTERNAL_API_SECRET_LENGTH:
            raise ValueError(
                f"BOT_INTERNAL_API_SECRET must be at least {MIN_BOT_INTERNAL_API_SECRET_LENGTH} "
                "characters and equal to INTERNAL_API_SECRET in the bot's .env. " + ENV_EXAMPLE_HINT
            )
        if not all(
            character.isascii() and character.isprintable() and not character.isspace()
            for character in raw
        ):
            raise ValueError(
                "BOT_INTERNAL_API_SECRET may contain only printable ASCII characters without spaces."
            )
        return value

    @field_validator("trusted_proxy_addresses")
    @classmethod
    def _trusted_proxy_addresses_are_addresses(cls, value: str) -> str:
        parse_trusted_proxy_addresses(value)
        return value.strip()

    @property
    def trusted_proxies(self) -> frozenset[IPv4Address | IPv6Address]:
        """The parsed set of proxy addresses whose X-Forwarded-For is believed.

        Returns
        -------
        frozenset[IPv4Address | IPv6Address]
            Empty unless LYVURE_WEB_TRUSTED_PROXY_ADDRESSES names at least one
            address; validated at construction, so this never raises.
        """
        return parse_trusted_proxy_addresses(self.trusted_proxy_addresses)

    @model_validator(mode="after")
    def _live_mode_is_a_deliberate_decision(self) -> WebSettings:
        """Refuse a live Stripe key unless live mode was switched on explicitly."""
        if self.stripe_live_mode and not self.stripe_allow_live_mode:
            raise ValueError(
                "STRIPE_SECRET_KEY is a LIVE key, and STRIPE_ALLOW_LIVE_MODE is not set. Live "
                "payments are a separate, deliberate step: use a test key (sk_test_/rk_test_) "
                "or set LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE=true on purpose."
            )
        return self

    @property
    def stripe_live_mode(self) -> bool:
        """Whether the configured key is a live-mode key (events must then be live too).

        Returns
        -------
        bool
            True when the configured secret key is a live-mode key, in which case
            only live events are accepted.
        """
        return self.stripe_secret_key.get_secret_value().startswith(STRIPE_LIVE_KEY_PREFIXES)

    @property
    def frontend_origin(self) -> str:
        """The single browser origin this service serves, derived from the post-login URL.

        Returns
        -------
        str
            The single scheme-and-host origin this service serves, derived from the
            post-login URL so the two cannot disagree.

        Notes
        -----
        Mutating billing requests must come from here. Derived rather than
        configured separately so the two can never disagree.
        """
        parsed = urlparse(self.post_login_redirect_url)
        return f"{parsed.scheme}://{parsed.netloc}".lower()

    @field_validator("session_cookie_name", "oauth_state_cookie_name")
    @classmethod
    def _cookie_name_is_a_token(cls, value: str) -> str:
        """Reject cookie names containing characters that would break Set-Cookie.

        A name with a space, semicolon or equals sign does not fail loudly --
        it emits a header the browser silently discards or, worse, parses as
        two attributes, which would look like "the session just never sticks."
        """
        stripped = value.strip()
        if not stripped or not all(
            character.isalnum() or character in "_-." for character in stripped
        ):
            raise ValueError("cookie names must be non-empty and alphanumeric/._- only.")
        return stripped


def load_web_settings() -> WebSettings:
    """Load and validate web settings, raising WebConfigurationError on failure.

    Returns
    -------
    WebSettings
        A fully validated configuration.

    Raises
    ------
    WebConfigurationError
        On any validation failure, carrying one plain-text message rather
        than pydantic's structured error.

    Notes
    -----
    The entry point production code should use, for the same reason
    lyvure.config.load_settings exists: it flattens pydantic's error structure
    into one readable line so a misconfigured container fails immediately with
    an actionable cause instead of a traceback from inside uvicorn.
    """
    try:
        return WebSettings()
    except ValidationError as exc:
        # include_input=False: the flattened message is built from the
        # validators' own text, and the raw values -- secrets among them --
        # are not even handed to this loop.
        messages = [
            str(error.get("ctx", {}).get("error", error["msg"]))
            for error in exc.errors(include_input=False)
        ]
        raise WebConfigurationError(" ".join(messages)) from None
