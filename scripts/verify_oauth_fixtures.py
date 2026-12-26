"""ASGI factories for the Phase 4b live verification run.

Two factories, each started by uvicorn in its own process by
scripts/verify_oauth_flow.py, so the OAuth2 flow runs over real TCP sockets
with real HTTP rather than through an in-process transport. Everything the
backend does -- form-encoding the token exchange, sending Basic auth, setting
cookies, parsing JSON -- happens exactly as it would against Discord.

The dataset is the same shape as the test suite's: one moderator who manages
one Lyvure guild and one guild Lyvure is absent from, and one plain member with no
management rights anywhere. That combination is what makes the guild filter's
two conditions observable in the transcript rather than asserted in prose.
"""

from __future__ import annotations

import os

from pydantic import SecretStr

from fake_discord import (
    PERMISSION_MANAGE_GUILD,
    PERMISSION_SEND_MESSAGES,
    FakeDiscordState,
    FakeGuild,
    FakeUser,
    create_fake_discord,
)
from lyvure_web.app import create_app
from lyvure_web.config import WebSettings

CLIENT_ID = "123456789012345678"
CLIENT_SECRET = "verification-client-secret-DO-NOT-REUSE"
BOT_TOKEN = "verification-bot-token-DO-NOT-REUSE"

MODERATOR_ID = "5000"
PLAIN_MEMBER_ID = "6000"


def build_state() -> FakeDiscordState:
    """The fixture dataset, identical in both processes that need to know it."""
    state = FakeDiscordState(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, bot_token=BOT_TOKEN)
    state.guilds = {
        "1000": FakeGuild(id="1000", name="Lyvure Test Server", icon="a1b2c3d4"),
        "2000": FakeGuild(id="2000", name="Server Without Lyvure", icon=None),
        "3000": FakeGuild(id="3000", name="Server Where I Am A Member", icon=None),
    }
    # Lyvure is in 1000 and 3000, absent from 2000.
    state.bot_guild_ids = {"1000", "3000"}
    state.users = {
        MODERATOR_ID: FakeUser(
            id=MODERATOR_ID,
            username="moderator",
            global_name="The Moderator",
            avatar="deadbeef",
            guild_permissions={
                "1000": PERMISSION_MANAGE_GUILD,
                "2000": PERMISSION_MANAGE_GUILD,
                "3000": PERMISSION_SEND_MESSAGES,
            },
        ),
        PLAIN_MEMBER_ID: FakeUser(
            id=PLAIN_MEMBER_ID,
            username="plainmember",
            global_name=None,
            avatar=None,
            guild_permissions={
                "1000": PERMISSION_SEND_MESSAGES,
                "3000": PERMISSION_SEND_MESSAGES,
            },
        ),
    }
    return state


def build_fake():
    """uvicorn factory for the Discord stand-in."""
    return create_fake_discord(build_state())


def build_backend():
    """uvicorn factory for the real backend, pointed at the stand-in.

    Reads the fake's base URL and the frontend origin from the environment the
    parent script sets, so nothing about the application itself is special-
    cased for verification -- this is create_app with production settings.
    """
    return create_app(
        WebSettings(
            _env_file=None,
            discord_client_id=CLIENT_ID,
            discord_client_secret=SecretStr(CLIENT_SECRET),
            discord_bot_token=SecretStr(BOT_TOKEN),
            discord_api_base=os.environ["VERIFY_DISCORD_API_BASE"],
            oauth_redirect_uri=os.environ["VERIFY_REDIRECT_URI"],
            post_login_redirect_url=os.environ["VERIFY_POST_LOGIN_URL"],
            # Left at the production default (True) on purpose: the point of
            # this run is to see the real flags on the real wire.
            session_cookie_secure=True,
            # Required since Phase 4c, and never exercised by the OAuth run:
            # obviously-fake values that could not reach a real Stripe account
            # or a real bot even if something did call them.
            stripe_portal_configuration_id="bpc_safe",
            stripe_managed_payments_country_block="test",
            stripe_secret_key=SecretStr("sk_test_oauthVerificationNotARealKey"),
            stripe_webhook_secret=SecretStr("whsec_oauthVerificationNotARealSecret"),
            stripe_price_id="price_oauthVerificationNotARealPrice",
            stripe_api_base="http://127.0.0.1:9",
            bot_internal_api_url="http://127.0.0.1:9",
            bot_internal_api_secret=SecretStr("oauth-verification-not-a-real-internal-secret"),
        )
    )
