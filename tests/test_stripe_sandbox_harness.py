"""Exercise the future guided test without a Stripe account, user files or network."""

from __future__ import annotations

import sys

import pytest

import verify_stripe_sandbox as sandbox
from lyvure.internal_access import AccessRefusal, authorize_manager


@pytest.fixture
def settings() -> sandbox.Secrets:
    internal = "X" * 36
    return sandbox.Secrets(
        {
            "LYVURE_WEB_STRIPE_SECRET_KEY": "rk_test_fixture",
            "LYVURE_WEB_STRIPE_WEBHOOK_SECRET": "whsec_fixture",
            "LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK": "test",
            "LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID": "bpc_fixture",
            "LYVURE_WEB_STRIPE_PRICES": "pro:month=price_A,pro:year=price_B,pro_plus:month=price_C,pro_plus:year=price_D",
            "LYVURE_WEB_BOT_INTERNAL_API_SECRET": internal,
        },
        {"INTERNAL_API_SECRET": internal},
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("SECRET_KEY", "rk_live_fixture"),
        ("SECRET_KEY", "sk_test_fixture"),
        ("ALLOW_LIVE_MODE", "true"),
        ("API_BASE", "https://example.invalid"),
        ("MANAGED_PAYMENTS_COUNTRY_BLOCK", "off"),
        ("MANAGED_PAYMENTS_COUNTRY_BLOCK", "live"),
        ("PORTAL_CONFIGURATION_ID", ""),
        ("PRICES", ""),
        ("PRICE_ID", "price_A"),
        ("WEBHOOK_SECRET", ""),
    ],
)
def test_requires_restricted_sandbox_and_current_contract(settings, key, value):
    settings.validate()
    settings.web[f"LYVURE_WEB_STRIPE_{key}"] = value
    with pytest.raises(sandbox.SandboxRefusal):
        settings.validate()


def test_no_implicit_internal_key(settings):
    settings.root.clear()
    with pytest.raises(sandbox.SandboxRefusal):
        settings.validate()


@pytest.mark.parametrize(
    "args", [[], ["--run-sandbox"], ["--run-sandbox", "--account", "acct_fixture"]]
)
def test_operator_must_opt_in_before_loading_any_files(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["verify_stripe_sandbox.py", *args])
    monkeypatch.setattr(sandbox.Secrets, "load", lambda: pytest.fail("read local credentials"))
    with pytest.raises(SystemExit) as exc:
        sandbox.main()
    assert exc.value.code == 2


async def test_bot_authorizes_only_the_matching_discord_fixture():
    discord = sandbox.FixtureDiscord()
    for guild, user, expected in (
        (1000, 5000, discord),
        (1000, 5001, AccessRefusal.ACTOR_NOT_PERMITTED),
        (2000, 5000, AccessRefusal.LYVURE_NOT_IN_GUILD),
    ):
        assert (
            await authorize_manager(discord, guild_id=guild, actor_user_id=user, timeout_seconds=1)
            is expected
        )


def test_sandbox_backend_can_be_built_with_only_local_discord_settings(settings, monkeypatch):
    import logging

    from lyvure_web import app

    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(sandbox.Secrets, "load", lambda: settings)
    monkeypatch.setenv("SBX_BOT_API_URL", "http://127.0.0.1:18081")
    monkeypatch.setenv("SBX_DISCORD_API_BASE", "http://127.0.0.1:18090/api/v10")
    monkeypatch.setattr(app, "create_app", lambda config: config)
    config = sandbox.build_backend()
    assert config.checkout_countries_confirmed
    assert not config.stripe_live_mode
    assert config.stripe_portal_configuration_id == "bpc_fixture"
    assert config.discord_api_base == "http://127.0.0.1:18090/api/v10"


@pytest.mark.parametrize("behavior", ["inclusive", "exclusive"])
@pytest.mark.parametrize("drift", ["none", "live", "tax_code", "currency", "archived"])
def test_guided_catalog_preflight_uses_cli_only(settings, tmp_path, monkeypatch, behavior, drift):
    from fake_stripe import FakeStripeState

    stripe = FakeStripeState()
    for (plan, interval), price in settings.catalog().regular.items():
        amount = 100 if plan == "pro" else 200
        obj = stripe.add_price(
            price,
            interval=interval,
            unit_amount=amount,
            tax_behavior=behavior,
            product={"active": True, "livemode": False, "tax_code": "txcd_12345678"},
        )
        obj["currency_options"] = obj["_currency_options"]
    target = stripe.prices["price_D"]
    if drift == "live":
        target["livemode"] = True
    if drift == "archived":
        target["active"] = False
    if drift == "tax_code":
        target["product"]["tax_code"] = "txcd_98765432"
    if drift == "currency":
        target["currency_options"]["eur"]["tax_behavior"] = (
            "exclusive" if behavior == "inclusive" else "inclusive"
        )
    cli = sandbox.StripeCli("acct_fixture")
    monkeypatch.setattr(cli, "get", lambda path, params: stripe.prices[path.split("/")[-1]])
    run = sandbox.Run(settings, sandbox.Report(settings), cli, sandbox.Stack(tmp_path), tmp_path)
    if drift == "none":
        sandbox.step_catalog(run)
        assert not run.report.failed
    else:
        with pytest.raises(sandbox.SandboxRefusal):
            sandbox.step_catalog(run)
