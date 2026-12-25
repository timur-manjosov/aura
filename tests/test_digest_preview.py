"""A saved digest has one rendering, independent of how it was requested."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.commands.digest import digest_command
from lyvure.config import CardStyle, MessageLook
from lyvure.db.digest_state import get_digest_runs
from lyvure.digest.scheduler import send_due_digests
from lyvure.setup_health import server_health
from tests.test_digest_command import _make_interaction
from tests.test_digest_scheduler import CHANNEL_A, GUILD_A, NOW, FakeGateway, configure, ready_guild
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401
from tests.test_plans_cost_brakes import _gate, _settings
from tests.test_setup_health import STATE, healthy_settings
from tests.test_setup_health import ready_guild as health_guild


@pytest.mark.parametrize(
    ("look", "style"),
    [
        (MessageLook.CLASSIC, CardStyle.EMBED),
        (MessageLook.CARD, CardStyle.EMBED),
        (MessageLook.CARD, CardStyle.CONTAINER),
    ],
)
async def test_preview_matches_dispatch_and_never_consumes_the_window(
    pair: DBPair, look: MessageLook, style: CardStyle
) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    guild = MagicMock(spec=discord.Guild, id=GUILD_A, preferred_locale="ko")
    guild.get_channel.return_value = None
    interaction = _make_interaction(db=db)
    interaction.guild = guild
    interaction.response.defer = AsyncMock()
    interaction.client.settings = _settings(digest_look=look, answer_card_style=style)
    interaction.client.plan_gate = PlanGate.unenforced()
    with patch("lyvure.commands.digest.utc_now", return_value=NOW):
        await digest_command.callback(interaction, preview=True)
    kwargs = interaction.followup.send.await_args.kwargs
    assert kwargs["ephemeral"] is True
    assert not kwargs["allowed_mentions"].everyone
    assert await get_digest_runs(other, guild_id=GUILD_A, limit=1) == []
    with patch.object(channel, "guild", guild), patch.object(channel, "send", AsyncMock()) as sent:
        assert (
            await send_due_digests(
                other, gw, now=NOW, plan_gate=PlanGate.unenforced(), look=look, card_style=style
            )
            == 1
        )
        posted = sent.await_args.kwargs
    if "embed" in kwargs:
        assert kwargs["embed"].to_dict() == posted["embed"].to_dict()
    else:
        assert kwargs["view"].to_components() == posted["view"].to_components()


async def test_preview_mixed_with_edits_is_refused_without_side_effects(pair: DBPair) -> None:
    db = pair[0]
    interaction = _make_interaction(db=db)
    await configure(db)
    before = db.total_changes
    await digest_command.callback(interaction, enabled=False, preview=True)
    interaction.response.send_message.assert_awaited_once()
    assert db.total_changes == before


@pytest.mark.parametrize("reason", ["failed", "unconfirmed"])
async def test_delivery_issue_is_visible_then_clears_after_recovery(
    pair: DBPair, reason: str
) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    channel.raises = (
        discord.Forbidden(MagicMock(status=403), "closed") if reason == "failed" else TimeoutError()
    )
    assert await send_due_digests(db, gw, now=NOW, plan_gate=PlanGate.unenforced()) == 0
    settings = healthy_settings(billing_complimentary_guild_ids=str(GUILD_A))

    async def issues() -> set[str]:
        health = await server_health(
            other,
            gate=_gate(settings),
            guild=health_guild(GUILD_A),
            state=replace(STATE, digest_channel_id=CHANNEL_A),
            settings=settings,
            intents=discord.Intents.all(),
            now=NOW,
        )
        return {issue.value for issue in health.issues}

    assert f"digest_{reason}" in await issues()
    channel.raises = None
    await send_due_digests(other, gw, now=NOW + timedelta(weeks=1), plan_gate=PlanGate.unenforced())
    assert f"digest_{reason}" not in await issues()


async def test_preview_queues_once_to_read_and_once_to_validate(pair: DBPair) -> None:
    """A later watermark invalidates a prepared display even if its text is unchanged."""
    from lyvure.db.connection import connection_lock
    from lyvure.digest import scheduler

    db, other = pair
    gateway = FakeGateway()
    await ready_guild(db, gateway)
    guild = MagicMock(spec=discord.Guild, id=GUILD_A, preferred_locale="de")
    guild.get_channel.return_value = None
    lock = connection_lock(db)

    async def preview() -> str:
        value = await scheduler.preview_digest(
            db, guild=guild, settings=_settings(), plan_gate=PlanGate.unenforced(), now=NOW
        )
        return value.status

    render = scheduler._render
    with (
        patch.object(lock, "acquire", wraps=lock.acquire) as queued,
        patch.object(db, "_execute", wraps=db._execute) as work,
    ):
        assert await preview() == "ready"
    assert queued.await_count == 2
    # The final comparison sees settings, sources and watermark together.
    assert work.await_count == 3

    from typing import Any

    async def deliver_first(*args: Any, **kwargs: Any) -> Any:
        assert not lock.locked()
        message = await render(*args, **kwargs)
        with patch.object(scheduler, "_render", render):
            assert (
                await send_due_digests(other, gateway, now=NOW, plan_gate=PlanGate.unenforced())
                == 1
            )
        return message

    with patch.object(scheduler, "_render", deliver_first):
        assert await preview() == "changed"
