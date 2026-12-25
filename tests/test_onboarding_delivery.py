"""Synthetic member journeys through the welcome ledger, Discord and help."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import DEFAULT, AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.commands.help import help_command
from lyvure.config import CardStyle, MessageLook, Settings
from lyvure.db.connection import utc_day, utc_iso, write_transaction
from lyvure.db.deletion import forget_fact
from lyvure.db.guild_locale import set_locale_locked
from lyvure.db.onboarding_state import count_onboarding_sends_on
from lyvure.db.repository import init_schema, supersede_fact
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.onboarding.builder import build_onboarding_content
from lyvure.onboarding.listener import handle_member_join
from lyvure.setup_health import server_health
from tests.test_onboarding_listener import (
    CHANNEL_A,
    GUILD_A,
    GUILD_B,
    FakeGateway,
    _member,
    _settings,
    add_fact,
    configure,
    ready_guild,
)
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401
from tests.test_setup_health import STATE
from tests.test_setup_health import ready_guild as health_guild

TODAY = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
TOMORROW = TODAY + timedelta(seconds=1)


async def _deliver(
    db: aiosqlite.Connection,
    gw: FakeGateway,
    member: discord.Member,
    settings: Settings | None = None,
    gate: PlanGate | None = None,
) -> None:
    await handle_member_join(
        member,
        db=db,
        gateway=gw,
        settings=settings or _settings(),
        plan_gate=gate or PlanGate.unenforced(),
    )


async def _count(db: aiosqlite.Connection, day: datetime = TODAY) -> int:
    return await count_onboarding_sends_on(db, guild_id=GUILD_A, day=utc_day(day))


async def test_order_and_eligibility_with_no_vectors(pair: DBPair) -> None:
    db, _ = pair
    await add_fact(db, content="First rule.")
    await add_fact(db, content="Later rule.")
    await add_fact(db, content="Tournament on 2022-01-03.", category="event")
    await add_fact(db, content="New year on 2026-12-31.", category="event")
    await add_fact(db, content="Every Friday since 2020-04-03.", category="event")
    await add_fact(db, content="Rules apply since 2020-04-03.")
    await add_fact(db, content="\u200b\u202e\n\t")
    await add_fact(db, content="Yesterday.", category="milestone")
    await add_fact(db, content="Another guild.", guild_id=GUILD_B)
    traced: list[str] = []
    await db.set_trace_callback(traced.append)
    try:
        content = await build_onboarding_content(db, guild_id=GUILD_A, limit=15, today=TODAY.date())
    finally:
        await db.set_trace_callback(None)
    assert [f.content for f in content.rules] == [
        "Rules apply since 2020-04-03.",
        "Later rule.",
        "First rule.",
    ]
    assert [f.content for f in content.other] == [
        "Every Friday since 2020-04-03.",
        "New year on 2026-12-31.",
    ]
    assert content.total_eligible == 5
    # Take the generation before the first page in case another is needed.
    version, query = traced
    assert version == "PRAGMA main.data_version"
    assert "embedding" not in query.lower()


async def test_wave_of_one_hundred_joins_is_bounded_and_shared(pair: DBPair) -> None:
    db, _ = pair
    gw = FakeGateway()
    await ready_guild(db, gw, with_content=False)
    await db.executemany(
        """INSERT INTO facts (guild_id,channel_id,message_id,content,embedding,status,created_at)
           VALUES(?,?,?, ?, zeroblob(1536), 'active',?)""",
        [(GUILD_A, CHANNEL_A, i + 1, f"Guideline {i}.", utc_iso(TODAY)) for i in range(2000)],
    )
    await db.commit()
    settings = _settings()
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
            await asyncio.gather(
                *(_deliver(db, gw, _member(user_id=i + 1), settings) for i in range(100))
            )
    finally:
        await db.set_trace_callback(None)
    assert len(gw.sent) == 20
    assert await _count(db) == 20
    assert all("Guideline 1999." in str(m.embed.to_dict()) for m in gw.sent)
    # A full selection is shared by the live wave. Only bounded checks may repeat.
    reads = [q.lower() for q in statements if "from facts" in q.lower()]
    assert len([q for q in reads if "id in (" not in q]) == 1
    assert not any("embedding" in q for q in reads)
    assert len(statements) < 300


async def test_independent_connections_share_slots_and_reset_at_utc_midnight(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    settings = _settings()
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await asyncio.gather(
            *(
                _deliver(pair[i % 2], gw, _member(user_id=i + 1, joined_at=TODAY), settings)
                for i in range(100)
            )
        )
    assert len(gw.sent) == await _count(other) == 20
    with patch("lyvure.onboarding.listener.utc_now", return_value=TOMORROW):
        await _deliver(db, gw, _member(user_id=101, joined_at=TOMORROW), settings)
    assert len(gw.sent) == 21
    assert await _count(db, TOMORROW) == 1


@pytest.mark.parametrize("reverse", [True, False])
async def test_rejoin_is_quiet_even_across_midnight_and_out_of_order(
    pair: DBPair, reverse: bool
) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    moments = [TODAY, TOMORROW]
    if reverse:
        moments.reverse()
    for conn, moment in zip((db, other), moments, strict=True):
        with patch("lyvure.onboarding.listener.utc_now", return_value=moment):
            await _deliver(conn, gw, _member(user_id=17, joined_at=moment))
    assert len(gw.sent) == 1
    later = TODAY + timedelta(days=2)
    with patch("lyvure.onboarding.listener.utc_now", return_value=later):
        await _deliver(db, gw, _member(user_id=17, joined_at=later))
    assert len(gw.sent) == 2


@pytest.mark.parametrize(
    "kind", ["bot", "system", "no_channel", "no_view", "no_send", "no_embed", "foreign"]
)
async def test_exclusions_and_missing_channel_never_spend_a_slot(
    pair: DBPair, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    db, _ = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    member = _member(user_id=17017017, bot=kind == "bot")
    member.system = kind == "system"
    _permissions(channel, view=kind != "no_view", send=kind != "no_send", embed=kind != "no_embed")
    if kind == "no_channel":
        gw.channels.clear()
    if kind == "foreign":
        channel.guild.id = GUILD_B
    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        caplog.at_level(logging.WARNING),
    ):
        await _deliver(db, gw, member)
    assert not gw.sent
    assert await _count(db) == 0
    member.send.assert_not_called()
    if kind in {"system", "bot"}:
        assert gw.resolve_calls == 0
    else:
        assert caplog.records
    assert str(member.id) not in caplog.text


def _permissions(
    channel: object, *, view: bool = True, send: bool = True, embed: bool = True
) -> None:
    channel.guild.me = object()
    channel.permissions_for = MagicMock(
        return_value=discord.Permissions(
            view_channel=view, send_messages=send, embed_links=embed, read_message_history=True
        )
    )


@pytest.mark.parametrize("change", ["replace", "disable", "locale", "erase"])
async def test_handoff_does_not_use_a_stale_snapshot(pair: DBPair, change: str) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw, with_content=False)
    old = await add_fact(db, content="Old rule.")
    original = gw.resolve_channel
    updated = False

    async def resolve(channel_id: int) -> discord.TextChannel | None:
        nonlocal updated
        if not updated:
            updated = True
            if change == "replace":
                await supersede_fact(
                    other,
                    guild_id=GUILD_A,
                    old_fact_id=old,
                    channel_id=CHANNEL_A,
                    message_id=22,
                    content="New rule.",
                    embedding=b"",
                )
            elif change == "disable":
                await configure(other, enabled=False)
            elif change == "locale":
                async with write_transaction(other):
                    await set_locale_locked(other, guild_id=GUILD_A, locale="ja", actor_id=1)
            else:
                await forget_fact(other, guild_id=GUILD_A, fact_id=old)
        return await original(channel_id)

    with (
        patch.object(gw, "resolve_channel", side_effect=resolve),
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
    ):
        await _deliver(db, gw, _member())
    if change in {"erase", "disable"}:
        assert not gw.sent and await _count(db) == 0
    else:
        assert len(gw.sent) == 1
        if change == "replace":
            assert "Old rule." not in str(gw.sent[0].embed.to_dict())
            assert "New rule." in str(gw.sent[0].embed.to_dict())
        else:
            assert gw.sent[0].embed.title == t("onboarding_title", "ja")


@pytest.mark.parametrize("plan", ["free", "trial", "pro", "pro_plus"])
async def test_real_gate_with_exhausted_answers(pair: DBPair, plan: str) -> None:
    from lyvure.plans.trials import start_trial_if_eligible
    from tests.test_plans_cost_brakes import FREE_A, PLUS, PRO, _asks, _gate
    from tests.test_plans_cost_brakes import NOW as trial_now
    from tests.test_plans_cost_brakes import _settings as plans

    db, other = pair
    settings = plans()
    gate = _gate(settings)
    gid = {"free": FREE_A, "trial": FREE_A, "pro": PRO, "pro_plus": PLUS}[plan]
    if plan == "trial":
        assert await start_trial_if_eligible(db, gate, guild_id=gid, now=trial_now, days=14)
    gw = FakeGateway()
    await ready_guild(db, gw, guild_id=gid)
    await _asks(db, gid, 300, now=trial_now)
    with patch("lyvure.onboarding.listener.utc_now", return_value=trial_now):
        await _deliver(other, gw, _member(guild_id=gid), settings, gate)
    assert len(gw.sent) == 1


@pytest.mark.parametrize("status", ["rejected", "uncertain", "cancelled"])
async def test_delivery_outcome_is_visible_without_member_data(
    pair: DBPair, status: str, caplog: pytest.LogCaptureFixture
) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    member = _member(user_id=15780013000001)
    detail = f"private detail {member.id}"
    if status == "rejected":
        error = discord.Forbidden(MagicMock(status=403), detail)
    elif status == "cancelled":
        error = asyncio.CancelledError()
    else:
        error = TimeoutError(detail)

    async def fail(**kwargs: object) -> None:
        raise error

    with patch.object(channel, "send", side_effect=fail), caplog.at_level(logging.ERROR):
        if status == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await _deliver(db, gw, member)
        else:
            await _deliver(db, gw, member)
            assert caplog.records
    assert "private detail" not in caplog.text and str(member.id) not in caplog.text
    await _deliver(other, gw, member)
    assert not gw.sent

    async def reasons() -> set[str]:
        health = await server_health(
            other,
            gate=PlanGate.unenforced(),
            guild=health_guild(GUILD_A),
            state=replace(STATE, onboarding_channel_id=CHANNEL_A),
            settings=_settings(),
            intents=discord.Intents.all(),
            now=TODAY,
        )
        return set(health.issues)

    expected = "welcome_failed" if status == "rejected" else "welcome_unconfirmed"
    assert expected in await reasons()
    await _deliver(db, gw, _member(user_id=91))
    assert len(gw.sent) == 1 and expected not in await reasons()


@pytest.mark.parametrize(
    "outcome", ["closed", "ok", "no_welcome", "not_visible", "limit", "duplicate", "uncertain"]
)
async def test_only_a_requested_private_copy_consumes_shared_capacity(
    pair: DBPair, outcome: str, caplog: pytest.LogCaptureFixture
) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    _permissions(channel)
    member = _member(user_id=77880077001)
    member.send = AsyncMock()
    settings = _settings(daily_cap=1 if outcome == "limit" else 20)
    client = SimpleNamespace(
        settings=settings, db=other, plan_gate=PlanGate.unenforced(), onboarding_gateway=gw
    )

    async def request() -> str:
        interaction = MagicMock()
        interaction.client = client
        interaction.guild_id = GUILD_A
        interaction.guild = member.guild
        interaction.user = member
        interaction.locale = "ko"
        interaction.response.defer = AsyncMock()
        interaction.followup.send = AsyncMock()
        await help_command.callback(interaction, welcome_dm=True)
        interaction.response.defer.assert_awaited_once_with(ephemeral=True)
        reply = interaction.followup.send.await_args
        assert reply.kwargs["ephemeral"]
        return str(reply.args[0])

    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        caplog.at_level(logging.INFO),
    ):
        if outcome != "no_welcome":
            await _deliver(db, gw, member, settings)
            assert gw.sent[0].embed.title == t("onboarding_title", "en-US")
        member.send.assert_not_called()
        if outcome == "not_visible":
            _permissions(channel, view=False)
        elif outcome == "closed":
            member.send.side_effect = discord.Forbidden(
                MagicMock(status=403), f"private {member.id}"
            )
        elif outcome == "uncertain":
            member.send.side_effect = TimeoutError(f"private {member.id}")
        if outcome == "duplicate":
            answers = await asyncio.gather(*(request() for _ in range(10)))
            assert answers.count(t("welcome_dm_sent", "ko")) == 1
            assert answers.count(t("welcome_dm_used", "ko")) == 9
        else:
            expected = {
                "closed": "closed",
                "ok": "sent",
                "no_welcome": "unavailable",
                "not_visible": "unavailable",
                "limit": "limit",
                "uncertain": "unconfirmed",
            }[outcome]
            assert await request() == t(f"welcome_dm_{expected}", "ko")
        sent = outcome in {"closed", "ok", "duplicate", "uncertain"}
        assert member.send.await_count == int(sent)
        if sent:
            msg = member.send.await_args.kwargs
            assert msg["embed"].title == t("onboarding_title", "ko")
            assert msg["allowed_mentions"].to_dict() == {"parse": []}
        assert await _count(db) == int(sent) + int(outcome != "no_welcome")
        assert len(gw.sent) == int(outcome != "no_welcome")
    assert str(member.id) not in caplog.text


async def test_previous_schema_reopens_without_replaying_welcomes(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    member = _member()
    await _deliver(db, gw, member)
    await db.execute("DROP INDEX idx_onboarding_dm_day")
    for col in ("dm_day", "delivery_state"):
        await db.execute(f"ALTER TABLE onboarding_sends DROP COLUMN {col}")
    await db.commit()
    await init_schema(db)
    await init_schema(other)
    await _deliver(other, gw, member)
    assert len(gw.sent) == 1
    assert await other.execute_fetchall("SELECT dm_day,delivery_state FROM onboarding_sends") == [
        (None, "legacy")
    ]


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
@pytest.mark.parametrize("privacy", [False, True])
async def test_long_welcome_survives_both_looks_and_client_limits(
    locale: str, privacy: bool
) -> None:
    from lyvure.answer_card import card_to_embed, card_to_layout_view
    from lyvure.cards import build_onboarding_card
    from lyvure.onboarding.formatter import build_onboarding_embed
    from tests.test_digest_presentation import _units, _verify, _verify_text
    from tests.test_onboarding_formatter import CHANNEL, content, fact

    text = (
        "@here <@&777> [click](https://example.org) \x00\u202e@every\u200bone "
        + "🦋友愛친구" * 2500
    )
    items = [fact(i, text) for i in range(25)]
    data = content(rules=items, status_changes=items, other=items, total_eligible=84)
    classic = build_onboarding_embed(data, locale=locale, privacy_line=privacy)
    card = build_onboarding_card(
        data, locale=locale, server_name=text, channel_names={CHANNEL: text}, privacy_line=privacy
    )
    embed = card_to_embed(card)
    _verify(classic)
    _verify(embed)
    blocks = [
        item.content
        for item in card_to_layout_view(card).walk_children()
        if isinstance(item, discord.ui.TextDisplay)
    ]
    assert sum(map(_units, blocks)) <= 4000
    _verify_text("\n".join(blocks))
    for footer in [classic.footer.text, embed.footer.text, "\n".join(blocks)]:
        assert ("/lyvure-privacy" in footer) == privacy
        assert t("onboarding_capped_note", locale, count=9) in footer


async def test_forgotten_source_and_truncation_have_no_broken_links() -> None:
    from lyvure.onboarding.formatter import build_onboarding_embed
    from tests.test_onboarding_formatter import content, fact

    text = "Rules apply. " + "elephant " * 2000
    item = fact(1, text).model_copy(update={"message_id": 0})
    field = build_onboarding_embed(content(other=[item]), locale="en-US").fields[0]
    assert "elephant…" in str(field.value)
    assert "discord.com" not in str(field.value)


async def test_serial_handoff_keeps_database_available_and_rechecks_after_wait(
    pair: DBPair,
) -> None:
    db, _ = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw, with_content=False)
    old = await add_fact(db, content="First rule.")
    entered = asyncio.Event()
    release = asyncio.Event()
    original = channel.send
    active = 0
    maximum = 0

    async def send(**kwargs: object) -> None:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        try:
            entered.set()
            await release.wait()
            await original(**kwargs)
        finally:
            active -= 1

    clock = TODAY
    with (
        patch.object(channel, "send", side_effect=send),
        patch("lyvure.onboarding.listener.utc_now", side_effect=lambda: clock),
    ):
        async with asyncio.timeout(10):
            joins = asyncio.gather(*(_deliver(db, gw, _member(user_id=i + 1)) for i in range(5)))
            await entered.wait()
            try:
                await supersede_fact(
                    db,
                    guild_id=GUILD_A,
                    old_fact_id=old,
                    channel_id=CHANNEL_A,
                    message_id=11,
                    content="Second rule.",
                    embedding=b"",
                )
                clock = TOMORROW
            finally:
                release.set()
            await joins
    assert len(gw.sent) == 5
    assert maximum == 1
    assert await _count(db) == 1 and await _count(db, TOMORROW) == 4
    assert "First rule." in str(gw.sent[0].embed.to_dict())
    assert all("Second rule." in str(post.embed.to_dict()) for post in gw.sent[1:])


@pytest.mark.parametrize("other_writer", [False, True])
@pytest.mark.parametrize("change", ["new", "promotion", "other_guild", "interrupted"])
async def test_a_waiting_join_uses_the_current_ranking(
    pair: DBPair, other_writer: bool, change: str
) -> None:
    db, other = pair
    writer = other if other_writer else db
    gw = FakeGateway()
    channel = await ready_guild(db, gw, with_content=False)
    await add_fact(db, content="First rule.")
    candidate = await add_fact(db, content="Second rule.", category="event")
    settings = _settings(fact_limit=1)
    entered, release = asyncio.Event(), asyncio.Event()
    original = channel.send

    async def send(**kwargs: object) -> None:
        entered.set()
        await release.wait()
        await original(**kwargs)

    # The next join must not associate old content with a failed refresh.
    selections = AsyncMock(wraps=build_onboarding_content)
    if change == "interrupted":
        selections.side_effect = [DEFAULT, OSError("selection unavailable"), DEFAULT]
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        with (
            patch("lyvure.onboarding.listener.build_onboarding_content", new=selections),
            patch.object(channel, "send", side_effect=send),
            patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        ):
            async with asyncio.timeout(10):
                joins = asyncio.gather(*(_deliver(db, gw, _member(), settings) for _ in range(3)))
                await entered.wait()
                try:
                    if change == "promotion":
                        await writer.execute(
                            "UPDATE pending_facts SET category='rule' WHERE confirmed_fact_id=?",
                            (candidate,),
                        )
                        await writer.commit()
                    elif change in ("new", "interrupted"):
                        await add_fact(writer, content="New rule.")
                    else:
                        await add_fact(writer, content="Elsewhere.", guild_id=GUILD_B)
                finally:
                    release.set()
                await joins
    finally:
        await db.set_trace_callback(None)
    assert len(gw.sent) == (2 if change == "interrupted" else 3)
    assert "First rule." in str(gw.sent[0].embed.to_dict())
    expected = {
        "new": "New rule.",
        "interrupted": "New rule.",
        "promotion": "Second rule.",
        "other_guild": "First rule.",
    }
    assert all(expected[change] in str(post.embed.to_dict()) for post in gw.sent[1:])
    reads = [q for q in statements if "FROM facts AS f" in q and "id IN (" not in q]
    # Only the owning writer can identify which guild changed.
    assert len(reads) == (1 if change == "other_guild" and not other_writer else 2)


async def test_rejected_container_cannot_replay_an_obsolete_welcome(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw, with_content=False)
    old = await add_fact(db, content="First rule.")
    settings = _settings().model_copy(
        update={"onboarding_look": MessageLook.CARD, "answer_card_style": CardStyle.CONTAINER}
    )

    async def send(**kwargs: object) -> None:
        assert "view" in kwargs
        await forget_fact(other, guild_id=GUILD_A, fact_id=old)
        raise discord.HTTPException(MagicMock(status=400), "refused")

    with patch.object(channel, "send", side_effect=send) as attempt:
        await _deliver(db, gw, _member(), settings)
    assert attempt.await_count == 1 and not gw.sent
    assert await db.execute_fetchall("SELECT delivery_state FROM onboarding_sends") == [("failed",)]


@pytest.mark.parametrize(
    ("text", "published_days_ago", "visible"),
    [
        ("Party tomorrow.", 1, False),
        ("Party tomorrow.", 0, True),
        ("Party today.", 1, False),
        ("Meet next Friday.", 8, False),
        ("Meeting next week.", 9, False),
        ("Meeting next   week.", 9, False),
        ("Meeting next week.", 2, True),
        ("来週の金曜日は新年会です。", 2, True),
        ("다음 주 금요일에 만나요.", 2, True),
        ("Letzte Woche war die Halle zu.", 9, False),
        ("Our party was last week.", 9, False),
        ("Last week of each month.", 9, True),
        ("El viernes de la próxima semana.", 9, False),
        ("Encontro na semana que vem.", 9, False),
        ("Treffen nächsten Dienstag, nächste Woche.", 9, False),
        ("Vendredi de la semaine prochaine.", 9, False),
        ("Gelecek hafta cuma etkinlik var.", 9, False),
        ("W przyszłym tygodniu spotkanie.", 9, False),
        ("来週の金曜日は新年会です。", 9, False),
        ("다음주금요일에만나요.", 9, False),
        ("来週の金曜日は新年会です。", 0, True),
        ("다음 주제는 영화입니다.", 9, True),
        ("Classes every week on Friday.", 9, True),
        ("Treffen morgen.", 1, False),
        ("Morgen treffen wir uns.", 1, False),
        ("Jeden Morgen gibt es eine Runde.", 6, True),
        ("Guten Morgen zusammen!", 6, True),
        ("Am Morgen ist es ruhig.", 6, True),
        ("Jeden Donnerstag bis zum 30. Dezember 2026.", 7, False),
        ("Every Monday from 2026-12-07 to 2026-12-28.", 31, False),
        ("Every Monday from 2026-12-07 to 2027-01-28.", 31, True),
        ("Every Thursday. First meeting on November 19, 2026.", 55, True),
        ("毎週木曜日、２０２６年１２月３０日まで。", 7, False),
        ("매주목요일 ２０２６년１２월３０일까지.", 7, False),
        ("La fiesta es manana.", 1, False),
        ("La fiesta es mañana.", 1, False),
        ("La fête a lieu demain.", 1, False),
        ("Hoje temos uma festa.", 1, False),
        ("Yarın parti var.", 1, False),
        ("Impreza jutro.", 1, False),
        ("明日は例会です。", 1, False),
        ("내일 모여요.", 1, False),
        ("Every morning in June.", 30, True),
        ("Party on 2026-12-30.", 3, False),
        ("Party on 2026-12-31.", 3, True),
        ("Proposals welcome since December 3, 2025.", 3, True),
        ("Rules have changed since yesterday.", 0, True),
        ("\u200d\u200c \u200d", 0, False),
    ],
)
async def test_context_dependent_phrases_are_not_repeated_on_a_different_day(
    text: str, published_days_ago: int, visible: bool
) -> None:
    from tests.test_onboarding_builder import add_fact as manual

    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact_id = await manual(
            db, content=text, created_at=TODAY - timedelta(days=published_days_ago)
        )
        await db.execute("UPDATE facts SET message_id=0 WHERE id=?", (fact_id,))
        await db.commit()
        selected = await build_onboarding_content(
            db, guild_id=GUILD_A, limit=15, today=TODAY.date()
        )
        assert (not selected.is_empty) == visible


async def test_saturated_guild_skips_content_work_after_restart(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    settings = _settings(daily_cap=1)
    await _deliver(db, gw, _member(), settings)
    with patch(
        "lyvure.onboarding.listener.build_onboarding_content", new_callable=AsyncMock
    ) as select:
        await _deliver(other, gw, _member(), settings)
        select.assert_not_awaited()
    assert len(gw.sent) == 1


async def test_member_copy_and_automatic_delivery_race_for_the_last_slot(pair: DBPair) -> None:
    from lyvure.onboarding.listener import WelcomeResult, request_welcome_copy

    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    _permissions(channel)
    settings = _settings(daily_cap=2)
    first = _member()
    first.send = AsyncMock()
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await _deliver(db, gw, first, settings)
        result, _ = await asyncio.gather(
            request_welcome_copy(
                first,
                db=other,
                gateway=gw,
                settings=settings,
                plan_gate=PlanGate.unenforced(),
                locale="fr",
            ),
            _deliver(db, gw, _member(), settings),
        )
    assert result in {WelcomeResult.SENT, WelcomeResult.LIMIT}
    assert len(gw.sent) + first.send.await_count == await _count(other) == 2


async def test_rejoin_becomes_eligible_exactly_at_one_day(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    for moment in (
        TODAY,
        TODAY + timedelta(days=1) - datetime.resolution,
        TODAY + timedelta(days=1),
    ):
        with patch("lyvure.onboarding.listener.utc_now", return_value=moment):
            await _deliver(other, gw, _member(user_id=99, joined_at=moment))
    assert len(gw.sent) == 2


async def test_lookup_seeks_to_the_confirmed_fact_in_both_engines(pair: DBPair) -> None:
    db, _ = pair
    await add_fact(db)
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        await build_onboarding_content(db, guild_id=GUILD_A, limit=15, today=TODAY.date())
    finally:
        await db.set_trace_callback(None)
    version, query = statements
    assert version == "PRAGMA main.data_version"
    plan = await db.execute_fetchall("EXPLAIN QUERY PLAN " + query)
    # A seek on just (guild,status) inside the scalar subquery scans every
    # confirmed candidate for each active fact in the worst case.
    assert any("confirmed_fact_id=?" in row[-1] for row in plan)


async def test_failed_reservation_rolls_back_before_a_send(
    pair: DBPair, caplog: pytest.LogCaptureFixture
) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    member = _member()
    await db.execute("""CREATE TEMP TRIGGER fail_welcome BEFORE INSERT ON onboarding_sends
                        BEGIN SELECT RAISE(ABORT, 'fixture detail'); END""")
    with (
        caplog.at_level(logging.ERROR),
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
    ):
        await _deliver(db, gw, member)
    assert not db.in_transaction and not gw.sent
    assert await _count(other) == 0
    assert caplog.records and "fixture detail" not in caplog.text
    await _deliver(other, gw, member)
    assert len(gw.sent) == 1


async def test_repeated_same_join_on_independent_connections(pair: DBPair) -> None:
    db, _ = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    who = _member(user_id=88)
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await asyncio.gather(*(_deliver(pair[i % 2], gw, who) for i in range(20)))
    assert len(gw.sent) == await _count(db) == 1


@pytest.mark.parametrize("stage", ["lookup", "send"])
async def test_blocked_welcome_releases_its_turn(pair: DBPair, stage: str) -> None:
    """Expire on suspension. Only a handoff reserves an attempt."""
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    target, operation = (gw, "resolve_channel") if stage == "lookup" else (channel, "send")
    member = _member()

    async def stalled(*args: object, **kwargs: object) -> None:
        await asyncio.Event().wait()

    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        async with asyncio.timeout(5):
            with (
                patch("lyvure.discord_transport.STEP_TIMEOUT_SECONDS", 0.0),
                patch.object(target, operation, stalled),
            ):
                await _deliver(db, gw, member)
        assert not db.in_transaction
        assert await _count(other) == int(stage == "send")
        await _deliver(other, gw, member)
        await _deliver(db, gw, _member())
        assert len(gw.sent) == (2 if stage == "lookup" else 1)
        assert await _count(other) == 2


async def test_a_waiting_private_request_can_expire_without_reserving(pair: DBPair) -> None:
    """A channel rate-limit wait must not consume the lifetime of a help interaction."""
    from lyvure.onboarding.listener import WelcomeResult, request_welcome_copy

    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    stalled, release = asyncio.Event(), asyncio.Event()

    async def hold(**kwargs: object) -> None:
        stalled.set()
        await release.wait()

    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        patch.object(channel, "send", hold),
    ):
        task = asyncio.create_task(_deliver(db, gw, _member()))
        try:
            async with asyncio.timeout(5):
                await stalled.wait()
                with patch("lyvure.discord_transport.STEP_TIMEOUT_SECONDS", 0.0):
                    result = await request_welcome_copy(
                        _member(),
                        db=db,
                        gateway=gw,
                        settings=_settings(),
                        plan_gate=PlanGate.unenforced(),
                        locale="de",
                    )
                assert result is WelcomeResult.UNAVAILABLE
        finally:
            release.set()
            await task
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await _deliver(db, gw, _member())
    assert len(gw.sent) == 1
    assert await _count(other) == 2


@pytest.mark.parametrize("lookup", ["deleted", "timeout", "disconnect"])
async def test_a_wave_only_resolves_an_unavailable_target_once(pair: DBPair, lookup: str) -> None:
    """A missing channel must not multiply a network wait by every queued arrival."""
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)

    async def unavailable(channel_id: int) -> None:
        assert channel_id == CHANNEL_A
        if lookup == "timeout":
            raise TimeoutError
        if lookup == "disconnect":
            raise OSError

    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        patch.object(gw, "resolve_channel", side_effect=unavailable) as resolve,
    ):
        settings = _settings()
        await asyncio.gather(*(_deliver(db, gw, _member(), settings) for _ in range(100)))
        assert await _count(other) == 0 and not gw.sent
        assert resolve.await_count == 1
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await _deliver(db, gw, _member())
    assert len(gw.sent) == await _count(other) == 1


async def test_a_channel_repair_during_lookup_reaches_the_waiting_members(pair: DBPair) -> None:
    """The failed route says nothing about a new configuration."""
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    destination = CHANNEL_A + 1
    fixed = gw.add_channel(destination, GUILD_A)
    gw.channels.pop(CHANNEL_A)
    original = gw.resolve_channel

    async def repair(channel_id: int) -> discord.TextChannel | None:
        if channel_id == CHANNEL_A:
            await configure(other, channel_id=destination)
        return await original(channel_id)

    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        patch.object(gw, "resolve_channel", side_effect=repair),
    ):
        await asyncio.gather(*(_deliver(db, gw, _member()) for _ in range(3)))
    assert len(gw.sent) == await _count(other) == 3
    assert all(sent.channel_id == fixed.id for sent in gw.sent)


async def test_a_fresh_arrival_can_recover_while_the_old_queue_is_draining(pair: DBPair) -> None:
    """A temporary channel lookup failure has no time-based cooldown."""
    from lyvure.db.onboarding_config import OnboardingConfig, get_onboarding_config

    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    original = gw.resolve_channel
    failed = False
    draining = asyncio.Event()
    release = asyncio.Event()
    fresh_join = asyncio.Event()

    async def lookup(channel_id: int) -> discord.TextChannel | None:
        nonlocal failed
        if not failed:
            failed = True
            return None
        return await original(channel_id)

    async def read(connection: aiosqlite.Connection, *, guild_id: int) -> OnboardingConfig | None:
        if failed:
            draining.set()
            await release.wait()
        return await get_onboarding_config(connection, guild_id=guild_id)

    async def fresh() -> None:
        fresh_join.set()
        await _deliver(db, gw, _member())

    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        patch("lyvure.onboarding.listener.get_onboarding_config", side_effect=read),
        patch.object(gw, "resolve_channel", side_effect=lookup) as resolve,
    ):
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(_deliver(db, gw, _member()))
            group.create_task(_deliver(db, gw, _member()))
            await draining.wait()
            group.create_task(fresh())
            await fresh_join.wait()
            release.set()
    assert resolve.await_count == 2
    assert len(gw.sent) == await _count(other) == 1


async def test_unrenderable_rules_do_not_hide_a_readable_welcome(pair: DBPair) -> None:
    """Do not spend a slot or the fact limit on a formatting placeholder."""
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw, with_content=False)
    for value in ("\u200b\u200d", "\ufe0f", "…", "x" + "\u0301" * 10_000):
        await add_fact(db, content=value)
    with patch("lyvure.onboarding.listener.utc_now", return_value=TODAY):
        await _deliver(db, gw, _member())
        assert not gw.sent and await _count(other) == 0
        await add_fact(db, content="목요일 독서 모임.", category="event")
        await _deliver(db, gw, _member(), _settings(fact_limit=1))
    assert len(gw.sent) == 1
    assert "목요일 독서 모임." in str(gw.sent[0].embed.to_dict())


async def test_busy_welcome_needs_two_writer_turns_per_reused_selection(pair: DBPair) -> None:
    """Reserve after fresh validation and settle every handoff. Share only the preflight."""
    from lyvure.db.connection import connection_lock

    db, _ = pair
    gateway = FakeGateway()
    await ready_guild(db, gateway)
    lock = connection_lock(db)
    size = 10
    first_selection_turns = 2  # settings with count, then the small projection
    with (
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
        patch.object(lock, "acquire", wraps=lock.acquire) as turns,
    ):
        await asyncio.gather(*(_deliver(db, gateway, _member(user_id=i + 1)) for i in range(size)))
    assert len(gateway.sent) == size
    assert turns.await_count <= 2 * size + first_selection_turns


@pytest.mark.parametrize("route", ["disabled", "changed", "removed", "permission", "locale"])
async def test_waiting_joins_recheck_the_last_successful_route(pair: DBPair, route: str) -> None:
    """A recent successful handoff is never authority for a queued one."""
    db, other = pair
    gateway = FakeGateway()
    previous = await ready_guild(db, gateway)
    next_id = CHANNEL_A + 1
    gateway.add_channel(next_id, GUILD_A)
    original = previous.send
    first = asyncio.Event()
    release = asyncio.Event()

    async def hold(**kwargs: object) -> None:
        await original(**kwargs)
        first.set()
        await release.wait()

    with (
        patch.object(previous, "send", side_effect=hold),
        patch("lyvure.onboarding.listener.utc_now", return_value=TODAY),
    ):
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(_deliver(db, gateway, _member()))
            group.create_task(_deliver(db, gateway, _member()))
            await first.wait()
            try:
                if route == "disabled":
                    await configure(other, enabled=False)
                elif route == "locale":
                    async with write_transaction(other):
                        await set_locale_locked(other, guild_id=GUILD_A, locale="ja", actor_id=1)
                else:
                    await configure(other, channel_id=next_id)
                    if route == "removed":
                        del gateway.channels[CHANNEL_A]
                    elif route == "permission":
                        _permissions(previous, send=False)
            finally:
                release.set()
    wanted = [CHANNEL_A]
    if route != "disabled":
        wanted.append(CHANNEL_A if route == "locale" else next_id)
    assert [m.channel_id for m in gateway.sent] == wanted
    assert await _count(db) == len(wanted)
    if route == "locale":
        assert gateway.sent[-1].embed.title == t("onboarding_title", "ja")
