"""Receipt and rendering assertions for the shared rehearsal writer."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, cast
from unittest.mock import Mock

import discord

from discord_fakes import FakeGuild, _sent
from lyvure.commands.help import help_command
from lyvure.config import CardStyle, MessageLook
from lyvure.db.onboarding_state import count_onboarding_sends_on
from lyvure.digest.scheduler import send_due_digests
from lyvure.main import LyvureClient
from lyvure.onboarding import ClientOnboardingGateway
from lyvure.plans.limits import Capability
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.invocation import Invocation

BURST: Final = 100
WAVE_PERIOD: Final = 7
DELETED: Final = 7
UNWRITABLE: Final = 11
_MEMBER_BLOCK: Final = 1_000_000


@dataclass(frozen=True)
class Arrival:
    """A join needs neither a websocket nor a heavyweight SDK mock."""

    id: int
    guild: FakeGuild
    joined_at: datetime
    bot: bool = False
    system: bool = False


@dataclass
class Mailbox:
    """Record actual transport handoffs. Never count calls that did not reach send."""

    community: Community
    id: int
    guild: FakeGuild
    writable: bool
    sent: int = 0

    def permissions_for(self, _member: object) -> discord.Permissions:
        return discord.Permissions(
            view_channel=True,
            read_message_history=True,
            send_messages=self.writable,
            embed_links=True,
        )

    async def send(self, **kwargs: Any) -> None:
        assert self.writable
        mentions = kwargs["allowed_mentions"]
        assert not mentions.everyone and not mentions.roles and not mentions.users
        delivery = _sent(kwargs)
        text = delivery.visible_text()
        self.community.assert_local(text)
        assert f"/{self.community.id}/" in text
        self.sent += 1


@dataclass
class Deliveries:
    """Keep the plan, schedule, web preview and prepared summaries on one clock."""

    run: Fleet
    client: LyvureClient
    day: int
    boxes: dict[int, Mailbox] = field(default_factory=dict)
    disabled: set[int] = field(default_factory=set)
    counts: Counter[str] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        for g in GUILDS:
            guild = FakeGuild(g.id, g.locale)
            guild.me = object()  # type: ignore[attr-defined]
            for cid in (g.welcome, g.digest):
                self.boxes[cid] = Mailbox(
                    g, cid, guild, not (self.day == 1 and g.index == UNWRITABLE)
                )
                if self.day == 1 and g.index == DELETED:
                    self.disabled.add(cid)
        self.client.onboarding_gateway = cast(ClientOnboardingGateway, self)

    async def resolve_channel(self, channel_id: int) -> discord.TextChannel | None:
        if channel_id in self.disabled:
            return None
        return self.boxes[channel_id]  # type: ignore[return-value]

    async def preview(self, g: Community) -> None:
        """A simultaneous delivery may finish first. Only a ready preview contains text."""
        reply = await self.run.browser(g).get(f"/api/knowledge/guilds/{g.id}/digest-preview")
        assert reply.status_code == 200, (g.index, reply.status_code)
        data = reply.json()
        status = data["status"]
        if self.run.gate.allows(g.id, Capability.DIGEST):
            assert status in {"ready", "empty", "changed"}
        else:
            assert status == "plan"
        g.assert_local(reply.text, required=status == "ready")
        self.run.counts["preview"] += 1
        self.run.counts[f"preview_{status}"] += 1

    async def tick(self) -> int:
        """Use two renderers in alternation. They compete for the same durable claim."""
        look = MessageLook.CARD if self.day % 2 else MessageLook.CLASSIC
        total = await send_due_digests(
            self.run.db,
            self,
            now=self.run.now(),
            plan_gate=self.run.gate,
            look=look,
            card_style=CardStyle.CONTAINER,
            care_line=True,
        )
        self.counts[look.value] += total
        return total

    async def arrivals(self, g: Community) -> None:
        """Exercise a duplicate join, an ineligible account and the shared DM allowance."""
        box = self.boxes[g.welcome]
        start = g.id * _MEMBER_BLOCK + self.day * (BURST + 1)
        many = self.day % WAVE_PERIOD == 0
        size = BURST if many else 1
        arrivals = [Arrival(start + n, box.guild, self.run.now()) for n in range(size)]
        arrivals.extend([arrivals[0], Arrival(start + size, box.guild, self.run.now(), bot=True)])
        await asyncio.gather(*(self.client.on_member_join(member) for member in arrivals))  # type: ignore[arg-type]
        self.run.counts["joins"] += len(arrivals)
        available = box.writable and box.id not in self.disabled
        if not available:
            self.run.counts["unavailable"] += 1
        automatic = min(size, self.run.settings.onboarding_daily_cap) if available else 0
        assert box.sent == automatic, (g.index, self.day, box.sent, automatic)
        copies = int(not many and available)
        if copies:
            await self._request_twice(g, arrivals[0])
        attempts = await count_onboarding_sends_on(
            self.run.db, guild_id=g.id, day=self.run.now().date().isoformat()
        )
        assert attempts == automatic + copies
        self.run.counts["welcome"] += automatic
        self.run.counts["copy"] += copies

    async def _request_twice(self, g: Community, arrival: Arrival) -> None:
        guild = arrival.guild
        copies: list[str] = []

        async def receive(**kwargs: object) -> None:
            copies.append(_sent(kwargs).visible_text())

        account = Mock(
            spec=discord.Member,
            id=arrival.id,
            guild=guild,
            joined_at=arrival.joined_at,
            bot=False,
            system=False,
        )
        account.send = receive

        async def click() -> None:
            interaction = Invocation(
                client=self.client,
                guild=guild,
                channel=guild.add_channel(g.welcome, "welcome"),
                user=account,
                created_at=self.run.now(),
            )
            await help_command.callback(interaction, welcome_dm=True)  # type: ignore[call-arg,arg-type]
            assert len(interaction.replies) == 1 and interaction.replies[0].ephemeral

        await asyncio.gather(click(), click())
        (only_copy,) = copies
        g.assert_local(only_copy)

    async def settle(self) -> None:
        """A changed snapshot may defer a window. A stable retry must not duplicate it."""
        await self.tick()
        total = 0
        for g in GUILDS:
            box = self.boxes[g.digest]
            due = self.day > 0 and self.run.gate.allows(g.id, Capability.DIGEST)
            expected = int(due and box.writable and box.id not in self.disabled)
            assert box.sent == expected, (self.day, g.index, box.sent, expected)
            total += box.sent
        assert self.counts.total() == total
        assert await self.tick() == 0
        assert sum(self.boxes[g.digest].sent for g in GUILDS) == total
        for look, value in self.counts.items():
            self.run.counts["digest_" + look] += value
