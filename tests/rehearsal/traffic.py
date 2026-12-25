"""Exercise overlapping command, listener, capture, review and dashboard paths."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, cast
from unittest.mock import patch

import discord
import numpy as np
from fastembed import TextEmbedding
from litellm.types.utils import ModelResponse

from discord_fakes import FakeAuthor, FakeGuild, FakeMessage
from lyvure.backfill.worker import advance_due_backfills
from lyvure.care.scan import scan_guild
from lyvure.commands.ask import ask_command
from lyvure.db.backfill_runs import get_running_runs, start_backfill_run
from lyvure.db.care import SuggestionKind, open_suggestions
from lyvure.db.extraction_queue import read_batch
from lyvure.db.pending_facts import confirm_pending_fact, discard_pending_fact, get_pending_facts
from lyvure.db.repository import create_fact, link_facts
from lyvure.extraction.pipeline import _flush_channel
from lyvure.main import LyvureClient, build_intents
from lyvure.plans.imports import import_batches_left
from lyvure.plans.limits import Capability
from lyvure.proactive import QuestionDetector
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.vector_index import active_index
from multilingual_cases import groups
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.invocation import Invocation
from tests.test_answer_check import _verdict
from tests.test_answer_contract import _reply
from tests.test_backfill_worker import FakeChannel
from tests.test_extraction_verifier import _check
from tests.test_supersession_judge import _judgement

DIMENSION: Final = 384
ROOM: Final = 0
LOCKER: Final = 1
ARCHIVE: Final = 2
STUDIO: Final = 3
SIGN: Final = 4
HISTORY: Final = 5
BULLETIN: Final = 6
SAMPLES: Final = {sv.locale: sv for _, sv, _ in groups()}
MEMBERS: Final = 100
SOURCE_BLOCK: Final = 1024
ACTIVE: Final[ContextVar[tuple[Community, str]]] = ContextVar("rehearsal_source")


def room_text(g: Community) -> str:
    """Use a distinct room name in the language selected for each guild."""
    return SAMPLES[g.locale].fact("room").text.replace("B17", g.marker).replace("Ｂ１７", g.marker)


def _question(g: Community) -> str:
    return next(q.text for q in SAMPLES[g.locale].questions if q.key == "room")


def _change(g: Community, day: int) -> str:
    return f"The locker for {g.marker} has moved to shelf S{day + 1}."


def _past(g: Community, day: int) -> str:
    return f"The printed handbook for {g.marker} has edition P{day + 1}."


def _source(g: Community, now: datetime, offset: int) -> int:
    return discord.utils.time_snowflake(now) + SOURCE_BLOCK * g.index + offset


def vector(topic: int) -> np.ndarray:
    """Give each topic a unit embedding with the production vector width."""
    result = np.zeros(DIMENSION, dtype=np.float32)
    result[topic] = 1
    return result


class Vectors:
    """Replace only inference. Ranking, caches and lexical matching stay real."""

    def embed(self, documents: list[str], **_kwargs: object) -> Iterator[np.ndarray]:
        for text in documents:
            if "handbook" in text:
                yield vector(HISTORY)
            else:
                yield vector(LOCKER if "locker" in text else ROOM)


class Detector:
    """Admit all samples so a failed path cannot hide behind an early exit."""

    async def question_likeness(self, _text: str) -> float:
        return 1.0


@dataclass
class Work:
    run: Fleet
    client: LyvureClient
    vectors: TextEmbedding
    lockers: dict[int, int]
    day: int = 0
    before_flush: asyncio.Barrier | None = None

    async def complete(
        self, *, model: str, messages: list[dict[str, str]], **_: object
    ) -> ModelResponse:
        """Return deterministic provider JSON only after checking actual prompt ownership.

        Notes
        -----
        A routing bug should fail here even if a later check suppresses the
        reply. The oracle travels with the calling task, never with the DB row.
        """
        g, stage = ACTIVE.get()
        prompt = messages[-1]["content"]
        g.assert_local(prompt)
        self.run.counts[model] += 1
        if model == "test/synthesis":
            if stage == "proactive":
                self.run.counts["post_attempts"] += 1
            assert room_text(g) in prompt
            answer = _reply(
                request_reading=_question(g),
                lead=room_text(g),
                relations=[],
                points=[],
                fact_notes=[{"n": 1, "covers": "room"}],
                used_fact_numbers=[1],
            )
            if stage == "proactive":
                answer["message_kind"] = "sincere_request"
            raw = json.dumps(answer, ensure_ascii=False)
        elif model == "other/check":
            raw = _verdict(("L", [], True))
        elif model == "test/capture":
            line = _past(g, self.day) if stage == "import" else _change(g, self.day)
            assert line in prompt
            raw = json.dumps(
                {
                    "facts": [
                        {
                            "message": 1,
                            "content": line,
                            "category": "announcement",
                            "language": "English",
                        }
                    ]
                }
            )
        elif model == "other/verify":
            raw = json.dumps({"checks": [_check(1)]})
        elif model == "test/judge" and stage == "care":
            assert "studio" in prompt
            raw = json.dumps(
                _judgement(
                    category="contradiction",
                    change_signal="none",
                    shared_subject="studio",
                    reasoning="Two entrances are named.",
                )
            )
        else:
            assert model == "test/judge" and stage == "capture"
            raw = json.dumps(
                _judgement(
                    change_signal="has moved to",
                    shared_subject="locker",
                    reasoning="The shelf changed.",
                )
            )
        return ModelResponse(
            choices=[{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 900, "completion_tokens": 60, "total_tokens": 960},
        )

    async def seed(self, g: Community) -> None:
        ids: dict[int, int] = {}
        for index, text in ((ROOM, room_text(g)), (LOCKER, _change(g, -1))):
            fact = await create_fact(
                self.run.db,
                guild_id=g.id,
                channel_id=g.capture,
                message_id=_source(g, self.run.now(), index),
                content=text,
                embedding=vector(index).tobytes(),
            )
            ids[index] = fact.id
        self.lockers[g.id] = ids[LOCKER]
        # The link must survive replacement and still resolve to the latest shelf.
        assert await link_facts(
            self.run.db, guild_id=g.id, fact_id_1=ids[ROOM], fact_id_2=ids[LOCKER]
        )

    async def seed_care(self, g: Community) -> None:
        """One free duplicate and one disagreement for the shared judge each."""
        for n, (topic, description) in enumerate(
            (
                (SIGN, "Use the green sign."),
                (SIGN, "Use the green sign."),
                (STUDIO, "The studio uses only the east entrance."),
                (STUDIO, "The studio uses only the west entrance."),
            )
        ):
            await create_fact(
                self.run.db,
                guild_id=g.id,
                channel_id=g.capture,
                message_id=_source(g, self.run.now(), 10 + n),
                content=f"{g.marker} {description}",
                embedding=vector(topic).tobytes(),
            )

    async def bulletin(self, g: Community) -> None:
        """Publish before this window closes even if the live replacement lands later."""
        await create_fact(
            self.run.db,
            guild_id=g.id,
            channel_id=g.capture,
            message_id=_source(g, self.run.now(), BULLETIN),
            content=f"The bulletin for {g.marker} is edition B{self.day + 1}.",
            embedding=vector(BULLETIN + self.day).tobytes(),
        )

    async def ask(self, g: Community) -> None:
        assert not await self.request(g, requester=g.id * MEMBERS)

    async def invoke(self, g: Community, *, requester: int) -> Invocation:
        """Exercise the same invocation through both reliable and failing transports."""
        guild = FakeGuild(g.id, g.locale)
        interaction = Invocation(
            client=self.client,
            guild=guild,
            channel=guild.add_channel(g.chat, "chat"),
            user=FakeAuthor(requester),
            created_at=self.run.now(),
        )
        ACTIVE.set((g, "ask"))
        await ask_command.callback(interaction, _question(g))  # type: ignore[call-arg,arg-type]
        return interaction

    async def request(self, g: Community, *, requester: int) -> bool:
        """Return whether the real callback delivered the private, unmetered fallback."""
        interaction = await self.invoke(g, requester=requester)
        replies = interaction.replies
        assert len(replies) == 1
        text = replies[0].visible_text()
        g.assert_local(text)
        assert f"/{g.id}/{g.capture}/" in text
        self.run.counts["ask"] += 1
        return replies[0].ephemeral

    def message(self, g: Community, *, capture: bool) -> FakeMessage:
        guild = FakeGuild(g.id, g.locale)
        channel = guild.add_channel(
            g.capture if capture else g.chat, "notices" if capture else "chat"
        )
        return FakeMessage(
            _source(g, self.run.now(), 3 if capture else 4),
            _change(g, self.day) if capture else _question(g),
            FakeAuthor(g.id * MEMBERS + (1 if capture else 2)),
            channel,
            guild,
            self.run.now(),
        )

    async def dispatch(self, g: Community) -> FakeMessage:
        """Deliver a fresh question to the gateway on the guild's regular chat channel."""
        message = self.message(g, capture=False)
        ACTIVE.set((g, "proactive"))
        await self.client.on_message(message)  # type: ignore[arg-type]
        return message

    async def proactive(self, g: Community, *, competing: bool = False) -> bool:
        """Check unsolicited output and report whether it used a monthly slot.

        Notes
        -----
        Direct questions can take the last monthly slot concurrently.
        In that wave the caller reconciles both paths against the ledger.
        """
        message = await self.dispatch(g)
        posts = message.channel.sent
        if self.run.gate.allows(g.id, Capability.PROACTIVE):
            if competing and not posts:
                self.run.counts["monthly_silent"] += 1
                return False
            assert len(posts) == 1, (g.index, self.day, self.run.counts)
            text = posts[0].visible_text()
            g.assert_local(text)
            assert f"/{g.id}/{g.capture}/" in text
            self.run.counts["proactive"] += 1
        else:
            assert not posts
            self.run.counts["free_silent"] += 1
        return bool(posts)

    async def capture(self, g: Community) -> None:
        """Take a real intake through verification and an atomic moderator replacement."""
        db = self.run.db
        message = self.message(g, capture=True)
        ACTIVE.set((g, "capture"))
        await self.client.on_message(message)  # type: ignore[arg-type]
        batch = await read_batch(
            db, channel_id=g.capture, limit=self.run.settings.extraction_batch_max_messages
        )
        assert [(m.guild_id, m.message_id) for m in batch] == [(g.id, message.id)]
        self.run.counts["capture"] += 1
        if self.before_flush is not None:
            await self.before_flush.wait()
        assert await _flush_channel(
            db,
            self.vectors,
            channel_id=g.capture,
            settings=self.run.settings,
            now=self.run.now(),
            plan_gate=self.run.gate,
        )
        active = await get_pending_facts(db, guild_id=g.id, limit=3)
        (candidate,) = [p for p in active if p.message_id == message.id]
        for pending in active:
            g.assert_local(pending.content)
        assert candidate.content == message.content
        assert candidate.replacement_target == self.lockers[g.id]
        replacement = await confirm_pending_fact(
            db,
            guild_id=g.id,
            pending_id=candidate.id,
            resolved_by_id=g.admin,
            replace_fact_id=self.lockers[g.id],
        )
        self.lockers[g.id] = replacement.id
        self.run.counts["review"] += 1

    async def care(self, g: Community) -> None:
        ACTIVE.set((g, "care"))
        report = await scan_guild(
            self.run.db,
            guild_id=g.id,
            settings=self.run.settings,
            plan_gate=self.run.gate,
            now=self.run.now(),
        )
        if self.day == 0:
            assert report.judge_calls == 1 and report.suggestions_made == {
                SuggestionKind.DUPLICATE: 1,
                SuggestionKind.CONFLICT: 1,
            }, (g.index, report)
        else:
            assert not report.judge_calls
        assert {s.kind for s in await open_suggestions(self.run.db, guild_id=g.id)} == {
            SuggestionKind.DUPLICATE,
            SuggestionKind.CONFLICT,
        }
        self.run.counts["care_judged"] += report.judge_calls
        self.run.counts["care"] += 1

    async def check_index(self, g: Community) -> None:
        index = await active_index(self.run.db, g.id, DIMENSION)
        current = self.lockers[g.id]

        def verify_snapshot() -> None:
            # Inspect every source without manufacturing a second archive of models.
            assert all(f.guild_id == g.id and g.marker in f.content for f in index._facts)
            assert [i for i, text in index.texts.pairs if "locker" in text] == [current]

        await asyncio.to_thread(verify_snapshot)
        self.run.counts["indexes"] += 1


class History:
    """One real backfill worker, one historical row per eligible guild and day."""

    def __init__(self, work: Work) -> None:
        self.work = work
        self.channels: dict[int, tuple[Community, FakeChannel]] = {}

    async def prepare(self, g: Community) -> None:
        run = self.work.run
        limits = run.gate.safe_limits_for(g.id)
        if not await import_batches_left(run.db, guild_id=g.id, limits=limits, now=run.now()):
            run.counts["import_exhausted"] += 1
            return
        sent = run.now() - timedelta(minutes=30)
        guild = FakeGuild(g.id, g.locale)
        message = FakeMessage(
            _source(g, sent, HISTORY),
            _past(g, self.work.day),
            FakeAuthor(g.id * MEMBERS + 3),
            guild.add_channel(g.capture, "notices"),
            guild,
            sent,
        )
        channel = FakeChannel([message], channel_id=g.capture)  # type: ignore[list-item]
        channel.guild = guild  # type: ignore[assignment]
        self.channels[channel.id] = (g, channel)
        await start_backfill_run(
            run.db,
            guild_id=g.id,
            channel_id=channel.id,
            requested_by_id=g.admin,
            after_message_id=message.id - 1,
            until_message_id=message.id + 1,
            now=run.now(),
        )

    async def resolve_channel(self, channel_id: int) -> discord.TextChannel:
        g, channel = self.channels[channel_id]
        ACTIVE.set((g, "import"))
        return cast(discord.TextChannel, channel)

    async def advance(self) -> None:
        run = self.work.run
        advanced = await advance_due_backfills(
            run.db,
            self.work.vectors,
            self,
            cast(QuestionDetector, Detector()),
            settings=run.settings,
            now=run.now(),
            plan_gate=run.gate,
        )
        assert advanced == len(self.channels), (advanced, len(self.channels))
        assert not await get_running_runs(run.db)

    async def check(self) -> None:
        """Leave no unresolved historical row between simulated days."""
        run = self.work.run
        for g in GUILDS:
            rows = await get_pending_facts(run.db, guild_id=g.id, limit=3)
            if g.capture not in self.channels:
                assert not rows
                continue
            (row,) = rows
            g.assert_local(row.content)
            assert row.content == _past(g, self.work.day)
            await discard_pending_fact(
                run.db, guild_id=g.id, pending_id=row.id, resolved_by_id=g.admin
            )
            run.counts["backfill"] += 1


@contextmanager
def traffic(run: Fleet) -> Iterator[Work]:
    """Use real callbacks. Replace service boundaries and the simulated UTC clock."""
    client = LyvureClient(intents=build_intents(), settings=run.settings)
    client.db = run.db
    client.deletion_ledger = run.ledger
    client.plan_gate = run.gate
    vectors = cast(TextEmbedding, Vectors())
    client.embedding_model = vectors
    client.question_detector = cast(QuestionDetector, Detector())
    client.fact_worthiness_detector = cast(QuestionDetector, Detector())
    client.gate_config = ProactiveGateConfig.from_settings(run.settings)
    work = Work(run, client, vectors, {})
    with ExitStack() as stack:
        stack.enter_context(patch("litellm.acompletion", new=work.complete))
        for module in (
            "onboarding.listener",
            "knowledge_api",
            "commands.privacy",
            "privacy.requests",
            "extraction.pipeline",
            "backfill.worker",
            "commands.ask",
            "proactive.listener",
            "proactive.responder",
        ):
            stack.enter_context(patch(f"lyvure.{module}.utc_now", new=run.now))
        for module in ("extraction.distiller", "extraction.supersession", "synthesis"):
            stack.enter_context(patch(f"lyvure.{module}.load_settings", new=lambda: run.settings))
        yield work
