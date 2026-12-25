"""The proactive funnel: where answerable questions are lost in a lively channel.

    python scripts/proactive_funnel.py [--days 7] [--seed 6] [--cooldown 900,300,120]
        [--grace 13] [--answer-seconds 9] [--out FILE]

docs/QUALITY_STANDARD.md, rule 1, for proactive relief in realistic traffic.
The acceptance run (scripts/game_night_acceptance.py) asks every question on
its own; here the same questions arrive inside invented multi-speaker chat --
banter, statements, keyword-heavy jokes, people answering each other -- in
four channels of four languages, over several virtual days, and every message
goes through the SHIPPED listener (`lyvure.proactive.listener.handle_message`):
the channel switch, Stage 1, Stage 2, the cooldown and the daily cap, the
grace period, the freshness recheck, the paid stage, the watch until the post.

Free: no model is called. Three stand-ins replace what cannot run offline:

* the clock -- the listener reads the message's own (virtual) time, so the
  cooldown and the day boundary are the transcript's;
* the grace period and the watch until the post -- decided from the
  transcript with production's rule (`TranscriptGrace`): a different human
  writing in the channel within the grace period, or within the time the
  answer takes after it, stands Lyvure down;
* the paid stage -- an oracle that posts for a question the cases label
  answerable and declines everything else (the acceptance run measures how
  often the real model does that; this script measures everything around it).

For every answerable question the report names the stage where it was lost,
whether a human had answered it, and how often a non-question used up the
channel's cooldown first. Run with several cooldowns to see the grid.

Everything is invented; never imported by the bot; not a test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aiosqlite
from fastembed import TextEmbedding

from discord_fakes import FakeAuthor, FakeMessage
from game_night_acceptance import World, build_settings, build_world
from game_night_cases import ENGLISH, GERMAN, JAPANESE, SPANISH, GameNightServer
from lyvure.billing import PlanGate
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_signals import SynthesisOutcome, get_recent_signals
from lyvure.db.repository import init_schema
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.proactive.grace import GraceWaitOutcome
from lyvure.proactive.question_detector import QuestionDetector
from lyvure.proactive.responder import ProactiveResponseOutcome

START: Final = datetime(2026, 12, 14, 7, 0, tzinfo=UTC)

# Chat that is not a request, per language: plain banter, and banter that uses
# the server's keyword (the kind of message Stage 1 and 2 can let through).
CHATTER: Final[dict[str, tuple[str, ...]]] = {
    "de": (
        "haha ja genau",
        "bin gleich wieder da",
        "hat jemand das neue update gesehen?",
        "lol",
        "ich muss noch einkaufen",
        "der neue trailer sieht mega aus",
        "gute nacht leute",
        "moin zusammen",
        "mein kaffee ist leer 😭",
        "das wetter ist echt mies heute",
        "ich hab gestern bis 3 uhr gezockt",
        "omg ja",
        "wer ist heute abend online?",
        "kennt ihr das neue album?",
        "spieleabend war letzte woche echt lustig",
        "ich bring freitag wieder catan mit lol",
        "beim spieleabend hab ich so hart verloren 😂",
        "freu mich schon auf spieleabend",
        "spieleabend ohne mira ist nicht dasselbe",
    ),
    "en-US": (
        "lmao same",
        "brb",
        "anyone seen the new patch notes?",
        "lol",
        "gotta go grocery shopping",
        "good night everyone",
        "morning all",
        "my coffee is empty",
        "game night last week was a blast",
        "bringing catan again on friday lol",
        "i lost so hard at game night 😂",
    ),
    "es-ES": (
        "jajaja sí",
        "ahora vuelvo",
        "alguien ha visto la actualización?",
        "buenas noches gente",
        "la noche de juegos de la semana pasada fue genial",
        "el viernes traigo catan otra vez jaja",
        "perdí fatal en la noche de juegos 😂",
    ),
    "ja": (
        "わかるw",
        "ちょっと離席します",
        "新しいアップデート見た？",
        "おやすみー",
        "先週のゲームナイト楽しかった",
        "金曜またカタン持っていくわw",
        "ゲームナイトでボロ負けした😂",
    ),
}

# What a member says when they answer a question themselves, per need.
HUMAN_ANSWERS: Final[dict[str, dict[str, str]]] = {
    "de": {
        "time": "freitags ab halb acht",
        "place": "in der stadtbibliothek nord, gemeinschaftsraum",
        "bring": "snacks selber mitbringen, getränke gibts vor ort",
        "signup": "über die umfrage in #spieleabend bis donnerstag",
        "other": "frag mal mira, die weiß das",
    },
    "en-US": {"time": "fridays from 7:30", "place": "north library", "other": "ask mira"},
    "es-ES": {
        "time": "los viernes a las 19:30",
        "place": "en la biblioteca norte",
        "other": "pregúntale a mira",
    },
    "ja": {
        "time": "金曜の19時半からだよ",
        "place": "北図書館だよ",
        "other": "ミラさんに聞いてみて",
    },
}

SERVERS_IN_TRAFFIC: Final[tuple[GameNightServer, ...]] = (GERMAN, ENGLISH, SPANISH, JAPANESE)


@dataclass
class ChatMessage:
    """One message of the invented transcript.

    Attributes
    ----------
    at
        When it was posted (virtual time).
    author
        Who wrote it (a small integer per speaker).
    text
        What it says.
    question
        The game-night question key when this is a question from the cases.
    answerable
        Whether the cases label it answerable on its own.
    answered_by_human_at
        When another member answered it, if anyone did.
    """

    at: datetime
    author: int
    text: str
    question: str | None = None
    answerable: bool = False
    answered_by_human_at: datetime | None = None
    message_id: int = 0


@dataclass
class Channel:
    """One channel's transcript."""

    server: GameNightServer
    messages: list[ChatMessage] = field(default_factory=list)


def generate_channel(server: GameNightServer, *, days: int, rng: random.Random) -> Channel:
    """Return a lively channel's invented transcript over `days` virtual days.

    Notes
    -----
    Each day holds 8 to 12 bursts of conversation between 07:00 and 23:00 UTC.
    A burst has 3 to 5 speakers and 8 to 25 messages, 4 to 60 seconds apart
    (median about 15). About one message in eight is a question from the
    cases (answerable ones three times as often as negatives); a member
    answers an answerable question in 35 % of cases, 10 to 90 seconds later.
    These are assumptions about a lively support channel, stated so a reader
    can disagree with them; the seed makes every run identical.
    """
    channel = Channel(server)
    chatter = CHATTER[server.locale]
    answers = HUMAN_ANSWERS[server.locale]
    answerable = [q for q in server.questions if q.answerable]
    negatives = [q for q in server.questions if q.kind == "negative"]
    for day in range(days):
        day_start = START + timedelta(days=day)
        burst_starts = sorted(rng.uniform(0, 16 * 3600) for _ in range(rng.randint(8, 12)))
        for burst_start in burst_starts:
            at = day_start + timedelta(seconds=burst_start)
            speakers = [rng.randint(1, 40) for _ in range(rng.randint(3, 5))]
            pending_answer: list[tuple[datetime, int, str]] = []
            for _ in range(rng.randint(8, 25)):
                at += timedelta(seconds=min(60.0, max(4.0, rng.lognormvariate(2.7, 0.6))))
                while pending_answer and pending_answer[0][0] <= at:
                    answer_at, author, text = pending_answer.pop(0)
                    channel.messages.append(ChatMessage(answer_at, author, text))
                author = rng.choice(speakers)
                roll = rng.random()
                if roll < 0.09:
                    question = rng.choice(answerable)
                    message = ChatMessage(at, author, question.text, question.key, True)
                    if rng.random() < 0.35:
                        helper = rng.choice([s for s in speakers if s != author] or [author + 1])
                        delay = rng.uniform(10, 90)
                        need = question.needs[0] if question.needs else "other"
                        message.answered_by_human_at = at + timedelta(seconds=delay)
                        pending_answer.append(
                            (
                                message.answered_by_human_at,
                                helper,
                                answers.get(need, answers["other"]),
                            )
                        )
                        pending_answer.sort()
                    channel.messages.append(message)
                elif roll < 0.12:
                    question = rng.choice(negatives)
                    channel.messages.append(ChatMessage(at, author, question.text, question.key))
                else:
                    channel.messages.append(ChatMessage(at, author, rng.choice(chatter)))
            for answer_at, author, text in pending_answer:
                channel.messages.append(ChatMessage(answer_at, author, text))
    channel.messages.sort(key=lambda message: message.at)
    return channel


class _Watch:
    """The transcript's answer to AnswerWatch.stale_reason."""

    def __init__(self, reason: str | None) -> None:
        self._reason = reason

    def stale_reason(self, *, deadline_seconds: float) -> str | None:
        return self._reason


class TranscriptGrace:
    """Production's grace rule, decided from the transcript instead of a timer.

    Parameters
    ----------
    transcript
        Every message of the channel, in time order.
    grace_seconds, answer_seconds
        The grace period, and how long the answer and its check take after it.
    rule
        "any" -- production: any different human's message stands Lyvure down;
        "reply" -- only a message that answers the question does (the
        transcript knows which ones do).
    """

    def __init__(
        self,
        transcript: list[ChatMessage],
        *,
        grace_seconds: float,
        answer_seconds: float,
        rule: str,
    ) -> None:
        self._by_id = {message.message_id: message for message in transcript}
        self._transcript = transcript
        self._grace = timedelta(seconds=grace_seconds)
        self._answer = timedelta(seconds=answer_seconds)
        self._rule = rule
        self.reasons: dict[int, str] = {}

    def _interrupted(self, question: ChatMessage, start: datetime, end: datetime) -> str | None:
        for message in self._transcript:
            if message.at <= start or message.author == question.author:
                continue
            if message.at > end:
                break
            is_answer = (
                question.answered_by_human_at is not None
                and message.at == question.answered_by_human_at
            )
            if self._rule == "any" or is_answer:
                return "human answer" if is_answer else "other chat"
        return None

    @contextmanager
    def observe(self, **_: Any) -> Iterator[bool]:
        """Replay unique messages. The transcript supplies all interruptions."""
        yield True

    async def wait(
        self, *, channel_id: int, asker_id: int, message_id: int, seconds: float
    ) -> GraceWaitOutcome:
        """Report whether a different human wrote within the grace period."""
        question = self._by_id[message_id]
        reason = self._interrupted(question, question.at, question.at + self._grace)
        if reason is not None:
            self.reasons[message_id] = f"grace: {reason}"
            return GraceWaitOutcome.CANCELLED_BY_HUMAN
        return GraceWaitOutcome.EXPIRED

    @contextmanager
    def watch_answer(self, *, channel_id: int, asker_id: int, message_id: int) -> Iterator[_Watch]:
        """Report whether a different human wrote while the answer was written."""
        question = self._by_id[message_id]
        start = question.at + self._grace
        reason = self._interrupted(question, start, start + self._answer)
        if reason is not None:
            self.reasons[message_id] = f"moved on: {reason}"
        yield _Watch("the conversation moved on" if reason else None)


PAID_CALLS: Counter[str] = Counter()


def _oracle(answerable_ids: set[int]) -> Any:
    """Return a stand-in for the paid stage: posts exactly for answerable questions."""

    async def respond(message: Any, *, freshness: Any = None, **_: Any) -> ProactiveResponseOutcome:
        PAID_CALLS["calls"] += 1
        if message.id not in answerable_ids:
            return ProactiveResponseOutcome(
                answers_question=False, posted=False, outcome=SynthesisOutcome.DECLINED
            )
        if freshness is not None and freshness.stale_reason(deadline_seconds=1e9):
            return ProactiveResponseOutcome(
                answers_question=True, posted=False, outcome=SynthesisOutcome.MOVED_ON
            )
        return ProactiveResponseOutcome(
            answers_question=True, posted=True, outcome=SynthesisOutcome.POSTED
        )

    return respond


async def run_once(
    channels: list[Channel],
    *,
    worlds: dict[str, World],
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    detector: QuestionDetector,
    cooldown: float,
    silent: float | None,
    grace: float,
    answer_seconds: float,
    rule: str,
    daily_cap: int,
) -> dict[str, Any]:
    """Run every channel's transcript through the listener once; return the counts."""
    from lyvure.proactive.listener import handle_message

    settings = build_settings({}, configured=False).model_copy(
        update={
            "proactive_cooldown_seconds": cooldown,
            "proactive_silent_cooldown_seconds": silent,
            "proactive_grace_period_seconds": grace,
            "proactive_daily_cap": daily_cap,
        }
    )
    config = ProactiveGateConfig.from_settings(settings)
    plan_gate = PlanGate.from_settings(settings, records=[])
    PAID_CALLS.clear()
    await conn.execute("DELETE FROM proactive_escalations")
    await conn.execute("DELETE FROM proactive_signals")
    await conn.commit()

    counts: Counter[str] = Counter()
    blockers: Counter[str] = Counter()
    for channel_index, channel in enumerate(channels):
        world = worlds[channel.server.locale]
        channel_id = 70_000_000 + channel_index
        discord_channel = world.guild.add_channel(channel_id, channel.server.channel)
        await set_channel_enabled(
            conn, guild_id=world.guild.id, channel_id=channel_id, enabled=True, updated_by_id=1
        )
        for index, message in enumerate(channel.messages):
            message.message_id = channel_id * 10_000 + index
        grace_stub = TranscriptGrace(
            channel.messages, grace_seconds=grace, answer_seconds=answer_seconds, rule=rule
        )
        answerable_ids = {m.message_id for m in channel.messages if m.answerable}
        last_eligible: ChatMessage | None = None
        for message in channel.messages:
            fake = FakeMessage(
                id=message.message_id,
                content=message.text,
                author=FakeAuthor(message.author),
                channel=discord_channel,
                guild=world.guild,
                created_at=message.at,
            )
            with (
                patch("lyvure.proactive.listener.utc_now", return_value=message.at),
                patch("lyvure.proactive.listener.respond_with_synthesis", _oracle(answerable_ids)),
            ):
                await handle_message(
                    fake,  # type: ignore[arg-type]
                    db=conn,
                    detector=detector,
                    model=model,
                    config=config,
                    settings=settings,
                    grace_registry=grace_stub,  # type: ignore[arg-type]
                    plan_gate=plan_gate,
                )
            signal = next(
                (
                    row
                    for row in await get_recent_signals(conn, guild_id=world.guild.id, limit=5)
                    if row.message_id == message.message_id
                ),
                None,
            )
            verdict = signal.verdict.value if signal else "not classified"
            if verdict == "eligible" and not message.answerable:
                counts["eligible non-questions"] += 1
            if verdict == "eligible":
                last_eligible = message
            if not message.answerable:
                continue
            answered = message.answered_by_human_at is not None
            prefix = "human-answered" if answered else "unanswered"
            counts[f"{prefix} questions"] += 1
            if signal is not None and signal.synthesis_posted:
                stage = "posted"
            elif verdict != "eligible":
                stage = verdict
                if verdict == "cooldown_active" and last_eligible is not None:
                    blockers["a question" if last_eligible.answerable else "a non-question"] += 1
            else:
                stage = grace_stub.reasons.get(message.message_id, "paid stage declined")
            counts[f"{prefix}: {stage}"] += 1
    async with conn.execute("SELECT COUNT(*) FROM proactive_escalations") as cursor:
        row = await cursor.fetchone()
    return {
        "counts": dict(counts),
        "cooldown blocked after": dict(blockers),
        "slots": int(row[0]) if row else 0,
        "paid calls": PAID_CALLS["calls"],
    }


class CachedEmbedding:
    """Wrap a fastembed model and embed each distinct text once across the grid."""

    def __init__(self, model: TextEmbedding) -> None:
        self._model = model
        self._cache: dict[str, Any] = {}

    def embed(self, texts: list[str], **kwargs: Any) -> Iterator[Any]:
        """Yield one embedding per text, computing only the ones not seen before."""
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            for text, vector in zip(missing, self._model.embed(missing, **kwargs), strict=True):
                self._cache[text] = vector
        for text in texts:
            yield self._cache[text]


async def main_async(opts: argparse.Namespace) -> int:
    """Generate the traffic and run the grid."""
    rng = random.Random(opts.seed)
    channels = [generate_channel(server, days=opts.days, rng=rng) for server in SERVERS_IN_TRAFFIC]
    settings = build_settings({}, configured=False)
    model: Any = CachedEmbedding(TextEmbedding(settings.embedding_model))
    detector = await QuestionDetector.create(model)
    conn = await aiosqlite.connect(":memory:")
    await init_schema(conn)
    worlds = {
        server.locale: await build_world(conn, model, server, guild_id=20_000 + index)
        for index, server in enumerate(SERVERS_IN_TRAFFIC, start=1)
    }
    total = sum(len(channel.messages) for channel in channels)
    questions = sum(1 for channel in channels for m in channel.messages if m.answerable)
    print(f"{len(channels)} channels, {total} messages, {questions} answerable questions")
    results: list[dict[str, Any]] = []
    for rule in opts.rules:
        for cooldown in opts.cooldown:
            for silent in opts.silent or [None]:
                for grace in opts.grace:
                    result = await run_once(
                        channels,
                        worlds=worlds,
                        conn=conn,
                        model=model,
                        detector=detector,
                        cooldown=cooldown,
                        silent=silent,
                        grace=grace,
                        answer_seconds=opts.answer_seconds,
                        rule=rule,
                        daily_cap=opts.daily_cap,
                    )
                    result.update(
                        {"rule": rule, "cooldown": cooldown, "silent": silent, "grace": grace}
                    )
                    results.append(result)
                    counts = result["counts"]
                    unanswered = counts.get("unanswered questions", 0)
                    posted = counts.get("unanswered: posted", 0)
                    dup = counts.get("human-answered: posted", 0)
                    print(
                        f"rule={rule:<5} cooldown={cooldown:>6.0f}s silent={silent} grace={grace:>4.0f}s: "
                        f"posted {posted}/{unanswered} unanswered questions "
                        f"({posted / max(1, unanswered):.0%}), duplicates {dup}/"
                        f"{counts.get('human-answered questions', 0)}, "
                        f"non-questions eligible {counts.get('eligible non-questions', 0)}, "
                        f"slots {result['slots']}, paid calls {result['paid calls']}",
                        flush=True,
                    )
                    for key, value in sorted(counts.items()):
                        if key.startswith("unanswered:") or key.startswith("human-answered:"):
                            print(f"      {key}: {value}")
                    print(f"      cooldown blocked after: {result['cooldown blocked after']}")
    await conn.close()
    if opts.out:
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


def _floats(raw: str) -> list[float]:
    return [float(part) for part in raw.split(",") if part]


def main() -> int:
    """Parse the options and run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--cooldown", type=_floats, default=[900.0])
    parser.add_argument("--silent", type=_floats, default=None)
    parser.add_argument("--grace", type=_floats, default=[13.0])
    parser.add_argument("--answer-seconds", type=float, default=9.0)
    parser.add_argument("--daily-cap", type=int, default=60)
    parser.add_argument("--rules", type=lambda raw: raw.split(","), default=["any"])
    parser.add_argument("--out", type=Path)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
