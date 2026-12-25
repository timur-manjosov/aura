"""The daily delivery count survives erasure of the underlying member rows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.db.connection import utc_day, utc_iso
from lyvure.db.deletion import (
    MemberDeletionMode,
    RetentionPolicy,
    apply_retention,
    forget_member,
    purge_guild,
)
from lyvure.db.onboarding_state import (
    OnboardingSendOutcome,
    count_onboarding_sends_on,
    finish_welcome,
    reserve_welcome,
)
from lyvure.db.repository import init_schema
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401

DAY = datetime(2026, 12, 31, 16, tzinfo=UTC)
GUILD = 110
MEMBER = 211
POLICY = RetentionPolicy(1, 1, 1)


async def _welcome(
    db: aiosqlite.Connection, user: int, now: datetime, *, private: bool = False
) -> OnboardingSendOutcome:
    result = await reserve_welcome(
        db,
        guild_id=GUILD,
        user_id=user,
        joined_at=utc_iso(DAY if private else now),
        fact_count=1,
        daily_cap=2,
        now=now,
        private=private,
    )
    if result.row_id is not None:
        await finish_welcome(db, guild_id=GUILD, row_id=result.row_id, sent=True)
    return result.outcome


async def _usage(db: aiosqlite.Connection, at: datetime = DAY) -> int:
    return await count_onboarding_sends_on(db, guild_id=GUILD, day=utc_day(at))


@pytest.mark.parametrize("mode", list(MemberDeletionMode))
async def test_member_erasure_keeps_only_the_daily_count(
    pair: DBPair, mode: MemberDeletionMode
) -> None:
    db, other = pair
    assert await _welcome(db, MEMBER, DAY) is OnboardingSendOutcome.CLAIMED
    assert await _welcome(other, MEMBER, DAY, private=True) is OnboardingSendOutcome.CLAIMED
    await forget_member(other, user_id=MEMBER, guild_id=GUILD, mode=mode, before=DAY)
    assert not list(
        await db.execute_fetchall("SELECT id FROM onboarding_sends WHERE guild_id=?", (GUILD,))
    )
    assert await _usage(db) == 2
    assert await _welcome(db, MEMBER + 1, DAY) is OnboardingSendOutcome.DAILY_CAP_REACHED
    tomorrow = DAY + timedelta(days=1)
    assert await _welcome(other, MEMBER + 1, tomorrow) is OnboardingSendOutcome.CLAIMED
    await purge_guild(other, guild_id=GUILD, before=DAY)
    assert await _usage(db) == 0
    assert await _usage(db, tomorrow) == 1
    await purge_guild(other, guild_id=GUILD, before=tomorrow)
    assert await _usage(db, tomorrow) == 0


async def test_expiring_a_welcome_keeps_todays_copy_count(pair: DBPair) -> None:
    db, other = pair
    tomorrow = DAY + timedelta(days=1, seconds=5)
    assert await _welcome(db, MEMBER, DAY) is OnboardingSendOutcome.CLAIMED
    assert await _welcome(other, MEMBER, tomorrow, private=True) is OnboardingSendOutcome.CLAIMED
    await apply_retention(db, now=tomorrow, policy=POLICY)
    assert not list(await other.execute_fetchall("SELECT id FROM onboarding_sends"))
    assert await _usage(other, tomorrow) == 1
    assert await _welcome(db, MEMBER + 2, tomorrow) is OnboardingSendOutcome.CLAIMED
    assert await _welcome(db, MEMBER + 3, tomorrow) is OnboardingSendOutcome.DAILY_CAP_REACHED
    await apply_retention(db, now=tomorrow + timedelta(days=2), policy=POLICY)
    assert await _usage(other, tomorrow) == 0


async def test_migration_protects_today_even_if_the_first_action_is_erasure(pair: DBPair) -> None:
    """An old database may still be serving today's arrivals during an upgrade."""
    db, other = pair
    await db.execute("DROP INDEX idx_onboarding_dm_day")
    for col in ("dm_day", "delivery_state"):
        await db.execute(f"ALTER TABLE onboarding_sends DROP COLUMN {col}")
    await db.execute(
        """INSERT INTO onboarding_sends
       (guild_id,user_id,joined_at,send_day,fact_count,sent_at)
       VALUES (?,?,?,?,1,?)""",
        (GUILD, MEMBER, utc_iso(DAY), utc_day(DAY), utc_iso(DAY)),
    )
    await db.commit()
    with patch("lyvure.db.onboarding_state.utc_now", return_value=DAY):
        await init_schema(db)
        await init_schema(other)
    await forget_member(
        other, user_id=MEMBER, guild_id=GUILD, mode=MemberDeletionMode.UNLINK, before=DAY
    )
    assert await _usage(db) == 1
    assert await _welcome(db, MEMBER + 1, DAY) is OnboardingSendOutcome.CLAIMED
    assert await _usage(other) == 2


async def test_concurrent_final_slot_after_retention(pair: DBPair) -> None:
    """The remaining grant is linearizable across database processes."""
    import asyncio

    db, other = pair
    tomorrow = DAY + timedelta(days=1, seconds=5)
    assert await _welcome(db, MEMBER, DAY) is OnboardingSendOutcome.CLAIMED
    assert await _welcome(other, MEMBER, tomorrow, private=True) is OnboardingSendOutcome.CLAIMED
    await apply_retention(db, now=tomorrow, policy=POLICY)
    results = await asyncio.gather(
        *(_welcome(pair[i % 2], MEMBER + 1 + i, tomorrow) for i in range(10))
    )
    assert results.count(OnboardingSendOutcome.CLAIMED) == 1
    assert results.count(OnboardingSendOutcome.DAILY_CAP_REACHED) == 9
    assert await _usage(other, tomorrow) == 2


@pytest.mark.parametrize("private", [False, True])
async def test_reservation_checkpoints_once_around_live_validation(
    pair: DBPair, private: bool
) -> None:
    """Only stage and commit need a worker handoff around a local check."""
    db, other = pair
    if private:
        assert await _welcome(db, MEMBER, DAY) is OnboardingSendOutcome.CLAIMED

    async def accept() -> bool:
        assert await _usage(other, DAY) == int(private)
        return True

    with patch.object(db, "_execute", wraps=db._execute) as work:
        result = await reserve_welcome(
            db,
            guild_id=GUILD,
            user_id=MEMBER,
            joined_at=utc_iso(DAY),
            fact_count=1,
            daily_cap=2,
            now=DAY,
            private=private,
            validate_locked=accept,
        )
    assert result.outcome is OnboardingSendOutcome.CLAIMED
    assert work.await_count <= 2
    assert await _usage(other, DAY) == int(private) + 1


@pytest.mark.parametrize("failure", ["changed", "cancel", "error"])
async def test_abandoned_welcome_never_spends_or_creates_a_receipt(
    pair: DBPair, failure: str
) -> None:
    """A failed last check must leave the entire day and the join available."""
    import asyncio

    db, other = pair

    async def check() -> bool:
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "error":
            raise OSError
        return False

    async def reserve() -> OnboardingSendOutcome:
        result = await reserve_welcome(
            db,
            guild_id=GUILD,
            user_id=MEMBER,
            joined_at=utc_iso(DAY),
            fact_count=1,
            daily_cap=1,
            now=DAY,
            validate_locked=check,
        )
        return result.outcome

    if failure == "changed":
        assert await reserve() is OnboardingSendOutcome.CHANGED
    else:
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else OSError):
            await reserve()
    assert await _usage(other, DAY) == 0
    assert await _welcome(other, MEMBER, DAY) is OnboardingSendOutcome.CLAIMED
