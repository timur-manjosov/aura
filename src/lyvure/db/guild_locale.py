"""Server language for unattended messages. Interactions keep the caller's locale."""

from __future__ import annotations

import aiosqlite

from lyvure.db.connection import connection_lock, utc_now_iso
from lyvure.i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES


def effective_locale(override: str | None, preferred: object) -> str:
    """Resolve the override or Discord preference to one supported language.

    Notes
    -----
    An invalid override is itself a configuration error. Use the same
    documented fallback as the translator and flag it in the server check.
    """
    choice = override if override is not None else str(preferred)
    return choice if choice in SUPPORTED_LOCALES else DEFAULT_LOCALE


async def guild_locale(conn: aiosqlite.Connection, *, guild_id: int, preferred: object) -> str:
    """Resolve a server's language with one primary-key lookup."""
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            "SELECT locale FROM guild_locale WHERE guild_id = ?", (guild_id,)
        )
    row = next(iter(rows), None)
    return effective_locale(row[0] if row is not None else None, preferred)


async def set_locale_locked(
    conn: aiosqlite.Connection, *, guild_id: int, locale: str | None, actor_id: int
) -> None:
    """Apply a validated choice or restore automatic selection in the setup transaction."""
    if locale is None:
        await conn.execute("DELETE FROM guild_locale WHERE guild_id = ?", (guild_id,))
        return
    if locale not in SUPPORTED_LOCALES:
        raise ValueError("Unsupported server language")
    await conn.execute(
        """INSERT INTO guild_locale (guild_id, locale, updated_by_id, updated_at)
           VALUES (?, ?, ?, ?)
           ON CONFLICT (guild_id) DO UPDATE SET
               locale = excluded.locale, updated_by_id = excluded.updated_by_id,
               updated_at = excluded.updated_at""",
        (guild_id, locale, actor_id, utc_now_iso()),
    )
