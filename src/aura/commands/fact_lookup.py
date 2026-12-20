"""Find a fact fast: its number or a few words, for every command that takes one (Stufe 6h).

Typing a fact's number from memory was the only way to name a fact in
/aura-supersede, /aura-link, /aura-unlink, /aura-forget and /aura-facts.
Autocomplete now offers "#12 · the fact's text" while a moderator types
either a number or any words of the text.

**Who may see it.** Discord runs autocomplete before -- and independently
of -- a command's own permission check, so a member without Manage Server
could otherwise read every fact's text through the suggestion list. Every
lookup here returns nothing unless the asker holds Manage Server in that
server right now.

Text matching is plain: case- and accent-folded containment of every typed
word (NFKC, casefold, combining marks dropped), so "mentoriat" finds
"Mentoriat" and "über" finds "Über". It selects facts for a moderator to
look at; it never decides what an answer says.
"""

from __future__ import annotations

import unicodedata
from typing import Final

import aiosqlite
import discord
from discord import app_commands

from aura.db.models import FactStatus
from aura.db.repository import get_fact_texts

# Discord's own limits on autocomplete: 25 choices, names of 1..100 characters.
MAX_CHOICES: Final = 25
_CHOICE_NAME_LIMIT: Final = 100
_TYPED_LIMIT: Final = 100


def fold(text: str) -> str:
    """Return `text` folded for matching: NFKC, casefold, combining marks dropped.

    Parameters
    ----------
    text
        Any text.

    Returns
    -------
    str
        The folded text; whitespace runs become one space.
    """
    decomposed = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).casefold())
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(stripped.split())


def matches(content: str, typed: str) -> bool:
    """Report whether every word typed occurs in `content` (folded).

    Parameters
    ----------
    content
        A fact's text.
    typed
        What the moderator typed.

    Returns
    -------
    bool
        True for an empty query.
    """
    haystack = fold(content)
    return all(word in haystack for word in fold(typed).split())


def choice_name(fact_id: int, content: str, status: FactStatus) -> str:
    """Return the one-line label "#12 · text" for a choice, within Discord's limit.

    Parameters
    ----------
    fact_id
        The fact's number.
    content
        Its text (member-written).
    status
        Retired facts are marked.

    Returns
    -------
    str
        1..100 characters, no line breaks or control characters.
    """
    clean = " ".join("".join(c if c.isprintable() else " " for c in content).split())
    marker = " (✕)" if status is FactStatus.SUPERSEDED else ""
    prefix = f"#{fact_id}{marker} · "
    room = _CHOICE_NAME_LIMIT - len(prefix)
    body = clean if len(clean) <= room else clean[: max(room - 1, 0)] + "…"
    return (prefix + body)[:_CHOICE_NAME_LIMIT] or f"#{fact_id}"


async def find_fact_choices(
    db: aiosqlite.Connection,
    *,
    guild_id: int,
    typed: str,
    include_superseded: bool = False,
) -> list[app_commands.Choice[int]]:
    """Return up to 25 facts matching a typed number or words.

    Parameters
    ----------
    db
        Open database connection.
    guild_id
        The server.
    typed
        The text in the option so far; a leading "#" is ignored.
    include_superseded
        Offer retired facts too (after active ones), for commands that act on
        them (deleting one, looking one up).

    Returns
    -------
    list[app_commands.Choice[int]]
        Digits only: the fact with exactly that number first, then numbers
        starting with them, then facts whose text contains them. Otherwise
        facts containing every typed word, newest first.
    """
    query = typed.strip()[:_TYPED_LIMIT].lstrip("#").strip()
    facts = await get_fact_texts(db, guild_id=guild_id, include_superseded=include_superseded)
    if query.isdigit() and query.isascii():
        exact = [fact for fact in facts if str(fact[0]) == query]
        prefix = [fact for fact in facts if str(fact[0]).startswith(query) and fact not in exact]
        by_text = [fact for fact in facts if query in fact[1] and fact not in exact + prefix]
        ordered = exact + prefix + by_text
    else:
        ordered = [fact for fact in facts if matches(fact[1], query)]
    return [
        app_commands.Choice(name=choice_name(fact_id, content, status), value=fact_id)
        for fact_id, content, status in ordered[:MAX_CHOICES]
    ]


def may_look_up(interaction: discord.Interaction) -> bool:
    """Report whether the asker may see fact texts in suggestions: Manage Server, in a server.

    Parameters
    ----------
    interaction
        The autocomplete interaction.

    Returns
    -------
    bool
    """
    if interaction.guild_id is None:
        return False
    permissions = getattr(interaction, "permissions", None)
    return bool(permissions is not None and permissions.manage_guild)


async def _autocomplete(
    interaction: discord.Interaction, current: str, *, include_superseded: bool
) -> list[app_commands.Choice[int]]:
    if not may_look_up(interaction):
        return []
    db = getattr(interaction.client, "db", None)
    if db is None or interaction.guild_id is None:
        return []
    return await find_fact_choices(
        db, guild_id=interaction.guild_id, typed=current, include_superseded=include_superseded
    )


async def active_fact_autocomplete(
    interaction: discord.Interaction, current: str
) -> list[app_commands.Choice[int]]:
    """Autocomplete an option that takes an ACTIVE fact (supersede, link, unlink).

    Parameters
    ----------
    interaction
        The autocomplete interaction.
    current
        What was typed so far.

    Returns
    -------
    list[app_commands.Choice[int]]
        Empty unless the asker holds Manage Server here.
    """
    return await _autocomplete(interaction, current, include_superseded=False)


async def any_fact_autocomplete(
    interaction: discord.Interaction, current: str
) -> list[app_commands.Choice[int]]:
    """Autocomplete an option that takes any fact, retired ones too (forget, look up).

    Parameters
    ----------
    interaction
        The autocomplete interaction.
    current
        What was typed so far.

    Returns
    -------
    list[app_commands.Choice[int]]
        Empty unless the asker holds Manage Server here.
    """
    return await _autocomplete(interaction, current, include_superseded=True)
