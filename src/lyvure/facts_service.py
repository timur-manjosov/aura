"""Service layer between Discord-facing commands and the fact repository.

This exists as a seam, not for its own sake: a fact's embedding has to be
computed at the exact moment it's created, and that has to happen in exactly
one place. Commands must call add_fact() (the manual "Add as Lyvure Fact" path)
or confirm_fact() (the automatic /lyvure-pending confirmation path) here, never
lyvure.db.repository.create_fact() or lyvure.db.pending_facts.confirm_pending_fact()
directly, so that a hook that must run whenever ANY fact becomes active only
ever needs to be added in this one module.

**Multi-Representation Indexing, Part 1's trigger point lives here.** Both
functions below end by scheduling lyvure.variants_service.generate_variants_for_fact
as a background task -- never awaited inline -- because both of their callers
are on a live Discord interaction's response path (a modal submission, a
button press), and generating variants costs two sequential LLM round trips
nothing in that path is waiting on. See _schedule_variant_generation for the
fire-and-forget mechanics and why they are safe.
"""

from __future__ import annotations

import logging

import aiosqlite
from fastembed import TextEmbedding

from lyvure.care.wake import wake_care_scan
from lyvure.db import fact_work
from lyvure.db.models import Fact
from lyvure.db.pending_facts import confirm_pending_fact
from lyvure.db.repository import create_fact
from lyvure.embeddings import EMBEDDING_DTYPE, embed_text
from lyvure.variants_service import generate_variants_for_fact

logger = logging.getLogger(__name__)


def _schedule_variant_generation(
    conn: aiosqlite.Connection, model: TextEmbedding, fact: Fact
) -> None:
    """Start optional enrichment without delaying acknowledgement.

    Notes
    -----
    Both entry points commit the canonical fact first. The connection
    owns background jobs until completion, erasure or shutdown. Care
    always wakes, including when optional enrichment is at capacity.
    """
    fact_work.start(conn, fact.id, lambda: generate_variants_for_fact(conn, model, fact))
    wake_care_scan()


async def add_fact(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    content: str,
    source_author_id: int | None = None,
) -> Fact:
    """Create a new active fact from a Discord message, embedding included.

    Parameters
    ----------
    conn
        Open database connection.
    model
        The loaded embedding model.
    guild_id, channel_id, message_id
        The origin reference.
    content
        The sentence a moderator entered.
    source_author_id
        The author of the message the fact was taken from (P7a), so a deletion
        request can find it.

    Returns
    -------
    Fact
        The newly created active fact, embedding already stored.

    Notes
    -----
    Embeds `content` before touching the database, then makes exactly one
    repository call that writes content and embedding together in the same row.
    Two separate writes -- insert, then a follow-up update with the embedding --
    would leave a window where a fact exists without one, the same atomicity
    reasoning `supersede_fact` already applies to its own two-statement
    transaction.

    Schedules variant generation as background enrichment once the fact exists
    (see `_schedule_variant_generation`) -- the manual "Add as Lyvure Fact" half of
    Multi-Representation Indexing Part 1's single trigger point.
    """
    embedding = await embed_text(model, content)
    fact = await create_fact(
        conn,
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        content=content,
        embedding=embedding.astype(EMBEDDING_DTYPE, copy=False).tobytes(),
        source_author_id=source_author_id,
    )
    _schedule_variant_generation(conn, model, fact)
    return fact


async def confirm_fact(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    guild_id: int,
    pending_id: int,
    resolved_by_id: int,
    replace_fact_id: int | None = None,
) -> Fact:
    """Confirm a staged extraction candidate into a real active fact.

    Parameters
    ----------
    conn
        Open database connection.
    model
        The loaded embedding model, for the background variant generation only.
    guild_id
        Guild the candidate must belong to.
    pending_id
        The candidate to confirm.
    resolved_by_id
        The moderator confirming it.
    replace_fact_id
        Optional active fact to retire in the same commit.

    Returns
    -------
    Fact
        The newly created active fact.

    Raises
    ------
    PendingFactNotFoundError
        If this guild has no candidate with that ID.
    ReplacementChangedError
        If the selected predecessor is no longer eligible.
    PendingFactAlreadyResolvedError
        If someone else resolved it first.

    Notes
    -----
    A thin wrapper around `lyvure.db.pending_facts.confirm_pending_fact` that adds
    exactly one thing: scheduling variant generation once the fact exists -- the
    automatic /lyvure-pending half of the same single trigger point `add_fact`
    serves for the manual path (see this module's docstring). The embedding is
    unaffected: `confirm_pending_fact` reuses the one computed when the candidate
    was staged.

    Review errors propagate unchanged. A candidate that was
    never confirmed has no fact for variant generation to run against, so those
    paths never reach the scheduling call.
    """
    fact = await confirm_pending_fact(
        conn,
        guild_id=guild_id,
        pending_id=pending_id,
        resolved_by_id=resolved_by_id,
        replace_fact_id=replace_fact_id,
    )
    _schedule_variant_generation(conn, model, fact)
    return fact
