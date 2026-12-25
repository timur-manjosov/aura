"""Best-effort human-readable channel names for LLM prompt context.

Both /lyvure-ask and proactive relief (see `lyvure.commands.ask`,
`lyvure.proactive.responder`) resolve a channel to a name for the synthesis
prompt's question-channel and per-fact-channel context (see `lyvure.synthesis`'s
`question_channel_name` and `fact_channel_names` parameters). The graceful ID
fallback `lyvure.extraction.pipeline._channel_name` already uses, for the same
reason, lives here once instead of being copied at each call site.

Invariant this module maintains
-------------------------------
A resolution never fails and never returns an empty string. A channel name is
prompt context, never an identifier anything depends on, and a channel with no
usable name -- a partial object, an uncached lookup, or one deleted or renamed
since a fact was recorded -- must never be the reason an answer is not
produced. Callers therefore never have to special-case a missing entry.

Imports `discord` for the guild type only; it performs no I/O and reads only
discord.py's local cache.
"""

from __future__ import annotations

import logging

import discord

logger = logging.getLogger(__name__)


def channel_display_name(channel: object, channel_id: int) -> str:
    """Return a human-readable name for `channel`, falling back to its ID.

    Parameters
    ----------
    channel
        Any object that may carry a `name` attribute, or None. Typed as
        `object` rather than a discord.py union because the point is to
        tolerate whatever the cache returns, including a partial object.
    channel_id
        The channel's ID, used as the fallback label.

    Returns
    -------
    str
        The channel's name, or `channel_id` rendered as a string when the
        object has no name, has a blank one, or is None.
    """
    name = getattr(channel, "name", None)
    return str(name) if name else str(channel_id)


def fact_channel_names(guild: discord.Guild | None, channel_ids: set[int]) -> dict[int, str]:
    """Resolve each of `channel_ids` against `guild`'s channel cache.

    Parameters
    ----------
    guild
        The guild whose cache to read, or None when the guild itself is
        unknown. None is a supported input, not an error: every ID then
        resolves to its own string form.
    channel_ids
        The distinct channel IDs to resolve.

    Returns
    -------
    dict[int, str]
        One entry per requested ID, always. See `channel_display_name` for the
        per-entry fallback.

    Notes
    -----
    Keyed by channel ID rather than by fact ID because several facts routinely
    share one channel; a fact-keyed mapping would carry one entry per fact for
    the same repeated name.
    """
    return {
        channel_id: channel_display_name(
            guild.get_channel(channel_id) if guild is not None else None, channel_id
        )
        for channel_id in channel_ids
    }


def can_post_summary(channel: discord.TextChannel) -> bool:
    """Check all channel permissions needed by the primary and fallback formats.

    Notes
    -----
    A live text channel must also support fallback to an embed. Adapters
    without a Discord permission cache validate access on resolution.
    """
    if not hasattr(channel, "permissions_for"):
        return True
    member = channel.guild.me
    if member is None:
        return False
    return not _permission_gaps(channel.permissions_for(member))


def _permission_gaps(permissions: discord.Permissions) -> tuple[str, ...]:
    """Return one dashboard hint per missing permission in delivery order."""
    return tuple(
        key
        for key, allowed in (
            ("health_view", permissions.view_channel),
            ("health_send", permissions.send_messages),
            ("health_embed", permissions.embed_links),
        )
        if not allowed
    )


def summary_permission_hints(channel: discord.TextChannel) -> tuple[str, ...]:
    """Explain a channel choice without preventing a moderator from saving it.

    Notes
    -----
    A cache miss is inconclusive. The actual send path independently checks
    all three permissions and records a failed delivery if access is absent.
    """
    try:
        member = channel.guild.me
        if member is not None:
            return _permission_gaps(channel.permissions_for(member))
    except Exception as exc:
        logger.error("Could not check summary permissions (%s)", type(exc).__name__)
    return ()
