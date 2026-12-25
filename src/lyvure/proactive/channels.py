"""Which channel's proactive switch governs a message (6c).

A message in a thread arrives with the THREAD as its channel, and a thread has
its own ID. Moderators switch proactive relief on for text channels; looking a
thread's ID up in that table always finds nothing, so every question asked in
a thread was silently ignored. With PROACTIVE_FOLLOW_THREADS on, a message in a
public thread is governed by its parent channel's switch; a private thread is
never followed (its members chose a closed conversation).

Pure; imports only discord.
"""

from __future__ import annotations

import discord

# The thread kinds whose messages anyone who can see the parent channel can read.
_PUBLIC_THREAD_TYPES = frozenset(
    {discord.ChannelType.public_thread, discord.ChannelType.news_thread}
)


def governing_channel_id(channel: object, *, follow_threads: bool) -> int | None:
    """Return the ID of the channel whose proactive switch applies to a message.

    Parameters
    ----------
    channel
        The message's channel, as discord.py delivers it.
    follow_threads
        PROACTIVE_FOLLOW_THREADS.

    Returns
    -------
    int or None
        The channel's own ID for anything that is not a thread; for a thread,
        its parent's ID when `follow_threads` is on and the thread is public,
        else None (not followed).
    """
    if isinstance(channel, discord.Thread):
        if not follow_threads or channel.type not in _PUBLIC_THREAD_TYPES:
            return None
        return channel.parent_id
    return int(channel.id)  # type: ignore[attr-defined]


def thread_parent_id(channel: object) -> int | None:
    """Return a thread's parent channel ID, or None when `channel` is not a thread."""
    if isinstance(channel, discord.Thread):
        return channel.parent_id
    return None
