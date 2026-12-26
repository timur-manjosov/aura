"""Manual fact entry: a message context menu to create facts, and a list command."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING

import aiosqlite
import discord
from discord import app_commands
from fastembed import TextEmbedding

from lyvure.commands.fact_lookup import any_fact_autocomplete, matching_facts
from lyvure.commands.metadata import command_text
from lyvure.commands.notices import send_confirmation
from lyvure.commands.review import ReviewView
from lyvure.db.models import Fact, FactStatus
from lyvure.db.repository import (
    RepositoryError,
    get_fact_by_id,
    get_fact_texts,
    get_facts_by_ids,
    get_linked_fact_ids,
    get_predecessor_ids,
    reinstate_fact,
)
from lyvure.db.source_guard import SourceWithdrawn, source_allowed, watch_snapshot
from lyvure.display_safety import safe_inline
from lyvure.embeddings import find_similar_facts
from lyvure.facts_service import add_fact
from lyvure.glyphs import BRAND_ACCENT
from lyvure.i18n import t

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)

# Discord's own hard cap for a modal TextInput's default/max_length, not a
# choice made here -- see discord.ui.TextInput's docs ("Can only be up to
# 4000 characters"). Truncate to this, never guess or hardcode a different one.
_TEXT_INPUT_MAX_LENGTH = 4000
_EDIT_TIMEOUT_SECONDS = 120.0

_LIST_DISPLAY_LIMIT = 20
# Comfortably under an embed field value's 1024-character hard cap, and
# facts are meant to be distilled sentences (see CLAUDE.md) -- this is a
# safety margin for a moderator pasting something far longer, not the
# expected case.
_FIELD_VALUE_DISPLAY_LIMIT = 200

# Discord's slash command STRING options default to a 6000-character max --
# comfortably enough for a full-text query, but far too long to ever put
# raw into an embed title (hard-capped by Discord at 256 characters). This
# is the display-only budget for a query embedded in fact_search_results_header;
# the full, untruncated query text is still what gets embedded and searched.
_QUERY_DISPLAY_LIMIT = 100


def _truncate(content: str, limit: int) -> str:
    """Truncate content to limit characters, appending an ellipsis if it was cut."""
    if len(content) <= limit:
        return content
    return content[: limit - 1] + "…"


class AddFactModal(discord.ui.Modal):
    """Collects and distills a fact's content from a moderator, pre-filled from a message.

    Takes the DB connection and embedding model directly rather than
    reaching into interaction.client.db / .embedding_model from on_submit:
    Modal.on_submit/on_error are generic over the client type in the base
    class, so narrowing their interaction parameter to Interaction[LyvureClient]
    here would be an incompatible override. Accepting both as constructor
    arguments (from callers that *aren't* overriding a generic base method,
    and so can type interaction.client precisely) sidesteps that entirely.
    """

    def __init__(
        self,
        *,
        db: aiosqlite.Connection,
        model: TextEmbedding,
        locale: str,
        guild_id: int,
        channel_id: int,
        message_id: int,
        prefill_content: str,
        source_author_id: int | None = None,
    ) -> None:
        super().__init__(
            title=_truncate(t("fact_add_modal_title", locale), 45), timeout=_EDIT_TIMEOUT_SECONDS
        )
        self._db = db
        self._model = model
        self._guild_id = guild_id
        self._channel_id = channel_id
        self._message_id = message_id
        self._source_author_id = source_author_id

        default = _truncate(prefill_content, _TEXT_INPUT_MAX_LENGTH) if prefill_content else None
        self.content_input: discord.ui.TextInput[discord.ui.Modal] = discord.ui.TextInput(
            style=discord.TextStyle.paragraph,
            max_length=_TEXT_INPUT_MAX_LENGTH,
            required=True,
        )
        # Setting the default after construction avoids a second copy as submitted text.
        self.content_input.default = default
        label_text = _truncate(t("fact_add_modal_label", locale), 45)
        self.add_item(discord.ui.Label(text=label_text, component=self.content_input))

        watch_snapshot(db, self)

    def discard_snapshot(self, guild_id: int | None, user_id: int | None) -> None:
        """Discard the source if its author or server is withdrawn."""
        if (guild_id is None or self._guild_id == guild_id) and (
            user_id is None or user_id == self._source_author_id
        ):
            self._source_author_id = None
            self._message_id = 0
            self.content_input.default = None
            self.stop()

    async def on_submit(self, interaction: discord.Interaction) -> None:
        """Validate and store the submitted content, replying ephemerally either way.

        Parameters
        ----------
        interaction
            The modal submission. Its locale decides the reply's language.

        Returns
        -------
        None
        """
        locale = str(interaction.locale)
        if interaction.guild_id != self._guild_id or not interaction.permissions.manage_guild:
            await interaction.response.send_message(
                t("fact_permission_error", locale), ephemeral=True
            )
            return
        content = (self.content_input.value or "").strip()

        if not content:
            await interaction.response.send_message(
                t("fact_add_empty_error", locale), ephemeral=True
            )
            return

        try:
            message_id, author_id = self._message_id, self._source_author_id
            if (
                not message_id
                or not await source_allowed(self._db, self._guild_id, message_id, author_id)
                or not self._message_id
            ):
                raise SourceWithdrawn
            fact = await add_fact(
                self._db,
                self._model,
                guild_id=self._guild_id,
                channel_id=self._channel_id,
                message_id=message_id,
                content=content,
                source_author_id=author_id,
            )
        except SourceWithdrawn:
            await interaction.response.send_message(
                t("privacy_source_unavailable", locale), ephemeral=True
            )
            return
        await send_confirmation(interaction, t("fact_add_success", locale, fact_id=fact.id))

    async def on_error(  # type: ignore[override]
        self, _interaction: discord.Interaction, error: Exception
    ) -> None:
        """Log unexpected failures through Lyvure's own logger.

        Parameters
        ----------
        _interaction
            The submission that failed. Unused: nothing is sent to the user here.
        error
            The exception discord.py caught.

        Returns
        -------
        None

        Notes
        -----
        Attaching a local error handler (this method, or the command-level
        ones below) suppresses discord.py's own default logging for that
        interaction, so this replaces it rather than adding to it.
        """
        logger.error("Unhandled error submitting AddFactModal", exc_info=error)


async def _handle_fact_command_error(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    """Shared error handler for both fact commands.

    Attaching this via .error() stops CommandTree's default logging for
    these two commands (it only logs when a command has no local handler),
    so anything other than the permission-check failure is logged here
    instead, rather than silently disappearing.
    """
    if isinstance(error, app_commands.MissingPermissions):
        locale = str(interaction.locale)
        message = t("fact_permission_error", locale)
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)
        return

    logger.error(
        "Unhandled error in fact command %r",
        interaction.command.name if interaction.command else "<unknown>",
        exc_info=error,
    )


@app_commands.context_menu(name=command_text("fact_add_modal_title"))
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
async def add_fact_context_menu(
    interaction: discord.Interaction[LyvureClient], message: discord.Message
) -> None:
    """Open a pre-filled modal to turn the right-clicked message into a fact.

    Parameters
    ----------
    interaction
        The command invocation. Carries the invoker's locale, the guild it was
        run in, and the client the database, models and plan gate hang off.
    message
        The message a moderator invoked the context menu on. Its text prefills
        the modal and its permalink becomes the fact's origin reference.

    Returns
    -------
    None
    """
    assert message.guild is not None  # guaranteed by guild_only()
    db = interaction.client.db
    assert db is not None  # setup_hook always finishes before commands go live
    model = interaction.client.embedding_model
    assert model is not None  # setup_hook always finishes before commands go live

    locale = str(interaction.locale)
    if message.guild.id != interaction.guild_id or not await source_allowed(
        db, message.guild.id, message.id, message.author.id
    ):
        await interaction.response.send_message(
            t("privacy_source_unavailable", locale), ephemeral=True
        )
        return
    modal = AddFactModal(
        db=db,
        model=model,
        locale=locale,
        guild_id=message.guild.id,
        channel_id=message.channel.id,
        message_id=message.id,
        prefill_content=message.content,
        source_author_id=message.author.id,
    )
    try:
        await interaction.response.send_modal(modal)
    finally:
        # Discord submits the field on confirmation. Keep no chat prefill in its view store.
        modal.content_input.default = None


_FactNumber = app_commands.Range[int, 1, 9007199254740991]
_PageNumber = app_commands.Range[int, 1, 1_000_000]

# How many earlier facts a fact's own view lists, and how many links.
_DETAIL_LIST_LIMIT = 5
_DETAIL_FACT_LIMIT = 900


@app_commands.command(name="lyvure-facts", description=command_text("help_cmd_lyvure_facts"))
@app_commands.describe(
    query=command_text("facts_option_query"),
    page=command_text("facts_option_page"),
    fact=command_text("facts_option_fact"),
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
async def list_facts_command(
    interaction: discord.Interaction[LyvureClient],
    query: str | None = None,
    page: _PageNumber | None = None,
    fact: _FactNumber | None = None,
) -> None:
    """List the guild's active facts, search them, or open one.

    Parameters
    ----------
    interaction
        The command invocation. Carries the invoker's locale, the guild it was
        run in, and the client the database, models and plan gate hang off.
    query
        Optional text: facts containing every word come first, then facts
        ranked by similarity; None lists the newest instead.
    page
        Optional page of the newest-first list (Stufe 6h).
    fact
        Optional fact to open: text, source, status, what it replaced, what
        replaced it, links; a retired fact can be reactivated (Stufe 6h).

    Returns
    -------
    None

    Notes
    -----
    `fact` wins over `query`, which wins over `page`. Without any: the newest
    `_LIST_DISPLAY_LIMIT` active facts, the Phase 1c view, now with a page
    hint when there are more.
    """
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    locale = str(interaction.locale)

    db = interaction.client.db
    assert db is not None  # setup_hook always finishes before commands go live

    if fact is not None:
        await _respond_with_fact_detail(
            interaction, db, guild_id=interaction.guild_id, fact_id=fact, locale=locale
        )
        return

    stripped_query = query.strip() if query else ""
    if stripped_query:
        model = interaction.client.embedding_model
        assert model is not None  # setup_hook always finishes before commands go live
        await _respond_with_search_results(
            interaction,
            db,
            model,
            guild_id=interaction.guild_id,
            query=stripped_query,
            locale=locale,
        )
        return

    facts = await get_fact_texts(db, guild_id=interaction.guild_id)

    if not facts:
        await interaction.response.send_message(t("fact_list_empty", locale), ephemeral=True)
        return

    pages = max(1, -(-len(facts) // _LIST_DISPLAY_LIMIT))
    current = min(page or 1, pages)
    start = (current - 1) * _LIST_DISPLAY_LIMIT
    shown = facts[start : start + _LIST_DISPLAY_LIMIT]
    remaining = len(facts) - start - len(shown)

    embed = discord.Embed(color=BRAND_ACCENT, title=t("fact_list_title", locale))
    for fact_id, content, _status in shown:
        embed.add_field(
            name=f"#{fact_id}",
            value=safe_inline(content, _FIELD_VALUE_DISPLAY_LIMIT),
            inline=False,
        )
    footer: list[str] = []
    if remaining > 0:
        footer.append(t("fact_list_truncated_note", locale, count=remaining))
    if pages > 1:
        footer.append(t("fact_list_page_hint", locale, page=current, pages=pages))
    if footer:
        embed.set_footer(text=" ".join(footer))

    await interaction.response.send_message(embed=embed, ephemeral=True)


async def _respond_with_search_results(
    interaction: discord.Interaction[LyvureClient],
    db: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    guild_id: int,
    query: str,
    locale: str,
) -> None:
    """Show facts containing every word of the query, then the most similar others.

    Notes
    -----
    Stufe 6h: similarity alone scores a bare keyword, an inflected form or a
    compound near its noise floor, so a moderator searching "Mentoriat" never
    saw the facts that contain it. Word containment (case- and accent-folded)
    comes first now; the similarity scores stay shown for the rest, as the
    raw debug view this always was.
    """
    texts = await get_fact_texts(db, guild_id=guild_id)
    word_hits = [
        (fact_id, content)
        for fact_id, content, _ in await asyncio.to_thread(
            matching_facts, texts, query, limit=_LIST_DISPLAY_LIMIT
        )
    ]
    results = await find_similar_facts(db, model, guild_id=guild_id, query=query)
    display_query = _truncate(query, _QUERY_DISPLAY_LIMIT)

    if not results and not word_hits:
        await interaction.response.send_message(
            t("fact_search_no_matches", locale, query=display_query), ephemeral=True
        )
        return

    embed = discord.Embed(
        color=BRAND_ACCENT, title=t("fact_search_results_header", locale, query=display_query)
    )
    listed: set[int] = set()
    for fact_id, content in word_hits[:_LIST_DISPLAY_LIMIT]:
        listed.add(fact_id)
        embed.add_field(
            name=f"#{fact_id}",
            value=safe_inline(content, _FIELD_VALUE_DISPLAY_LIMIT),
            inline=False,
        )
    for found, score in results:
        if len(listed) >= _LIST_DISPLAY_LIMIT:
            break
        if found.id in listed:
            continue
        listed.add(found.id)
        embed.add_field(
            name=f"#{found.id} ({score:.3f})",
            value=safe_inline(found.content, _FIELD_VALUE_DISPLAY_LIMIT),
            inline=False,
        )

    await interaction.response.send_message(embed=embed, ephemeral=True)


def _fact_line(fact: Fact) -> str:
    return f"#{fact.id} · {safe_inline(fact.content, _FIELD_VALUE_DISPLAY_LIMIT)}"


async def _respond_with_fact_detail(
    interaction: discord.Interaction[LyvureClient],
    db: aiosqlite.Connection,
    *,
    guild_id: int,
    fact_id: int,
    locale: str,
) -> None:
    """Show one fact: its text, source, status, history and links."""
    found = await get_fact_by_id(db, guild_id=guild_id, fact_id=fact_id)
    if found is None:
        await interaction.response.send_message(
            t("fact_detail_not_found", locale, fact_id=fact_id), ephemeral=True
        )
        return
    embed = discord.Embed(
        color=BRAND_ACCENT,
        title=t("fact_detail_title", locale, fact_id=found.id),
        description=safe_inline(found.content, _DETAIL_FACT_LIMIT),
    )
    recorded = f"<t:{int(found.created_at.timestamp())}:d>"
    if found.status is FactStatus.ACTIVE:
        status = t("fact_detail_active", locale, date=recorded)
    else:
        retired = f"<t:{int(found.superseded_at.timestamp())}:d>" if found.superseded_at else "?"
        status = t("fact_detail_superseded", locale, date=retired)
    embed.add_field(name=t("fact_detail_status_label", locale), value=status, inline=False)
    if found.message_id > 0 and found.channel_id > 0:
        link = f"https://discord.com/channels/{guild_id}/{found.channel_id}/{found.message_id}"
        embed.add_field(name=t("fact_detail_source_label", locale), value=link, inline=False)

    related_ids: list[int] = []
    if found.superseded_by_id is not None:
        related_ids.append(found.superseded_by_id)
    predecessors = (await get_predecessor_ids(db, guild_id=guild_id, fact_ids=[found.id])).get(
        found.id, []
    )[:_DETAIL_LIST_LIMIT]
    linked = (await get_linked_fact_ids(db, guild_id=guild_id, fact_ids=[found.id])).get(
        found.id, []
    )[:_DETAIL_LIST_LIMIT]
    related = await get_facts_by_ids(
        db, guild_id=guild_id, fact_ids=[*related_ids, *predecessors, *linked]
    )
    if found.superseded_by_id is not None and found.superseded_by_id in related:
        embed.add_field(
            name=t("fact_detail_replaced_by_label", locale),
            value=_fact_line(related[found.superseded_by_id]),
            inline=False,
        )
    for label, ids in (
        ("fact_detail_replaces_label", predecessors),
        ("fact_detail_links_label", linked),
    ):
        lines = [_fact_line(related[i]) for i in ids if i in related]
        if lines:
            embed.add_field(name=t(label, locale), value="\n".join(lines)[:1024], inline=False)

    view: ReactivateView | None = None
    if found.status is FactStatus.SUPERSEDED:
        view = ReactivateView(
            db=db,
            guild_id=guild_id,
            fact_id=found.id,
            locale=locale,
            invoker_id=interaction.user.id,
        )
        await interaction.response.send_message(embed=embed, view=view, ephemeral=True)
        view.message = await interaction.original_response()
        return
    await interaction.response.send_message(embed=embed, ephemeral=True)


class ReactivateView(ReviewView):
    """ "Reactivate" on a retired fact's own view: the undo of a supersession.

    Every press is re-authorised (the invoker, the same server, Manage Server
    now). The fact becomes active again with no successor; facts it had
    replaced stay retired and still point at it, so the chain stays sound.
    """

    def __init__(
        self,
        *,
        db: aiosqlite.Connection,
        guild_id: int,
        fact_id: int,
        locale: str,
        invoker_id: int,
    ) -> None:
        super().__init__(timeout=120.0)
        self._db = db
        self._guild_id = guild_id
        self._fact_id = fact_id
        self._locale = locale
        self._invoker_id = invoker_id
        self._done = False
        watch_snapshot(db, self)
        button: discord.ui.Button[ReactivateView] = discord.ui.Button(
            label=t("fact_reactivate_button", locale), style=discord.ButtonStyle.primary
        )
        button.callback = self._reactivate  # type: ignore[method-assign,assignment]
        self.add_item(button)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Let only the invoker, in the same server, still holding Manage Server, press.

        Parameters
        ----------
        interaction
            The press.

        Returns
        -------
        bool
        """
        if interaction.user.id != self._invoker_id or interaction.guild_id != self._guild_id:
            await interaction.response.send_message(
                t("pending_wrong_user_error", self._locale), ephemeral=True
            )
            return False
        permissions = getattr(interaction, "permissions", None)
        if permissions is None or not permissions.manage_guild:
            await interaction.response.send_message(
                t("fact_permission_error", self._locale), ephemeral=True
            )
            return False
        return True

    async def _reactivate(self, interaction: discord.Interaction) -> None:
        if self._done:
            if not interaction.response.is_done():
                await interaction.response.defer()
            return
        self._done = True
        self.stop()
        try:
            await reinstate_fact(self._db, guild_id=self._guild_id, fact_id=self._fact_id)
            text = t("fact_reactivated", self._locale, fact_id=self._fact_id)
        except RepositoryError:
            text = t("fact_reactivate_failed", self._locale, fact_id=self._fact_id)
        await interaction.response.edit_message(content=text, embed=None, view=None)

    async def on_timeout(self) -> None:
        """Take the button away once it no longer answers."""
        if self._done or self.message is None:
            return
        with contextlib.suppress(discord.HTTPException):
            await self.message.edit(view=None)


add_fact_context_menu.error(_handle_fact_command_error)
list_facts_command.error(_handle_fact_command_error)
list_facts_command.autocomplete("fact")(any_fact_autocomplete)


def register_fact_commands(tree: app_commands.CommandTree) -> None:
    """Register the fact-related context menu and slash command onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(add_fact_context_menu)
    tree.add_command(list_facts_command)
