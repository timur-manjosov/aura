"""/aura-setup: the guided setup assistant, and the screens it shows.

A thin Discord layer over aura.setup_flow, which holds every decision (what is
current, what changes, which channel can take what, what applying writes).
This module turns those decisions into four screens, a summary and a result,
and turns clicks back into calls. The four expert commands (`/aura-config`,
`/aura-digest`, `/aura-onboarding`, `/aura-plan`) stay exactly as they were;
the assistant is a second way in, not a replacement.

Guarantees, each enforced here rather than trusted to Discord:

* **Every click is authorised again**: only the admin who opened the assistant,
  only in the server it was opened in, only while they still hold Manage
  Server, and only while the assistant is still open.
* **Apply runs at most once** per assistant: the flag is set synchronously
  before the first `await`, the buttons are removed in the same response, and a
  timed-out or cancelled assistant refuses every later click.
* **The admin sees what happens before it happens** -- the summary lists every
  change and every channel that will be skipped and why -- and the result says
  honestly what was and was not applied. Applying never writes more than the
  summary showed.
* **The P7a capture notice is posted exactly as `/aura-config` posts it**:
  through `post_capture_notice_once`, after the result is shown, only for
  channels whose learning switch was actually turned on, and only with
  `PRIVACY_INFO_ENABLED`.
* **Opening is bounded**: one opening per server every
  `SETUP_OPEN_COOLDOWN_SECONDS`, and at most `SETUP_LOAD_CONCURRENCY`
  openings reading the settings at once across all servers, so the read of
  every channel's switches cannot crowd out the rest of the bot.
* **No mention ever pings**: every message is an embed sent with
  `AllowedMentions.none()`, so a channel or server name cannot reach anyone.

State lives only in the view (no table, no migration) and ends with it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

import discord
from discord import app_commands

from aura.billing.plan_gate import tiers_on
from aura.commands.plan import plan_name, plan_refusal_text, pro_feature_refusal
from aura.digest.intervals import DigestInterval, describe_interval
from aura.glyphs import BRAND_ACCENT, OUTLINE, SOLID
from aura.i18n import t
from aura.plans.limits import Capability
from aura.plans.setup_rules import setup_plan_rules
from aura.privacy.notices import post_capture_notice_once
from aura.setup_discord import channel_facts
from aura.setup_flow import (
    MAX_SELECTABLE_CHANNELS,
    ApplyOutcome,
    ApplyReport,
    ChangeKind,
    ChangeStatus,
    ChannelProblem,
    CheckedChanges,
    DatabaseSetupWriter,
    SetupChange,
    SetupState,
    SetupStep,
    accept_channel_selection,
    apply_setup,
    check_changes,
    compute_changes,
    keep_current,
    load_current_setup,
    next_step,
    previous_step,
    step_is_editable,
)

if TYPE_CHECKING:
    from aura.main import AuraClient

logger = logging.getLogger(__name__)

# Inactivity, not total time: discord.py restarts the countdown on every click.
# Ten minutes is long enough to look up a channel name between two screens and
# well inside the 15 minutes an interaction token stays valid, so the expiry
# notice can always be written with the token of the last click.
WIZARD_TIMEOUT_SECONDS: Final = 600.0

# The channel kinds every expert command accepts (discord.TextChannel covers
# both): a select menu offers only these, and the server-side check refuses
# anything else a forged submit might carry.
_TEXT_CHANNEL_TYPES: Final = [discord.ChannelType.text, discord.ChannelType.news]

_NO_MENTIONS: Final = discord.AllowedMentions.none()

# Discord's ceiling for an embed description. Restated rather than imported
# from aura.theme: that module belongs to the answer format, and only the
# answering paths may import it (tests/test_answer_format_boundaries.py).
EMBED_DESCRIPTION_LIMIT: Final = 4096

# Opening the assistant reads two switches per text channel (up to 500
# channels, so up to 1,000 queries) on the one database connection every guild
# shares. One opening per server in this many seconds is plenty for real use
# (two admins opening it together wait a moment), and it keeps one server from
# queueing those reads back to back.
SETUP_OPEN_COOLDOWN_SECONDS: Final = 5.0

# How many openings may read their settings at the same time, across all
# servers. Further openings wait their turn (they are already deferred, so
# Discord shows "thinking"); the connection always has room for other work.
SETUP_LOAD_CONCURRENCY: Final = 2

# How many servers the cooldown remembers; the oldest entries go first, and an
# entry older than the cooldown is no longer needed anyway.
SETUP_OPEN_MEMORY: Final = 4096


class SetupOpenGate:
    """Decides whether the assistant may be opened in a server right now.

    Parameters
    ----------
    cooldown_seconds
        Minimum time between two openings in one server.
    capacity
        How many servers it remembers at most.
    concurrency
        How many openings may read the settings at once.
    clock
        Monotonic clock; injectable for tests.

    Notes
    -----
    In process only, like the welcome cache: a restart forgets it, which at
    worst allows one extra opening per server.
    """

    def __init__(
        self,
        *,
        cooldown_seconds: float = SETUP_OPEN_COOLDOWN_SECONDS,
        capacity: int = SETUP_OPEN_MEMORY,
        concurrency: int = SETUP_LOAD_CONCURRENCY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cooldown = cooldown_seconds
        self._capacity = capacity
        self._clock = clock
        self._last_open: OrderedDict[int, float] = OrderedDict()
        self.loading = asyncio.Semaphore(concurrency)

    def claim(self, guild_id: int) -> float | None:
        """Claim an opening for a server.

        Parameters
        ----------
        guild_id
            The server.

        Returns
        -------
        float or None
            None when the opening may go ahead (and is recorded); otherwise the
            seconds left until the next one may.

        Notes
        -----
        Synchronous, so two openings dispatched at once cannot both pass.
        """
        now = self._clock()
        last = self._last_open.get(guild_id)
        if last is not None and now - last < self._cooldown:
            return self._cooldown - (now - last)
        self._last_open[guild_id] = now
        self._last_open.move_to_end(guild_id)
        while len(self._last_open) > self._capacity:
            self._last_open.popitem(last=False)
        return None

    def __len__(self) -> int:
        """Return how many servers are remembered."""
        return len(self._last_open)


OPEN_GATE: Final = SetupOpenGate()

# A component callback, as discord.py stores it on an item.
type _Callback = Callable[[discord.Interaction[Any]], Coroutine[Any, Any, None]]

_BULLET: Final = "• "

_PROBLEM_REASON_KEYS: Final[dict[ChannelProblem, str]] = {
    ChannelProblem.NOT_FOUND: "setup_problem_not_found",
    ChannelProblem.NOT_TEXT: "setup_problem_not_text",
}
_PERMISSION_NAME_KEYS: Final[dict[ChannelProblem, str]] = {
    ChannelProblem.MISSING_VIEW_CHANNEL: "setup_permission_view_channel",
    ChannelProblem.MISSING_SEND_MESSAGES: "setup_permission_send_messages",
    ChannelProblem.MISSING_EMBED_LINKS: "setup_permission_embed_links",
}

_STEP_TITLE_KEYS: Final[dict[SetupStep, str]] = {
    SetupStep.LEARN: "setup_title_learn",
    SetupStep.DIGEST: "setup_title_digest",
    SetupStep.WELCOME: "setup_title_welcome",
    SetupStep.PROACTIVE: "setup_title_proactive",
    SetupStep.SUMMARY: "setup_title_summary",
}
_STEP_BODY_KEYS: Final[dict[SetupStep, str]] = {
    SetupStep.LEARN: "setup_body_learn",
    SetupStep.DIGEST: "setup_body_digest",
    SetupStep.WELCOME: "setup_body_welcome",
    SetupStep.PROACTIVE: "setup_body_proactive",
}


# --- words -------------------------------------------------------------------


def _mention(channel_id: int) -> str:
    return f"<#{channel_id}>"


def describe_change(change: SetupChange, locale: str) -> str:
    """Word one change for the summary and the result.

    Parameters
    ----------
    change
        The change.
    locale
        The admin's language.

    Returns
    -------
    str
        One line, naming the channel as a mention (rendered as its name, never
        a ping) and, for the digest, the cadence.
    """
    interval = (
        describe_interval(change.interval_seconds, locale)
        if change.interval_seconds is not None
        else ""
    )
    return t(
        f"setup_change_{change.kind.value}",
        locale,
        channel=_mention(change.channel_id),
        interval=interval,
    )


def describe_problems(problems: Sequence[ChannelProblem], locale: str) -> str:
    """Say why a channel cannot take a change, naming any missing permission.

    Parameters
    ----------
    problems
        From `aura.setup_flow.channel_problems`; never empty.
    locale
        The admin's language.

    Returns
    -------
    str
        A short reason, e.g. "Aura needs Send Messages, Embed Links there".
    """
    reasons = [t(_PROBLEM_REASON_KEYS[p], locale) for p in problems if p in _PROBLEM_REASON_KEYS]
    missing = [
        f"*{t(_PERMISSION_NAME_KEYS[p], locale)}*" for p in problems if p in _PERMISSION_NAME_KEYS
    ]
    if missing:
        reasons.append(
            t(
                "setup_problem_missing_permissions",
                locale,
                permissions=t("answer_list_separator", locale).join(missing),
            )
        )
    return "; ".join(reasons)


def permission_fix_line(
    problem_sets: Iterable[Sequence[ChannelProblem]], locale: str
) -> str | None:
    """Return the one line that says how to give Aura a missing permission, when one is missing.

    Parameters
    ----------
    problem_sets
        The problems of every skipped change.
    locale
        The admin's language.

    Returns
    -------
    str or None
        The fix, said once under the list (Stufe 6d: an error names its remedy);
        None when no permission is missing.
    """
    if any(p in _PERMISSION_NAME_KEYS for problems in problem_sets for p in problems):
        return t("setup_permission_fix", locale)
    return None


def fit_lines(lines: Sequence[str], locale: str, *, limit: int = EMBED_DESCRIPTION_LIMIT) -> str:
    """Join lines, dropping whole lines from the end so the text fits `limit`.

    Parameters
    ----------
    lines
        The lines, most important first.
    locale
        For the "and N more" line.
    limit
        The most characters the result may have.

    Returns
    -------
    str
        All lines when they fit; otherwise as many leading lines as fit with a
        final "… and N more" line. Never longer than `limit`, and never a line
        cut mid-word (a cut channel mention would render as raw markup).
    """
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    kept: list[str] = []
    for index, line in enumerate(lines):
        more = t("setup_more_lines", locale, count=len(lines) - index)
        if len("\n".join([*kept, line, more])) > limit:
            return "\n".join([*kept, more])[:limit]
        kept.append(line)
    return "\n".join(kept)[:limit]  # pragma: no cover - the loop always returns


def progress_line(step: SetupStep) -> str:
    """Return the assistant's progress in the brand's shapes, e.g. "■ ■ □ □".

    Parameters
    ----------
    step
        A settings screen (not SUMMARY).

    Returns
    -------
    str
        One solid square per screen reached, one outlined square per screen
        ahead. The title says "2/4" in words; the shapes only repeat it.
    """
    screens = [s for s in SetupStep if s is not SetupStep.SUMMARY]
    return " ".join(SOLID if s <= step else OUTLINE for s in screens)


def try_it_lines(applied: Sequence[SetupChange], locale: str) -> list[str]:
    """Return the result screen's "Try it now" block for what was just applied.

    Parameters
    ----------
    applied
        The changes that were applied.
    locale
        The admin's language.

    Returns
    -------
    list[str]
        A bold heading and numbered steps: when a channel was switched on for
        learning, where to write and where to confirm; always how to ask.
        Each step names an existing command; none promises a timing.
    """
    learning = [c for c in applied if c.kind is ChangeKind.EXTRACTION_ON]
    steps: list[str] = []
    if learning:
        steps.append(t("setup_try_learn", locale, channel=_mention(learning[0].channel_id)))
        steps.append(t("setup_try_pending", locale))
    steps.append(t("setup_try_ask", locale))
    return [
        f"**{t('setup_try_heading', locale)}**",
        *(f"{number}. {step}" for number, step in enumerate(steps, start=1)),
    ]


def render_step_body(
    step: SetupStep,
    *,
    locale: str,
    editable: bool,
    pro_note: str | None,
    privacy_notice: bool,
) -> str:
    """Return the explanatory text of one settings screen.

    Parameters
    ----------
    step
        A settings screen (not SUMMARY).
    locale
        The admin's language.
    editable
        False when the screen is read-only (more channels on than a menu holds).
    pro_note
        The Free-plan note, or None on a server that may use Pro.
    privacy_notice
        Whether newly chosen learning channels get the P7a notice (said on the
        learning screen, because members are told only when it is on).

    Returns
    -------
    str
        The screen's text, within the embed limit.
    """
    lines = [progress_line(step), t(_STEP_BODY_KEYS[step], locale)]
    if step is SetupStep.LEARN and privacy_notice:
        lines.append(t("setup_learn_notice", locale))
    if not editable:
        lines.append(t("setup_readonly_note", locale, limit=MAX_SELECTABLE_CHANNELS))
    if pro_note is not None:
        lines.append(pro_note)
    return fit_lines(lines, locale)


def render_summary(checked: CheckedChanges, *, locale: str, pro_note: str | None) -> str:
    """Return the summary screen: what will change, and what will be skipped and why.

    Parameters
    ----------
    checked
        The changes, split by the channel check.
    locale
        The admin's language.
    pro_note
        The Free-plan note when a listed change needs Pro and the server is on
        Free; None otherwise.

    Returns
    -------
    str
        Within the embed limit.
    """
    if not checked.accepted and not checked.rejected:
        return t("setup_summary_nothing", locale)
    lines: list[str] = []
    if checked.accepted:
        lines.append(t("setup_summary_intro", locale))
        lines += [_BULLET + describe_change(change, locale) for change in checked.accepted]
    else:
        lines.append(t("setup_summary_nothing", locale))
    if checked.rejected:
        lines.append(t("setup_summary_skipped_header", locale))
        lines += [
            _BULLET
            + t(
                "setup_skipped_line",
                locale,
                change=describe_change(rejected.change, locale),
                reason=describe_problems(rejected.problems, locale),
            )
            for rejected in checked.rejected
        ]
        fix = permission_fix_line((r.problems for r in checked.rejected), locale)
        if fix is not None:
            lines.append(fix)
    if pro_note is None:
        return fit_lines(lines, locale)
    # The plan note survives a long list: it explains why Apply will refuse.
    head = fit_lines(lines, locale, limit=EMBED_DESCRIPTION_LIMIT - len(pro_note) - 1)
    return f"{head}\n{pro_note}"


def _result_line(
    change: SetupChange, status: ChangeStatus, problems: Sequence[ChannelProblem], locale: str
) -> str:
    if status is ChangeStatus.SKIPPED:
        reason = describe_problems(problems, locale)
    else:
        reason = t("setup_failed_reason", locale)
    return _BULLET + t(
        "setup_skipped_line", locale, change=describe_change(change, locale), reason=reason
    )


def render_result(
    report: ApplyReport,
    *,
    locale: str,
    refusal: str | None,
    dashboard_url: str | None,
) -> str:
    """Return the last screen: what was applied, what was not, and what to do next.

    Parameters
    ----------
    report
        From `aura.setup_flow.apply_setup`.
    locale
        The admin's language.
    refusal
        The plan gate's refusal text, used when the outcome is REFUSED_PRO.
    dashboard_url
        The web dashboard, or None when none is configured.

    Returns
    -------
    str
        Never says "done" unless every change was applied.
    """
    if report.outcome is ApplyOutcome.REFUSED_PRO:
        return refusal or t("plan_pro_required", locale)
    lines: list[str] = []
    if report.outcome is ApplyOutcome.NOTHING_TO_DO:
        lines.append(t("setup_result_nothing", locale))
    elif report.outcome is ApplyOutcome.COMPLETE:
        lines.append(t("setup_result_complete", locale))
    else:
        lines.append(t("setup_result_partial", locale))
    applied = [r for r in report.results if r.status is ChangeStatus.APPLIED]
    missed = [r for r in report.results if r.status is not ChangeStatus.APPLIED]
    if applied and missed:
        lines.append(t("setup_result_applied_header", locale))
    lines += [_BULLET + describe_change(result.change, locale) for result in applied]
    if missed:
        lines.append(t("setup_result_not_applied_header", locale))
        lines += [_result_line(r.change, r.status, r.problems, locale) for r in missed]
        fix = permission_fix_line((r.problems for r in missed), locale)
        if fix is not None:
            lines.append(fix)
    next_steps = ["", *try_it_lines([r.change for r in applied], locale), t("setup_again", locale)]
    if dashboard_url:
        next_steps.append(t("plan_manage_link", locale, url=dashboard_url))
    # The next steps are the part an admin needs most, so they survive a long
    # list: the list is fitted into what remains after them.
    tail = "\n".join(next_steps)
    head = fit_lines(lines, locale, limit=EMBED_DESCRIPTION_LIMIT - len(tail) - 1)
    return f"{head}\n{tail}"


# --- Discord facts ----------------------------------------------------------------


def _changed_channel_ids(changes: Iterable[SetupChange]) -> set[int]:
    return {change.channel_id for change in changes}


def _embed(title: str, description: str) -> discord.Embed:
    return discord.Embed(title=title, description=description, color=BRAND_ACCENT)


async def _send_ephemeral(interaction: discord.Interaction[Any], text: str) -> None:
    """Answer an interaction privately, whether or not it was answered already."""
    if interaction.response.is_done():
        await interaction.followup.send(text, ephemeral=True, allowed_mentions=_NO_MENTIONS)
    else:
        await interaction.response.send_message(text, ephemeral=True, allowed_mentions=_NO_MENTIONS)


# --- the view ----------------------------------------------------------------------


class SetupWizardView(discord.ui.View):
    """The assistant's screens, for one admin in one server.

    Parameters
    ----------
    current
        The server's settings when the assistant was opened.
    locale
        The admin's language.
    guild_locale
        The server's language, for the public capture notice.
    invoker_id
        The admin who opened it; nobody else may click.
    guild_id
        The server it was opened in.
    pro_note
        The Free-plan note shown on every screen, or None when Pro is allowed.
    privacy_notice
        Whether `PRIVACY_INFO_ENABLED` is on.
    dashboard_url
        The web dashboard, or None.
    """

    def __init__(
        self,
        *,
        current: SetupState,
        locale: str,
        guild_locale: str,
        invoker_id: int,
        guild_id: int,
        pro_note: str | None,
        privacy_notice: bool,
        dashboard_url: str | None,
    ) -> None:
        super().__init__(timeout=WIZARD_TIMEOUT_SECONDS)
        self._current = current
        self._desired = current
        self._locale = locale
        self._guild_locale = guild_locale
        self._invoker_id = invoker_id
        self._guild_id = guild_id
        self._pro_note = pro_note
        self._privacy_notice = privacy_notice
        self._dashboard_url = dashboard_url
        self._step = SetupStep.LEARN
        self._confirmed: tuple[SetupChange, ...] = ()
        # Checked and set with no `await` in between, so two clicks dispatched
        # at once cannot both get past it.
        self._finished = False
        self._last_interaction: discord.Interaction[Any] | None = None
        self.message: discord.WebhookMessage | None = None

    # -- state seen by tests --

    @property
    def step(self) -> SetupStep:
        """Return the screen currently shown."""
        return self._step

    @property
    def desired(self) -> SetupState:
        """Return the settings the admin has chosen so far."""
        return self._desired

    @property
    def finished(self) -> bool:
        """Report whether the assistant was applied, cancelled or timed out."""
        return self._finished

    # -- rendering --

    def render(self, guild: discord.Guild | None) -> discord.Embed:
        """Build the current screen and its components.

        Parameters
        ----------
        guild
            The server, to check the channels the summary lists; None reads
            every channel as not found.

        Returns
        -------
        discord.Embed
            The screen's text; the components are set on this view.
        """
        self.clear_items()
        title = t(_STEP_TITLE_KEYS[self._step], self._locale)
        if self._step is SetupStep.SUMMARY:
            return _embed(title, self._render_summary(guild))
        editable = step_is_editable(self._current, self._step)
        if editable:
            self._add_step_selects()
        self._add_navigation()
        body = render_step_body(
            self._step,
            locale=self._locale,
            editable=editable,
            pro_note=self._pro_note,
            privacy_notice=self._privacy_notice,
        )
        return _embed(title, body)

    def _render_summary(self, guild: discord.Guild | None) -> str:
        changes = compute_changes(self._current, self._desired)
        facts = channel_facts(guild, _changed_channel_ids(changes)) if guild else {}
        checked = check_changes(changes, facts)
        self._confirmed = checked.accepted
        apply_button = self._button("setup_button_apply", discord.ButtonStyle.success, self._apply)
        apply_button.disabled = not checked.accepted
        self.add_item(apply_button)
        self.add_item(self._button("setup_button_back", discord.ButtonStyle.secondary, self._back))
        self.add_item(self._button("setup_button_cancel", discord.ButtonStyle.danger, self._cancel))
        needs_pro_note = any(change.leaves_feature_on for change in checked.accepted)
        return render_summary(
            checked, locale=self._locale, pro_note=self._pro_note if needs_pro_note else None
        )

    def _button(
        self,
        label_key: str,
        style: discord.ButtonStyle,
        callback: _Callback,
    ) -> discord.ui.Button[SetupWizardView]:
        button: discord.ui.Button[SetupWizardView] = discord.ui.Button(
            label=t(label_key, self._locale), style=style, row=2
        )
        button.callback = callback  # type: ignore[method-assign,assignment]
        return button

    def _add_navigation(self) -> None:
        back = self._button("setup_button_back", discord.ButtonStyle.secondary, self._back)
        back.disabled = self._step is SetupStep.LEARN
        self.add_item(back)
        self.add_item(self._button("setup_button_skip", discord.ButtonStyle.secondary, self._skip))
        self.add_item(self._button("setup_button_next", discord.ButtonStyle.primary, self._next))
        self.add_item(self._button("setup_button_cancel", discord.ButtonStyle.danger, self._cancel))

    def _channel_select(
        self,
        placeholder_key: str,
        selected: Iterable[int],
        *,
        max_values: int,
        callback: _Callback,
        row: int = 0,
    ) -> discord.ui.ChannelSelect[SetupWizardView]:
        select: discord.ui.ChannelSelect[SetupWizardView] = discord.ui.ChannelSelect(
            channel_types=_TEXT_CHANNEL_TYPES,
            placeholder=t(placeholder_key, self._locale),
            min_values=0,
            max_values=max_values,
            default_values=[discord.Object(id=cid) for cid in sorted(selected)][:max_values],
            row=row,
        )
        select.callback = callback  # type: ignore[method-assign,assignment]
        return select

    def _add_step_selects(self) -> None:
        desired = self._desired
        if self._step is SetupStep.LEARN:
            self.add_item(
                self._channel_select(
                    "setup_placeholder_learn",
                    desired.extraction_channel_ids,
                    max_values=MAX_SELECTABLE_CHANNELS,
                    callback=self._on_learn,
                )
            )
        elif self._step is SetupStep.PROACTIVE:
            self.add_item(
                self._channel_select(
                    "setup_placeholder_proactive",
                    desired.proactive_channel_ids,
                    max_values=MAX_SELECTABLE_CHANNELS,
                    callback=self._on_proactive,
                )
            )
        elif self._step is SetupStep.WELCOME:
            self.add_item(
                self._channel_select(
                    "setup_placeholder_welcome",
                    []
                    if desired.onboarding_channel_id is None
                    else [desired.onboarding_channel_id],
                    max_values=1,
                    callback=self._on_welcome,
                )
            )
        elif self._step is SetupStep.DIGEST:
            self.add_item(
                self._channel_select(
                    "setup_placeholder_digest_channel",
                    [] if desired.digest_channel_id is None else [desired.digest_channel_id],
                    max_values=1,
                    callback=self._on_digest_channel,
                )
            )
            self.add_item(self._interval_select())

    def _interval_select(self) -> discord.ui.Select[SetupWizardView]:
        current = self._desired.digest_interval_seconds
        options = [
            discord.SelectOption(
                label=describe_interval(int(interval), self._locale),
                value=str(int(interval)),
                default=int(interval) == current,
            )
            for interval in DigestInterval
        ]
        select: discord.ui.Select[SetupWizardView] = discord.ui.Select(
            placeholder=t(
                "setup_placeholder_digest_interval",
                self._locale,
                interval=describe_interval(current, self._locale),
            ),
            min_values=1,
            max_values=1,
            options=options,
            row=1,
        )
        select.callback = self._on_interval  # type: ignore[method-assign,assignment]
        return select

    async def _show(self, interaction: discord.Interaction[Any]) -> None:
        await interaction.response.edit_message(
            embed=self.render(interaction.guild), view=self, allowed_mentions=_NO_MENTIONS
        )

    # -- authorisation --

    async def interaction_check(self, interaction: discord.Interaction[Any]) -> bool:
        """Re-authorise every click: same admin, same server, still allowed, still open.

        Parameters
        ----------
        interaction
            The click.

        Returns
        -------
        bool
            True to run the component's callback. Every refusal is answered
            privately, so the clicker is never left with "interaction failed".
        """
        if interaction.user.id != self._invoker_id or interaction.guild_id != self._guild_id:
            await _send_ephemeral(interaction, t("setup_wrong_user", self._locale))
            return False
        permissions = getattr(interaction, "permissions", None)
        if permissions is None or not permissions.manage_guild:
            await _send_ephemeral(interaction, t("config_permission_error", self._locale))
            return False
        if self._finished:
            await _send_ephemeral(interaction, t("setup_finished_error", self._locale))
            return False
        self._last_interaction = interaction
        return True

    async def on_error(
        self,
        interaction: discord.Interaction[Any],
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        """Answer any unexpected failure in a callback with a plain, private message.

        Parameters
        ----------
        interaction
            The click that failed.
        error
            What was raised; only its type is logged.
        item
            The component.

        Returns
        -------
        None
        """
        logger.error("Setup assistant failed on a click: %s", type(error).__name__)
        with contextlib.suppress(discord.HTTPException):
            await _send_ephemeral(interaction, t("setup_error", self._locale))

    # -- selects --

    async def _apply_selection(
        self,
        interaction: discord.Interaction[Any],
        update: Callable[[frozenset[int]], SetupState],
        *,
        max_channels: int,
    ) -> None:
        values = getattr(interaction, "data", None) or {}
        raw_ids = values.get("values", []) if isinstance(values, dict) else []
        try:
            ids = [int(value) for value in raw_ids]
        except (TypeError, ValueError):
            ids = None
        selection = (
            accept_channel_selection(ids, max_channels=max_channels) if ids is not None else None
        )
        if selection is None:
            await _send_ephemeral(
                interaction, t("setup_too_many_channels", self._locale, limit=max_channels)
            )
            return
        self._desired = update(selection)
        await self._show(interaction)

    async def _on_learn(self, interaction: discord.Interaction[Any]) -> None:
        await self._apply_selection(
            interaction,
            lambda ids: replace(self._desired, extraction_channel_ids=ids),
            max_channels=MAX_SELECTABLE_CHANNELS,
        )

    async def _on_proactive(self, interaction: discord.Interaction[Any]) -> None:
        await self._apply_selection(
            interaction,
            lambda ids: replace(self._desired, proactive_channel_ids=ids),
            max_channels=MAX_SELECTABLE_CHANNELS,
        )

    async def _on_welcome(self, interaction: discord.Interaction[Any]) -> None:
        await self._apply_selection(
            interaction,
            lambda ids: replace(self._desired, onboarding_channel_id=min(ids, default=None)),
            max_channels=1,
        )

    async def _on_digest_channel(self, interaction: discord.Interaction[Any]) -> None:
        await self._apply_selection(
            interaction,
            lambda ids: replace(self._desired, digest_channel_id=min(ids, default=None)),
            max_channels=1,
        )

    async def _on_interval(self, interaction: discord.Interaction[Any]) -> None:
        data = getattr(interaction, "data", None) or {}
        raw = data.get("values", []) if isinstance(data, dict) else []
        allowed = {str(int(interval)): int(interval) for interval in DigestInterval}
        if len(raw) == 1 and raw[0] in allowed:
            self._desired = replace(self._desired, digest_interval_seconds=allowed[raw[0]])
        # A value outside the closed set (a forged submit) leaves the cadence as it was.
        await self._show(interaction)

    # -- navigation --

    async def _back(self, interaction: discord.Interaction[Any]) -> None:
        self._step = previous_step(self._step)
        await self._show(interaction)

    async def _next(self, interaction: discord.Interaction[Any]) -> None:
        self._step = next_step(self._step)
        await self._show(interaction)

    async def _skip(self, interaction: discord.Interaction[Any]) -> None:
        self._desired = keep_current(self._desired, self._current, self._step)
        self._step = next_step(self._step)
        await self._show(interaction)

    async def _cancel(self, interaction: discord.Interaction[Any]) -> None:
        self._finished = True
        self.stop()
        await interaction.response.edit_message(
            embed=_embed(
                t("setup_title_summary", self._locale), t("setup_cancelled", self._locale)
            ),
            view=None,
            allowed_mentions=_NO_MENTIONS,
        )

    # -- apply --

    async def _apply(self, interaction: discord.Interaction[Any]) -> None:
        if self._finished or self._step is not SetupStep.SUMMARY:
            await _send_ephemeral(interaction, t("setup_finished_error", self._locale))
            return
        self._finished = True
        self.stop()
        confirmed = self._confirmed
        await interaction.response.edit_message(
            embed=_embed(t("setup_title_summary", self._locale), t("setup_applying", self._locale)),
            view=None,
            allowed_mentions=_NO_MENTIONS,
        )
        client = interaction.client
        db = getattr(client, "db", None)
        guild = interaction.guild
        if db is None or guild is None:
            await interaction.edit_original_response(
                embed=_embed(t("setup_title_summary", self._locale), t("setup_error", self._locale))
            )
            return
        gate = getattr(client, "plan_gate", None)
        plan_rules = (
            await setup_plan_rules(db, gate, guild_id=self._guild_id)
            if gate is not None and tiers_on(gate)
            else None
        )
        refusal = None if plan_rules is not None else pro_feature_refusal(interaction)
        report = await apply_setup(
            confirmed,
            facts_by_channel=channel_facts(guild, _changed_channel_ids(confirmed)),
            pro_allowed=refusal is None,
            writer=DatabaseSetupWriter(db, guild_id=self._guild_id, actor_id=interaction.user.id),
            plan_rules=plan_rules,
        )
        if report.plan_refusal is not None:
            # Stufe 6a: the plan's own reason -- a feature it lacks, or its
            # capture channel limit.
            refusal = plan_refusal_text(interaction, report.plan_refusal)
        logger.info(
            "Setup applied in a server: %s (%d change(s))",
            report.outcome.value,
            len(report.results),
        )
        text = render_result(
            report, locale=self._locale, refusal=refusal, dashboard_url=self._dashboard_url
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.edit_original_response(
                embed=_embed(t("setup_title_result", self._locale), text),
                allowed_mentions=_NO_MENTIONS,
            )
        # P7a, exactly as /aura-config: after the admin's own reply, so a slow or
        # refused post never delays or fails it.
        if self._privacy_notice:
            await self._post_capture_notices(db, guild, report)

    async def _post_capture_notices(
        self, db: Any, guild: discord.Guild, report: ApplyReport
    ) -> None:
        for change in report.applied(ChangeKind.EXTRACTION_ON):
            channel = guild.get_channel(change.channel_id)
            if not isinstance(channel, discord.TextChannel):
                continue
            try:
                await post_capture_notice_once(db, channel, locale=self._guild_locale)
            except Exception as exc:
                logger.warning("Could not record a capture notice: %s", type(exc).__name__)

    # -- timeout --

    async def on_timeout(self) -> None:
        """An abandoned assistant changes nothing, and says so."""
        if self._finished:
            return
        self._finished = True
        embed = _embed(t("setup_title_summary", self._locale), t("setup_expired", self._locale))
        with contextlib.suppress(discord.HTTPException):
            if self._last_interaction is not None:
                await self._last_interaction.edit_original_response(embed=embed, view=None)
            elif self.message is not None:
                await self.message.edit(embed=embed, view=None)


# --- opening it ------------------------------------------------------------------------


async def open_setup_wizard(interaction: discord.Interaction[AuraClient]) -> None:
    """Open the assistant for an admin, privately, prefilled with the current settings.

    Parameters
    ----------
    interaction
        A `/aura-setup` invocation or a click on the welcome message's button.
        The caller has already established that it comes from a server and
        from someone with Manage Server.

    Returns
    -------
    None

    Raises
    ------
    Exception
        A failure to read the settings propagates to the caller's error
        handler, which answers privately.
    """
    assert interaction.guild_id is not None  # both callers check
    locale = str(interaction.locale)
    wait = OPEN_GATE.claim(interaction.guild_id)
    if wait is not None:
        await _send_ephemeral(
            interaction, t("setup_busy", locale, seconds=max(1, round(wait + 0.5)))
        )
        return
    await interaction.response.defer(ephemeral=True, thinking=True)
    client = interaction.client
    db = client.db
    guild = interaction.guild
    if db is None or guild is None:
        await interaction.followup.send(t("setup_error", locale), ephemeral=True)
        return
    async with OPEN_GATE.loading:
        current = await load_current_setup(
            db,
            guild_id=interaction.guild_id,
            channel_ids=[channel.id for channel in guild.text_channels],
        )
    settings = client.settings
    view = SetupWizardView(
        current=current,
        locale=locale,
        guild_locale=str(getattr(guild, "preferred_locale", None) or locale),
        invoker_id=interaction.user.id,
        guild_id=interaction.guild_id,
        pro_note=pro_feature_refusal_note(interaction),
        privacy_notice=settings.privacy_info_enabled,
        dashboard_url=settings.billing_dashboard_url,
    )
    view.message = await interaction.followup.send(
        embed=view.render(guild),
        view=view,
        ephemeral=True,
        wait=True,
        allowed_mentions=_NO_MENTIONS,
    )


def pro_feature_refusal_note(interaction: discord.Interaction[AuraClient]) -> str | None:
    """Return the Free-plan note the screens show, or None when Pro is allowed.

    Parameters
    ----------
    interaction
        The opening interaction.

    Returns
    -------
    str or None
        A friendly note that switching on will be refused (switching off still
        works), with the dashboard link when one is configured.

    Notes
    -----
    Advice only: the binding decision is taken again at Apply
    (`pro_feature_refusal`), so a plan that changes while the assistant is open
    is honoured either way.
    """
    gate = interaction.client.plan_gate
    if gate is not None and tiers_on(gate):
        return _plan_note(interaction)
    if pro_feature_refusal(interaction) is None:
        return None
    locale = str(interaction.locale)
    lines = [t("setup_pro_note", locale)]
    dashboard_url = interaction.client.settings.billing_dashboard_url
    if dashboard_url:
        lines.append(t("plan_upgrade_link", locale, url=dashboard_url))
    return "\n".join(lines)


def _plan_note(interaction: discord.Interaction[AuraClient]) -> str | None:
    """Return the screens' note about the guild's plan while plans are on (Stufe 6a).

    Returns None when the plan includes every feature without a channel limit;
    otherwise which features stay off and how many channels capture may run in,
    with the dashboard link when one is configured.
    """
    assert interaction.guild_id is not None  # both callers check
    gate = interaction.client.plan_gate
    assert gate is not None  # checked by the caller
    limits = gate.safe_limits_for(interaction.guild_id)
    locale = str(interaction.locale)
    lines: list[str] = []
    if not (limits.includes(Capability.PROACTIVE) and limits.includes(Capability.DIGEST)):
        lines.append(t("setup_plan_note_features", locale, plan=plan_name(limits.tier, locale)))
    if limits.capture_channels is not None:
        lines.append(t("setup_plan_note_capture", locale, limit=limits.capture_channels))
    if not lines:
        return None
    dashboard_url = interaction.client.settings.billing_dashboard_url
    if dashboard_url:
        lines.append(t("plan_upgrade_link", locale, url=dashboard_url))
    return "\n".join(lines)


async def _handle_setup_command_error(
    interaction: discord.Interaction[AuraClient], error: app_commands.AppCommandError
) -> None:
    """Answer every failure privately: the permission refusal, or a plain error.

    Unlike the older expert commands, an unexpected failure is not only logged:
    the admin is told, so the command never ends in silence.
    """
    locale = str(interaction.locale)
    if isinstance(error, app_commands.MissingPermissions):
        message = t("config_permission_error", locale)
    else:
        cause = getattr(error, "original", error)
        logger.error("Unhandled error in /aura-setup: %s", type(cause).__name__)
        message = t("setup_error", locale)
    with contextlib.suppress(discord.HTTPException):
        await _send_ephemeral(interaction, message)


@app_commands.command(
    name="aura-setup",
    description="Set Aura up for this server step by step (moderators only).",
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
async def setup_command(interaction: discord.Interaction[AuraClient]) -> None:
    """Open the setup assistant.

    Parameters
    ----------
    interaction
        The command invocation.

    Returns
    -------
    None
    """
    await open_setup_wizard(interaction)


setup_command.error(_handle_setup_command_error)


def register_setup_command(tree: app_commands.CommandTree) -> None:
    """Register /aura-setup onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(setup_command)
