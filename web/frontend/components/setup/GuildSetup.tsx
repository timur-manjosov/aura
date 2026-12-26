"use client";

/**
 * Review and apply four features and the server language together.
 *
 * What the page holds is a draft: the admin's choices, kept in React state
 * only -- never in browser storage or the address -- and gone
 * with the tab. The review list is computed from the setup the page read
 * and the draft, in the order and with the words of the bot's /lyvure-setup
 * summary (lib/setupChanges, lib/setupText). The bot decides: it recomputes
 * the changes from its own current state, checks permissions and every
 * channel again, and its per-change answer is what the result shows.
 *
 * When the setup changed since the page read it, the bot writes nothing and
 * says so; the page then reads the setup again and makes the admin's own
 * edits again on top of it (lib/setupChanges.withChanges), so the next
 * review shows both what someone else changed and what the admin wants.
 */

import { useDraftGuard } from "./useDraftGuard";
import { useCallback, useEffect, useId, useMemo, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { KnowledgeFrame } from "@/components/knowledge/KnowledgeFrame";
import { Badge } from "@/components/ui/Badge";
import { Button, LinkButton } from "@/components/ui/Button";
import { Skeleton } from "@/components/ui/Skeleton";
import { Notice } from "@/components/ui/Notice";
import {
  applySetup,
  fetchCurrentUser,
  fetchSetupView,
  type ApplyResult,
  type CurrentUser,
  type SetupChannel,
  type SetupFeature,
  type SetupState,
  type SetupView,
} from "@/lib/api";
import {
  FEATURE_OF_KIND,
  computeChanges,
  previewChanges,
  reviewedChanges,
  setupRefusal,
  withChanges,
  type SetupChange,
} from "@/lib/setupChanges";
import { SUPPORTED_LOCALES } from "@/lib/i18n";
import { t } from "@/lib/locales";
import { PLAN_NAME_KEYS } from "@/lib/planText";
import { setupErrorKey } from "@/lib/setupErrors";
import { changeLine, intervalLabel, problemReason } from "@/lib/setupText";
import { inviteUrl } from "@/lib/site";

import { ChannelChecklist } from "./ChannelChecklist";
import { ChannelSelect } from "./ChannelSelect";
import { DigestPreview } from "./DigestPreview";
import { ServerHealth } from "./ServerHealth";
import { SetupNow } from "./SetupNow";
import { SetupSection, type SectionStatus } from "./SetupSection";
import { SignedOutNotice } from "./SetupShell";
import styles from "./setup.module.css";

/**
 * The admin's choices. Digest and welcome each keep their switch apart from
 * their channel, so switching one off and on again keeps the channel picked.
 */
type Draft = {
  locale: SetupState["locale"];
  extraction: string[];
  proactive: string[];
  digestOn: boolean;
  digestChannel: string | null;
  digestInterval: number;
  onboardingOn: boolean;
  onboardingChannel: string | null;
};

type LoadState =
  | { status: "loading" }
  | { status: "signed-out" }
  | { status: "error"; code: string }
  | { status: "ready"; view: SetupView };

type Message = { key: string; tone: "info" | "success" | "warning" | "danger" };

/** The result of the last apply, with the channel names it was made with. */
type ShownResult = {
  result: ApplyResult;
  channels: ReadonlyMap<string, SetupChannel>;
  language?: SetupState["locale"];
};

function draftOf(state: SetupState): Draft {
  return {
    locale: state.locale,
    extraction: [...state.extraction_channel_ids],
    proactive: [...state.proactive_channel_ids],
    digestOn: state.digest_channel_id !== null,
    digestChannel: state.digest_channel_id,
    digestInterval: state.digest_interval_seconds,
    onboardingOn: state.onboarding_channel_id !== null,
    onboardingChannel: state.onboarding_channel_id,
  };
}

/** The setup a draft asks for; a switched-on feature without a channel stays as it is. */
function desiredOf(draft: Draft, current: SetupState): SetupState {
  const digestOn = draft.digestOn && draft.digestChannel !== null;
  return {
    locale: draft.locale,
    extraction_channel_ids: draft.extraction,
    proactive_channel_ids: draft.proactive,
    digest_channel_id: draft.digestOn ? (draft.digestChannel ?? current.digest_channel_id) : null,
    digest_interval_seconds: digestOn ? draft.digestInterval : current.digest_interval_seconds,
    onboarding_channel_id: draft.onboardingOn ? (draft.onboardingChannel ?? current.onboarding_channel_id) : null,
  };
}

function isOn(state: SetupState, feature: SetupFeature): boolean {
  switch (feature) {
    case "extraction":
      return state.extraction_channel_ids.length > 0;
    case "proactive":
      return state.proactive_channel_ids.length > 0;
    case "digest":
      return state.digest_channel_id !== null;
    case "onboarding":
      return state.onboarding_channel_id !== null;
  }
}

const STATUS_LABEL_KEYS: Readonly<Record<SectionStatus, string>> = {
  on: "setup_status_on",
  off: "setup_status_off",
  changed: "setup_status_changed",
};

const RESULT_LABEL_KEYS = {
  applied: "setup_result_applied",
  skipped: "setup_result_skipped",
  failed: "setup_result_failed",
} as const;

const OUTCOME_KEYS: Readonly<Record<ApplyResult["outcome"], string>> = {
  complete: "setup_result_complete",
  partial: "setup_result_partial",
  nothing_to_do: "setup_result_nothing",
};

async function loadSetup(guildId: string): Promise<{ user: CurrentUser | null; state: LoadState }> {
  const me = await fetchCurrentUser();
  if (me.kind === "error") {
    return {
      user: null,
      state: me.code === "not_authenticated" ? { status: "signed-out" } : { status: "error", code: me.code },
    };
  }
  const view = await fetchSetupView(guildId);
  if (view.kind === "error") {
    return {
      user: me.value,
      state: view.code === "not_authenticated" ? { status: "signed-out" } : { status: "error", code: view.code },
    };
  }
  return { user: me.value, state: { status: "ready", view: view.value } };
}

export function GuildSetup({ guildId }: { guildId: string }) {
  const { translate } = useTranslation();
  const idPrefix = useId();
  const [user, setUser] = useState<CurrentUser | null>(null);
  const [load, setLoad] = useState<LoadState>({ status: "loading" });
  const [draft, setDraft] = useState<Draft | null>(null);
  const [applying, setApplying] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);
  const [shown, setShown] = useState<ShownResult | null>(null);

  /** Read the setup; with `keep`, make those edits again on top of what was read. */
  const read = useCallback(
    async (keep: readonly SetupChange[] = [], language?: SetupState["locale"]) => {
      let next: { user: CurrentUser | null; state: LoadState };
      try {
        next = await loadSetup(guildId);
      } catch {
        next = { user: null, state: { status: "error", code: "error_generic" } };
      }
      setUser(next.user);
      setLoad(next.state);
      if (next.state.status === "ready") {
        setDraft(draftOf(withChanges(next.state.view.state, keep, language)));
      }
      return next.state.status === "ready";
    },
    [guildId],
  );

  useEffect(() => {
    void read();
  }, [read]);

  useEffect(() => {
    // The result can be a full screen below the action, especially with a long list.
    const target = shown ? "result" : message ? "review" : null;
    if (target === null) return;
    const heading = document.getElementById(`${idPrefix}-${target}`);
    heading?.focus({ preventScroll: true });
    heading?.scrollIntoView({ block: "nearest" });
  }, [idPrefix, shown, message]);

  const view = load.status === "ready" ? load.view : null;
  const channelsById = useMemo(
    () => new Map((view?.channels ?? []).map((channel) => [channel.id, channel])),
    [view],
  );
  const desired = useMemo(
    () => (view !== null && draft !== null ? desiredOf(draft, view.state) : null),
    [draft, view],
  );
  const changes = useMemo(
    () => (view !== null && desired !== null ? computeChanges(view.state, desired) : []),
    [view, desired],
  );
  const languageChanged = desired !== null && desired.locale !== view?.state.locale;
  const changeCount = changes.length + Number(languageChanged);
  const missingChannel = draft !== null && (
    (draft.digestOn && draft.digestChannel === null) ||
    (draft.onboardingOn && draft.onboardingChannel === null)
  );
  useDraftGuard(changeCount > 0 || missingChannel, translate("setup_confirm_leave"));
  const refresh = async () => {
    if (applying || missingChannel) return;
    setApplying(true);
    setShown(null);
    setMessage(null);
    try {
      await read(changes, languageChanged ? desired?.locale : undefined);
    } finally {
      setApplying(false);
    }
  };
  const previewed = useMemo(() => previewChanges(changes, view?.channels ?? []), [changes, view]);
  const changedFeatures = new Set(changes.map((change) => FEATURE_OF_KIND[change.kind]));
  const review = useMemo(
    () => view && desired ? reviewedChanges(view.state, previewed, desired.locale) : null,
    [view, previewed, desired],
  );
  const refusal = view && review ? setupRefusal(view.state, review.accepted, view.plan) : null;
  const canApply = !applying && !missingChannel && refusal === null && review !== null &&
    (review.accepted.length > 0 || languageChanged);

  const statusOf = (feature: SetupFeature): SectionStatus =>
    changedFeatures.has(feature) ? "changed" : view !== null && isOn(view.state, feature) ? "on" : "off";

  const apply = async () => {
    if (!canApply || view === null || desired === null || review === null) {
      return;
    }
    setApplying(true);
    setMessage(null);
    setShown(null);
    const answer = await applySetup(guildId, view.revision, review.desired).catch(
      () => ({ kind: "error", code: "setup_unavailable" }) as const,
    );
    if (answer.kind === "ok") {
      const result: ApplyResult = review.skipped.length === 0 ? answer.value : {
        ...answer.value,
        outcome: "partial",
        results: [...answer.value.results, ...review.skipped],
      };
      setShown({ result, channels: channelsById, language: languageChanged ? desired.locale : undefined });
      setLoad({ status: "ready", view: { ...view, revision: result.revision, state: result.state, health: result.health } });
      setDraft(draftOf(result.state));
    } else if (answer.code === "setup_stale") {
      const reread = await read(changes, languageChanged ? desired.locale : undefined);
      setMessage(reread ? { key: "setup_stale_notice", tone: "warning" } : null);
    } else if (answer.code === "not_authenticated") {
      setLoad({ status: "signed-out" });
    } else {
      setMessage({ key: setupErrorKey(answer.code), tone: "danger" });
    }
    setApplying(false);
  };

  const update = (patch: Partial<Draft>) => setDraft((previous) => (previous === null ? previous : { ...previous, ...patch }));
  const statusLabel = (feature: SetupFeature) => translate(STATUS_LABEL_KEYS[statusOf(feature)]);
  const invite = inviteUrl();

  const intervals =
    view === null
      ? []
      : view.digest_intervals.includes(draft?.digestInterval ?? view.state.digest_interval_seconds)
        ? view.digest_intervals
        : [...view.digest_intervals, draft?.digestInterval ?? view.state.digest_interval_seconds];

  return (
    <KnowledgeFrame
      guildId={guildId}
      section="setup"
      guildName={view?.guild.name}
      heading={translate("nav_section_setup")}
      lead={translate("setup_page_lead")}
      badge={
        view === null ? undefined : (
          <Badge tone={view.plan.tier === "free" ? "neutral" : "accent"}>
            {translate(view.plan.trial ? "setup_trial_badge" : PLAN_NAME_KEYS[view.plan.tier])}
          </Badge>
        )
      }
      user={load.status === "signed-out" ? null : user}
      onSignedOut={() => setLoad({ status: "signed-out" })}
    >

      {load.status === "loading" && <Skeleton label={translate("loading")} rows={4} shape="panel" />}
      {load.status === "signed-out" && <SignedOutNotice />}
      {load.status === "error" && (
        <Notice tone={load.code === "setup_disabled" || load.code === "lyvure_not_in_guild" ? "info" : "danger"} live>
          <span>{translate(setupErrorKey(load.code))}</span>
          {load.code === "lyvure_not_in_guild" && invite !== null ? (
            <LinkButton size="small" variant="secondary" href={invite} external>
              {translate("setup_invite_button")}
            </LinkButton>
          ) : load.code === "guild_not_manageable" || load.code === "setup_disabled" || load.code === "lyvure_not_in_guild" ? null : (
            <Button size="small" onClick={() => void read()}>
              {translate("retry_button")}
            </Button>
          )}
        </Notice>
      )}

      {view !== null && draft !== null && (
        <div className={styles.setupLayout}>
          <div className={styles.setupMain}>
          <ServerHealth
            id={`${idPrefix}-health`}
            health={view.health}
            channels={channelsById}
            busy={applying || missingChannel}
            refresh={() => void refresh()}
            translate={translate}
          />
          <SetupNow state={view.state} channelsById={channelsById} translate={translate} />
          <div className={styles.section}>
            <label htmlFor={`${idPrefix}-language`}>{translate("setup_language")}</label>
            <select
              className={styles.select}
              id={`${idPrefix}-language`}
              value={draft.locale ?? ""}
              disabled={applying}
              onChange={(event) => {
                const code = event.target.value;
                update({ locale: SUPPORTED_LOCALES.find((language) => language === code) ?? null });
              }}
            >
              <option value="">{translate("setup_language_auto")}</option>
              {SUPPORTED_LOCALES.map((code) => (
                <option key={code} value={code} lang={code}>{t("setup_language_name", code)}</option>
              ))}
            </select>
          </div>
          <SetupSection
            id={`${idPrefix}-extraction`}
            title={translate("setup_section_extraction_title")}
            body={translate("setup_section_extraction_body")}
            status={statusOf("extraction")}
            statusLabel={statusLabel("extraction")}
          >
            {view.plan.capture_channel_limit !== null && (
              <p className={styles.muted}>
                {translate("setup_capture_limit", { count: view.plan.capture_channel_limit })}
              </p>
            )}
            {view.capture_notice && <p className={styles.muted}>{translate("setup_learn_notice")}</p>}
            <ChannelChecklist
              feature="extraction"
              channels={view.channels}
              selected={draft.extraction}
              onChange={(extraction) => update({ extraction })}
              label={translate("setup_section_extraction_title")}
              disabled={applying}
              translate={translate}
            />
          </SetupSection>

          <SetupSection
            id={`${idPrefix}-digest`}
            title={translate("setup_section_digest_title")}
            body={translate("setup_section_digest_body")}
            status={statusOf("digest")}
            statusLabel={statusLabel("digest")}
          >
            <label className={styles.choice}>
              <input
                type="checkbox"
                checked={draft.digestOn}
                disabled={applying}
                onChange={(event) => update({ digestOn: event.target.checked })}
              />
              <span>{translate("setup_digest_toggle")}</span>
            </label>
            {draft.digestOn && draft.digestChannel === null && (
              <span className={styles.problem} role="status">{translate("setup_need_channel")}</span>
            )}
            {draft.digestOn && (
              <div className={styles.fields}>
                <div className={styles.field}>
                  <label htmlFor={`${idPrefix}-digest-channel`}>{translate("setup_channel_label")}</label>
                  <ChannelSelect
                    id={`${idPrefix}-digest-channel`}
                    feature="digest"
                    channels={view.channels}
                    value={draft.digestChannel}
                    onChange={(digestChannel) => update({ digestChannel })}
                    disabled={applying}
                    translate={translate}
                  />
                </div>
                <div className={styles.field}>
                  <label htmlFor={`${idPrefix}-digest-interval`}>{translate("setup_interval_label")}</label>
                  <select
                    id={`${idPrefix}-digest-interval`}
                    className={styles.select}
                    value={draft.digestInterval}
                    disabled={applying}
                    onChange={(event) => update({ digestInterval: Number(event.target.value) })}
                  >
                    {intervals.map((seconds) => (
                      <option key={seconds} value={seconds}>
                        {intervalLabel(seconds, translate)}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
            {draft.digestOn && changeCount === 0 && !applying && view.state.digest_channel_id !== null && (
              view.plan.allowed_features.includes("digest") ? (
                <DigestPreview key={view.revision} guildId={guildId} />
              ) : (
                <p className={styles.muted}>{translate("digest_preview_plan")}</p>
              )
            )}
          </SetupSection>

          <SetupSection
            id={`${idPrefix}-onboarding`}
            title={translate("setup_section_onboarding_title")}
            body={translate("setup_section_onboarding_body")}
            status={statusOf("onboarding")}
            statusLabel={statusLabel("onboarding")}
          >
            <label className={styles.choice}>
              <input
                type="checkbox"
                checked={draft.onboardingOn}
                disabled={applying}
                onChange={(event) => update({ onboardingOn: event.target.checked })}
              />
              <span>{translate("setup_onboarding_toggle")}</span>
            </label>
            {draft.onboardingOn && draft.onboardingChannel === null && (
              <span className={styles.problem} role="status">{translate("setup_need_channel")}</span>
            )}
            {draft.onboardingOn && (
              <div className={styles.field}>
                <label htmlFor={`${idPrefix}-onboarding-channel`}>{translate("setup_channel_label")}</label>
                <ChannelSelect
                  id={`${idPrefix}-onboarding-channel`}
                  feature="onboarding"
                  channels={view.channels}
                  value={draft.onboardingChannel}
                  onChange={(onboardingChannel) => update({ onboardingChannel })}
                  disabled={applying}
                  translate={translate}
                />
              </div>
            )}
          </SetupSection>

          <SetupSection
            id={`${idPrefix}-proactive`}
            title={translate("setup_section_proactive_title")}
            body={translate("setup_section_proactive_body")}
            status={statusOf("proactive")}
            statusLabel={statusLabel("proactive")}
          >
            <ChannelChecklist
              feature="proactive"
              channels={view.channels}
              selected={draft.proactive}
              onChange={(proactive) => update({ proactive })}
              label={translate("setup_section_proactive_title")}
              disabled={applying}
              translate={translate}
            />
          </SetupSection>
          </div>

          <div className={styles.setupAside}>
          <section className={styles.review} aria-labelledby={`${idPrefix}-review`}>
            <h2 id={`${idPrefix}-review`} tabIndex={-1} className={styles.reviewHeading}>
              {translate("setup_review_heading")}
            </h2>
            {message !== null && (
              <Notice tone={message.tone} live>
                {translate(message.key)}
              </Notice>
            )}
            {missingChannel && <Notice tone="warning">{translate("setup_need_channel")}</Notice>}
            {changeCount === 0 ? (
              <p className={styles.muted}>{translate("setup_review_nothing")}</p>
            ) : (
              <>
                <p>{translate("setup_summary_intro")}</p>
                <ul className={styles.changeList}>
                  {languageChanged && (
                    <li className={styles.changeLine}>
                      {translate("setup_language_choice", {
                        language: draft.locale === null
                          ? translate("setup_language_auto")
                          : t("setup_language_name", draft.locale),
                      })}
                    </li>
                  )}
                  {previewed
                    .filter((change) => change.problems.length === 0)
                    .map((change) => (
                      <li key={`${change.kind}-${change.channel_id}`} className={styles.changeLine}>
                        {changeLine(change, channelsById, translate)}
                      </li>
                    ))}
                </ul>
                {previewed.some((change) => change.problems.length > 0) && (
                  <>
                    <p>{translate("setup_summary_skipped_header")}</p>
                    <ul className={styles.changeList}>
                      {previewed
                        .filter((change) => change.problems.length > 0)
                        .map((change) => (
                          <li key={`${change.kind}-${change.channel_id}`} className={`${styles.changeLine} ${styles.skipped}`}>
                            {translate("setup_skipped_line", {
                              change: changeLine(change, channelsById, translate),
                              reason: problemReason(change.problems, translate) ?? "",
                            })}
                          </li>
                        ))}
                    </ul>
                  </>
                )}
                {refusal === "feature" && <Notice tone="warning">{translate("setup_review_pro_note")}</Notice>}
                {refusal === "capture_limit" && (
                  <Notice tone="warning">
                    {translate("setup_capture_limit", { count: view.plan.capture_channel_limit ?? 0 })}
                  </Notice>
                )}
              </>
            )}
            <div className={styles.actions}>
              <Button
                busy={applying}
                disabled={!canApply}
                onClick={() => void apply()}
              >
                {translate(applying ? "setup_applying" : "setup_apply_button")}
              </Button>
              <Button
                variant="secondary"
                disabled={applying || (changeCount === 0 && !missingChannel)}
                onClick={() => {
                  setDraft(draftOf(view.state));
                  setMessage(null);
                }}
              >
                {translate("setup_discard_button")}
              </Button>
            </div>
            {changeCount > 0 && (
              <p className={styles.muted}>{translate("setup_unsaved", { count: changeCount })}</p>
            )}
          </section>

          {shown !== null && (
            <section className={styles.review} aria-labelledby={`${idPrefix}-result`}>
              <h2 id={`${idPrefix}-result`} className={styles.reviewHeading} tabIndex={-1}>{translate("setup_result_heading")}</h2>
              <Notice tone={shown.result.outcome === "partial" ? "warning" : "success"} live>
                {translate(OUTCOME_KEYS[shown.result.outcome])}
              </Notice>
              {(shown.language !== undefined || shown.result.results.length > 0) && (
                <ul className={styles.changeList}>
                  {shown.language !== undefined && (
                    <li className={styles.changeLine}>
                      <span className={`${styles.statusLabel} ${shown.result.state.locale === shown.language ? styles.applied : styles.failed}`}>
                        {translate(shown.result.state.locale === shown.language ? "setup_result_applied" : "setup_result_failed")}
                      </span>
                      <span>
                        {translate("setup_language_choice", {
                          language: shown.language === null ? translate("setup_language_auto") : t("setup_language_name", shown.language),
                        })}
                      </span>
                    </li>
                  )}
                  {shown.result.results.map((entry) => {
                    const line = changeLine(entry, shown.channels, translate);
                    const reason =
                      entry.status === "failed"
                        ? translate("setup_failed_reason")
                        : entry.status === "skipped"
                          ? problemReason(entry.problems, translate)
                          : null;
                    return (
                      <li key={`${entry.kind}-${entry.channel_id}`} className={styles.changeLine}>
                        <span className={`${styles.statusLabel} ${styles[entry.status]}`}>
                          {translate(RESULT_LABEL_KEYS[entry.status])}
                        </span>
                        <span>{reason === null ? line : translate("setup_skipped_line", { change: line, reason })}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          )}
          </div>

          {changeCount > 0 && (
            // Below the two-column width the review sits after all four
            // settings; this bar keeps the unsaved count in view and leads
            // there. Hidden from the wide layout, where the review is beside
            // the settings.
            <div className={styles.setupBar}>
              <span className={styles.setupBarCount}>
                <span className={styles.setupBarMark} aria-hidden="true" />
                {translate("setup_unsaved", { count: changeCount })}
              </span>
              <Button
                size="small"
                onClick={() => {
                  const heading = document.getElementById(`${idPrefix}-review`);
                  heading?.scrollIntoView({ block: "start" });
                  heading?.focus({ preventScroll: true });
                }}
              >
                {translate("setup_review_jump")}
              </Button>
            </div>
          )}
        </div>
      )}
    </KnowledgeFrame>
  );
}
