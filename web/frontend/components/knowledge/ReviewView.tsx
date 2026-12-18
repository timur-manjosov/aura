"use client";

/**
 * The review inbox: one open candidate at a time, confirmed or discarded.
 *
 * The same decision as /aura-pending in Discord, made by the bot with the
 * same functions; the page only asks. Confirming makes the candidate a new
 * fact and changes no existing one. A candidate that contradicts a fact is
 * framed in red with its own mark, and is confirmed only after a second,
 * explicit step -- the bot refuses it otherwise.
 *
 * Nothing is kept in the browser: the queue lives in React state, and a
 * decision is sent exactly once. When another moderator decided the same
 * candidate first, the page says so and reads the list again.
 *
 * Keyboard: while focus is inside the candidate, C confirms (a contradiction
 * still goes to its second step), D discards, S skips and Escape leaves the
 * second step -- the same actions as the buttons, never a different path. A
 * held key does not repeat, and a key with a modifier or inside a text field
 * is left to the browser. After a decision focus moves to the next
 * candidate's heading, so a reader can go on without the mouse. Skipping
 * only moves a candidate to the back of this page's queue; it sends nothing.
 */

import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { KeyboardEvent } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { Skeleton } from "@/components/ui/Skeleton";
import { Notice } from "@/components/ui/Notice";
import { StatusMark } from "@/components/ui/StatusMark";
import type { ApiResult } from "@/lib/api";
import { confirmCandidate, discardCandidate, fetchCandidatePage } from "@/lib/knowledgeApi";
import { knowledgeErrorKey } from "@/lib/knowledgeErrors";
import type { Candidate, Decision } from "@/lib/knowledgeShapes";
import { CATEGORY_KEYS, RELATIONSHIP_HINT_KEYS, RELATIONSHIP_KEYS, formatCount, formatDate } from "@/lib/knowledgeText";
import { reviewOrder, skipCandidate } from "@/lib/reviewQueue";

import { FactMark, FactText, SourceLink } from "./FactText";
import { KnowledgeError } from "./KnowledgeError";
import { KnowledgeFrame } from "./KnowledgeFrame";
import { useSignedInRead } from "./useSignedInRead";
import styles from "./knowledge.module.css";

type Message = { key: string; tone: "info" | "success" | "warning" | "danger"; params?: Record<string, string | number> };

/** The keys of the candidate's actions, matched case-insensitively. */
const REVIEW_KEYS = { confirm: "c", discard: "d", skip: "s" } as const;

/** Whether a key press belongs to the page's shortcuts rather than to the browser or a text field. */
function isShortcut(event: KeyboardEvent<HTMLElement>): boolean {
  if (event.altKey || event.ctrlKey || event.metaKey || event.repeat || event.nativeEvent.isComposing) {
    return false;
  }
  const target = event.target as HTMLElement;
  return !(target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

export function ReviewView({ guildId }: { guildId: string }) {
  const { locale, translate } = useTranslation();
  const idPrefix = useId();
  const load = useCallback(() => fetchCandidatePage(guildId, null), [guildId]);
  const { user, state, setState, reload } = useSignedInRead(load);
  const [decided, setDecided] = useState<ReadonlySet<number>>(new Set());
  const [pendingCount, setPendingCount] = useState<number | null>(null);
  const [deciding, setDeciding] = useState(false);
  const [confirmStep, setConfirmStep] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);
  const [resolvedElsewhere, setResolvedElsewhere] = useState(false);
  const [reviewOff, setReviewOff] = useState(false);
  const [guildName, setGuildName] = useState<string | null>(null);
  const [skipped, setSkipped] = useState<readonly number[]>([]);
  const [decidedHere, setDecidedHere] = useState(0);
  // A second click in the same tick sees `deciding` still false; this does not.
  const inFlight = useRef(false);
  // Set by a decision or a skip: the next candidate's heading then takes focus,
  // because the panel the focused button was in is replaced.
  const focusNext = useRef(false);
  const headingRef = useRef<HTMLHeadingElement>(null);

  const page = state.status === "ready" ? state.value : null;
  if (page !== null && page.guild.name !== guildName) {
    setGuildName(page.guild.name);
  }
  const queue = page === null ? [] : reviewOrder(page.candidates.filter((candidate) => !decided.has(candidate.id)), skipped);
  const candidate: Candidate | null = queue[0] ?? null;
  const count = pendingCount ?? page?.pending_count ?? 0;
  const candidateId = candidate?.id ?? null;

  useEffect(() => {
    if (focusNext.current && candidateId !== null) {
      focusNext.current = false;
      headingRef.current?.focus();
    }
  }, [candidateId]);

  const readAgain = async () => {
    setDecided(new Set());
    setSkipped([]);
    setPendingCount(null);
    setConfirmStep(false);
    setResolvedElsewhere(false);
    await reload();
  };

  const skip = () => {
    if (candidate === null || inFlight.current || queue.length < 2) {
      return;
    }
    setConfirmStep(false);
    setMessage(null);
    focusNext.current = true;
    setSkipped((previous) => skipCandidate(previous, candidate.id));
  };

  const decide = async (action: "confirm" | "discard") => {
    if (candidate === null || inFlight.current) {
      return;
    }
    inFlight.current = true;
    setDeciding(true);
    setMessage(null);
    let result: ApiResult<Decision>;
    try {
      result =
        action === "confirm"
          ? await confirmCandidate(guildId, candidate.id, candidate.relationship?.kind === "contradiction" && confirmStep)
          : await discardCandidate(guildId, candidate.id);
    } catch {
      result = { kind: "error", code: "error_generic" };
    }
    inFlight.current = false;
    setDeciding(false);
    setConfirmStep(false);
    if (result.kind === "ok") {
      const nextDecided = new Set(decided).add(candidate.id);
      setDecided(nextDecided);
      setDecidedHere((value) => value + 1);
      focusNext.current = true;
      setPendingCount(result.value.pending_count);
      setMessage(
        action === "confirm" && result.value.fact_id !== null
          ? { key: "review_confirmed", tone: "success", params: { id: result.value.fact_id } }
          : { key: "review_discarded", tone: "success" },
      );
      const remaining = queue.filter((item) => !nextDecided.has(item.id)).length;
      if (remaining === 0 && result.value.pending_count > 0) {
        setDecided(new Set());
        setSkipped([]);
        setPendingCount(null);
        await reload();
      }
      return;
    }
    switch (result.code) {
      case "not_authenticated":
        setState({ status: "signed-out" });
        return;
      case "candidate_resolved":
        setResolvedElsewhere(true);
        return;
      case "review_disabled":
        setReviewOff(true);
        return;
      case "contradiction_unconfirmed":
        setConfirmStep(true);
        setMessage({ key: knowledgeErrorKey(result.code), tone: "warning" });
        return;
      default:
        setMessage({ key: knowledgeErrorKey(result.code), tone: "danger" });
    }
  };

  const contradiction = candidate?.relationship?.kind === "contradiction";
  const canAct = !reviewOff && !resolvedElsewhere;

  const askConfirm = () => {
    if (contradiction) {
      setMessage(null);
      setConfirmStep(true);
    } else {
      void decide("confirm");
    }
  };

  const onCandidateKey = (event: KeyboardEvent<HTMLElement>) => {
    if (!canAct || deciding || !isShortcut(event)) {
      return;
    }
    const key = event.key.toLowerCase();
    if (confirmStep) {
      // The second step offers only "confirm" and "cancel"; so do the keys.
      if (key === "escape") {
        event.preventDefault();
        setConfirmStep(false);
      } else if (key === REVIEW_KEYS.confirm && contradiction) {
        event.preventDefault();
        void decide("confirm");
      }
      return;
    }
    if (key === REVIEW_KEYS.confirm) {
      event.preventDefault();
      askConfirm();
    } else if (key === REVIEW_KEYS.discard) {
      event.preventDefault();
      void decide("discard");
    } else if (key === REVIEW_KEYS.skip) {
      event.preventDefault();
      skip();
    }
  };

  return (
    <KnowledgeFrame
      guildId={guildId}
      section="review"
      heading={guildName === null ? translate("nav_section_review") : translate("review_page_heading", { name: guildName })}
      lead={translate("review_page_lead")}
      user={user}
      onSignedOut={() => setState({ status: "signed-out" })}
    >
      {state.status === "signed-out" && <SignedOutNotice />}
      {state.status === "loading" && <Skeleton label={translate("loading")} rows={1} shape="panel" />}
      {state.status === "error" && <KnowledgeError code={state.code} onRetry={() => void readAgain()} />}
      {page !== null && (
        <>
          <div className={styles.progress}>
            <p className={styles.count} role="status">
              {decidedHere === 0
                ? translate("review_open_count", { count: formatCount(count, locale) })
                : translate("review_progress", { done: formatCount(decidedHere, locale), open: formatCount(count, locale) })}
            </p>
            {decidedHere > 0 && (
              <div className={styles.progressTrack} aria-hidden="true">
                <div
                  className={styles.progressFill}
                  style={{ transform: `scaleX(${decidedHere / Math.max(decidedHere + count, 1)})` }}
                />
              </div>
            )}
          </div>
          {message !== null && (
            <Notice tone={message.tone} live>
              {translate(message.key, message.params)}
            </Notice>
          )}
          {reviewOff && (
            <Notice tone="info" live>
              {translate("review_error_disabled")}
            </Notice>
          )}
          {resolvedElsewhere && (
            <Notice tone="info" live>
              <span>{translate("review_error_resolved")}</span>
              <Button size="small" onClick={() => void readAgain()}>
                {translate("review_reload_button")}
              </Button>
            </Notice>
          )}
          {candidate === null ? (
            count === 0 ? (
              <EmptyState
                title={translate("review_empty_title")}
                body={translate("review_empty_body")}
                imageAlt={translate("image_alt_empty")}
                headingLevel="h2"
              />
            ) : (
              <Notice tone="info">
                <span>{translate("review_more_waiting")}</span>
                <Button size="small" onClick={() => void readAgain()}>
                  {translate("review_reload_button")}
                </Button>
              </Notice>
            )
          ) : (
            <section
              key={candidate.id}
              className={`${styles.panel} ${styles.candidate} ${styles.candidateEnter} ${contradiction ? styles.contradiction : ""}`}
              aria-labelledby={`${idPrefix}-candidate`}
              onKeyDown={onCandidateKey}
            >
              <h2 id={`${idPrefix}-candidate`} ref={headingRef} tabIndex={-1} className={styles.candidateHeading}>
                {translate("review_candidate_heading", { id: candidate.id })}
              </h2>
              {contradiction && (
                <p className={styles.conflictLabel}>
                  <span className={styles.conflictMark} aria-hidden="true" />
                  <span>{translate("review_relationship_contradiction")}</span>
                </p>
              )}
              <div className={styles.compare}>
                <div className={`${styles.compareSide} ${styles.newSide}`}>
                  <h3>{translate("review_side_candidate")}</h3>
                  <StatusMark status="open" label={translate("review_status_open")} showLabel />
                  <p className={styles.text} dir="auto">
                    {candidate.content}
                  </p>
                  <p className={styles.meta}>
                    <span>{translate(CATEGORY_KEYS[candidate.category])}</span>
                    <span>{translate("review_proposed_on", { date: formatDate(candidate.created_at, locale) })}</span>
                  </p>
                  <div className={styles.sourceRow}>
                    <SourceLink url={candidate.source_url} />
                  </div>
                </div>
                {candidate.similar_fact !== null && (
                  <div className={styles.compareSide}>
                    <h3>{translate("review_side_existing")}</h3>
                    <FactMark fact={candidate.similar_fact} />
                    <FactText fact={candidate.similar_fact} />
                  </div>
                )}
              </div>
              {candidate.relationship !== null && candidate.similar_fact !== null ? (
                <div className={styles.reasoning}>
                  {!contradiction && (
                    <p>
                      <strong>{translate(RELATIONSHIP_KEYS[candidate.relationship.kind])}</strong>
                    </p>
                  )}
                  <p>{translate(RELATIONSHIP_HINT_KEYS[candidate.relationship.kind], { id: candidate.similar_fact.id })}</p>
                  <h3>{translate("review_reasoning_heading")}</h3>
                  <p className={styles.text} dir="auto">
                    {candidate.relationship.reasoning}
                  </p>
                </div>
              ) : candidate.similar_fact !== null ? (
                <p className={styles.muted}>{translate("review_similar_hint", { id: candidate.similar_fact.id })}</p>
              ) : (
                <p className={styles.muted}>{translate("review_nothing_similar")}</p>
              )}

              {canAct && (
                <>
                  <p className={`${styles.muted} ${styles.small}`}>{translate("review_final_note")}</p>
                  {contradiction && confirmStep ? (
                    <div className={styles.confirmStep} role="group" aria-labelledby={`${idPrefix}-confirm-step`}>
                      <p id={`${idPrefix}-confirm-step`}>{translate("review_contradiction_confirm_text", { id: candidate.similar_fact?.id ?? "" })}</p>
                      <div className={styles.actions}>
                        <Button busy={deciding} disabled={deciding} onClick={() => void decide("confirm")}>
                          {translate(deciding ? "review_deciding" : "review_contradiction_confirm_button")}
                        </Button>
                        <Button variant="secondary" disabled={deciding} onClick={() => setConfirmStep(false)}>
                          {translate("review_cancel_button")}
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className={styles.actions}>
                      <Button busy={deciding} disabled={deciding} onClick={askConfirm}>
                        {translate(deciding ? "review_deciding" : "review_confirm_button")}
                      </Button>
                      <Button variant="secondary" disabled={deciding} onClick={() => void decide("discard")}>
                        {translate("review_discard_button")}
                      </Button>
                      {queue.length > 1 && (
                        <Button variant="secondary" disabled={deciding} onClick={skip}>
                          {translate("review_skip_button")}
                        </Button>
                      )}
                    </div>
                  )}
                  {!confirmStep && (
                    <p className={styles.keys}>
                      <span>{translate("review_keys_label")}</span>
                      <span>
                        <kbd>{REVIEW_KEYS.confirm.toUpperCase()}</kbd> {translate("review_confirm_button")}
                      </span>
                      <span>
                        <kbd>{REVIEW_KEYS.discard.toUpperCase()}</kbd> {translate("review_discard_button")}
                      </span>
                      {queue.length > 1 && (
                        <span>
                          <kbd>{REVIEW_KEYS.skip.toUpperCase()}</kbd> {translate("review_skip_button")}
                        </span>
                      )}
                    </p>
                  )}
                </>
              )}
            </section>
          )}
        </>
      )}
    </KnowledgeFrame>
  );
}
