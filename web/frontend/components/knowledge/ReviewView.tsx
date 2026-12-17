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
 */

import { useCallback, useId, useRef, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { LoadingLine } from "@/components/ui/LoadingLine";
import { Notice } from "@/components/ui/Notice";
import { StatusMark } from "@/components/ui/StatusMark";
import type { ApiResult } from "@/lib/api";
import { confirmCandidate, discardCandidate, fetchCandidatePage } from "@/lib/knowledgeApi";
import { knowledgeErrorKey } from "@/lib/knowledgeErrors";
import type { Candidate, Decision } from "@/lib/knowledgeShapes";
import { CATEGORY_KEYS, RELATIONSHIP_HINT_KEYS, RELATIONSHIP_KEYS, formatCount, formatDate } from "@/lib/knowledgeText";

import { FactMark, FactText, SourceLink } from "./FactText";
import { KnowledgeError } from "./KnowledgeError";
import { KnowledgeFrame } from "./KnowledgeFrame";
import { useSignedInRead } from "./useSignedInRead";
import styles from "./knowledge.module.css";

type Message = { key: string; tone: "info" | "success" | "warning" | "danger"; params?: Record<string, string | number> };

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
  // A second click in the same tick sees `deciding` still false; this does not.
  const inFlight = useRef(false);

  const page = state.status === "ready" ? state.value : null;
  if (page !== null && page.guild.name !== guildName) {
    setGuildName(page.guild.name);
  }
  const queue = page === null ? [] : page.candidates.filter((candidate) => !decided.has(candidate.id));
  const candidate: Candidate | null = queue[0] ?? null;
  const count = pendingCount ?? page?.pending_count ?? 0;

  const readAgain = async () => {
    setDecided(new Set());
    setPendingCount(null);
    setConfirmStep(false);
    setResolvedElsewhere(false);
    await reload();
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
      setPendingCount(result.value.pending_count);
      setMessage(
        action === "confirm" && result.value.fact_id !== null
          ? { key: "review_confirmed", tone: "success", params: { id: result.value.fact_id } }
          : { key: "review_discarded", tone: "success" },
      );
      const remaining = queue.filter((item) => !nextDecided.has(item.id)).length;
      if (remaining === 0 && result.value.pending_count > 0) {
        setDecided(new Set());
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
      {state.status === "loading" && <LoadingLine label={translate("loading")} />}
      {state.status === "error" && <KnowledgeError code={state.code} onRetry={() => void readAgain()} />}
      {page !== null && (
        <>
          <p className={styles.count} role="status">
            {translate("review_open_count", { count: formatCount(count, locale) })}
          </p>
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
            >
              <h2 id={`${idPrefix}-candidate`}>{translate("review_candidate_heading", { id: candidate.id })}</h2>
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
                  <div className={styles.meta}>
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

              {!reviewOff && !resolvedElsewhere && (
                <>
                  <p className={`${styles.muted} ${styles.small}`}>{translate("review_final_note")}</p>
                  {contradiction && confirmStep ? (
                    <div className={styles.confirmStep} role="group" aria-labelledby={`${idPrefix}-confirm-step`}>
                      <p id={`${idPrefix}-confirm-step`}>{translate("review_contradiction_confirm_text", { id: candidate.similar_fact?.id ?? "" })}</p>
                      <div className={styles.actions}>
                        <Button disabled={deciding} onClick={() => void decide("confirm")}>
                          {translate(deciding ? "review_deciding" : "review_contradiction_confirm_button")}
                        </Button>
                        <Button variant="secondary" disabled={deciding} onClick={() => setConfirmStep(false)}>
                          {translate("review_cancel_button")}
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className={styles.actions}>
                      <Button
                        disabled={deciding}
                        onClick={() => {
                          if (contradiction) {
                            setMessage(null);
                            setConfirmStep(true);
                          } else {
                            void decide("confirm");
                          }
                        }}
                      >
                        {translate(deciding ? "review_deciding" : "review_confirm_button")}
                      </Button>
                      <Button variant="secondary" disabled={deciding} onClick={() => void decide("discard")}>
                        {translate("review_discard_button")}
                      </Button>
                    </div>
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
