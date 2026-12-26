"use client";

import Link from "next/link";
import { useCallback } from "react";

import { Diagram } from "@/components/brand/Diagram";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { guildSectionHref, SectionGlyph, type GuildSection } from "@/components/knowledge/GuildNav";
import { KnowledgeError } from "@/components/knowledge/KnowledgeError";
import { KnowledgeFrame } from "@/components/knowledge/KnowledgeFrame";
import { useSignedInRead } from "@/components/knowledge/useSignedInRead";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { Icon } from "@/components/ui/Icon";
import { Notice } from "@/components/ui/Notice";
import { Skeleton } from "@/components/ui/Skeleton";
import { fetchSetupView, type ApiResult } from "@/lib/api";
import { fetchCandidatePage, fetchDataOverview } from "@/lib/knowledgeApi";
import { formatCount, formatDate } from "@/lib/knowledgeText";
import { PLAN_NAME_KEYS } from "@/lib/planText";
import { setupErrorKey } from "@/lib/setupErrors";

import styles from "./ServerOverview.module.css";

// Failure of one read must not turn a different panel into a zero or an empty inbox.
async function read<T>(request: Promise<ApiResult<T>>): Promise<ApiResult<T>> {
  return request.catch(() => ({ kind: "error", code: "error_generic" }));
}

async function loadOverview(guildId: string) {
  const [data, review, setup] = await Promise.all([
    read(fetchDataOverview(guildId)),
    read(fetchCandidatePage(guildId, null)),
    read(fetchSetupView(guildId)),
  ]);
  for (const result of [data, review, setup]) {
    if (result.kind === "error" && result.code === "not_authenticated") return result;
  }
  return { kind: "ok", value: { data, review, setup } } as const;
}

export function ServerOverview({ guildId }: { guildId: string }) {
  const { translate, locale } = useTranslation();
  const load = useCallback(() => loadOverview(guildId), [guildId]);
  const { state, user, reload, setState } = useSignedInRead(load);
  const page = state.status === "ready" ? state.value : null;
  const data = page?.data.kind === "ok" ? page.data.value : null;
  const review = page?.review.kind === "ok" ? page.review.value : null;
  const setup = page?.setup.kind === "ok" ? page.setup.value : null;
  const guild = setup?.guild ?? data?.guild ?? review?.guild;
  const href = (section: GuildSection) => guildSectionHref(guildId, section);
  const ready = setup?.health && Object.keys(setup.health.issues).length === 0;
  const metrics = [
    ["knowledge", "overview_facts", data && formatCount(data.counts.facts_active, locale)],
    ["review", "data_count_candidates_open", data && formatCount(data.counts.candidates_open, locale)],
    ["plan", "nav_section_plan", setup && translate(setup.plan.trial ? "setup_trial_badge" : PLAN_NAME_KEYS[setup.plan.tier])],
  ] as const;

  return (
    <KnowledgeFrame guildId={guildId} guildName={guild?.name} section="overview"
      heading={translate("nav_section_overview")} user={user} onSignedOut={() => setState({ status: "signed-out" })}>
      {state.status === "signed-out" && <SignedOutNotice />}
      {state.status === "loading" && <Skeleton label={translate("loading")} rows={2} shape="panel" />}
      {state.status === "error" && <KnowledgeError code={state.code} onRetry={reload} />}
      {page && (
        <>
          <div className={styles.stats}>
            {metrics.map(([section, key, value]) => (
              <Link key={section} href={href(section)}>
                <span><SectionGlyph section={section} />{translate(key)}</span>
                <strong>{value ?? "—"}</strong>
                <Icon name="up" size={16} />
              </Link>
            ))}
          </div>
          {page.data.kind === "error" && <KnowledgeError code={page.data.code} onRetry={reload} />}
          <div className={styles.overview}>
            <section className={styles.panel}>
              <div className={styles.heading}>
                <h2>{translate("overview_inbox")}</h2>
                {review && <Badge>{translate("review_open_count", { count: formatCount(review.pending_count, locale) })}</Badge>}
              </div>
              {page.review.kind === "error" && <KnowledgeError code={page.review.code} onRetry={reload} />}
              {review?.pending_count === 0 && (
                <EmptyState title={translate("review_empty_title")} body={translate("review_empty_body")} />
              )}
              {review && review.pending_count > 0 && (
                <>
                  {review.candidates.slice(0, 3).map((candidate) => (
                    <div className={styles.item} key={candidate.id}>
                      <small>{translate("review_candidate_heading", { id: candidate.id })} · {formatDate(candidate.created_at, locale)}</small>
                      <p dir="auto">{candidate.content}</p>
                    </div>
                  ))}
                  <Link href={href("review")}>{translate("review_title")}<Icon name="right" /></Link>
                </>
              )}
            </section>
            <aside className={`island ${styles.panel}`}>
              <Diagram count={10} />
              <p className="eyebrow">{translate("overview_health")}</p>
              {page.setup.kind === "error" && (
                <Notice tone="warning">
                  {translate(setupErrorKey(page.setup.code))}
                  <Button size="small" onClick={reload}>{translate("retry_button")}</Button>
                </Notice>
              )}
              {setup && (setup.health ? (
                <>
                  <h2>{translate(ready ? "health_ready" : "health_fix")}</h2>
                  <p>{translate(ready ? "health_try" : "setup_page_lead")}</p>
                </>
              ) : <p>{translate("setup_features_unknown")}</p>)}
              <Link href={href("setup")}>{translate("nav_section_setup")}<Icon name="right" /></Link>
            </aside>
          </div>
        </>
      )}
    </KnowledgeFrame>
  );
}
