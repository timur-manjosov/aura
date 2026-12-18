"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LinkButton } from "@/components/ui/Button";
import { StatusMark } from "@/components/ui/StatusMark";
import type { KnowledgeFact } from "@/lib/knowledgeShapes";
import { CATEGORY_KEYS, formatDate } from "@/lib/knowledgeText";

import styles from "./knowledge.module.css";

/** The status mark of a fact: solid while it holds, dashed once replaced. */
export function FactMark({ fact }: { fact: KnowledgeFact }) {
  const { translate } = useTranslation();
  return (
    <StatusMark
      status={fact.status === "active" ? "current" : "outdated"}
      label={translate(fact.status === "active" ? "knowledge_status_active" : "knowledge_status_superseded")}
    />
  );
}

/** "Open in Discord" for a source link the page has checked, or nothing. */
export function SourceLink({ url }: { url: string | null }) {
  const { translate } = useTranslation();
  if (url === null) {
    return <span>{translate("knowledge_no_source")}</span>;
  }
  return (
    <LinkButton size="small" variant="ghost" href={url} external>
      {translate("knowledge_open_in_discord")}
    </LinkButton>
  );
}

/**
 * A fact's sentence and what is known about it: its number, its kind, when
 * it was recorded and replaced, and where it came from. The sentence is a
 * text node -- never markup -- with its own reading direction.
 */
export function FactText({
  fact,
  showSource = true,
  clamped = false,
}: {
  fact: KnowledgeFact;
  showSource?: boolean;
  /** Cut a long sentence after a few lines, as the list does. */
  clamped?: boolean;
}) {
  const { locale, translate } = useTranslation();
  return (
    <>
      <p className={clamped ? `${styles.text} ${styles.clamped}` : styles.text} dir="auto">
        {fact.content}
      </p>
      <p className={styles.meta}>
        <span>{translate("knowledge_fact_number", { id: fact.id })}</span>
        {fact.category !== null && <span>{translate(CATEGORY_KEYS[fact.category])}</span>}
        <span>{translate("knowledge_recorded_on", { date: formatDate(fact.created_at, locale) })}</span>
        {fact.superseded_at !== null && (
          <span>{translate("knowledge_superseded_on", { date: formatDate(fact.superseded_at, locale) })}</span>
        )}
      </p>
      {showSource && (
        <div className={styles.sourceRow}>
          <SourceLink url={fact.source_url} />
        </div>
      )}
    </>
  );
}
