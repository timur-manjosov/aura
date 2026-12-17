/**
 * Words and dates for the knowledge, review and data pages.
 *
 * Every user-facing word comes from the catalogues; this module only picks
 * the key. Dates are formatted in the reader's language by the browser.
 */

import type { FactCategory, FactFilter, RelationshipKind } from "./knowledgeShapes";

export const CATEGORY_KEYS: Readonly<Record<FactCategory, string>> = {
  announcement: "knowledge_category_announcement",
  rule: "knowledge_category_rule",
  decision: "knowledge_category_decision",
  event: "knowledge_category_event",
  status_change: "knowledge_category_status_change",
  milestone: "knowledge_category_milestone",
};

export const FILTER_KEYS: Readonly<Record<FactFilter, string>> = {
  active: "knowledge_filter_active",
  superseded: "knowledge_filter_superseded",
  all: "knowledge_filter_all",
};

/** The short name of each relationship, shown as the comparison's label. */
export const RELATIONSHIP_KEYS: Readonly<Record<RelationshipKind, string>> = {
  supersession: "review_relationship_supersession",
  complementary: "review_relationship_complementary",
  contradiction: "review_relationship_contradiction",
  independent: "review_relationship_independent",
};

/** What each relationship means for the decision, in one sentence. */
export const RELATIONSHIP_HINT_KEYS: Readonly<Record<RelationshipKind, string>> = {
  supersession: "review_hint_supersession",
  complementary: "review_hint_complementary",
  contradiction: "review_hint_contradiction",
  independent: "review_hint_independent",
};

/** A recorded moment as a date in `locale`; the raw date part when the browser cannot format it. */
export function formatDate(iso: string, locale: string): string {
  const moment = new Date(iso);
  if (Number.isNaN(moment.getTime())) {
    return "";
  }
  try {
    return new Intl.DateTimeFormat(locale, { dateStyle: "medium" }).format(moment);
  } catch {
    return moment.toISOString().slice(0, "YYYY-MM-DD".length);
  }
}

/** A count in `locale`'s digits and grouping. */
export function formatCount(count: number, locale: string): string {
  try {
    return new Intl.NumberFormat(locale).format(count);
  } catch {
    return String(count);
  }
}
