/**
 * The shapes the knowledge, review and data answers must have before a page
 * uses them.
 *
 * The same rule as lib/apiShapes: each parser returns the typed value or
 * `null`, and the caller turns `null` into an ordinary error. The backend
 * already validates every answer of the bot; checking again here keeps a
 * malformed or hostile answer from reaching the page as if it were typed --
 * above all, a source link is only ever a Discord message link of the server
 * the page asked about, and every text is plain, bounded and free of
 * characters that could reorder the text around it.
 *
 * Imports only pure functions (lib/apiShapes, lib/displayText), so the Python
 * test suite runs this module through node as shipped
 * (web/backend/tests/test_frontend_knowledge.py).
 */

import type { ManageableGuild } from "./api";
import { isSnowflake, parseGuild } from "./apiShapes";
import { cleanDisplayText } from "./displayText";

export type KnowledgeFactStatus = "active" | "superseded";

/** The filter of the fact list, as the backend takes it. */
export type FactFilter = KnowledgeFactStatus | "all";

/** What a fact or candidate is about, as the bot's `FactCategory`. */
export type FactCategory = "announcement" | "rule" | "decision" | "event" | "status_change" | "milestone";

/** How a candidate relates to the most similar existing fact, as the bot's `PendingRelationship`. */
export type RelationshipKind = "supersession" | "complementary" | "contradiction" | "independent";

/** One fact as the knowledge pages show it. IDs are numbers: Lyvure's own row IDs, never Discord IDs. */
export type KnowledgeFact = {
  id: number;
  content: string;
  status: KnowledgeFactStatus;
  /** When the fact was recorded (ISO 8601). */
  created_at: string;
  /** When it was replaced, or null while it holds. */
  superseded_at: string | null;
  category: FactCategory | null;
  successor_id: number | null;
  predecessor_ids: number[];
  /** A Discord message link of this server, or null when there is none to show. */
  source_url: string | null;
};

export type FactPage = {
  guild: ManageableGuild;
  facts: KnowledgeFact[];
  next_cursor: number | null;
};

export type FactDetail = {
  fact: KnowledgeFact;
  /** The replacement chain, oldest first, the fact itself included. */
  history: KnowledgeFact[];
  linked: KnowledgeFact[];
};

export type Relationship = { kind: RelationshipKind; reasoning: string };

export type Candidate = {
  id: number;
  content: string;
  category: FactCategory;
  created_at: string;
  source_url: string | null;
  /** The existing fact the candidate was compared with, or null. */
  similar_fact: KnowledgeFact | null;
  /** Set only together with `similar_fact`. */
  relationship: Relationship | null;
};

export type CandidatePage = {
  guild: ManageableGuild;
  pending_count: number;
  candidates: Candidate[];
  next_cursor: number | null;
};

export type Decision = { pending_count: number; fact_id: number | null };

export type DataCounts = {
  facts_active: number;
  facts_superseded: number;
  links: number;
  candidates_open: number;
  candidates_confirmed: number;
  candidates_discarded: number;
};

export type DataOverview = {
  guild: ManageableGuild;
  counts: DataCounts;
  capture: { extraction_channels: number; proactive_channels: number; digest_on: boolean; onboarding_on: boolean };
  retention: {
    guild_purge_grace_days: number;
    departure_purge_active: boolean;
    proactive_signal_days: number;
    ask_member_id_days: number;
    onboarding_send_days: number;
  };
  privacy: {
    privacy_info: boolean;
    data_deletion: boolean;
    data_export: boolean;
    ai_label: boolean;
    encryption_at_rest: boolean;
  };
};

const FACT_STATUSES = ["active", "superseded"] as const satisfies readonly KnowledgeFactStatus[];
const CATEGORIES = [
  "announcement",
  "rule",
  "decision",
  "event",
  "status_change",
  "milestone",
] as const satisfies readonly FactCategory[];
const RELATIONSHIPS = [
  "supersession",
  "complementary",
  "contradiction",
  "independent",
] as const satisfies readonly RelationshipKind[];

/** The largest row ID the page accepts: the largest integer a JavaScript number holds exactly. */
const MAX_ROW_ID = Number.MAX_SAFE_INTEGER;

/** The most items one list may hold; the backend sends no more. */
const MAX_FACTS_PER_PAGE = 50;
const MAX_HISTORY_LENGTH = 41;
const MAX_LINKED_FACTS = 50;
const MAX_PREDECESSOR_IDS = 10;
const MAX_CANDIDATES_PER_PAGE = 50;

/** The longest texts shown, in code points; the bot cuts them already. */
export const MAX_FACT_TEXT_LENGTH = 1000;
export const MAX_REASONING_LENGTH = 600;

/** The longest timestamp accepted; ISO 8601 is never longer. */
const MAX_TIMESTAMP_LENGTH = 40;

/** The largest count shown; the backend sends no more. */
const MAX_COUNT = 10_000_000;
const MAX_CHANNELS = 500;
const MAX_RETENTION_DAYS = 3650;

/** Shown in place of a text that has nothing readable left. */
const EMPTY_TEXT = "…";

/**
 * The only links a source may be: a Discord message link, three canonical
 * IDs, nothing before or after. The first ID must be the server asked about.
 */
const DISCORD_MESSAGE_LINK = /^https:\/\/discord\.com\/channels\/([1-9][0-9]{0,18})\/([1-9][0-9]{0,18})\/([1-9][0-9]{0,18})$/;

type Fields = { readonly [field: string]: unknown };

function isRecord(value: unknown): value is Fields {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isOneOf<T extends string>(value: unknown, allowed: readonly T[]): value is T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value);
}

/** Whether `value` is one of Lyvure's row IDs: a positive integer a number holds exactly. */
export function isRowId(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 1 && value <= MAX_ROW_ID;
}

function isCount(value: unknown, max: number): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 && value <= max;
}

function isTimestamp(value: unknown): value is string {
  return typeof value === "string" && value.length <= MAX_TIMESTAMP_LENGTH && Number.isFinite(Date.parse(value));
}

/** A text as the page shows it: plain, readable, bounded. */
export function cleanText(raw: unknown, maxLength: number): string {
  return cleanDisplayText(raw, EMPTY_TEXT, maxLength);
}

/**
 * The source link to show, or null: only a Discord message link whose server
 * is `guildId`. Anything else -- another host, another server, a lookalike
 * with a trailing path or a userinfo part -- is dropped, never shown.
 */
export function sourceLink(raw: unknown, guildId: string): string | null {
  if (typeof raw !== "string") {
    return null;
  }
  const match = DISCORD_MESSAGE_LINK.exec(raw);
  return match !== null && match[1] === guildId ? raw : null;
}

function parseOptionalRowId(value: unknown): number | null | undefined {
  if (value === null) {
    return null;
  }
  return isRowId(value) ? value : undefined;
}

/** One fact, or null when the answer is not one. */
export function parseFact(value: unknown, guildId: string): KnowledgeFact | null {
  if (
    !isRecord(value) ||
    !isRowId(value.id) ||
    typeof value.content !== "string" ||
    !isOneOf(value.status, FACT_STATUSES) ||
    !isTimestamp(value.created_at) ||
    !(value.superseded_at === null || isTimestamp(value.superseded_at)) ||
    !(value.category === null || isOneOf(value.category, CATEGORIES)) ||
    !Array.isArray(value.predecessor_ids) ||
    value.predecessor_ids.length > MAX_PREDECESSOR_IDS ||
    !value.predecessor_ids.every(isRowId)
  ) {
    return null;
  }
  const successor = parseOptionalRowId(value.successor_id);
  if (successor === undefined) {
    return null;
  }
  return {
    id: value.id,
    content: cleanText(value.content, MAX_FACT_TEXT_LENGTH),
    status: value.status,
    created_at: value.created_at,
    superseded_at: value.superseded_at,
    category: value.category,
    successor_id: successor,
    predecessor_ids: [...(value.predecessor_ids as number[])],
    source_url: sourceLink(value.source_url, guildId),
  };
}

function parseList<T>(value: unknown, max: number, parse: (item: unknown) => T | null): T[] | null {
  if (!Array.isArray(value) || value.length > max) {
    return null;
  }
  const items: T[] = [];
  for (const entry of value) {
    const item = parse(entry);
    if (item === null) {
      return null;
    }
    items.push(item);
  }
  return items;
}

function parseOwnGuild(value: unknown, guildId: string): ManageableGuild | null {
  const guild = parseGuild(value);
  return guild !== null && guild.id === guildId ? guild : null;
}

/** A page of facts of `guildId`, or null when the answer is not one -- or is about another server. */
export function parseFactPage(value: unknown, guildId: string): FactPage | null {
  if (!isRecord(value) || !isSnowflake(guildId)) {
    return null;
  }
  const guild = parseOwnGuild(value.guild, guildId);
  const facts = parseList(value.facts, MAX_FACTS_PER_PAGE, (item) => parseFact(item, guildId));
  const cursor = parseOptionalRowId(value.next_cursor);
  if (guild === null || facts === null || cursor === undefined) {
    return null;
  }
  return { guild, facts, next_cursor: cursor };
}

/** One fact with its history and its linked facts, or null when the answer is not about `factId`. */
export function parseFactDetail(value: unknown, guildId: string, factId: number): FactDetail | null {
  if (!isRecord(value) || !isSnowflake(guildId)) {
    return null;
  }
  const fact = parseFact(value.fact, guildId);
  const history = parseList(value.history, MAX_HISTORY_LENGTH, (item) => parseFact(item, guildId));
  const linked = parseList(value.linked, MAX_LINKED_FACTS, (item) => parseFact(item, guildId));
  if (fact === null || fact.id !== factId || history === null || linked === null) {
    return null;
  }
  return { fact, history, linked };
}

function parseRelationship(value: unknown): Relationship | null {
  if (!isRecord(value) || !isOneOf(value.kind, RELATIONSHIPS) || typeof value.reasoning !== "string") {
    return null;
  }
  return { kind: value.kind, reasoning: cleanText(value.reasoning, MAX_REASONING_LENGTH) };
}

/** One candidate, or null when the answer is not one. */
export function parseCandidate(value: unknown, guildId: string): Candidate | null {
  if (
    !isRecord(value) ||
    !isRowId(value.id) ||
    typeof value.content !== "string" ||
    !isOneOf(value.category, CATEGORIES) ||
    !isTimestamp(value.created_at)
  ) {
    return null;
  }
  const similar = value.similar_fact === null ? null : parseFact(value.similar_fact, guildId);
  const relationship = value.relationship === null ? null : parseRelationship(value.relationship);
  if (
    (value.similar_fact !== null && similar === null) ||
    (value.relationship !== null && relationship === null) ||
    // A relationship names how the candidate relates to a fact; without the
    // fact it would describe nothing the page can show.
    (relationship !== null && similar === null)
  ) {
    return null;
  }
  return {
    id: value.id,
    content: cleanText(value.content, MAX_FACT_TEXT_LENGTH),
    category: value.category,
    created_at: value.created_at,
    source_url: sourceLink(value.source_url, guildId),
    similar_fact: similar,
    relationship,
  };
}

/** A page of open candidates of `guildId`, or null when the answer is not one. */
export function parseCandidatePage(value: unknown, guildId: string): CandidatePage | null {
  if (!isRecord(value) || !isSnowflake(guildId) || !isCount(value.pending_count, MAX_COUNT)) {
    return null;
  }
  const guild = parseOwnGuild(value.guild, guildId);
  const candidates = parseList(value.candidates, MAX_CANDIDATES_PER_PAGE, (item) => parseCandidate(item, guildId));
  const cursor = parseOptionalRowId(value.next_cursor);
  if (guild === null || candidates === null || cursor === undefined) {
    return null;
  }
  return { guild, pending_count: value.pending_count, candidates, next_cursor: cursor };
}

/** The answer to a confirmation or a discard, or null when it is not one. */
export function parseDecision(value: unknown): Decision | null {
  if (!isRecord(value) || !isCount(value.pending_count, MAX_COUNT)) {
    return null;
  }
  const factId = parseOptionalRowId(value.fact_id);
  if (factId === undefined) {
    return null;
  }
  return { pending_count: value.pending_count, fact_id: factId };
}

function countsOf<K extends string>(value: unknown, keys: readonly K[], max: number): Record<K, number> | null {
  if (!isRecord(value)) {
    return null;
  }
  const result = {} as Record<K, number>;
  for (const key of keys) {
    const count = value[key];
    if (!isCount(count, max)) {
      return null;
    }
    result[key] = count;
  }
  return result;
}

function flagsOf<K extends string>(value: unknown, keys: readonly K[]): Record<K, boolean> | null {
  if (!isRecord(value)) {
    return null;
  }
  const result = {} as Record<K, boolean>;
  for (const key of keys) {
    const flag = value[key];
    if (typeof flag !== "boolean") {
      return null;
    }
    result[key] = flag;
  }
  return result;
}

const COUNT_KEYS = [
  "facts_active",
  "facts_superseded",
  "links",
  "candidates_open",
  "candidates_confirmed",
  "candidates_discarded",
] as const satisfies readonly (keyof DataCounts)[];
const CAPTURE_COUNT_KEYS = ["extraction_channels", "proactive_channels"] as const;
const CAPTURE_FLAG_KEYS = ["digest_on", "onboarding_on"] as const;
const RETENTION_DAY_KEYS = [
  "guild_purge_grace_days",
  "proactive_signal_days",
  "ask_member_id_days",
  "onboarding_send_days",
] as const;
const PRIVACY_KEYS = [
  "privacy_info",
  "data_deletion",
  "data_export",
  "ai_label",
  "encryption_at_rest",
] as const satisfies readonly (keyof DataOverview["privacy"])[];

/** The data overview of `guildId`, or null when the answer is not one. */
export function parseDataOverview(value: unknown, guildId: string): DataOverview | null {
  if (!isRecord(value) || !isSnowflake(guildId) || !isRecord(value.retention)) {
    return null;
  }
  const guild = parseOwnGuild(value.guild, guildId);
  const counts = countsOf(value.counts, COUNT_KEYS, MAX_COUNT);
  const captureCounts = countsOf(value.capture, CAPTURE_COUNT_KEYS, MAX_CHANNELS);
  const captureFlags = flagsOf(value.capture, CAPTURE_FLAG_KEYS);
  const retentionDays = countsOf(value.retention, RETENTION_DAY_KEYS, MAX_RETENTION_DAYS);
  const departurePurge = value.retention.departure_purge_active;
  const privacy = flagsOf(value.privacy, PRIVACY_KEYS);
  if (
    guild === null ||
    counts === null ||
    captureCounts === null ||
    captureFlags === null ||
    retentionDays === null ||
    Object.values(retentionDays).some((days) => days < 1) ||
    typeof departurePurge !== "boolean" ||
    privacy === null
  ) {
    return null;
  }
  return {
    guild,
    counts,
    capture: { ...captureCounts, ...captureFlags },
    retention: { ...retentionDays, departure_purge_active: departurePurge },
    privacy,
  };
}

const PREVIEW_STATES = ["ready", "plan", "empty", "off", "changed"] as const;
const MAX_PREVIEW_BLOCKS = 2 * 25 + 4; // field labels, values and frame
const MAX_PREVIEW_UNITS = 6000;

export type DigestPreview = {
  status: (typeof PREVIEW_STATES)[number];
  blocks: string[];
};

/** Accept the saved guild's bounded presentation, preserving Discord line breaks. */
export function parseDigestPreview(value: unknown, guildId: string): DigestPreview | null {
  if (
    !isRecord(value) ||
    !isSnowflake(guildId) ||
    value.guild_id !== guildId ||
    !isOneOf(value.status, PREVIEW_STATES) ||
    !Array.isArray(value.blocks) ||
    (value.blocks.length > 0) !== (value.status === "ready") ||
    value.blocks.length > MAX_PREVIEW_BLOCKS
  ) return null;

  const blocks: string[] = [];
  let remaining = MAX_PREVIEW_UNITS;
  for (const block of value.blocks) {
    if (typeof block !== "string" || block.length > remaining || !block.trim()) return null;
    remaining -= block.length;
    blocks.push(block.split("\n").map((line) => cleanDisplayText(line, "", MAX_PREVIEW_UNITS)).join("\n"));
  }
  return { status: value.status, blocks };
}
