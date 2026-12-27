/**
 * The shapes the backend's answers must have before the page uses them.
 *
 * TypeScript types vanish at runtime, so a response that parses as JSON but
 * has the wrong shape -- a proxy's error page relayed with status 200, a
 * truncated body, a backend bug -- would otherwise reach the page as if it
 * were typed: `.map` on an object, a date built from a string, a name that is
 * not text. Each parser here returns the typed value or `null`, and the
 * caller turns `null` into an ordinary error, so a malformed answer looks
 * exactly like an unavailable backend: an error message and a retry, never a
 * crash or a blank page.
 *
 * Pure functions with no runtime imports, so the Python test suite can run them
 * through node the same way it runs lib/i18n.ts (see
 * web/backend/tests/test_frontend_api_shapes.py).
 */

import type {
  ApplyResult,
  BillingGuild,
  ChangeKind,
  ChangeResult,
  ChangeStatus,
  ChannelProblem,
  CurrentUser,
  GuildPlan,
  ManageableGuild,
  RedirectTarget,
  SetupChannel,
  SetupFeature,
  SetupGuild,
  SetupHealth,
  SetupState,
  SetupView,
} from "./api";

// Type-only import: erased at runtime, so this module still loads on its own.
// Each list below must name exactly its type's members; `satisfies` rejects
// an extra one and the `Exhaustive` checks a missing one.
const PLAN_TIERS = ["free", "pro"] as const satisfies readonly GuildPlan["tier"][];
const MAX_PLAN_LIMIT = 1_000_000;
const PLAN_NAMES = ["free", "pro", "pro_plus"] as const satisfies readonly GuildPlan["plan"][];
const PLAN_BASES = [
  "billing_not_enforced",
  "complimentary",
  "subscription",
] as const satisfies readonly GuildPlan["basis"][];
const PLAN_STANDINGS = [
  "no_subscription",
  "ended",
  "active",
  "renewal_pending",
  "payment_pending",
  "canceling",
  "payment_grace",
] as const satisfies readonly GuildPlan["standing"][];

type Exhaustive<Listed, All> = [Exclude<All, Listed>] extends [never] ? true : never;
const PLAN_LISTS_ARE_EXHAUSTIVE: [
  Exhaustive<(typeof PLAN_TIERS)[number], GuildPlan["tier"]>,
  Exhaustive<(typeof PLAN_NAMES)[number], GuildPlan["plan"]>,
  Exhaustive<(typeof PLAN_BASES)[number], GuildPlan["basis"]>,
  Exhaustive<(typeof PLAN_STANDINGS)[number], GuildPlan["standing"]>,
] = [true, true, true, true];
void PLAN_LISTS_ARE_EXHAUSTIVE;

const SETUP_FEATURES = [
  "extraction",
  "digest",
  "onboarding",
  "proactive",
] as const satisfies readonly SetupFeature[];
const CHANNEL_PROBLEMS = [
  "not_found",
  "not_text",
  "view_channel",
  "send_messages",
  "embed_links",
] as const satisfies readonly ChannelProblem[];
const CHANGE_KINDS = [
  "extraction_on",
  "extraction_off",
  "digest_on",
  "digest_update",
  "digest_off",
  "onboarding_on",
  "onboarding_update",
  "onboarding_off",
  "proactive_on",
  "proactive_off",
] as const satisfies readonly ChangeKind[];
const CHANGE_STATUSES = ["applied", "skipped", "failed"] as const satisfies readonly ChangeStatus[];
const APPLY_OUTCOMES = [
  "complete",
  "partial",
  "nothing_to_do",
] as const satisfies readonly ApplyResult["outcome"][];
const CHANNEL_KINDS = ["text", "news"] as const satisfies readonly SetupChannel["kind"][];

const SETUP_LISTS_ARE_EXHAUSTIVE: [
  Exhaustive<(typeof SETUP_FEATURES)[number], SetupFeature>,
  Exhaustive<(typeof CHANNEL_PROBLEMS)[number], ChannelProblem>,
  Exhaustive<(typeof CHANGE_KINDS)[number], ChangeKind>,
  Exhaustive<(typeof CHANGE_STATUSES)[number], ChangeStatus>,
  Exhaustive<(typeof APPLY_OUTCOMES)[number], ApplyResult["outcome"]>,
  Exhaustive<(typeof CHANNEL_KINDS)[number], SetupChannel["kind"]>,
] = [true, true, true, true, true, true];
void SETUP_LISTS_ARE_EXHAUSTIVE;

/** The most channels one list may hold; the backend sends no more. */
const MAX_SETUP_CHANNELS = 500;
const MAX_TARGETS = 2 * MAX_SETUP_CHANNELS + 2;
const MAX_REVIEW_DAYS = 365;
const SERVER_LANGUAGES = ["en-US", "es-ES", "pt-BR", "de", "fr", "tr", "pl", "ja", "ko"] as const;
const HEALTH_ISSUES = new Set([
  "no_channels",
  "no_facts",
  "locale",
  "missing",
  "archived",
  "view",
  "history",
  "send",
  "embed",
  "threads",
  "content",
  "members",
  "capture_off",
  "ask_off",
  "proactive_off",
  "plan_capture",
  "plan_proactive",
  "plan_digest",
  "digest_failed",
  "digest_unconfirmed",
  "welcome_failed",
  "welcome_unconfirmed",
  "plan_welcome",
  "capture_limit",
  "review",
  "month_brake",
  "month_limit",
  "ask_day",
  "capture_day",
  "proactive_day",
  "welcome_day",
  "ask_budget",
  "capture_budget",
  "proactive_budget",
  "notices",
]);

/** The most digest cadences offered at once. */
const MAX_DIGEST_INTERVAL_CHOICES = 12;

/** The most changes one apply can report: every channel twice, plus digest and welcome. */
const MAX_CHANGE_RESULTS = 4 * MAX_SETUP_CHANNELS + 2;

/** The shortest and longest digest cadence the bot stores, in seconds. */
const MIN_DIGEST_INTERVAL_SECONDS = 60;
const MAX_DIGEST_INTERVAL_SECONDS = 10 * 365 * 24 * 60 * 60;

/** Longest name shown, in code points; Discord allows 100. */
const MAX_NAME_LENGTH = 100;

/** The bot's fingerprint of a setup: a SHA-256 in hex. */
const REVISION = /^[0-9a-f]{64}$/;

/**
 * Characters that are never part of a readable name: controls, format
 * characters (which include the bidirectional overrides that could make a
 * name read backwards next to it), surrogates and private-use or unassigned
 * code points. The backend removes them already; removing them again here
 * keeps that true for any answer that reaches the page.
 */
const UNREADABLE = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}]/gu;

/** A Discord snowflake as the backend sends it: decimal digits, at most 20. */
const SNOWFLAKE = /^[0-9]{1,20}$/;

/** A canonical snowflake, as the setup routes take and give it: no leading zero. */
const CANONICAL_SNOWFLAKE = /^[1-9][0-9]{0,19}$/;

/** A Discord icon hash: 32 hex digits, `a_` first for an animated one. */
const ICON_HASH = /^(a_)?[0-9a-f]{32}$/;

/**
 * The latest moment a Date can hold, in seconds (ECMAScript's limit of
 * 8.64e15 ms). A timestamp beyond it makes Intl.DateTimeFormat throw.
 */
const MAX_TIMESTAMP_SECONDS = 8.64e12;

/**
 * Hosts a billing redirect may send the browser to. The backend already
 * validates every URL Stripe returns against the same list; checking again
 * here means a compromised or misconfigured backend still cannot turn
 * "Upgrade" into a redirect somewhere else.
 */
const BILLING_REDIRECT_HOSTS: ReadonlySet<string> = new Set([
  "checkout.stripe.com",
  "billing.stripe.com",
]);

type Fields = { readonly [field: string]: unknown };

export function isRecord(value: unknown): value is Fields {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isOneOf<T extends string>(value: unknown, allowed: readonly T[]): value is T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value);
}

function isDiscordId(value: unknown): value is string {
  return typeof value === "string" && SNOWFLAKE.test(value);
}

/** Whether `value` is a canonical Discord ID (the form the setup routes accept). */
export function isSnowflake(value: unknown): value is string {
  return typeof value === "string" && CANONICAL_SNOWFLAKE.test(value);
}

export function isTimestampOrNull(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= MAX_TIMESTAMP_SECONDS)
  );
}

function stringOrNull(value: unknown): string | null | undefined {
  if (value === null || typeof value === "string") {
    return value;
  }
  return undefined;
}

/** The signed-in user, or null when the answer is not one. */
export function parseCurrentUser(value: unknown): CurrentUser | null {
  if (!isRecord(value) || !isDiscordId(value.id) || typeof value.username !== "string") {
    return null;
  }
  const globalName = stringOrNull(value.global_name);
  const avatar = stringOrNull(value.avatar);
  if (globalName === undefined || avatar === undefined) {
    return null;
  }
  return { id: value.id, username: value.username, global_name: globalName, avatar };
}

/**
 * The servers the user can manage, or null when the answer is not a list of them.
 *
 * An icon that is not a Discord icon hash is dropped rather than refusing the
 * whole list: the icon is decoration, and the server is still the user's.
 */
export function parseManageableGuilds(value: unknown): ManageableGuild[] | null {
  if (!Array.isArray(value)) {
    return null;
  }
  const guilds: ManageableGuild[] = [];
  for (const entry of value) {
    if (!isRecord(entry) || !isDiscordId(entry.id) || typeof entry.name !== "string") {
      return null;
    }
    const icon = typeof entry.icon === "string" && ICON_HASH.test(entry.icon) ? entry.icon : null;
    guilds.push({ id: entry.id, name: entry.name, icon });
  }
  return guilds;
}

export function parseGuildPlan(value: unknown): GuildPlan | null {
  if (
    !isRecord(value) ||
    !isOneOf(value.tier, PLAN_TIERS) ||
    !isOneOf(value.basis, PLAN_BASES) ||
    !isOneOf(value.standing, PLAN_STANDINGS) ||
    !isTimestampOrNull(value.access_until) ||
    !isTimestampOrNull(value.paid_through) ||
    typeof value.active_subscription_count !== "number" ||
    !Number.isSafeInteger(value.active_subscription_count) ||
    value.active_subscription_count < 0 ||
    typeof value.can_subscribe !== "boolean" ||
    (value.first_payment_pending !== undefined &&
      (value.first_payment_pending !== true || value.billing_review !== true)) ||
    (value.billing_review !== undefined &&
      (value.billing_review !== true || value.can_subscribe || value.active_subscription_count !== 0)) ||
    typeof value.is_billing_owner !== "boolean"
  ) {
    return null;
  }
  // Stufe 6b. A backend that does not say yet is read as before: the tier,
  // and two plans.
  const plan = value.plan === undefined ? value.tier : value.plan;
  const tiersEnabled = value.tiers_enabled === undefined ? false : value.tiers_enabled;
  if (!isOneOf(plan, PLAN_NAMES) || typeof tiersEnabled !== "boolean" || (plan === "free") !== (value.tier === "free")) {
    return null;
  }
  const trial = value.trial_ends_at;
  if (trial !== undefined &&
      (!isTimestampOrNull(trial) || trial === null || trial <= 0 || plan !== "pro" || value.active_subscription_count !== 0)) {
    return null;
  }
  return {
    tier: value.tier,
    ...(trial === undefined ? {} : { trial_ends_at: trial }),
    plan,
    tiers_enabled: tiersEnabled,
    basis: value.basis,
    standing: value.standing,
    access_until: value.access_until,
    paid_through: value.paid_through,
    active_subscription_count: value.active_subscription_count,
    can_subscribe: value.can_subscribe,
    ...(value.first_payment_pending ? { first_payment_pending: true } : {}),
    ...(value.billing_review ? { billing_review: true } : {}),
    is_billing_owner: value.is_billing_owner,
  };
}

/** Each server's plan, or null when the answer is not a list of them. */
export function parseBillingGuilds(value: unknown): BillingGuild[] | null {
  if (!Array.isArray(value)) {
    return null;
  }
  const guilds: BillingGuild[] = [];
  for (const entry of value) {
    if (!isRecord(entry) || !isDiscordId(entry.id)) {
      return null;
    }
    const plan = parseGuildPlan(entry.plan);
    if (plan === null) {
      return null;
    }
    guilds.push({ id: entry.id, plan });
  }
  return guilds;
}

/** Whether `url` is an https URL on one of Stripe's hosted billing pages. */
export function isBillingRedirectUrl(url: string): boolean {
  try {
    const target = new URL(url);
    return (
      target.protocol === "https:" &&
      target.username === "" &&
      target.password === "" &&
      target.port === "" &&
      BILLING_REDIRECT_HOSTS.has(target.hostname)
    );
  } catch {
    return false;
  }
}

/** The billing page to send the browser to, or null when the answer is not a safe one. */
export function parseRedirectTarget(value: unknown): RedirectTarget | null {
  if (!isRecord(value) || typeof value.url !== "string" || !isBillingRedirectUrl(value.url)) {
    return null;
  }
  return { url: value.url };
}

/**
 * A name as plain, bounded text: unreadable characters removed, cut to 100
 * code points. It is rendered as a text node, never as markup; this only
 * keeps it readable and keeps one name from taking over the layout.
 */
export function cleanName(raw: string): string {
  return Array.from(raw.replace(UNREADABLE, "")).slice(0, MAX_NAME_LENGTH).join("").trim();
}

function isDigestInterval(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isSafeInteger(value) &&
    value >= MIN_DIGEST_INTERVAL_SECONDS &&
    value <= MAX_DIGEST_INTERVAL_SECONDS
  );
}

function parseIdList(value: unknown): string[] | null {
  if (!Array.isArray(value) || value.length > MAX_SETUP_CHANNELS || !value.every(isSnowflake)) {
    return null;
  }
  return [...new Set(value as string[])];
}

function parseOptionalId(value: unknown): string | null | undefined {
  if (value === null) {
    return null;
  }
  return isSnowflake(value) ? value : undefined;
}

function parseSetupState(value: unknown): SetupState | null {
  if (!isRecord(value)) {
    return null;
  }
  const language = value.locale ?? null;
  if (language !== null && !isOneOf(language, SERVER_LANGUAGES)) {
    return null;
  }
  const extraction = parseIdList(value.extraction_channel_ids);
  const proactive = parseIdList(value.proactive_channel_ids);
  const digest = parseOptionalId(value.digest_channel_id);
  const onboarding = parseOptionalId(value.onboarding_channel_id);
  if (
    extraction === null ||
    proactive === null ||
    digest === undefined ||
    onboarding === undefined ||
    !isDigestInterval(value.digest_interval_seconds)
  ) {
    return null;
  }
  return {
    extraction_channel_ids: extraction,
    proactive_channel_ids: proactive,
    digest_channel_id: digest,
    digest_interval_seconds: value.digest_interval_seconds,
    onboarding_channel_id: onboarding,
    locale: language,
  };
}

/** A missing check means unavailable. A malformed check never becomes a green status. */
function parseHealth(value: unknown): SetupHealth | null | undefined {
  if (value == null) return null;
  if (
    !isRecord(value) ||
    !isOneOf(value.language, SERVER_LANGUAGES) ||
    typeof value.show_thread_hint !== "boolean" ||
    typeof value.review_days !== "number" ||
    !Number.isSafeInteger(value.review_days) ||
    value.review_days < 1 ||
    value.review_days > MAX_REVIEW_DAYS ||
    !isRecord(value.issues)
  ) {
    return undefined;
  }
  const issues: SetupHealth["issues"] = {};
  for (const [code, ids] of Object.entries(value.issues)) {
    if (
      !HEALTH_ISSUES.has(code) ||
      !Array.isArray(ids) ||
      ids.length > MAX_TARGETS ||
      !ids.every(isSnowflake) ||
      new Set(ids).size !== ids.length
    ) {
      return undefined;
    }
    issues[code] = ids;
  }
  return { language: value.language, show_thread_hint: value.show_thread_hint, review_days: value.review_days, issues };
}

function parseProblems(value: unknown): ChannelProblem[] | null {
  if (
    !Array.isArray(value) ||
    value.length > CHANNEL_PROBLEMS.length ||
    !value.every((problem) => isOneOf(problem, CHANNEL_PROBLEMS))
  ) {
    return null;
  }
  return [...new Set(value as ChannelProblem[])];
}

function parseChannel(value: unknown): SetupChannel | null {
  if (
    !isRecord(value) ||
    !isSnowflake(value.id) ||
    typeof value.name !== "string" ||
    !isOneOf(value.kind, CHANNEL_KINDS) ||
    !isRecord(value.problems)
  ) {
    return null;
  }
  const problems = {} as Record<SetupFeature, ChannelProblem[]>;
  for (const feature of SETUP_FEATURES) {
    const parsed = parseProblems(value.problems[feature]);
    if (parsed === null) {
      return null;
    }
    problems[feature] = parsed;
  }
  return { id: value.id, name: cleanName(value.name), kind: value.kind, problems };
}

/** A server as the backend names it, or null when the answer is not one. */
export function parseGuild(value: unknown): ManageableGuild | null {
  if (!isRecord(value) || !isSnowflake(value.id) || typeof value.name !== "string") {
    return null;
  }
  const icon = typeof value.icon === "string" && ICON_HASH.test(value.icon) ? value.icon : null;
  return { id: value.id, name: cleanName(value.name), icon };
}

/** The servers for the setup overview, or null when the answer is not a list of them. */
export function parseSetupGuilds(value: unknown): SetupGuild[] | null {
  if (!Array.isArray(value)) {
    return null;
  }
  const guilds: SetupGuild[] = [];
  for (const entry of value) {
    const guild = parseGuild(entry);
    if (guild === null || !isRecord(entry) || typeof entry.lyvure_present !== "boolean") {
      return null;
    }
    const card: SetupGuild = { ...guild, lyvure_present: entry.lyvure_present };
    const summary = entry.summary;
    if (summary !== undefined) {
      if (!entry.lyvure_present) return null;
      if (summary === "unknown" || summary === "disabled") {
        card.summary = summary;
      } else {
        if (
          !isRecord(summary) ||
          typeof summary.features !== "number" ||
          !Number.isInteger(summary.features) ||
          summary.features < 0 ||
          summary.features > SETUP_FEATURES.length ||
          !isOneOf(summary.tier, PLAN_NAMES) ||
          typeof summary.trial !== "boolean" ||
          (summary.trial && summary.tier !== "pro")
        ) return null;
        card.summary = { features: summary.features, tier: summary.tier, trial: summary.trial };
      }
    }
    guilds.push(card);
  }
  return guilds;
}

/**
 * One server's setup, or null when the answer is not one -- or is about
 * another server than the one asked for.
 */
export function parseSetupView(value: unknown, guildId: string): SetupView | null {
  if (!isRecord(value) || typeof value.revision !== "string" || !REVISION.test(value.revision)) {
    return null;
  }
  const guild = parseGuild(value.guild);
  const state = parseSetupState(value.state);
  const health = parseHealth(value.health);
  if (health === undefined) return null;
  const plan = value.plan;
  if (
    guild === null ||
    guild.id !== guildId ||
    state === null ||
    !isRecord(plan) ||
    !isOneOf(plan.tier, PLAN_NAMES) ||
    typeof plan.trial !== "boolean" ||
    (plan.trial && plan.tier !== "pro") ||
    !Array.isArray(plan.allowed_features) ||
    plan.allowed_features.length > SETUP_FEATURES.length ||
    !plan.allowed_features.every((feature) => isOneOf(feature, SETUP_FEATURES)) ||
    new Set(plan.allowed_features).size !== plan.allowed_features.length ||
    (plan.capture_channel_limit !== null &&
      (typeof plan.capture_channel_limit !== "number" ||
        !Number.isSafeInteger(plan.capture_channel_limit) ||
        plan.capture_channel_limit < 0 ||
        plan.capture_channel_limit > MAX_PLAN_LIMIT)) ||
    typeof value.capture_notice !== "boolean" ||
    !Array.isArray(value.channels) ||
    value.channels.length > MAX_SETUP_CHANNELS ||
    !Array.isArray(value.digest_intervals) ||
    value.digest_intervals.length > MAX_DIGEST_INTERVAL_CHOICES ||
    !value.digest_intervals.every(isDigestInterval)
  ) {
    return null;
  }
  const channels: SetupChannel[] = [];
  const seen = new Set<string>();
  for (const entry of value.channels) {
    const channel = parseChannel(entry);
    if (channel === null || seen.has(channel.id)) {
      return null;
    }
    seen.add(channel.id);
    channels.push(channel);
  }
  return {
    guild,
    revision: value.revision,
    state,
    health,
    channels,
    plan: {
      tier: plan.tier,
      trial: plan.trial,
      allowed_features: plan.allowed_features,
      capture_channel_limit: plan.capture_channel_limit,
    },
    capture_notice: value.capture_notice,
    digest_intervals: [...new Set(value.digest_intervals as number[])],
  };
}

function parseChangeResult(value: unknown): ChangeResult | null {
  if (
    !isRecord(value) ||
    !isOneOf(value.kind, CHANGE_KINDS) ||
    !isSnowflake(value.channel_id) ||
    !(value.interval_seconds === null || isDigestInterval(value.interval_seconds)) ||
    !isOneOf(value.status, CHANGE_STATUSES)
  ) {
    return null;
  }
  const problems = parseProblems(value.problems);
  if (problems === null) {
    return null;
  }
  return {
    kind: value.kind,
    channel_id: value.channel_id,
    interval_seconds: value.interval_seconds,
    status: value.status,
    problems,
  };
}

/** The result of one apply, or null when the answer is not one. */
export function parseApplyResult(value: unknown): ApplyResult | null {
  if (
    !isRecord(value) ||
    !isOneOf(value.outcome, APPLY_OUTCOMES) ||
    typeof value.revision !== "string" ||
    !REVISION.test(value.revision) ||
    !Array.isArray(value.results) ||
    value.results.length > MAX_CHANGE_RESULTS
  ) {
    return null;
  }
  const state = parseSetupState(value.state);
  const health = parseHealth(value.health);
  if (health === undefined) return null;
  if (state === null) {
    return null;
  }
  const results: ChangeResult[] = [];
  for (const entry of value.results) {
    const result = parseChangeResult(entry);
    if (result === null) {
      return null;
    }
    results.push(result);
  }
  return { outcome: value.outcome, results, revision: value.revision, state, health };
}
