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

import type { BillingGuild, CurrentUser, GuildPlan, ManageableGuild, RedirectTarget } from "./api";

// Type-only import: erased at runtime, so this module still loads on its own.
// Each list below must name exactly its type's members; `satisfies` rejects
// an extra one and the `Exhaustive` checks a missing one.
const PLAN_TIERS = ["free", "pro"] as const satisfies readonly GuildPlan["tier"][];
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
  Exhaustive<(typeof PLAN_BASES)[number], GuildPlan["basis"]>,
  Exhaustive<(typeof PLAN_STANDINGS)[number], GuildPlan["standing"]>,
] = [true, true, true];
void PLAN_LISTS_ARE_EXHAUSTIVE;

/** A Discord snowflake as the backend sends it: decimal digits, at most 20. */
const SNOWFLAKE = /^[0-9]{1,20}$/;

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

function isRecord(value: unknown): value is Fields {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isOneOf<T extends string>(value: unknown, allowed: readonly T[]): value is T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value);
}

function isSnowflake(value: unknown): value is string {
  return typeof value === "string" && SNOWFLAKE.test(value);
}

function isTimestampOrNull(value: unknown): value is number | null {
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
  if (!isRecord(value) || !isSnowflake(value.id) || typeof value.username !== "string") {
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
    if (!isRecord(entry) || !isSnowflake(entry.id) || typeof entry.name !== "string") {
      return null;
    }
    const icon = typeof entry.icon === "string" && ICON_HASH.test(entry.icon) ? entry.icon : null;
    guilds.push({ id: entry.id, name: entry.name, icon });
  }
  return guilds;
}

function parseGuildPlan(value: unknown): GuildPlan | null {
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
    typeof value.is_billing_owner !== "boolean"
  ) {
    return null;
  }
  return {
    tier: value.tier,
    basis: value.basis,
    standing: value.standing,
    access_until: value.access_until,
    paid_through: value.paid_through,
    active_subscription_count: value.active_subscription_count,
    can_subscribe: value.can_subscribe,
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
    if (!isRecord(entry) || !isSnowflake(entry.id)) {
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
