/**
 * Words, amounts and dates for the plan page (Stufe 6b).
 *
 * Every user-facing word comes from the catalogues; this module only picks
 * the key. Amounts are Stripe's minor units, shown in the reader's language
 * by the browser; nothing here computes a price.
 */

import type { GuildPlan, PlanName } from "./api";
import type { Translate } from "./locales";
import type { ShownCurrency } from "./planShapes";

export const PLAN_NAME_KEYS: Readonly<Record<PlanName, string>> = {
  free: "plan_name_free",
  pro: "plan_name_pro",
  pro_plus: "plan_name_pro_plus",
};

/** What each plan includes, as catalogue keys (the same order on every card). */
export const PLAN_ITEM_KEYS: Readonly<Record<PlanName, readonly string[]>> = {
  free: ["pricing_free_item_ask", "pricing_free_item_manual", "pricing_free_item_maintain"],
  pro: [
    "pricing_pro_item_proactive",
    "pricing_pro_item_extraction",
    "pricing_pro_item_digest",
    "pricing_pro_item_onboarding",
    "pricing_pro_item_backfill",
    "pricing_pro_item_ask",
  ],
  pro_plus: [
    "plan_pro_plus_item_everything",
    "plan_pro_plus_item_answers",
    "plan_pro_plus_item_channels",
    "plan_pro_plus_item_same_ai",
  ],
};

const MILLISECONDS_PER_SECOND = 1000;

/** How a plan's dates are shown, in every locale. */
const PLAN_DATE_FORMAT: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short" };

/** Format a Unix timestamp in the reader's locale, or in the default one if theirs is unusable. */
function formatDate(seconds: number, locale: string): string {
  const moment = new Date(seconds * MILLISECONDS_PER_SECOND);
  try {
    return new Intl.DateTimeFormat(locale, PLAN_DATE_FORMAT).format(moment);
  } catch {
    return new Intl.DateTimeFormat("en-US", PLAN_DATE_FORMAT).format(moment);
  }
}

/** Show independent access alongside any subscription still in force or under review. */
export function planDescription(plan: GuildPlan, translate: Translate, locale: string): string | null {
  const dated = (key: string, seconds: number | null) =>
    seconds === null ? null : translate(key, { date: formatDate(seconds, locale) });
  let basis: string | null = null;
  if (plan.basis === "billing_not_enforced") {
    basis = translate("plan_basis_not_enforced");
  } else if (plan.basis === "complimentary") {
    basis = translate("plan_basis_complimentary");
  } else if (plan.trial_ends_at !== undefined) {
    basis = dated(plan.billing_review ? "plan_trial_status" : "plan_trial_until", plan.trial_ends_at);
  }
  const include = (detail: string | null) => basis && detail ? `${basis} ${detail}` : basis ?? detail;
  if (plan.first_payment_pending) {
    return include(translate("plan_first_payment_pending"));
  }
  if (plan.billing_review) {
    return include(translate("plan_billing_review"));
  }
  if (basis && !plan.active_subscription_count) {
    return basis;
  }
  switch (plan.standing) {
    case "active":
      return include(dated("plan_standing_active", plan.paid_through));
    case "renewal_pending":
      return include(dated("plan_standing_renewal_pending", plan.access_until));
    case "payment_pending":
      return include(translate("plan_standing_payment_pending"));
    case "canceling":
      return include(dated("plan_standing_canceling", plan.access_until));
    case "payment_grace":
      return include(dated("plan_standing_payment_grace", plan.access_until));
    case "ended":
      return include(translate("plan_standing_ended"));
    default:
      return null;
  }
}

const MINOR_UNITS: Readonly<Record<ShownCurrency, number>> = { eur: 100, usd: 100 };

/** An amount in minor units, in the reader's language, or in English if theirs is unusable. */
export function formatAmount(minor: number, currency: ShownCurrency, locale: string): string {
  const options: Intl.NumberFormatOptions = { style: "currency", currency: currency.toUpperCase() };
  const value = minor / MINOR_UNITS[currency];
  try {
    return new Intl.NumberFormat(locale, options).format(value);
  } catch {
    return new Intl.NumberFormat("en-US", options).format(value);
  }
}

/** A Unix time as a date, in the reader's language, or in English if theirs is unusable. */
export function formatDay(seconds: number, locale: string, utc = false): string {
  const moment = new Date(seconds * MILLISECONDS_PER_SECOND);
  const options: Intl.DateTimeFormatOptions = { dateStyle: "long", timeZone: utc ? "UTC" : undefined };
  try {
    return new Intl.DateTimeFormat(locale, options).format(moment);
  } catch {
    return new Intl.DateTimeFormat("en-US", options).format(moment);
  }
}
