/**
 * Words, amounts and dates for the plan page (Stufe 6b).
 *
 * Every user-facing word comes from the catalogues; this module only picks
 * the key. Amounts are Stripe's minor units, shown in the reader's language
 * by the browser; nothing here computes a price.
 */

import type { GuildPlan, PlanName } from "./api";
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

/** The standing sentence of a paid plan; {plan} and {date} filled in by the page. */
export const STANDING_KEYS: Readonly<Record<GuildPlan["standing"], string | null>> = {
  no_subscription: null,
  ended: "plan_page_standing_ended",
  active: "plan_page_standing_active",
  renewal_pending: "plan_page_standing_renewal_pending",
  payment_pending: "plan_page_standing_payment_pending",
  canceling: "plan_page_standing_canceling",
  payment_grace: "plan_page_standing_payment_grace",
};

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
  const moment = new Date(seconds * 1000);
  const options: Intl.DateTimeFormatOptions = { dateStyle: "long", timeZone: utc ? "UTC" : undefined };
  try {
    return new Intl.DateTimeFormat(locale, options).format(moment);
  } catch {
    return new Intl.DateTimeFormat("en-US", options).format(moment);
  }
}
