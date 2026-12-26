/**
 * Backend error codes of the plan routes and of a purchase, mapped to their
 * catalogue keys (Stufe 6b).
 *
 * As lib/knowledgeErrors: a code not listed is shown as the generic error,
 * never as itself. A test checks every code here against the backend's set
 * and every key against every catalogue. No Stripe text ever reaches here:
 * the backend answers with fixed codes only.
 */

export const PLAN_ERROR_KEYS: Readonly<Record<string, string>> = {
  guild_not_manageable: "knowledge_error_not_manageable",
  lyvure_not_in_guild: "setup_lyvure_absent_hint",
  discord_unavailable: "error_discord_unavailable",
  rate_limited: "error_rate_limited",
  billing_unavailable: "billing_unavailable",
  payment_provider_unavailable: "error_payment_provider",
  payment_provider_error: "error_payment_provider",
  portal_unsafe: "plan_portal_unsafe",
  first_payment_pending: "plan_first_payment_pending",
  checkout_countries_unconfirmed: "plan_checkout_countries_unconfirmed",
  upgrade_payment_pending: "plan_upgrade_payment_pending",
  upgrade_method_unsupported: "plan_upgrade_method_unsupported",
  not_billing_owner: "error_not_billing_owner",
  already_subscribed: "error_already_subscribed",
  nothing_to_buy: "error_nothing_to_buy",
  prices_unavailable: "plan_error_prices_unavailable",
  plan_not_offered: "plan_error_not_offered",
  already_on_plan: "plan_error_already_on_plan",
  plan_change_conflict: "plan_error_change_conflict",
  no_planned_change: "plan_error_no_planned_change",
  upgrade_payment_failed: "plan_error_upgrade_payment_failed",
  missing_request_header: "error_generic",
  forbidden_origin: "error_generic",
};

/** Codes that are a calm state of the page rather than a failure: no retry helps. */
export const PLAN_CALM_CODES: ReadonlySet<string> = new Set(["lyvure_not_in_guild", "guild_not_manageable"]);

/** The code lib/api gives a request that never got an answer. */
const NETWORK_UNREACHABLE = "network_unreachable";

/** The catalogue key for an error code. */
export function planErrorKey(code: string): string {
  if (code === NETWORK_UNREACHABLE) {
    return "billing_unavailable";
  }
  return Object.prototype.hasOwnProperty.call(PLAN_ERROR_KEYS, code) ? PLAN_ERROR_KEYS[code] : "error_generic";
}
