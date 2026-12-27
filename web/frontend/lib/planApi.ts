/**
 * The browser's calls to the plan routes (Stufe 6b).
 *
 * The same rules as lib/api: same-origin, the session cookie only, errors as
 * backend codes, the read tried at most twice, every write sent exactly once
 * with the request header a cross-site form cannot set. A server ID that is
 * not a canonical snowflake is never sent anywhere. No price is ever sent:
 * a plan change names the server alone, a purchase a plan and an interval.
 */

import { SETUP_REQUEST_HEADER, SETUP_REQUEST_HEADER_VALUE, requestParsed, type ApiResult } from "./api";
import { isSnowflake } from "./apiShapes";
import { parsePlanChange, parsePlanPage, type PlanChangeResult, type PlanPage } from "./planShapes";

const INVALID: ApiResult<never> = { kind: "error", code: "invalid_request" };

/** One server's plan page. */
export function fetchPlanPage(guildId: string): Promise<ApiResult<PlanPage>> {
  if (!isSnowflake(guildId)) {
    return Promise.resolve(INVALID);
  }
  return requestParsed(`/api/billing/guilds/${guildId}/plan`, parsePlanPage);
}

export type PlanChange = "upgrade" | "downgrade" | "downgrade_cancel";

/** A write may have reached the provider, or somebody else changed the subscription. */
export const REFRESH_AFTER_CHANGE_ERROR: ReadonlySet<string> = new Set([
  "payment_provider_unavailable",
  "payment_provider_error",
  "network_unreachable",
  "plan_change_conflict",
  "upgrade_payment_pending",
  "no_planned_change",
]);

const CHANGE_PATHS: Readonly<Record<PlanChange, string>> = {
  upgrade: "/api/billing/plan/upgrade",
  downgrade: "/api/billing/plan/downgrade",
  downgrade_cancel: "/api/billing/plan/downgrade/cancel",
};

/** Upgrade now, plan a downgrade for the period's end, or take a planned downgrade back. */
export function changePlan(guildId: string, change: PlanChange): Promise<ApiResult<PlanChangeResult>> {
  if (!isSnowflake(guildId)) {
    return Promise.resolve(INVALID);
  }
  return requestParsed(CHANGE_PATHS[change], parsePlanChange, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      [SETUP_REQUEST_HEADER]: SETUP_REQUEST_HEADER_VALUE,
    },
    body: JSON.stringify({ guild_id: guildId }),
  });
}
