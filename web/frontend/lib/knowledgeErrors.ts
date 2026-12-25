/**
 * Backend error codes of the knowledge, review and data routes, mapped to
 * their catalogue keys.
 *
 * As lib/setupErrors: a code not listed is shown as the generic error, never
 * as itself. A test checks every code here against the backend's set and
 * every key against every catalogue.
 */

export const KNOWLEDGE_ERROR_KEYS: Readonly<Record<string, string>> = {
  guild_not_manageable: "knowledge_error_not_manageable",
  lyvure_not_in_guild: "setup_lyvure_absent_hint",
  knowledge_disabled: "knowledge_error_disabled",
  review_disabled: "review_error_disabled",
  knowledge_unavailable: "knowledge_error_unavailable",
  knowledge_unsupported: "knowledge_error_unsupported",
  knowledge_busy: "knowledge_error_busy",
  fact_not_found: "knowledge_error_fact_not_found",
  candidate_resolved: "review_error_resolved",
  contradiction_unconfirmed: "review_error_contradiction",
  discord_unavailable: "error_discord_unavailable",
  rate_limited: "error_rate_limited",
};

/** Codes that are a calm state of the page rather than a failure: no retry helps. */
export const CALM_CODES: ReadonlySet<string> = new Set([
  "knowledge_disabled",
  "review_disabled",
  "lyvure_not_in_guild",
  "guild_not_manageable",
]);

/** The code lib/api gives a request that never got an answer. */
const NETWORK_UNREACHABLE = "network_unreachable";

/** The catalogue key for an error code. */
export function knowledgeErrorKey(code: string): string {
  if (code === NETWORK_UNREACHABLE) {
    return "knowledge_error_unavailable";
  }
  return Object.prototype.hasOwnProperty.call(KNOWLEDGE_ERROR_KEYS, code) ? KNOWLEDGE_ERROR_KEYS[code] : "error_generic";
}
