/**
 * Backend error codes of the setup routes, mapped to their catalogue keys.
 *
 * The backend answers with codes from a closed set (lyvure_web.errors.ErrorCode);
 * the page turns each into a sentence here. A code not listed is shown as the
 * generic error, never as itself. A test checks every code here against the
 * backend's set and every key against every catalogue.
 */
export const SETUP_ERROR_KEYS: Readonly<Record<string, string>> = {
  guild_not_manageable: "setup_error_not_manageable",
  lyvure_not_in_guild: "setup_lyvure_absent_hint",
  setup_disabled: "setup_error_disabled",
  setup_unavailable: "setup_error_unavailable",
  setup_unsupported: "setup_error_unsupported",
  setup_busy: "setup_error_busy",
  pro_required: "setup_error_pro_required",
  capture_channel_limit: "setup_error_capture_limit",
  discord_unavailable: "error_discord_unavailable",
  rate_limited: "error_rate_limited",
};

/** The code lib/api gives a request that never got an answer. */
export const NETWORK_UNREACHABLE = "network_unreachable";

/** The catalogue key for an error code. */
export function setupErrorKey(code: string): string {
  if (code === NETWORK_UNREACHABLE) {
    return "setup_error_unavailable";
  }
  return Object.prototype.hasOwnProperty.call(SETUP_ERROR_KEYS, code) ? SETUP_ERROR_KEYS[code] : "error_generic";
}
