/**
 * Text from Discord, made safe to show and to search.
 *
 * Server and user names are user-controlled. The backend already strips
 * control characters (lyvure_web.permissions.sanitize_guild_name) and React
 * escapes markup; these functions are the browser-side second layer, so a
 * name that slipped past the first -- a bidirectional override, a zero-width
 * joiner, a line separator -- still cannot reorder or break the text around
 * it.
 *
 * Pure functions with no imports, so the Python test suite runs them through
 * node as shipped (web/backend/tests/test_frontend_dashboard.py).
 */

/**
 * Format characters (bidirectional overrides and isolates, zero-width
 * characters), control characters, private-use and lone surrogate code
 * points, and line or paragraph separators.
 */
const INVISIBLE_OR_CONTROL = /[\p{Cc}\p{Cf}\p{Co}\p{Cs}\p{Zl}\p{Zp}]/gu;
const WHITESPACE_RUN = /\s+/gu;

/** The most code points a name is shown with; Discord allows 100. */
export const MAX_DISPLAY_NAME_LENGTH = 100;

/**
 * Return `raw` without invisible or control characters, whitespace collapsed,
 * cut to `maxLength` code points; `fallback` when nothing is left.
 */
export function cleanDisplayText(raw: unknown, fallback: string, maxLength = MAX_DISPLAY_NAME_LENGTH): string {
  if (typeof raw !== "string") {
    return fallback;
  }
  const cleaned = raw.replace(INVISIBLE_OR_CONTROL, "").replace(WHITESPACE_RUN, " ").trim();
  if (cleaned === "") {
    return fallback;
  }
  const codePoints = Array.from(cleaned);
  return codePoints.length > maxLength ? codePoints.slice(0, maxLength).join("") : cleaned;
}

/** Fold text for a forgiving search: compatibility forms, case and surrounding space. */
function foldForSearch(text: string): string {
  return text.normalize("NFKC").toLowerCase().trim();
}

/** Whether a server name matches what was typed into the filter; an empty filter matches all. */
export function matchesFilter(name: string, query: string): boolean {
  const needle = foldForSearch(cleanDisplayText(query, ""));
  return needle === "" || foldForSearch(name).includes(needle);
}
