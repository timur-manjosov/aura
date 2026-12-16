/**
 * Addresses the site links to, kept in one place.
 *
 * The repository is public; nothing here is a secret. There is deliberately
 * no bot-invite URL yet: none exists in the repository, so the call to action
 * leads to the dashboard instead (see docs/STATUS.md).
 */

/** The public source repository. */
export const REPOSITORY_URL = "https://github.com/timur-manjosov/aura";

/** Where "Open dashboard" and every call to action lead. */
export const DASHBOARD_PATH = "/dashboard";

/**
 * In-page anchors of the landing page, written with a leading "/" so the same
 * header works on the dashboard and the 404 page, where they navigate home.
 */
export const SECTION_IDS = {
  features: "features",
  change: "change",
  privacy: "privacy",
  pricing: "pricing",
} as const;
