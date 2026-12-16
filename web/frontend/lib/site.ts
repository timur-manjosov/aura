/**
 * Addresses the site links to, kept in one place.
 *
 * The repository is public; nothing here is a secret. There is deliberately
 * no bot-invite URL yet: none exists in the repository, so every call to
 * action starts the dashboard login instead (see docs/STATUS.md).
 */

/** The public source repository. */
export const REPOSITORY_URL = "https://github.com/timur-manjosov/aura";

/**
 * The backend's Discord login. It answers with a redirect to Discord and,
 * after consent, back to "/", where a signed-in visitor sees the dashboard.
 * Always a plain <a>: a client-side transition would fetch the redirect
 * instead of following it.
 */
export const LOGIN_PATH = "/api/auth/login";

/**
 * In-page anchors of the landing page. Links to them are written as "/#id",
 * so the same header works on the 404 page, where they navigate home.
 */
export const SECTION_IDS = {
  features: "features",
  change: "change",
  privacy: "privacy",
  pricing: "pricing",
} as const;
