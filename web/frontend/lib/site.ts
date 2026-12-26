/**
 * Addresses the site links to, kept in one place.
 *
 * The repository is public; nothing here is a secret. There is deliberately
 * no bot-invite URL yet: none exists in the repository, so every call to
 * action starts the dashboard login instead (see docs/STATUS.md).
 */

/**
 * CONFIGURATION ENTRY, NOT SET: the link that adds Lyvure to a server.
 *
 * `null` until the operator has a real one; while it is null the setup page
 * tells an admin that Lyvure is not in a server without offering a link, rather
 * than inventing one. Set it to the Discord authorisation URL of Lyvure's
 * application (https://discord.com/oauth2/authorize?client_id=...) before
 * launch; anything that is not an https URL on discord.com is ignored
 * (see `inviteUrl`).
 */
export const BOT_INVITE_URL: string | null = null;

/** The invite link if it is configured and points at Discord, otherwise null. */
export function inviteUrl(configured: string | null = BOT_INVITE_URL): string | null {
  if (configured === null) {
    return null;
  }
  try {
    const target = new URL(configured);
    return target.protocol === "https:" && target.hostname === "discord.com" && target.username === ""
      ? target.toString()
      : null;
  } catch {
    return null;
  }
}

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
  how: "how",
  features: "features",
  change: "change",
  privacy: "privacy",
  pricing: "pricing",
} as const;
