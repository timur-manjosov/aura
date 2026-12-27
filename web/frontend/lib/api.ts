/**
 * The browser's view of the backend.
 *
 * Every call is same-origin (`/api/...`, proxied by next.config.mjs) and sends
 * the session cookie via `credentials: "same-origin"`. There is no token
 * handling here, and there is nothing to add later: the browser never receives
 * a Discord token, so there is nothing for this module to store, refresh or
 * attach to a header.
 *
 * Errors are returned as backend error CODES, never as prose. The page turns a
 * code into text through the translation catalogue, which is what keeps
 * user-facing strings out of logic -- CLAUDE.md's rule, applied across the
 * process boundary.
 */

import type { SupportedLocale } from "./i18n";
import {
  isSnowflake,
  parseApplyResult,
  parseBillingGuilds,
  parseCurrentUser,
  parseManageableGuilds,
  parseRedirectTarget,
  parseSetupGuilds,
  parseSetupView,
} from "./apiShapes";

/**
 * A backend refusal. `minutes` is set only on `checkout_in_progress`: how
 * long the server's checkout can still be open, rounded up.
 */
export type ApiError = { kind: "error"; code: string; minutes?: number };
export type ApiOk<T> = { kind: "ok"; value: T };
export type ApiResult<T> = ApiOk<T> | ApiError;

export type CurrentUser = {
  id: string;
  username: string;
  global_name: string | null;
  avatar: string | null;
};

export type ManageableGuild = {
  id: string;
  name: string;
  icon: string | null;
};

/** The three plans (Stufe 6b); "pro" is also what a Pro Plus server's two-valued tier reads. */
export type PlanName = "free" | "pro" | "pro_plus";

/** A plan that can be bought. */
export type PaidPlan = "pro" | "pro_plus";

/** How often a subscription bills. */
export type BillingInterval = "month" | "year";

/** A guild's plan as the backend projects it: the standing, never who paid or with which account. */
export type GuildPlan = {
  tier: "free" | "pro";
  /** Which of the three plans; "pro_plus" only while three plans are in effect. */
  plan: PlanName;
  /** Whether three plans are in effect: Pro Plus is offered only then. */
  tiers_enabled: boolean;
  basis: "billing_not_enforced" | "complimentary" | "subscription";
  standing:
    | "no_subscription"
    | "ended"
    | "active"
    | "renewal_pending"
    | "payment_pending"
    | "canceling"
    | "payment_grace";
  access_until: number | null;
  trial_ends_at?: number;
  /** Set only while the current period's invoice is paid; never shown as "paid through" otherwise. */
  paid_through: number | null;
  active_subscription_count: number;
  can_subscribe: boolean;
  billing_review?: boolean;
  first_payment_pending?: boolean;
  is_billing_owner: boolean;
};

export type BillingGuild = { id: string; plan: GuildPlan };

export type RedirectTarget = { url: string };

/** The four settings the setup page changes, named as the bot names them. */
export type SetupFeature = "extraction" | "digest" | "onboarding" | "proactive";

/** Why Lyvure cannot use a channel for a feature, as the bot's `ChannelProblem`. */
export type ChannelProblem = "not_found" | "not_text" | "view_channel" | "send_messages" | "embed_links";

/** One concrete change, as the bot's `ChangeKind`. */
export type ChangeKind =
  | "extraction_on"
  | "extraction_off"
  | "digest_on"
  | "digest_update"
  | "digest_off"
  | "onboarding_on"
  | "onboarding_update"
  | "onboarding_off"
  | "proactive_on"
  | "proactive_off";

/** Four feature settings and a server language. A null channel disables the feature. */
export type SetupState = {
  extraction_channel_ids: string[];
  proactive_channel_ids: string[];
  digest_channel_id: string | null;
  digest_interval_seconds: number;
  onboarding_channel_id: string | null;
  /** Null follows the server language. Slash commands keep the caller's locale. */
  locale: SupportedLocale | null;
};

export type SetupHealth = {
  language: SupportedLocale;
  issues: Record<string, string[]>;
  review_days: number;
  show_thread_hint: boolean;
};

/** A channel a setting can name, with what stops each feature there (empty: nothing). */
export type SetupChannel = {
  id: string;
  name: string;
  kind: "text" | "news";
  problems: Record<SetupFeature, ChannelProblem[]>;
};

/** A server the user may manage, and whether Lyvure is in it. */
export type SetupGuild = ManageableGuild & {
  lyvure_present: boolean;
  summary?: { features: number; tier: PlanName; trial: boolean } | "unknown" | "disabled";
};

/** One server's setup as the page shows it. */
export type SetupView = {
  guild: ManageableGuild;
  /** The bot's fingerprint of the setup read; an apply against an older one is refused. */
  revision: string;
  state: SetupState;
  health: SetupHealth | null;
  channels: SetupChannel[];
  plan: {
    tier: PlanName;
    trial: boolean;
    allowed_features: SetupFeature[];
    capture_channel_limit: number | null;
  };
  /** Whether Lyvure posts a one-time notice in a channel it starts learning from. */
  capture_notice: boolean;
  digest_intervals: number[];
};

export type ChangeStatus = "applied" | "skipped" | "failed";

export type ChangeResult = {
  kind: ChangeKind;
  channel_id: string;
  interval_seconds: number | null;
  status: ChangeStatus;
  problems: ChannelProblem[];
};

export type ApplyResult = {
  outcome: "complete" | "partial" | "nothing_to_do";
  results: ChangeResult[];
  revision: string;
  state: SetupState;
  health: SetupHealth | null;
};

/**
 * The header every setup change carries. A cross-site form cannot set a
 * custom header, and the backend refuses a change without it.
 */
export const SETUP_REQUEST_HEADER = "X-Lyvure-Request";
export const SETUP_REQUEST_HEADER_VALUE = "setup";

/**
 * How long one attempt may take before it is abandoned. The backend's own
 * upstream calls are bounded well inside this, so a request still open after
 * it is one the browser would otherwise wait on indefinitely (a stalled
 * proxy, a dropped connection the OS has not noticed).
 */
const REQUEST_TIMEOUT_MS = 20_000;

/** One more attempt for a read that failed in transit, after this pause. */
const READ_RETRY_DELAY_MS = 800;

/**
 * Statuses a proxy answers while the backend restarts or is briefly
 * overloaded. A read that gets one is tried once more; any other status is
 * the backend's real answer.
 */
const TRANSIENT_STATUSES: ReadonlySet<number> = new Set([502, 503, 504]);

/** The error code for a request that never got an answer. */
const NETWORK_UNREACHABLE = "network_unreachable";

/** The error code for an answer that arrived but is not what the backend sends. */
const MALFORMED_RESPONSE = "error_generic";

/** Match the web service's upstream limit. Count bytes after HTTP decompression. */
const MAX_RESPONSE_BYTES = 8 * 1024 * 1024;
const INVALID_BODY = Symbol("invalid body");

type Attempt = { kind: "response"; response: Response; body: unknown } | { kind: "unreachable" };

/**
 * Grow a single buffer geometrically. A split code point or a missing
 * Content-Length must not change the result. A transport error still
 * belongs to the attempt, even after the response headers arrived.
 */
async function readJson(response: Response): Promise<unknown> {
  if (response.status === 204) return undefined;
  if (!response.body) return INVALID_BODY;
  const reader = response.body.getReader();
  let bytes = new Uint8Array(0);
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const end = length + value.length;
      if (end > MAX_RESPONSE_BYTES) {
        void reader.cancel().catch(() => undefined);
        return INVALID_BODY;
      }
      if (end > bytes.length) {
        const larger = new Uint8Array(Math.min(MAX_RESPONSE_BYTES, Math.max(end, 2 * bytes.length)));
        larger.set(bytes);
        bytes = larger;
      }
      bytes.set(value, length);
      length = end;
    }
  } finally {
    reader.releaseLock();
  }
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, length)));
  } catch {
    return INVALID_BODY;
  }
}

async function attempt(path: string, init: RequestInit | undefined): Promise<Attempt> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(path, {
      ...init,
      credentials: "same-origin",
      headers: { Accept: "application/json", ...(init?.headers ?? {}) },
      signal: controller.signal,
    });
    // Keep the abort signal active until the last byte.
    return { kind: "response", response, body: await readJson(response) };
  } catch {
    return { kind: "unreachable" };
  } finally {
    clearTimeout(timer);
  }
}

function pause(milliseconds: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/**
 * Send one request and read its JSON body, or the backend's error code.
 *
 * Reads (no method given, so GET) are tried at most twice: once more after a
 * transport failure or a transient proxy status. Writes are sent exactly
 * once -- a checkout or a logout that may already have reached the backend is
 * not this module's to repeat.
 */
async function request(
  path: string,
  init?: RequestInit,
): Promise<ApiResult<unknown>> {
  const isRead = init?.method === undefined;
  let outcome = await attempt(path, init);
  const transient =
    outcome.kind === "unreachable" || TRANSIENT_STATUSES.has(outcome.response.status);
  if (isRead && transient) {
    await pause(READ_RETRY_DELAY_MS);
    outcome = await attempt(path, init);
  }
  if (outcome.kind === "unreachable") {
    return { kind: "error", code: NETWORK_UNREACHABLE };
  }
  const { response, body } = outcome;

  if (response.status === 204) {
    return { kind: "ok", value: undefined };
  }

  if (body === INVALID_BODY) {
    return { kind: "error", code: MALFORMED_RESPONSE };
  }

  if (!response.ok) {
    const code =
      typeof body === "object" && body !== null && typeof (body as { error?: unknown }).error === "string"
        ? (body as { error: string }).error
        : "error_generic";
    const minutes = typeof body === "object" && body !== null ? (body as { minutes?: unknown }).minutes : undefined;
    // Only a small whole number is ever shown: the checkout's lifetime is at most a day.
    if (code === "checkout_in_progress" && typeof minutes === "number" && Number.isSafeInteger(minutes) && minutes >= 1 && minutes <= 1440) {
      return { kind: "error", code, minutes };
    }
    return { kind: "error", code };
  }
  return { kind: "ok", value: body };
}

/** Send a request and accept its answer only if `parse` recognises it. */
export async function requestParsed<T>(
  path: string,
  parse: (value: unknown) => T | null,
  init?: RequestInit,
): Promise<ApiResult<T>> {
  const result = await request(path, init);
  if (result.kind === "error") {
    return result;
  }
  const value = parse(result.value);
  return value === null ? { kind: "error", code: MALFORMED_RESPONSE } : { kind: "ok", value };
}

export function fetchCurrentUser(): Promise<ApiResult<CurrentUser>> {
  return requestParsed("/api/me", parseCurrentUser);
}

export function fetchManageableGuilds(): Promise<ApiResult<ManageableGuild[]>> {
  return requestParsed("/api/guilds", parseManageableGuilds);
}

export function fetchBillingGuilds(): Promise<ApiResult<BillingGuild[]>> {
  return requestParsed("/api/billing/guilds", parseBillingGuilds);
}

/** Every server the user may manage, and whether Lyvure is in each. */
export function fetchSetupGuilds(): Promise<ApiResult<SetupGuild[]>> {
  return requestParsed("/api/setup/guilds?summary=true", parseSetupGuilds);
}

/** The setup path of one server, or null for an ID that is not a snowflake. */
function setupPath(guildId: string, suffix = ""): string | null {
  return isSnowflake(guildId) ? `/api/setup/guilds/${guildId}${suffix}` : null;
}

/** One server's current setup, its channels and its plan. */
export function fetchSetupView(guildId: string): Promise<ApiResult<SetupView>> {
  const path = setupPath(guildId);
  if (path === null) {
    return Promise.resolve({ kind: "error", code: "invalid_request" });
  }
  return requestParsed(path, (value) => parseSetupView(value, guildId));
}

/**
 * Ask for `desired` to become the server's setup, if it is still at `revision`.
 *
 * Sent exactly once, like every write. A `setup_stale` error means someone
 * changed the setup since the page read it, and nothing was written.
 */
export function applySetup(
  guildId: string,
  revision: string,
  desired: SetupState,
): Promise<ApiResult<ApplyResult>> {
  const path = setupPath(guildId, "/apply");
  if (path === null) {
    return Promise.resolve({ kind: "error", code: "invalid_request" });
  }
  return requestParsed(path, parseApplyResult, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      [SETUP_REQUEST_HEADER]: SETUP_REQUEST_HEADER_VALUE,
    },
    body: JSON.stringify({ expected_revision: revision, desired }),
  });
}

function postForRedirect(path: string, guildId: string): Promise<ApiResult<RedirectTarget>> {
  // application/json on purpose: the backend refuses anything a cross-site
  // form could send, and this is the content type a form cannot. The answer
  // must be a Stripe-hosted page (lib/apiShapes.isBillingRedirectUrl), so a
  // compromised or misconfigured backend still cannot turn "Upgrade" into a
  // redirect somewhere else.
  return requestParsed(path, parseRedirectTarget, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ guild_id: guildId }),
  });
}

/** What a checkout buys: a plan and an interval, never a price -- the backend maps them. */
export type CheckoutChoice = { plan: PaidPlan; interval: BillingInterval };

/**
 * Ask the backend for a Stripe-hosted checkout for one guild; the guild is re-checked server-side.
 *
 * Without a choice the body is the guild alone, which the backend reads as
 * Pro, monthly. A checkout already in progress must finish or expire.
 */
export function startCheckout(guildId: string, choice?: CheckoutChoice): Promise<ApiResult<RedirectTarget>> {
  if (choice === undefined) {
    return postForRedirect("/api/billing/checkout", guildId);
  }
  return requestParsed("/api/billing/checkout", parseRedirectTarget, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      guild_id: guildId,
      plan: choice.plan,
      interval: choice.interval,
    }),
  });
}

/** Request the payer's portal for a server the payer currently manages. */
export function openBillingPortal(guildId: string): Promise<ApiResult<RedirectTarget>> {
  return postForRedirect("/api/billing/portal", guildId);
}

export async function logout(): Promise<ApiResult<void>> {
  // POST, not GET: a logout reachable by navigation is a logout any page can
  // trigger with an <img> tag.
  const result = await request("/api/auth/logout", { method: "POST" });
  return result.kind === "error" ? result : { kind: "ok", value: undefined };
}

/** Build the CDN URL for a guild icon whose hash the backend already validated. */
export function guildIconUrl(guild: ManageableGuild): string | null {
  return guild.icon
    ? `https://cdn.discordapp.com/icons/${guild.id}/${guild.icon}.png?size=64`
    : null;
}

/**
 * The first letter of a server's name, for the placeholder when it has no
 * icon: one whole grapheme (an accented letter or a joined emoji is never cut
 * in half), skipping leading marks and punctuation; "?" when there is none.
 */
export function guildInitial(name: string): string {
  // Not name[0]: an emoji or any astral-plane character is two UTF-16 code
  // units, and slicing one off renders as a replacement glyph.
  const parts =
    typeof Intl !== "undefined" && "Segmenter" in Intl
      ? Array.from(new Intl.Segmenter(undefined, { granularity: "grapheme" }).segment(name), (part) => part.segment)
      : Array.from(name);
  const first = parts.find((part) => /[\p{L}\p{N}\p{Extended_Pictographic}]/u.test(part));
  return first === undefined ? "?" : first.toUpperCase();
}
