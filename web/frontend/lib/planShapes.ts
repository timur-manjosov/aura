/**
 * The plan page's answer, checked field by field (Stufe 6b).
 *
 * Like lib/apiShapes: an answer that is not exactly what the backend sends is
 * no answer, so a misbehaving backend shows a generic error rather than a
 * page built from guesses. Amounts are minor units as Stripe holds them; the
 * page formats them, it never computes one.
 */

import type { BillingInterval, GuildPlan, PaidPlan } from "./api";
import { isOneOf, isRecord, isTimestampOrNull, parseGuildPlan } from "./apiShapes";

export const PAID_PLANS = ["pro", "pro_plus"] as const satisfies readonly PaidPlan[];
export const BILLING_INTERVALS = ["month", "year"] as const satisfies readonly BillingInterval[];

/** The currencies a price may be shown in; anything else is left out. */
export const SHOWN_CURRENCIES = ["eur", "usd"] as const;
export type ShownCurrency = (typeof SHOWN_CURRENCIES)[number];

/** The largest amount (minor units) the backend accepts from Stripe. */
const MAX_AMOUNT = 1_000_000;

/** One thing a server can buy now. */
export type PlanOffer = {
  plan: PaidPlan;
  interval: BillingInterval;
  /** Present and true only while the founder price is on sale. */
  founder: boolean;
  amounts: Partial<Record<ShownCurrency, number>>;
};

export type PendingChange = { plan: PaidPlan; at: number };

/** The caller's own subscription: shown only to the person who pays. */
export type OwnSubscription = {
  plan: PaidPlan | null;
  interval: BillingInterval | null;
  current_period_end: number;
  cancel_at: number | null;
  pending_change: PendingChange | null;
  /** The existing plan remains active while Stripe settles the upgrade. */
  upgrade_payment_pending: boolean;
};

export type PlanUsage = { month_used: number; month_limit: number; resets_at: number };

export type PlanActions = {
  buy: boolean;
  upgrade: boolean;
  downgrade: boolean;
  cancel_downgrade: boolean;
  cancel: boolean;
};

export type PlanPage = {
  plan: GuildPlan;
  usage: PlanUsage | null;
  /** null: the prices cannot be read now; plans are named without amounts and nothing is sold. */
  offers: PlanOffer[] | null;
  /** The founder window's end, only while it is open. */
  founder_until: number | null;
  own_subscription: OwnSubscription | null;
  own_subscription_unavailable: boolean;
  checkout_countries_unconfirmed?: boolean;
  actions: PlanActions;
};

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function isTimestamp(value: unknown): value is number {
  return isTimestampOrNull(value) && value !== null;
}

function parseAmounts(value: unknown): PlanOffer["amounts"] | null {
  if (!isRecord(value)) {
    return null;
  }
  const amounts: PlanOffer["amounts"] = {};
  for (const [currency, amount] of Object.entries(value)) {
    if (typeof amount !== "number" || !Number.isSafeInteger(amount) || amount <= 0 || amount > MAX_AMOUNT) {
      return null;
    }
    if (isOneOf(currency, SHOWN_CURRENCIES)) {
      amounts[currency] = amount;
    }
  }
  return amounts.eur === undefined ? null : amounts;
}

function parseOffer(value: unknown): PlanOffer | null {
  if (!isRecord(value) || !isOneOf(value.plan, PAID_PLANS) || !isOneOf(value.interval, BILLING_INTERVALS)) {
    return null;
  }
  if (value.founder !== undefined && value.founder !== true) {
    return null;
  }
  const amounts = parseAmounts(value.amounts);
  if (amounts === null) {
    return null;
  }
  return { plan: value.plan, interval: value.interval, founder: value.founder === true, amounts };
}

function parseOwn(value: unknown): OwnSubscription | null | undefined {
  if (value === null) {
    return null;
  }
  if (!isRecord(value)) {
    return undefined;
  }
  const { plan, interval, current_period_end, cancel_at, pending_change } = value;
  // Absent from a backend older than this field: nothing pending.
  const upgradePaymentPending = value.upgrade_payment_pending ?? false;
  if (typeof upgradePaymentPending !== "boolean") {
    return undefined;
  }
  if (
    !(plan === null || isOneOf(plan, PAID_PLANS)) ||
    !(interval === null || isOneOf(interval, BILLING_INTERVALS)) ||
    !isTimestamp(current_period_end) ||
    !isTimestampOrNull(cancel_at)
  ) {
    return undefined;
  }
  let pending: PendingChange | null = null;
  if (pending_change !== null) {
    if (!isRecord(pending_change) || !isOneOf(pending_change.plan, PAID_PLANS) || !isTimestamp(pending_change.at)) {
      return undefined;
    }
    pending = { plan: pending_change.plan, at: pending_change.at };
  }
  return {
    plan,
    interval,
    current_period_end,
    cancel_at,
    pending_change: pending,
    upgrade_payment_pending: upgradePaymentPending,
  };
}

/** The plan page, or null when the answer is not one. */
export function parsePlanPage(value: unknown): PlanPage | null {
  if (!isRecord(value)) {
    return null;
  }
  const plan = parseGuildPlan(value.plan);
  const own = parseOwn(value.own_subscription);
  const actions = value.actions;
  if (
    plan === null ||
    own === undefined ||
    typeof value.own_subscription_unavailable !== "boolean" ||
    !isRecord(actions) ||
    (value.checkout_countries_unconfirmed !== undefined &&
      (value.checkout_countries_unconfirmed !== true || actions.buy !== false)) ||
    !["buy", "upgrade", "downgrade", "cancel_downgrade", "cancel"].every((key) => typeof actions[key] === "boolean")
  ) {
    return null;
  }
  let usage: PlanUsage | null = null;
  if (value.usage !== null) {
    const raw = value.usage;
    if (!isRecord(raw) || !isCount(raw.month_used) || !isCount(raw.month_limit) || !isTimestamp(raw.resets_at)) {
      return null;
    }
    usage = { month_used: raw.month_used, month_limit: raw.month_limit, resets_at: raw.resets_at };
  }
  let offers: PlanOffer[] | null = null;
  if (value.offers !== null) {
    if (!Array.isArray(value.offers) || value.offers.length > PAID_PLANS.length * BILLING_INTERVALS.length) {
      return null;
    }
    offers = [];
    for (const raw of value.offers) {
      const offer = parseOffer(raw);
      if (offer === null) {
        return null;
      }
      offers.push(offer);
    }
  }
  const founderUntil = value.founder_until === undefined ? null : value.founder_until;
  if (!isTimestampOrNull(founderUntil)) {
    return null;
  }
  return {
    plan,
    usage,
    offers,
    founder_until: founderUntil,
    own_subscription: own,
    own_subscription_unavailable: value.own_subscription_unavailable,
    ...(value.checkout_countries_unconfirmed ? { checkout_countries_unconfirmed: true } : {}),
    actions: {
      buy: actions.buy === true,
      upgrade: actions.upgrade === true,
      downgrade: actions.downgrade === true,
      cancel_downgrade: actions.cancel_downgrade === true,
      cancel: actions.cancel === true,
    },
  };
}

export type PlanChangeResult =
  | { status: "upgrade_requested" }
  | { status: "upgrade_sync_pending" }
  | { status: "downgrade_planned"; at: number }
  | { status: "downgrade_cancelled" };

/** A plan change's answer, or null when it is not one. */
export function parsePlanChange(value: unknown): PlanChangeResult | null {
  if (!isRecord(value)) {
    return null;
  }
  if (
    value.status === "upgrade_requested" ||
    value.status === "upgrade_sync_pending" ||
    value.status === "downgrade_cancelled"
  ) {
    return { status: value.status };
  }
  if (value.status === "downgrade_planned" && isTimestamp(value.at)) {
    return { status: "downgrade_planned", at: value.at };
  }
  return null;
}
