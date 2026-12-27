"use client";

/**
 * One server's plan: what it is on and why, this month's AI answers, the
 * three plans with what they include and cost, and the one action that fits
 * (Stufe 6b).
 *
 * Nothing here decides who may do what: the page shows the actions the
 * backend says are possible (`actions`), and the backend checks every one
 * again when it is sent. No price ID ever reaches the browser; a purchase
 * names a plan and an interval, a change names the server.
 *
 * Deliberately calm: no countdown, no "only N left", no preselected yearly
 * billing. A founder offer has an end date. Upgrades always explain what
 * happens to an existing founder price, even after the offer closes.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { KnowledgeFrame } from "@/components/knowledge/KnowledgeFrame";
import knowledgeStyles from "@/components/knowledge/knowledge.module.css";
import { useSignedInRead } from "@/components/knowledge/useSignedInRead";
import { BillingHelp } from "@/components/plan/BillingHelp";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { LoadingLine } from "@/components/ui/LoadingLine";
import { Notice } from "@/components/ui/Notice";
import {
  openBillingPortal,
  startCheckout,
  type ApiResult,
  type BillingInterval,
  type PaidPlan,
  type PlanName,
  type RedirectTarget,
} from "@/lib/api";
import { REFRESH_AFTER_CHANGE_ERROR, changePlan, fetchPlanPage, type PlanChange } from "@/lib/planApi";
import { PLAN_CALM_CODES, planErrorKey } from "@/lib/planErrors";
import { BILLING_INTERVALS, type PlanOffer, type PlanPage } from "@/lib/planShapes";
import { PLAN_ITEM_KEYS, PLAN_NAME_KEYS, formatAmount, formatDay, planDescription } from "@/lib/planText";
import { formatCount } from "@/lib/knowledgeText";

import styles from "./plan.module.css";

type Translate = (key: string, params?: Record<string, string | number>) => string;

const INTERVAL_KEYS: Readonly<Record<BillingInterval, string>> = {
  month: "plan_interval_month",
  year: "plan_interval_year",
};

const PER_INTERVAL_KEYS: Readonly<Record<BillingInterval, string>> = {
  month: "plan_price_per_month",
  year: "plan_price_per_year",
};

/** What the reader has asked for and not yet confirmed, or just done. */
type Pending =
  | { kind: "idle" }
  | { kind: "confirm"; change: PlanChange }
  | { kind: "concurrent"; minutes: number }
  | { kind: "busy" }
  | { kind: "done"; key: string; params?: Record<string, string> }
  | { kind: "error"; code: string; change?: PlanChange };

export function PlanView({ guildId }: { guildId: string }) {
  const { locale, translate } = useTranslation();
  const load = useCallback(() => fetchPlanPage(guildId), [guildId]);
  const { user, state, setState, reload } = useSignedInRead(load);
  const page = state.status === "ready" ? state.value : null;
  // Monthly unless the reader picks yearly: a longer commitment is never the default.
  const [interval, setInterval] = useState<BillingInterval>("month");
  const [pending, setPending] = useState<Pending>({ kind: "idle" });

  const redirect = useCallback(async (call: () => Promise<ApiResult<RedirectTarget>>) => {
    setPending({ kind: "busy" });
    const result = await call();
    if (result.kind === "ok") {
      // A top-level navigation: Stripe's hosted pages do not run in a frame.
      window.location.assign(result.value.url);
      return;
    }
    if (result.code === "checkout_in_progress" && result.minutes !== undefined) {
      setPending({ kind: "concurrent", minutes: result.minutes });
      return;
    }
    setPending({ kind: "error", code: result.code });
  }, []);

  const buy = useCallback(
    (plan: PaidPlan, chosen: BillingInterval) =>
      void redirect(() => startCheckout(guildId, { plan, interval: chosen })),
    [guildId, redirect],
  );

  const applyChange = useCallback(
    async (change: PlanChange) => {
      setPending({ kind: "busy" });
      const result = await changePlan(guildId, change);
      if (result.kind === "error") {
        setPending({ kind: "error", code: result.code, change });
        // A timeout can occur between creating the schedule and setting its phases.
        // Refresh the page state, never replay the write.
        if (REFRESH_AFTER_CHANGE_ERROR.has(result.code)) {
          await reload();
        }
        return;
      }
      const outcome = result.value;
      if (outcome.status === "downgrade_planned") {
        setPending({ kind: "done", key: "plan_done_downgrade", params: { date: formatDay(outcome.at, locale) } });
      } else if (outcome.status === "upgrade_sync_pending") {
        setPending({ kind: "done", key: "plan_upgrade_sync_pending" });
      } else if (outcome.status === "upgrade_requested") {
        setPending({ kind: "done", key: "plan_done_upgrade" });
      } else {
        setPending({ kind: "done", key: "plan_done_downgrade_cancelled" });
      }
      await reload();
    },
    [guildId, locale, reload],
  );

  return (
    <KnowledgeFrame
      guildId={guildId}
      section="plan"
      heading={translate("plan_page_heading")}
      lead={translate("plan_page_lead")}
      user={user}
      onSignedOut={() => setState({ status: "signed-out" })}
    >
      {state.status === "signed-out" && <SignedOutNotice />}
      {state.status === "loading" && <LoadingLine label={translate("loading")} />}
      {state.status === "error" && pending.kind === "done" && (
        <Notice tone="success" live>{translate(pending.key, pending.params)}</Notice>
      )}
      {state.status === "error" && (
        <Notice tone={PLAN_CALM_CODES.has(state.code) ? "info" : "danger"}>
          <span>{translate(planErrorKey(state.code))}</span>
          {!PLAN_CALM_CODES.has(state.code) && (
            <Button size="small" onClick={() => void reload()}>
              {translate("retry_button")}
            </Button>
          )}
        </Notice>
      )}
      {page !== null && (
        <PlanSections
          page={page}
          locale={locale}
          translate={translate}
          interval={page.own_subscription?.interval ?? interval}
          onInterval={setInterval}
          pending={pending}
          onBuy={buy}
          onAsk={(change) => setPending({ kind: "confirm", change })}
          onConfirm={(change) => void applyChange(change)}
          onDismiss={() => setPending({ kind: "idle" })}
          onOpenPortal={() => void redirect(() => openBillingPortal(guildId))}
        />
      )}
      {(page !== null || state.status === "error") && <BillingHelp />}
    </KnowledgeFrame>
  );
}

type SectionsProps = {
  page: PlanPage;
  locale: string;
  translate: Translate;
  interval: BillingInterval;
  onInterval: (interval: BillingInterval) => void;
  pending: Pending;
  onBuy: (plan: PaidPlan, interval: BillingInterval) => void;
  onAsk: (change: PlanChange) => void;
  onConfirm: (change: PlanChange) => void;
  onDismiss: () => void;
  onOpenPortal: () => void;
};

/** A schedule exists but its switch to Pro has not been confirmed. */
function unfinishedSwitch(page: PlanPage, pending: Pending): boolean {
  return (
    page.actions.cancel_downgrade &&
    page.own_subscription?.pending_change === null &&
    (pending.kind === "idle" ||
      (pending.kind === "error" &&
        (pending.change === "downgrade" || pending.change === "downgrade_cancel") &&
        REFRESH_AFTER_CHANGE_ERROR.has(pending.code)))
  );
}

function PlanSections(props: SectionsProps) {
  const { page, locale, translate, interval, onInterval, pending } = props;
  const current: PlanName = page.plan.plan;
  const own = page.own_subscription;
  const showProPlus = page.plan.tiers_enabled || current === "pro_plus";
  const plans: PlanName[] = showProPlus ? ["free", "pro", "pro_plus"] : ["free", "pro"];
  const busy = pending.kind === "busy";
  const feedback = useRef<HTMLDivElement>(null);
  const showFeedback = !busy && pending.kind !== "idle";
  useEffect(() => {
    // On a phone the action and its confirmation can be several screens apart.
    // Focus the explanation first so the next Tab reaches the confirm button.
    if (!showFeedback) return;
    feedback.current?.focus({ preventScroll: true });
    feedback.current?.scrollIntoView({ block: "nearest" });
  }, [pending, showFeedback]);

  return (
    <>
      <section className={knowledgeStyles.panel} aria-labelledby="plan-current">
        <h2 id="plan-current">{translate("plan_current_heading")}</h2>
        <p>
          <Badge tone={current === "free" ? "neutral" : "accent"}>{translate(PLAN_NAME_KEYS[current])}</Badge>
        </p>
        <CurrentReason page={page} locale={locale} translate={translate} />
        {own?.pending_change && (
          <p>
            {translate("plan_pending_change", {
              plan: translate(PLAN_NAME_KEYS[own.pending_change.plan]),
              date: formatDay(own.pending_change.at, locale),
            })}
          </p>
        )}
        {pending.kind === "idle" && unfinishedSwitch(page, pending) && (
          <Notice tone="info">{translate("plan_incomplete_downgrade")}</Notice>
        )}
        {own?.upgrade_payment_pending && !(pending.kind === "error" && pending.code === "upgrade_payment_pending") && (
          <Notice tone="info">{translate("plan_upgrade_payment_pending")}</Notice>
        )}
        {page.own_subscription_unavailable && <Notice tone="info">{translate("plan_own_unavailable")}</Notice>}
        {page.plan.is_billing_owner && (
          <Button variant="secondary" size="small" disabled={busy} onClick={props.onOpenPortal}>
            {translate(busy ? "redirecting" : "manage_billing_button")}
          </Button>
        )}
        {page.usage !== null && (
          <div className={styles.usage}>
            <p className={styles.usageLabel}>
              {translate("plan_usage_label", { date: formatDay(page.usage.resets_at, locale, true) })}
            </p>
            <p className={`${styles.usageValue} tabular`}>
              {translate("plan_usage_value", {
                used: formatCount(page.usage.month_used, locale),
                limit: formatCount(page.usage.month_limit, locale),
              })}
            </p>
            {/* The same numbers as a line; the words above carry them. */}
            <div className={styles.usageTrack} aria-hidden="true">
              <div
                className={styles.usageFill}
                style={{ transform: `scaleX(${usageShare(page.usage.month_used, page.usage.month_limit)})` }}
              />
            </div>
          </div>
        )}
      </section>

      {showFeedback && (
        <div ref={feedback} tabIndex={-1} className={styles.feedback}>
          <PendingNotice {...props} />
        </div>
      )}

      <section className={knowledgeStyles.panel} aria-labelledby="plan-choices">
        <h2 id="plan-choices">{translate("plan_choices_heading")}</h2>
        {own?.interval ? (
          <p className={knowledgeStyles.muted}>
            {translate("plan_interval_legend")} · {translate(INTERVAL_KEYS[interval])}
          </p>
        ) : (
          <fieldset className={styles.intervals}>
            <legend className={knowledgeStyles.muted}>{translate("plan_interval_legend")}</legend>
            {BILLING_INTERVALS.map((choice) => (
              <label key={choice} className={styles.interval}>
                <input
                  type="radio"
                  name="plan-interval"
                  value={choice}
                  checked={interval === choice}
                  onChange={() => onInterval(choice)}
                />
                <span>{translate(INTERVAL_KEYS[choice])}</span>
              </label>
            ))}
          </fieldset>
        )}
        {page.checkout_countries_unconfirmed && (
          <Notice tone="info">{translate("plan_checkout_countries_unconfirmed")}</Notice>
        )}
        {page.actions.buy && (
          <p className={knowledgeStyles.muted}>
            {translate("plan_country_restriction")} {translate("plan_checkout_total")}
          </p>
        )}
        {page.offers === null && <Notice tone="info">{translate("plan_prices_unavailable")}</Notice>}
        {page.founder_until !== null && (
          <p className={knowledgeStyles.muted}>
            {translate("plan_founder_window", { date: formatDay(page.founder_until, locale) })}
          </p>
        )}
        <ul className={styles.plans}>
          {plans.map((plan) => (
            <PlanCard key={plan} plan={plan} {...props} current={current} busy={busy} />
          ))}
        </ul>
      </section>

      {current !== "free" && page.actions.cancel && (
        <section className={knowledgeStyles.panel} aria-labelledby="plan-cancel">
          <h2 id="plan-cancel">{translate("plan_cancel_heading")}</h2>
          <p className={knowledgeStyles.muted}>{translate("plan_cancel_body")}</p>
          <div className={knowledgeStyles.actions}>
            <Button variant="secondary" size="small" disabled={busy} onClick={props.onOpenPortal}>
              {translate(busy ? "redirecting" : "plan_cancel_button")}
            </Button>
          </div>
        </section>
      )}
    </>
  );
}

function CurrentReason({ page, locale, translate }: { page: PlanPage; locale: string; translate: Translate }) {
  const { plan } = page;
  const reason = planDescription(plan, translate, locale);
  if (reason === null) {
    return plan.standing === "no_subscription" ? (
      <p className={knowledgeStyles.muted}>{translate("plan_page_standing_none")}</p>
    ) : null;
  }
  if (plan.billing_review) {
    return <Notice tone="info">{reason}</Notice>;
  }
  return <p className={knowledgeStyles.muted}>{reason}</p>;
}

function PendingNotice({ page, locale, translate, interval, pending, onConfirm, onDismiss }: SectionsProps) {
  const own = page.own_subscription;
  if (pending.kind === "done") {
    return (
      <Notice tone="success" live>
        {translate(pending.key, pending.params)}
      </Notice>
    );
  }
  if (pending.kind === "error") {
    if (unfinishedSwitch(page, pending)) {
      return <Notice tone="warning" live>{translate("plan_incomplete_downgrade")}</Notice>;
    }
    return (
      <Notice tone={["first_payment_pending", "upgrade_payment_pending"].includes(pending.code) ? "info" : "danger"} live>
        {translate(planErrorKey(pending.code))}
      </Notice>
    );
  }
  if (pending.kind === "concurrent") {
    return (
      <Notice tone="warning" live>
        <span>{translate("plan_concurrent_warning", { minutes: formatCount(pending.minutes, locale) })}</span>
        <span className={knowledgeStyles.actions}>
          <Button size="small" variant="secondary" onClick={onDismiss}>
            {translate("plan_dismiss")}
          </Button>
        </span>
      </Notice>
    );
  }
  if (pending.kind === "confirm") {
    const target = pending.change === "upgrade" ? "pro_plus" : "pro";
    const date = own === null ? "" : formatDay(own.current_period_end, locale);
    const body =
      pending.change === "upgrade"
        ? translate("plan_confirm_upgrade")
        : pending.change === "downgrade"
          ? translate("plan_confirm_downgrade", { date })
          : translate(own?.pending_change ? "plan_confirm_keep" : "plan_cancel_incomplete");
    const button =
      pending.change === "upgrade"
        ? "plan_upgrade_now"
        : pending.change === "downgrade"
          ? "plan_downgrade_confirm"
          : "plan_keep_confirm";
    return (
      <Notice tone="info" live>
        <span>
          {body}
          {pending.change === "upgrade" && <strong> {translate("plan_upgrade_founder_loss")}</strong>}
        </span>
        {pending.change !== "downgrade_cancel" && (
          <PriceLine
            plan={target}
            offer={offerFor(page, target, interval)}
            interval={interval}
            page={page}
            locale={locale}
            translate={translate}
          />
        )}
        <span className={knowledgeStyles.actions}>
          <Button size="small" onClick={() => onConfirm(pending.change)}>
            {translate(button)}
          </Button>
          <Button size="small" variant="secondary" onClick={onDismiss}>
            {translate("plan_dismiss")}
          </Button>
        </span>
      </Notice>
    );
  }
  return null;
}

function offerFor(page: PlanPage, plan: PlanName, interval: BillingInterval): PlanOffer | null {
  return page.offers?.find((offer) => offer.plan === plan && offer.interval === interval) ?? null;
}

function PlanCard({
  plan,
  current,
  busy,
  page,
  locale,
  translate,
  interval,
  onBuy,
  onAsk,
}: SectionsProps & { plan: PlanName; current: PlanName; busy: boolean }) {
  const offer = plan === "free" ? null : offerFor(page, plan, interval);
  const isCurrent = plan === current;

  let action = null;
  if (plan !== "free" && page.actions.buy && offer !== null) {
    action = (
      <Button size="small" disabled={busy} onClick={() => onBuy(plan, interval)}>
        {translate(busy ? "redirecting" : "plan_choose_button", { plan: translate(PLAN_NAME_KEYS[plan]) })}
      </Button>
    );
  } else if (plan === "pro_plus" && page.actions.upgrade) {
    action = (
      <Button size="small" disabled={busy} onClick={() => onAsk("upgrade")}>
        {translate("plan_upgrade_button")}
      </Button>
    );
  } else if (plan === "pro" && current === "pro_plus" && page.actions.downgrade) {
    action = (
      <Button size="small" variant="secondary" disabled={busy} onClick={() => onAsk("downgrade")}>
        {translate("plan_downgrade_button")}
      </Button>
    );
  } else if (plan === "pro_plus" && page.actions.cancel_downgrade) {
    action = (
      <Button size="small" variant="secondary" disabled={busy} onClick={() => onAsk("downgrade_cancel")}>
        {translate("plan_keep_button", { plan: translate(PLAN_NAME_KEYS[plan]) })}
      </Button>
    );
  }

  return (
    <li className={`${styles.planCard} ${isCurrent ? styles.current : ""}`}>
      <div className={styles.planHead}>
        <h3>{translate(PLAN_NAME_KEYS[plan])}</h3>
        {isCurrent && <Badge tone="accent">{translate("plan_current_marker")}</Badge>}
        {offer?.founder && <Badge>{translate("plan_founder_badge")}</Badge>}
      </div>
      <PriceLine plan={plan} offer={offer} interval={interval} page={page} locale={locale} translate={translate} />
      <ul className={styles.items}>
        {plan === "free" && page.plan.tiers_enabled && <li>{translate("plan_free_capture")}</li>}
        {PLAN_ITEM_KEYS[plan].map((key) => (
          <li key={key}>{translate(key)}</li>
        ))}
      </ul>
      {plan === "pro_plus" && page.actions.upgrade && <p>{translate("plan_upgrade_founder_loss")}</p>}
      {action !== null && <div className={knowledgeStyles.actions}>{action}</div>}
    </li>
  );
}

function PriceLine({
  plan,
  offer,
  interval,
  page,
  locale,
  translate,
}: {
  plan: PlanName;
  offer: PlanOffer | null;
  interval: BillingInterval;
  page: PlanPage;
  locale: string;
  translate: Translate;
}) {
  if (plan === "free") {
    return <p className={styles.price}>{translate("plan_price_free")}</p>;
  }
  if (page.offers === null || offer === null || offer.amounts.eur === undefined) {
    return <p className={knowledgeStyles.muted}>{translate("plan_price_unknown")}</p>;
  }
  return (
    <>
      <p className={styles.price}>
        {translate(PER_INTERVAL_KEYS[interval], { amount: formatAmount(offer.amounts.eur, "eur", locale) })}
      </p>
      {offer.amounts.usd !== undefined && (
        <p className={knowledgeStyles.muted}>
          {translate("plan_price_usd", { amount: formatAmount(offer.amounts.usd, "usd", locale) })}
        </p>
      )}
    </>
  );
}

/** How much of the month's answers is used, from 0 to 1; 0 for a limit of 0 or nonsense numbers. */
function usageShare(used: number, limit: number): number {
  if (!Number.isFinite(used) || !Number.isFinite(limit) || limit <= 0 || used <= 0) {
    return 0;
  }
  return Math.min(used / limit, 1);
}
