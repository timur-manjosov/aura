"use client";

/**
 * "/": the landing page for visitors, the dashboard for a signed-in admin.
 *
 * Both live at one address because the backend returns every browser here
 * -- after Discord login, after Stripe Checkout (`/?checkout=...`) and from
 * the billing portal -- and that target is backend configuration this
 * frontend does not change. The page asks the backend who it is talking to
 * and picks the view: the landing page while that question is open and for
 * a visitor without a session; the dashboard (servers, plans, the one
 * billing action that fits each) once signed in. A Stripe return shows the
 * dashboard's loading state instead of the landing page, since a session is
 * all but certain there.
 *
 * One client component for the logic on purpose. Everything on the
 * dashboard depends on a session cookie the server component tree cannot
 * read without forwarding headers. The views themselves are presentational
 * components under components/.
 *
 * Billing never decides anything here. Whether a server may subscribe, who may
 * open the billing portal and what a plan is worth are all answered by the
 * backend (and by the bot behind it); this page only shows those answers and
 * sends the browser to the Stripe URL the backend returns. Plan information
 * failing to load leaves the server list intact -- signing in and seeing your
 * servers must not depend on billing being reachable.
 */

import { useCallback, useEffect, useMemo, useState } from "react";

import {
  fetchBillingGuilds,
  fetchCurrentUser,
  fetchManageableGuilds,
  guildIconUrl,
  guildInitial,
  logout,
  openBillingPortal,
  type CurrentUser,
  type GuildPlan,
  type ManageableGuild,
} from "@/lib/api";
import { BillingHelp } from "@/components/plan/BillingHelp";
import { AccountMenu } from "@/components/dashboard/AccountMenu";
import { GuildCard, GuildGrid } from "@/components/dashboard/GuildCard";
import type { GuildLine } from "@/components/dashboard/GuildCard";
import { GuildGridSkeleton } from "@/components/dashboard/GuildGridSkeleton";
import { GuildListMore, GuildListToolbar, useGuildList } from "@/components/dashboard/GuildListTools";
import { OverviewSummary, type SummaryFigure } from "@/components/dashboard/OverviewSummary";
import { guildSectionHref, type GuildSection } from "@/components/knowledge/GuildNav";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LandingPage } from "@/components/landing/LandingPage";
import { PageShell } from "@/components/site/PageShell";
import { Button, LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { EmptyState } from "@/components/ui/EmptyState";
import { Notice } from "@/components/ui/Notice";

import styles from "./page.module.css";
import { cleanDisplayText } from "@/lib/displayText";
import { planDescription } from "@/lib/planText";
import type { Translate } from "@/lib/locales";

type LoadState =
  | { status: "loading" }
  | { status: "anonymous" }
  | {
      status: "signed-in";
      user: CurrentUser;
      guilds: ManageableGuild[];
      // null: plan information could not be loaded; the list still renders.
      plans: Record<string, GuildPlan> | null;
    }
  | { status: "error"; code: string };

/** Backend error codes a billing action can return, mapped to their catalogue keys. */
const BILLING_ERROR_KEYS: Record<string, string> = {
  discord_unavailable: "error_discord_unavailable",
  guild_not_manageable: "error_guild_not_manageable",
  already_subscribed: "error_already_subscribed",
  nothing_to_buy: "error_nothing_to_buy",
  portal_unsafe: "plan_portal_unsafe",
  not_billing_owner: "error_not_billing_owner",
  payment_provider_unavailable: "error_payment_provider",
  payment_provider_error: "error_payment_provider",
  billing_unavailable: "billing_unavailable",
  rate_limited: "error_rate_limited",
};

/** Backend error codes a page load can return with their own message; anything else is generic. */
const LOAD_ERROR_KEYS: Record<string, string> = {
  discord_unavailable: "error_discord_unavailable",
  rate_limited: "error_rate_limited",
};

const CHECKOUT_NOTICES: Record<string, string> = {
  success: "checkout_success_notice",
  cancelled: "checkout_cancelled_notice",
};

/** The areas each server's card links to directly; its setup is the card's main action. */
const CARD_AREAS: readonly GuildSection[] = ["knowledge", "review", "data", "plan"];

/** Standings that ask the payer to look at billing. */
const ATTENTION_STANDINGS: ReadonlySet<GuildPlan["standing"]> = new Set([
  "payment_pending",
  "payment_grace",
  "renewal_pending",
]);

/** Whether a server's plan asks for a look: a payment to settle, or more than one subscription. */
function needsAttention(plan: GuildPlan): boolean {
  return plan.billing_review === true || ATTENTION_STANDINGS.has(plan.standing) || plan.active_subscription_count > 1;
}

/** The counts above the server list, from the plans already loaded. */
function summaryFigures(
  guilds: readonly ManageableGuild[],
  plans: Record<string, GuildPlan>,
  translate: Translate,
): SummaryFigure[] {
  const known = guilds.map((guild) => plans[guild.id]).filter((plan): plan is GuildPlan => plan !== undefined);
  if (known.length !== guilds.length) {
    return [{ key: "servers", label: translate("overview_stat_servers"), value: guilds.length }];
  }
  return [
    { key: "servers", label: translate("overview_stat_servers"), value: guilds.length },
    {
      key: "paid",
      label: translate("overview_stat_pro"),
      value: known.filter((plan) => plan.tier === "pro").length,
    },
    {
      key: "free",
      label: translate("overview_stat_free"),
      value: known.filter((plan) => plan.tier === "free").length,
    },
    {
      key: "attention",
      label: translate("overview_stat_attention"),
      value: known.filter(needsAttention).length,
      warning: true,
    },
  ];
}

/** Discord's longest display name; a longer one is cut rather than shown in a heading. */
const MAX_GREETING_NAME_LENGTH = 32;

/** The signed-in user's name as shown: display name, else username, cleaned; "" when neither is usable. */
function displayName(user: CurrentUser): string {
  return cleanDisplayText(user.global_name ?? user.username, "", MAX_GREETING_NAME_LENGTH);
}

/** The page state after a failed load: not being signed in is the ordinary first visit, not a failure. */
function stateAfterFailedLoad(code: string): LoadState {
  return code === "not_authenticated" ? { status: "anonymous" } : { status: "error", code };
}

/** Ask the backend who is signed in, which servers they manage and each server's plan. */
async function fetchPageState(): Promise<LoadState> {
  const me = await fetchCurrentUser();
  if (me.kind === "error") {
    return stateAfterFailedLoad(me.code);
  }

  const guilds = await fetchManageableGuilds();
  if (guilds.kind === "error") {
    return stateAfterFailedLoad(guilds.code);
  }

  let plans: Record<string, GuildPlan> | null = null;
  if (guilds.value.length > 0) {
    const billing = await fetchBillingGuilds();
    if (billing.kind === "ok") {
      plans = Object.fromEntries(billing.value.map((entry) => [entry.id, entry.plan]));
    }
  } else {
    plans = {};
  }
  return { status: "signed-in", user: me.value, guilds: guilds.value, plans };
}

export default function HomePage() {
  const { locale, translate } = useTranslation();
  const [state, setState] = useState<LoadState>({ status: "loading" });
  const [notice, setNotice] = useState<string | null>(null);
  const [busyGuild, setBusyGuild] = useState<string | null>(null);
  const [actionError, setActionError] = useState<{ guildId: string; key: string } | null>(null);
  // Whether this visit has seen a session, or is a Stripe return that all
  // but certainly has one. Until then a visitor sees the landing page while
  // the session is checked, and a failed check shows its error and retry on
  // top of the landing page rather than in place of it.
  const [expectSession, setExpectSession] = useState(false);

  // Read the checkout return parameter after mount, never during render: the
  // server does not have it, and reading it during render would make the
  // first client paint disagree with the HTML.
  useEffect(() => {
    const outcome = new URLSearchParams(window.location.search).get("checkout");
    if (outcome !== null && Object.hasOwn(CHECKOUT_NOTICES, outcome)) {
      setNotice(CHECKOUT_NOTICES[outcome]);
      setExpectSession(true);
    }
    if (outcome !== null) {
      // Drop the parameter so a reload does not show the notice again.
      window.history.replaceState(null, "", window.location.pathname);
    }
  }, []);

  const load = useCallback(async () => {
    setState({ status: "loading" });
    let next: LoadState;
    try {
      next = await fetchPageState();
    } catch {
      // lib/api returns every failure as a value, so reaching this is a bug
      // in the page itself; it must still end in the error view with its
      // retry, never in a loading state that never ends or an unhandled
      // rejection.
      next = { status: "error", code: "error_generic" };
    }
    if (next.status === "signed-in") {
      setExpectSession(true);
    }
    setState(next);
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const signOut = useCallback(async () => {
    setNotice(null);
    await logout();
    setState({ status: "anonymous" });
  }, []);

  const redirectForBilling = useCallback(
    async (guildId: string, action: typeof openBillingPortal) => {
      setBusyGuild(guildId);
      setActionError(null);
      const result = await action(guildId);
      if (result.kind === "ok") {
        // A top-level navigation: Stripe's hosted pages do not run in a frame.
        window.location.assign(result.value.url);
        return;
      }
      setBusyGuild(null);
      setActionError({ guildId, key: BILLING_ERROR_KEYS[result.code] ?? "error_generic" });
    },
    [],
  );

  const allGuilds = useMemo(() => (state.status === "signed-in" ? state.guilds : []), [state]);
  const plans = state.status === "signed-in" ? state.plans : null;
  const filters = useMemo<Partial<Record<string, (guild: ManageableGuild) => boolean>>>(() => plans ? {
    overview_stat_free: (guild: ManageableGuild) => plans[guild.id]?.tier === "free",
    overview_stat_pro: (guild: ManageableGuild) => plans[guild.id]?.tier === "pro",
  } : {}, [plans]);
  const list = useGuildList<ManageableGuild>(allGuilds, filters);

  const anyFreeGuild =
    state.status === "signed-in" &&
    state.plans !== null &&
    Object.values(state.plans).some((plan) => plan.tier === "free");

  const loadError =
    state.status === "error" ? (
      <Notice tone="danger" live>
        <span>{translate(LOAD_ERROR_KEYS[state.code] ?? "error_generic")}</span>
        <Button size="small" onClick={() => void load()}>
          {translate("retry_button")}
        </Button>
      </Notice>
    ) : null;

  if (state.status === "anonymous" || !expectSession) {
    return (
      <PageShell>
        {loadError && <Container className={styles.banner}>{loadError}</Container>}
        <LandingPage />
      </PageShell>
    );
  }

  const headerAction =
    state.status === "signed-in" ? (
      <AccountMenu
        name={displayName(state.user)}
        onSignOut={() => void signOut()}
      />
    ) : undefined;

  return (
    <PageShell headerAction={headerAction} mode="app">
      <Container className={styles.dashboard}>
        <header className={`${styles.header} enter`}>
          <div>
            <p className="eyebrow">{translate("my_servers")}</p>
            <h1>
              {state.status === "signed-in" && displayName(state.user) !== ""
                ? translate("dashboard_greeting", { name: displayName(state.user) })
                : translate("dashboard_heading")}
            </h1>
            <p className={styles.lead}>{translate("dashboard_lead")}</p>
          </div>
          {state.status === "signed-in" && state.plans !== null && state.guilds.length > 0 && (
            <OverviewSummary
              label={translate("overview_summary_label")}
              figures={summaryFigures(state.guilds, state.plans, translate)}
            />
          )}
        </header>

        {notice !== null && (
          <Notice tone={notice === "checkout_success_notice" ? "success" : "info"} live>
            {translate(notice)}
            {notice === "checkout_cancelled_notice" && <> {translate("plan_country_restriction")}</>}
          </Notice>
        )}

        {state.status === "loading" && <GuildGridSkeleton label={translate("loading")} />}

        {loadError}

        {state.status === "signed-in" && (
          <section className={styles.guilds} aria-labelledby="guilds-heading">
            <h2 className="visually-hidden" id="guilds-heading">{translate("guilds_heading")}</h2>
            {state.plans === null && <Notice tone="warning">{translate("billing_unavailable")}</Notice>}
            {state.guilds.length > 0 && <GuildListToolbar total={state.guilds.length} list={list} />}
            {state.guilds.length === 0 ? (
              <EmptyState title={translate("guilds_empty_title")} body={translate("guilds_empty_body")}>
                <LinkButton href="/setup">{translate("my_servers")}</LinkButton>
              </EmptyState>
            ) : list.shown.length === 0 ? (
              <p className={styles.lead} role="status">
                {translate("guilds_filter_empty")}
              </p>
            ) : (
              <GuildGrid compact={list.compact}>
                {list.shown.map((guild, order) => {
                  const plan = state.plans?.[guild.id] ?? null;
                  const description = plan ? planDescription(plan, translate, locale) : null;
                  const busy = busyGuild === guild.id;
                  const lines: GuildLine[] = [];
                  if (!plan && state.plans !== null) {
                    lines.push({ text: translate("billing_unavailable"), tone: "warning" });
                  }
                  if (description) {
                    lines.push({
                      text: description,
                      tone: plan && needsAttention(plan) ? "warning" : "plain",
                    });
                  }
                  if (plan && plan.active_subscription_count > 1) {
                    lines.push({
                      text: translate("plan_multiple_subscriptions", { count: plan.active_subscription_count }),
                      tone: "warning",
                    });
                  }
                  if (actionError?.guildId === guild.id) {
                    lines.push({ text: translate(actionError.key), tone: "danger" });
                  }
                  const shownName = cleanDisplayText(guild.name, translate("guild_name_fallback"));
                  return (
                    <GuildCard
                      key={guild.id}
                      order={order}
                      name={guild.name}
                      fallbackName={translate("guild_name_fallback")}
                      iconUrl={guildIconUrl(guild)}
                      iconAlt={translate("guild_icon_alt", { name: shownName })}
                      initial={guildInitial(shownName)}
                      // The backend lists only servers Lyvure is a member of.
                      presence={{ present: true, label: translate("guild_status_present") }}
                      badge={
                        plan
                          ? {
                              label: translate(
                                plan.plan === "pro_plus"
                                  ? "plan_badge_pro_plus"
                                  : plan.tier === "pro"
                                    ? "plan_badge_pro"
                                    : "plan_badge_free",
                              ),
                              tone: plan.tier === "pro" ? "accent" : "neutral",
                            }
                          : null
                      }
                      lines={lines}
                      areaLinks={{ guildId: guild.id, sections: CARD_AREAS }}
                      primaryAction={
                        <LinkButton size="small" href={`/setup?guild=${guild.id}`}>
                          {translate("setup_nav_link")}
                        </LinkButton>
                      }
                      secondaryActions={
                        <>
                          {plan?.can_subscribe && (
                            // Stufe 6b: buying happens on the server's plan
                            // page, where plan and interval are chosen.
                            <LinkButton variant="secondary" size="small" href={guildSectionHref(guild.id, "plan")}>
                              {translate("choose_plan_button")}
                            </LinkButton>
                          )}
                          {plan?.is_billing_owner && (
                            <Button
                              variant="secondary"
                              size="small"
                              disabled={busyGuild !== null}
                              onClick={() => void redirectForBilling(guild.id, openBillingPortal)}
                            >
                              {translate(busy ? "redirecting" : "manage_billing_button")}
                            </Button>
                          )}
                        </>
                      }
                    />
                  );
                })}
              </GuildGrid>
            )}
            {anyFreeGuild && <p className={styles.lead}>{translate("pro_features_note")}</p>}
            <GuildListMore remaining={list.remaining} onMore={list.showMore} />
            <BillingHelp />
          </section>
        )}
      </Container>
    </PageShell>
  );
}
