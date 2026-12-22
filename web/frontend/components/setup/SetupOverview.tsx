"use client";

/**
 * The setup overview: every server the user may manage, whether Aura is in
 * it, its plan and how many of the four features are on.
 *
 * The status of each server comes from the same read the setup page makes,
 * one server after another with at most two at a time and for at most
 * `STATUS_LOOKUP_LIMIT` servers, so a long server list costs a bounded number
 * of requests. A server beyond the limit, or whose read fails, simply shows
 * no status; the list itself never depends on it. When the bot reports that
 * web setup is switched off, the lookups stop and the page says so once.
 */

import { useCallback, useEffect, useState } from "react";

import { GuildCard, GuildGrid } from "@/components/dashboard/GuildCard";
import type { GuildLine } from "@/components/dashboard/GuildCard";
import { GuildGridSkeleton } from "@/components/dashboard/GuildGridSkeleton";
import { GuildListMore, GuildListToolbar, useGuildList } from "@/components/dashboard/GuildListTools";
import type { GuildSection } from "@/components/knowledge/GuildNav";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button, LinkButton } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { Notice } from "@/components/ui/Notice";
import {
  fetchCurrentUser,
  fetchSetupGuilds,
  fetchSetupView,
  guildIconUrl,
  guildInitial,
  type CurrentUser,
  type SetupGuild,
  type SetupView,
} from "@/lib/api";
import { cleanDisplayText } from "@/lib/displayText";
import { PLAN_NAME_KEYS } from "@/lib/planText";
import { featuresOn } from "@/lib/setupChanges";
import { setupErrorKey } from "@/lib/setupErrors";
import { inviteUrl } from "@/lib/site";

import { SetupShell, SignedOutNotice } from "./SetupShell";
import styles from "./setup.module.css";

/** The most servers whose status the overview reads. */
const STATUS_LOOKUP_LIMIT = 12;

/** How many status reads run at once. */
const STATUS_LOOKUP_CONCURRENCY = 2;

/** The areas a present server's card links to directly; its setup is the card's main action. */
const CARD_AREAS: readonly GuildSection[] = ["knowledge", "review", "data", "plan"];

/** No servers yet: the list's input while the page loads or is signed out. */
const NO_GUILDS: readonly SetupGuild[] = [];

type GuildStatus = { featuresOn: number; plan: SetupView["plan"] } | "unknown";

type OverviewState =
  | { status: "loading" }
  | { status: "signed-out" }
  | { status: "error"; code: string }
  | { status: "ready"; user: CurrentUser; guilds: SetupGuild[] };

async function loadOverview(): Promise<OverviewState> {
  const me = await fetchCurrentUser();
  if (me.kind === "error") {
    return me.code === "not_authenticated" ? { status: "signed-out" } : { status: "error", code: me.code };
  }
  const guilds = await fetchSetupGuilds();
  if (guilds.kind === "error") {
    return guilds.code === "not_authenticated"
      ? { status: "signed-out" }
      : { status: "error", code: guilds.code };
  }
  return { status: "ready", user: me.value, guilds: guilds.value };
}

export function SetupOverview() {
  const { translate } = useTranslation();
  const [state, setState] = useState<OverviewState>({ status: "loading" });
  const [statuses, setStatuses] = useState<Record<string, GuildStatus>>({});
  const [setupDisabled, setSetupDisabled] = useState(false);

  const load = useCallback(async () => {
    setState({ status: "loading" });
    setStatuses({});
    setSetupDisabled(false);
    let next: OverviewState;
    try {
      next = await loadOverview();
    } catch {
      next = { status: "error", code: "error_generic" };
    }
    setState(next);
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Read each present server's setup, a bounded number and a few at a time.
  useEffect(() => {
    if (state.status !== "ready") {
      return;
    }
    let cancelled = false;
    const queue = state.guilds.filter((guild) => guild.aura_present).slice(0, STATUS_LOOKUP_LIMIT);
    const worker = async () => {
      for (let guild = queue.shift(); guild !== undefined && !cancelled; guild = queue.shift()) {
        const answer = await fetchSetupView(guild.id);
        if (cancelled) {
          return;
        }
        if (answer.kind === "error" && answer.code === "setup_disabled") {
          cancelled = true;
          setSetupDisabled(true);
          return;
        }
        const status: GuildStatus =
          answer.kind === "ok"
            ? { featuresOn: featuresOn(answer.value.state), plan: answer.value.plan }
            : "unknown";
        const id = guild.id;
        setStatuses((previous) => ({ ...previous, [id]: status }));
      }
    };
    void Promise.all(Array.from({ length: STATUS_LOOKUP_CONCURRENCY }, worker));
    return () => {
      cancelled = true;
    };
  }, [state]);

  const invite = inviteUrl();
  const user = state.status === "ready" ? state.user : null;
  const list = useGuildList(state.status === "ready" ? state.guilds : NO_GUILDS);

  return (
    <SetupShell user={user} onSignedOut={() => setState({ status: "signed-out" })}>
      <header className={`${styles.header} enter`}>
        <h1>{translate("setup_overview_heading")}</h1>
        <p className={styles.muted}>{translate("setup_overview_lead")}</p>
      </header>

      {state.status === "loading" && <GuildGridSkeleton label={translate("loading")} />}
      {state.status === "signed-out" && <SignedOutNotice />}
      {state.status === "error" && (
        <Notice tone="danger" live>
          <span>{translate(setupErrorKey(state.code))}</span>
          <Button size="small" onClick={() => void load()}>
            {translate("retry_button")}
          </Button>
        </Notice>
      )}
      {setupDisabled && <Notice tone="info">{translate("setup_error_disabled")}</Notice>}

      {state.status === "ready" &&
        (state.guilds.length === 0 ? (
          <EmptyState
            title={translate("setup_overview_empty_title")}
            body={translate("setup_overview_empty_body")}
            imageAlt={translate("image_alt_empty")}
            headingLevel="h2"
          />
        ) : (
          <section className={styles.guildList} aria-labelledby="setup-guilds-heading">
          <h2 id="setup-guilds-heading" className="visually-hidden">
            {translate("guilds_heading")}
          </h2>
          <GuildListToolbar total={state.guilds.length} list={list} />
          {list.shown.length === 0 && (
            <p className={styles.muted} role="status">
              {translate("guilds_filter_empty")}
            </p>
          )}
          <GuildGrid>
            {list.shown.map((guild, order) => {
              const status = statuses[guild.id];
              const lines: GuildLine[] = [];
              if (!guild.aura_present) {
                if (invite === null) {
                  lines.push({ text: translate("setup_aura_absent_hint"), tone: "plain" });
                }
              } else if (status === "unknown") {
                lines.push({ text: translate("setup_features_unknown"), tone: "plain" });
              } else if (status !== undefined) {
                lines.push({
                  text: translate("setup_features_count", { count: status.featuresOn }),
                  tone: "plain",
                });
              }
              const plan = status !== undefined && status !== "unknown" ? status.plan : null;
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
                  presence={{
                    present: guild.aura_present,
                    label: translate(guild.aura_present ? "guild_status_present" : "guild_status_absent"),
                  }}
                  badge={
                    plan === null
                      ? null
                      : {
                          label: translate(plan.trial ? "setup_trial_badge" : PLAN_NAME_KEYS[plan.tier]),
                          tone: plan.tier === "free" ? "neutral" : "gold",
                        }
                  }
                  lines={lines}
                  areaLinks={guild.aura_present ? { guildId: guild.id, sections: CARD_AREAS } : undefined}
                  primaryAction={
                    guild.aura_present ? (
                      <LinkButton size="small" href={`/setup?guild=${guild.id}`}>
                        {translate("setup_open_button")}
                      </LinkButton>
                    ) : invite !== null ? (
                      <LinkButton size="small" variant="secondary" href={invite} external>
                        {translate("setup_invite_button")}
                      </LinkButton>
                    ) : undefined
                  }
                />
              );
            })}
          </GuildGrid>
          <GuildListMore remaining={list.remaining} onMore={list.showMore} />
          </section>
        ))}
    </SetupShell>
  );
}
