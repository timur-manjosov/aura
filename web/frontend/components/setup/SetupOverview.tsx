"use client";

/**
 * The setup overview: every server the user may manage, whether Lyvure is in
 * it, its plan and how many of the four features are on.
 *
 * The first page carries optional badges from one bounded overview read.
 * No channel list or full setup is fetched until a server is opened.
 */

import { useCallback, useEffect, useState } from "react";

import { GuildCard, GuildGrid } from "@/components/dashboard/GuildCard";
import type { GuildLine } from "@/components/dashboard/GuildCard";
import { OverviewSummary } from "@/components/dashboard/OverviewSummary";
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
  guildIconUrl,
  guildInitial,
  type CurrentUser,
  type SetupGuild,
} from "@/lib/api";
import { cleanDisplayText } from "@/lib/displayText";
import { PLAN_NAME_KEYS } from "@/lib/planText";
import { setupErrorKey } from "@/lib/setupErrors";
import { inviteUrl } from "@/lib/site";

import { SetupShell, SignedOutNotice } from "./SetupShell";
import styles from "./setup.module.css";

/** The areas a present server's card links to directly; its setup is the card's main action. */
const CARD_AREAS: readonly GuildSection[] = ["knowledge", "review", "data", "plan"];

/** No servers yet: the list's input while the page loads or is signed out. */
const NO_GUILDS: readonly SetupGuild[] = [];

const PRESENCE_FILTERS = {
  guilds_with: (guild: SetupGuild) => guild.lyvure_present,
  guilds_without: (guild: SetupGuild) => !guild.lyvure_present,
};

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
  const load = useCallback(async () => {
    setState({ status: "loading" });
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

  const setupDisabled = state.status === "ready" && state.guilds.some((guild) => guild.summary === "disabled");
  const invite = inviteUrl();
  const user = state.status === "ready" ? state.user : null;
  const guilds = state.status === "ready" ? state.guilds : NO_GUILDS;
  const list = useGuildList(guilds, PRESENCE_FILTERS);
  const present = guilds.filter((guild) => guild.lyvure_present).length;

  return (
    <SetupShell user={user} onSignedOut={() => setState({ status: "signed-out" })}>
      <header className={styles.directory}>
        <div>
          <p className="eyebrow">{translate("setup_overview_heading")}</p>
          <h1>{translate("my_servers")}</h1>
          <p className={styles.muted}>{translate("dashboard_lead")}</p>
        </div>
        {guilds.length > 0 && (
          <OverviewSummary label={translate("overview_summary_label")} figures={[
            { key: "servers", label: translate("nav_app_servers"), value: guilds.length },
            { key: "present", label: translate("guilds_with"), value: present },
            { key: "absent", label: translate("guilds_without"), value: guilds.length - present },
          ]} />
        )}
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
            <GuildGrid compact={list.compact}>
              {list.shown.map((guild, order) => {
                const status = guild.summary;
                const lines: GuildLine[] = [];
                if (!guild.lyvure_present) {
                  if (invite === null) {
                    lines.push({ text: translate("setup_lyvure_absent_hint"), tone: "plain" });
                  }
                } else if (status === "unknown" || status === undefined) {
                  lines.push({ text: translate("setup_features_unknown"), tone: "plain" });
                }
                const plan = typeof status === "object" ? status : null;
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
                      present: guild.lyvure_present,
                      label: translate(guild.lyvure_present ? "guild_status_present" : "guild_status_absent"),
                    }}
                    compactStatus={plan ? translate("setup_features_count", { count: plan.features }) : undefined}
                    badge={
                      plan === null
                        ? null
                        : {
                            label: translate(plan.trial ? "setup_trial_badge" : PLAN_NAME_KEYS[plan.tier]),
                            tone: plan.tier === "free" ? "neutral" : "accent",
                          }
                    }
                    lines={lines}
                    areaLinks={guild.lyvure_present ? { guildId: guild.id, sections: CARD_AREAS } : undefined}
                    primaryAction={
                      guild.lyvure_present ? (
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
