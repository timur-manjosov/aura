"use client";

/**
 * What Aura keeps for one server, counted, and how a server deletes or
 * exports it -- in Discord. The web deletes and exports nothing.
 *
 * The commands named here are the bot's own (lyvure.commands.data_admin and
 * lyvure.commands.privacy); each is said to be available only when the bot's
 * switch for it is on. The page makes no legal statement: the periods it
 * names are the bot's configuration, read from the bot.
 */

import { useCallback } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { CodeChip } from "@/components/ui/CodeChip";
import { LoadingLine } from "@/components/ui/LoadingLine";
import { Notice } from "@/components/ui/Notice";
import { StatusMark } from "@/components/ui/StatusMark";
import { fetchDataOverview } from "@/lib/knowledgeApi";
import type { DataCounts, DataOverview } from "@/lib/knowledgeShapes";
import { formatCount } from "@/lib/knowledgeText";

import { KnowledgeError } from "./KnowledgeError";
import { KnowledgeFrame } from "./KnowledgeFrame";
import { useSignedInRead } from "./useSignedInRead";
import styles from "./knowledge.module.css";

const COUNT_CARDS: readonly { key: keyof DataCounts; label: string }[] = [
  { key: "facts_active", label: "data_count_facts_active" },
  { key: "facts_superseded", label: "data_count_facts_superseded" },
  { key: "links", label: "data_count_links" },
  { key: "candidates_open", label: "data_count_candidates_open" },
  { key: "candidates_confirmed", label: "data_count_candidates_confirmed" },
  { key: "candidates_discarded", label: "data_count_candidates_discarded" },
];

/** The four parts of every fact, as CLAUDE.md names them. */
const PARTS: readonly { status: "current" | "outdated" | "open"; key: string }[] = [
  { status: "current", key: "data_part_fact" },
  { status: "current", key: "data_part_timestamp" },
  { status: "outdated", key: "data_part_status" },
  { status: "open", key: "data_part_link" },
];

export function DataView({ guildId }: { guildId: string }) {
  const { locale, translate } = useTranslation();
  const load = useCallback(() => fetchDataOverview(guildId), [guildId]);
  const { user, state, setState, reload } = useSignedInRead(load);
  const data = state.status === "ready" ? state.value : null;

  return (
    <KnowledgeFrame
      guildId={guildId}
      section="data"
      heading={data === null ? translate("nav_section_data") : translate("data_page_heading", { name: data.guild.name })}
      lead={translate("data_page_lead")}
      user={user}
      onSignedOut={() => setState({ status: "signed-out" })}
    >
      {state.status === "signed-out" && <SignedOutNotice />}
      {state.status === "loading" && <LoadingLine label={translate("loading")} />}
      {state.status === "error" && <KnowledgeError code={state.code} onRetry={() => void reload()} />}
      {data !== null && <DataSections data={data} locale={locale} translate={translate} />}
    </KnowledgeFrame>
  );
}

type Translate = (key: string, params?: Record<string, string | number>) => string;

function DataSections({ data, locale, translate }: { data: DataOverview; locale: string; translate: Translate }) {
  const { privacy, retention, capture } = data;
  return (
    <>
      <section className={styles.panel} aria-labelledby="data-counts">
        <h2 id="data-counts">{translate("data_counts_heading")}</h2>
        <ul className={styles.cards}>
          {COUNT_CARDS.map((card) => (
            <li key={card.key} className={styles.card}>
              <span className={styles.cardLabel}>{translate(card.label)}</span>
              <span className={styles.cardValue}>{formatCount(data.counts[card.key], locale)}</span>
            </li>
          ))}
        </ul>
        <p className={styles.muted}>
          {translate("data_capture_line", {
            extraction: formatCount(capture.extraction_channels, locale),
            proactive: formatCount(capture.proactive_channels, locale),
          })}
        </p>
      </section>

      <section className={styles.panel} aria-labelledby="data-parts">
        <h2 id="data-parts">{translate("data_parts_heading")}</h2>
        <ul className={styles.plainList}>
          {PARTS.map((part) => (
            <li key={part.key}>
              <StatusMark status={part.status} label={null} />
              <span>{translate(part.key)}</span>
            </li>
          ))}
        </ul>
        <p className={styles.muted}>{translate("data_parts_original_text")}</p>
      </section>

      <section className={styles.panel} aria-labelledby="data-delete">
        <h2 id="data-delete">{translate("data_delete_heading")}</h2>
        <p>{translate("data_web_changes_nothing")}</p>
        {!privacy.data_deletion && !privacy.data_export && !privacy.privacy_info && (
          <Notice tone="info">{translate("data_commands_off")}</Notice>
        )}
        <ul className={`${styles.plainList} ${styles.commandList}`}>
          <CommandLine command="/lyvure-forget" body={translate("data_command_forget")} available={privacy.data_deletion} translate={translate} />
          <CommandLine
            command="/lyvure-delete-server-data"
            body={translate("data_command_delete_server")}
            available={privacy.data_deletion}
            translate={translate}
          />
          <CommandLine command="/lyvure-export" body={translate("data_command_export")} available={privacy.data_export} translate={translate} />
          <CommandLine command="/lyvure-privacy" body={translate("data_command_privacy")} available={privacy.privacy_info} translate={translate} />
        </ul>
        {privacy.privacy_info && !privacy.data_deletion && (
          <p className={styles.muted}>{translate("data_member_delete_off")}</p>
        )}
      </section>

      <section className={styles.panel} aria-labelledby="data-leaving">
        <h2 id="data-leaving">{translate("data_leaving_heading")}</h2>
        <p>
          {retention.departure_purge_active
            ? translate("data_leaving_purge_on", { days: formatCount(retention.guild_purge_grace_days, locale) })
            : translate("data_leaving_purge_off")}
        </p>
        <p className={styles.muted}>{translate("data_leaving_billing")}</p>
        <h3>{translate("data_retention_heading")}</h3>
        {!retention.departure_purge_active && <p>{translate("data_retention_report")}</p>}
        <ul className={styles.plainList}>
          <li>{translate("data_retention_signals", { days: formatCount(retention.proactive_signal_days, locale) })}</li>
          <li>{translate("data_retention_ask", { days: formatCount(retention.ask_member_id_days, locale) })}</li>
          <li>{translate("data_retention_welcome", { days: formatCount(retention.onboarding_send_days, locale) })}</li>
        </ul>
        <p className={styles.muted}>
          {translate(privacy.encryption_at_rest ? "data_encryption_on" : "data_encryption_off")}
        </p>
      </section>
    </>
  );
}

function CommandLine({
  command,
  body,
  available,
  translate,
}: {
  command: string;
  body: string;
  available: boolean;
  translate: Translate;
}) {
  return (
    <li>
      <span>
        <CodeChip command={command} />{" "}
        <span className={styles.muted}>{translate(available ? "data_command_available" : "data_command_unavailable")}</span>
      </span>
      <span>{body}</span>
    </li>
  );
}
