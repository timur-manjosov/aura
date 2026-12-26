"use client";

import { StatusMark } from "@/components/ui/StatusMark";
import type { SetupChannel, SetupState } from "@/lib/api";
import type { Translate } from "@/lib/locales";
import { channelLabel, intervalLabel } from "@/lib/setupText";

import styles from "./setup.module.css";

type SetupNowProps = {
  /** The setup as Lyvure has it now: the last read or the last apply, never the page's draft. */
  state: SetupState;
  channelsById: ReadonlyMap<string, SetupChannel>;
  translate: Translate;
};

type Row = { key: string; title: string; on: boolean; value: string };

/**
 * "What applies on this server right now": the four settings as Lyvure has
 * them, one line each, before any change on this page. Each line carries its
 * state in words as well as in its mark (solid while on, outlined while off),
 * so the meaning never rests on shape or colour alone.
 */
export function SetupNow({ state, channelsById, translate }: SetupNowProps) {
  const channelCount = (count: number) =>
    count === 0 ? translate("setup_status_off") : translate("setup_now_channels", { count });
  const single = (channelId: string | null, extra?: string) =>
    channelId === null
      ? translate("setup_status_off")
      : extra === undefined
        ? channelLabel(channelId, channelsById, translate)
        : translate("setup_now_digest", { channel: channelLabel(channelId, channelsById, translate), rhythm: extra });
  const rows: Row[] = [
    {
      key: "extraction",
      title: translate("setup_section_extraction_title"),
      on: state.extraction_channel_ids.length > 0,
      value: channelCount(state.extraction_channel_ids.length),
    },
    {
      key: "digest",
      title: translate("setup_section_digest_title"),
      on: state.digest_channel_id !== null,
      value: single(state.digest_channel_id, intervalLabel(state.digest_interval_seconds, translate)),
    },
    {
      key: "onboarding",
      title: translate("setup_section_onboarding_title"),
      on: state.onboarding_channel_id !== null,
      value: single(state.onboarding_channel_id),
    },
    {
      key: "proactive",
      title: translate("setup_section_proactive_title"),
      on: state.proactive_channel_ids.length > 0,
      value: channelCount(state.proactive_channel_ids.length),
    },
  ];
  return (
    <section className={styles.now} aria-labelledby="setup-now-heading">
      <h2 id="setup-now-heading" className={styles.nowTitle}>
        {translate("setup_now_heading")}
      </h2>
      <dl className={styles.nowList}>
        {rows.map((row) => (
          <div key={row.key} className={styles.nowRow}>
            <dt className={styles.nowLabel}>
              <StatusMark
                status={row.on ? "current" : "open"}
                label={translate(row.on ? "setup_status_on" : "setup_status_off")}
              />
              {row.title}
            </dt>
            <dd className={row.on ? styles.nowValue : `${styles.nowValue} ${styles.nowOff}`}>
              <bdi>{row.value}</bdi>
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
