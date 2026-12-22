"use client";

import { Button } from "@/components/ui/Button";
import { StatusMark } from "@/components/ui/StatusMark";
import type { SetupChannel, SetupHealth } from "@/lib/api";
import { t, type Translate } from "@/lib/locales";
import { channelLabel } from "@/lib/setupText";

import styles from "./setup.module.css";

type Props = {
  health: SetupHealth | null;
  channels: ReadonlyMap<string, SetupChannel>;
  translate: Translate;
  refresh: () => void;
  busy: boolean;
  id: string;
};

/** Only saved settings go into a check. Show every affected channel without rendering its name as markup. */
export function ServerHealth({ health, channels, translate, refresh, busy, id }: Props) {
  const issues = Object.entries(health?.issues ?? {});
  const ready = health !== null && issues.length === 0;
  const retry = translate("health_refresh");
  const actions = { apply: translate("setup_apply_button"), review: translate("nav_section_review") };
  return (
    <section className={styles.section} aria-labelledby={id}>
      <div className={styles.sectionHeader}>
        <h2 id={id}>{translate("health_title")}</h2>
        <Button size="small" variant="secondary" disabled={busy} onClick={refresh}>
          {retry}
        </Button>
      </div>
      {health === null ? (
        <p role="status">{translate("health_unknown", { retry })}</p>
      ) : (
        <>
          <div className={styles.healthLine} role="status">
            <StatusMark status={ready ? "current" : "open"} label={null} />
            <strong>{translate(ready ? "health_ready" : "health_fix")}</strong>
            <span className={styles.muted}>
              {translate("setup_language_choice", { language: t("setup_language_name", health.language) })}
            </span>
          </div>
          {ready ? (
            <p>{translate("health_try")}</p>
          ) : (
            <ul className={styles.healthList}>
              {issues.map(([code, ids]) => (
                <li key={code}>
                  {translate(`health_${code}`, { ...actions, days: health.review_days })}
                  {ids.length > 0 && (
                    <div className={styles.healthChannels}>
                      {ids.map((channel) => (
                        <bdi key={channel}>{channelLabel(channel, channels, translate)}</bdi>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {health.show_thread_hint && <p className={styles.muted}>{translate("health_threads_off")}</p>}
        </>
      )}
    </section>
  );
}
