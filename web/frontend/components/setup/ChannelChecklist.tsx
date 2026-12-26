"use client";

import { useId, useMemo, useState } from "react";

import { Button } from "@/components/ui/Button";
import type { SetupChannel, SetupFeature } from "@/lib/api";
import type { Translate } from "@/lib/locales";
import { problemReason } from "@/lib/setupText";

import styles from "./setup.module.css";

/** From this many channels on, the list gets a filter field. */
const FILTER_FROM_CHANNELS = 8;
const PAGE_SIZE = 25;

type ChannelChecklistProps = {
  /** The feature the channels are picked for; decides which problems apply. */
  feature: SetupFeature;
  channels: readonly SetupChannel[];
  selected: readonly string[];
  onChange: (selected: string[]) => void;
  /** The visible name of the group, for assistive technology. */
  label: string;
  disabled: boolean;
  translate: Translate;
};

/**
 * Pick any number of channels for one feature.
 *
 * A channel Lyvure cannot use for the feature is shown with the reason and
 * cannot be ticked -- unless it is already on, so it can always be switched
 * off. A channel that is on but no longer exists is listed first, by its ID,
 * for the same reason. Names are text nodes; nothing here renders markup.
 */
export function ChannelChecklist({
  feature,
  channels,
  selected,
  onChange,
  label,
  disabled,
  translate,
}: ChannelChecklistProps) {
  const filterId = useId();
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(0);
  const selectedSet = useMemo(() => new Set(selected), [selected]);
  const known = useMemo(() => new Set(channels.map((channel) => channel.id)), [channels]);
  const missing = selected.filter((id) => !known.has(id));
  const needle = filter.trim().toLocaleLowerCase();
  const shown = needle === "" ? channels : channels.filter((c) => c.name.toLocaleLowerCase().includes(needle));

  const pages = Math.ceil(shown.length / PAGE_SIZE);
  const current = Math.max(0, Math.min(page, pages - 1));
  const visible = shown.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE);

  const toggle = (id: string, on: boolean) => {
    const next = new Set(selectedSet);
    if (on) {
      next.add(id);
    } else {
      next.delete(id);
    }
    onChange([...next]);
  };

  if (channels.length === 0 && missing.length === 0) {
    return <p className={styles.muted}>{translate("setup_channels_empty")}</p>;
  }

  return (
    <fieldset className={styles.checklist} disabled={disabled}>
      <legend className="visually-hidden">{label}</legend>
      <div className={styles.checklistHeader}>
        <span className={styles.muted} aria-live="polite">
          {translate("setup_channels_selected", { count: selected.length })}
        </span>
        {channels.length >= FILTER_FROM_CHANNELS && (
          <span className={styles.filter}>
            <label htmlFor={filterId}>{translate("setup_channel_filter_label")}</label>
            <input
              id={filterId}
              type="search"
              value={filter}
              maxLength={100}
              autoComplete="off"
              onChange={(event) => {
                setFilter(event.target.value);
                setPage(0);
              }}
            />
          </span>
        )}
      </div>
      <ul className={styles.channelList}>
        {missing.map((id) => (
          <li key={`missing-${id}`} className={styles.channel}>
            <label className={styles.choice}>
              <input type="checkbox" checked onChange={(event) => toggle(id, event.target.checked)} />
              <span className={styles.channelName}>{translate("setup_channel_unknown", { id })}</span>
            </label>
            <span className={styles.problem}>
              {translate("setup_channel_problem", { reason: translate("setup_problem_not_found") })}
            </span>
          </li>
        ))}
        {visible.map((channel) => {
          const isOn = selectedSet.has(channel.id);
          const reason = problemReason(channel.problems[feature], translate);
          return (
            <li key={channel.id} className={styles.channel}>
              <label className={styles.choice}>
                <input
                  type="checkbox"
                  checked={isOn}
                  disabled={reason !== null && !isOn}
                  onChange={(event) => toggle(channel.id, event.target.checked)}
                />
                <span className={styles.channelName}>#{channel.name}</span>
                {channel.kind === "news" && <span className={styles.kind}>{translate("setup_channel_news")}</span>}
              </label>
              {reason !== null && (
                <span className={styles.problem}>{translate("setup_channel_problem", { reason })}</span>
              )}
            </li>
          );
        })}
      </ul>
      {pages > 1 && (
        <div className={styles.channelPages}>
          <Button size="small" variant="secondary" disabled={current === 0} onClick={() => setPage(current - 1)}>
            {translate("setup_prev_page")}
          </Button>
          <span aria-live="polite">{translate("setup_page", { page: current + 1, pages })}</span>
          <Button size="small" variant="secondary" disabled={current === pages - 1} onClick={() => setPage(current + 1)}>
            {translate("setup_next_page")}
          </Button>
        </div>
      )}
      {shown.length === 0 && needle !== "" && <p className={styles.muted}>{translate("setup_channel_filter_empty")}</p>}
    </fieldset>
  );
}
