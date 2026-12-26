"use client";

import type { SetupChannel, SetupFeature } from "@/lib/api";
import type { Translate } from "@/lib/locales";
import { problemReason } from "@/lib/setupText";

import styles from "./setup.module.css";

type ChannelSelectProps = {
  id: string;
  feature: SetupFeature;
  channels: readonly SetupChannel[];
  /** The chosen channel, or null for none yet. */
  value: string | null;
  onChange: (channelId: string | null) => void;
  disabled: boolean;
  translate: Translate;
};

/**
 * Pick one channel for one feature, with a native select.
 *
 * Channels Lyvure cannot use for the feature are listed but disabled, so the
 * list matches the server; the chosen one's problem, if any, is spelled out
 * under the select. A chosen channel that no longer exists stays selectable
 * by its ID.
 */
export function ChannelSelect({ id, feature, channels, value, onChange, disabled, translate }: ChannelSelectProps) {
  const chosen = value === null ? undefined : channels.find((channel) => channel.id === value);
  const reason =
    value === null
      ? null
      : chosen === undefined
        ? translate("setup_problem_not_found")
        : problemReason(chosen.problems[feature], translate);
  const describedBy = reason === null ? undefined : `${id}-problem`;
  return (
    <>
      <select
        id={id}
        className={styles.select}
        value={value ?? ""}
        disabled={disabled}
        aria-describedby={describedBy}
        onChange={(event) => onChange(event.target.value === "" ? null : event.target.value)}
      >
        <option value="">{translate("setup_channel_choose")}</option>
        {value !== null && chosen === undefined && (
          <option value={value}>{translate("setup_channel_unknown", { id: value })}</option>
        )}
        {channels.map((channel) => (
          <option
            key={channel.id}
            value={channel.id}
            disabled={channel.id !== value && channel.problems[feature].length > 0}
          >
            #{channel.name}
          </option>
        ))}
      </select>
      {reason !== null && (
        <span id={describedBy} className={styles.problem}>
          {translate("setup_channel_problem", { reason })}
        </span>
      )}
    </>
  );
}
