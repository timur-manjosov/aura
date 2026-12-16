import type { ReactNode } from "react";

import { Badge } from "@/components/ui/Badge";

import styles from "./GuildCard.module.css";

export type GuildLine = {
  text: string;
  tone: "plain" | "warning" | "danger";
};

type GuildCardProps = {
  name: string;
  /** A Discord CDN icon URL, or null to show the initial instead. */
  iconUrl: string | null;
  iconAlt: string;
  initial: string;
  /** The plan badge, or null when plan information is unavailable. */
  badge: { label: string; tone: "neutral" | "gold" } | null;
  lines: readonly GuildLine[];
  /** The billing buttons that apply to this server, if any. */
  actions?: ReactNode;
};

/** Width and height, in CSS pixels, of a server's icon in the list. */
const GUILD_ICON_SIZE_PX = 40;

/**
 * One server in the dashboard list. Purely presentational: which lines and
 * which actions a server gets is decided by the page from the backend's
 * answers.
 */
export function GuildCard({ name, iconUrl, iconAlt, initial, badge, lines, actions }: GuildCardProps) {
  return (
    <li className={styles.guild}>
      {iconUrl ? (
        // eslint-disable-next-line @next/next/no-img-element -- a 40px avatar
        // from Discord's CDN needs no optimisation pipeline, and next/image
        // would add a server-side fetch of a third-party URL.
        <img
          className={styles.icon}
          src={iconUrl}
          alt={iconAlt}
          width={GUILD_ICON_SIZE_PX}
          height={GUILD_ICON_SIZE_PX}
        />
      ) : (
        <span className={styles.initial} aria-hidden="true">
          {initial}
        </span>
      )}
      <div className={styles.body}>
        <h3 className={styles.name}>
          <span className={styles.nameText}>{name}</span>
          {badge && <Badge tone={badge.tone}>{badge.label}</Badge>}
        </h3>
        {lines.map((line, index) => (
          <p key={index} className={`${styles.line} ${styles[line.tone]}`}>
            {line.text}
          </p>
        ))}
      </div>
      {actions && <div className={styles.actions}>{actions}</div>}
    </li>
  );
}
