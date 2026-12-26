"use client";

import Link from "next/link";
import { useId, useState } from "react";
import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import {
  SECTION_LABEL_KEYS,
  SectionGlyph,
  guildSectionHref,
  type GuildSection,
} from "@/components/knowledge/GuildNav";
import { enterStyle } from "@/components/motion/useScrollReveal";
import { Badge } from "@/components/ui/Badge";
import { Icon } from "@/components/ui/Icon";
import { cleanDisplayText } from "@/lib/displayText";

import styles from "./GuildCard.module.css";

export type GuildLine = {
  text: string;
  tone: "plain" | "warning" | "danger";
};

/** Whether Lyvure is in the server, in the shape language; null when unknown. */
export type GuildPresence = { present: boolean; label: string } | null;

type GuildCardProps = {
  name: string;
  /** A Discord CDN icon URL, or null to show the initial instead. */
  iconUrl: string | null;
  iconAlt: string;
  initial: string;
  compactStatus?: string;
  /** Shown when a server name is empty after cleaning. */
  fallbackName: string;
  presence: GuildPresence;
  /** The plan badge, or null when plan information is unavailable. */
  badge: { label: string; tone: "neutral" | "accent" } | null;
  lines: readonly GuildLine[];
  /** The card's main action, such as "Set up". */
  primaryAction?: ReactNode;
  /** Further actions that apply to this server, such as billing. */
  secondaryActions?: ReactNode;
  /** The card's position in its list, for the staggered entrance. */
  order: number;
  /** Direct links into some of this server's areas, such as its knowledge. */
  areaLinks?: { guildId: string; sections: readonly GuildSection[] };
};

/** Cards past this position enter without a stagger, so a long list never waits on its tail. */
const MAX_STAGGERED_CARDS = 12;

/** Width and height, in CSS pixels, of a server's icon on its card. */
const GUILD_ICON_SIZE_PX = 48;

/**
 * One server as a card in the grid. Purely presentational: which lines and
 * which actions a server gets is decided by the page from the backend's
 * answers.
 *
 * The name is cleaned, isolated with bdi and never replaced with an ID.
 */
export function GuildCard({
  name,
  iconUrl,
  iconAlt,
  initial,
  compactStatus,
  fallbackName,
  presence,
  badge,
  lines,
  primaryAction,
  secondaryActions,
  order,
  areaLinks,
}: GuildCardProps) {
  const { translate } = useTranslation();
  const headingId = useId();
  const overview = areaLinks && guildSectionHref(areaLinks.guildId, "overview");
  const shownName = cleanDisplayText(name, fallbackName);
  // A stale or unreachable icon falls back to the initial instead of the
  // browser's broken-image glyph.
  const [iconFailed, setIconFailed] = useState(false);
  return (
    <li className={`${styles.guild} enter`} style={enterStyle(Math.min(order, MAX_STAGGERED_CARDS))}>
      <div className={styles.top}>
        {iconUrl && !iconFailed ? (
          // eslint-disable-next-line @next/next/no-img-element -- a 48px avatar
          // from Discord's CDN needs no optimisation pipeline, and next/image
          // would add a server-side fetch of a third-party URL.
          <img
            className={styles.icon}
            src={iconUrl}
            alt={iconAlt}
            width={GUILD_ICON_SIZE_PX}
            height={GUILD_ICON_SIZE_PX}
            loading="lazy"
            decoding="async"
            referrerPolicy="no-referrer"
            onError={() => setIconFailed(true)}
            // An image that failed before hydration fired its error event
            // before this handler existed; catch that case on attach.
            ref={(element) => {
              if (element !== null && element.complete && element.naturalWidth === 0) {
                setIconFailed(true);
              }
            }}
          />
        ) : (
          <span className={styles.initial} aria-hidden="true">
            {initial}
          </span>
        )}
        <h3 id={headingId} className={styles.name}>
          {overview ? <Link href={overview}><bdi>{shownName}</bdi></Link> : <bdi>{shownName}</bdi>}
        </h3>
        <div>{badge && <Badge tone={badge.tone}>{badge.label}</Badge>}</div>
        {presence && (
          <span className={styles.presence}>
            <Icon name={presence.present ? "check" : "setup"} size={16} />
            {compactStatus ? <><span className="visually-hidden">{presence.label}</span>{compactStatus}</> : presence.label}
          </span>
        )}
        {overview && (
          <Link className={styles.open} href={overview} aria-describedby={headingId}>
            {translate("guilds_open")}<Icon name="right" size={16} />
          </Link>
        )}
      </div>
      {lines.length > 0 && (
        <div className={styles.lines}>
          {lines.map((line, index) => (
            <p key={index} className={styles[line.tone]} role={line.tone === "danger" ? "alert" : undefined}>
              {line.text}
            </p>
          ))}
        </div>
      )}
      {areaLinks ? (
        <details className={styles.details}>
          <summary aria-describedby={headingId}>{translate("guilds_details")}<Icon name="down" size={15} /></summary>
          <ul className={styles.areas}>
            {areaLinks.sections.map((section) => (
              <li key={section}>
                <Link className={styles.area} href={guildSectionHref(areaLinks.guildId, section)} aria-describedby={headingId}>
                  <SectionGlyph section={section} />
                  {translate(SECTION_LABEL_KEYS[section])}
                </Link>
              </li>
            ))}
          </ul>
          <div className={styles.actions}>{primaryAction}{secondaryActions}</div>
        </details>
      ) : primaryAction}
    </li>
  );
}

export function GuildGrid({ children, compact }: { children: ReactNode; compact: boolean }) {
  return <ul className={styles.grid} data-compact={compact}>{children}</ul>;
}
