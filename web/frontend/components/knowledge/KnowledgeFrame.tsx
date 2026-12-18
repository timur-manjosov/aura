"use client";

import Link from "next/link";
import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SetupShell } from "@/components/setup/SetupShell";
import setupStyles from "@/components/setup/setup.module.css";
import type { CurrentUser } from "@/lib/api";

import { GuildNav, SECTION_LABEL_KEYS, type GuildSection } from "./GuildNav";
import styles from "./knowledge.module.css";

type KnowledgeFrameProps = {
  guildId: string;
  section: GuildSection;
  heading: string;
  lead: string;
  user: CurrentUser | null;
  onSignedOut: () => void;
  /** Shown beside the heading, such as the server's plan. */
  badge?: ReactNode;
  children: ReactNode;
};

/**
 * The frame of every area of one server: the account menu, a way back to
 * all servers, the area's name, the heading, and the row of the server's
 * areas. The content below it enters with the page.
 */
export function KnowledgeFrame({ guildId, section, heading, lead, user, onSignedOut, badge, children }: KnowledgeFrameProps) {
  const { translate } = useTranslation();
  return (
    <SetupShell user={user} onSignedOut={onSignedOut}>
      <nav className={setupStyles.crumbs} aria-label={translate("nav_breadcrumb_label")}>
        <Link className={setupStyles.backLink} href="/setup">
          <span className={setupStyles.backArrow} aria-hidden="true" />
          {translate("setup_back_to_overview")}
        </Link>
      </nav>
      <header className={`${setupStyles.header} enter`}>
        <p className={setupStyles.kicker}>
          <span className={`${setupStyles.kickerGlyph} ${setupStyles[`glyph_${section}`]}`} aria-hidden="true" />
          {translate(SECTION_LABEL_KEYS[section])}
        </p>
        <div className={setupStyles.titleRow}>
          <h1>{heading}</h1>
          {badge}
        </div>
        <p className={styles.muted}>{lead}</p>
      </header>
      <GuildNav guildId={guildId} current={section} />
      <div className={`${setupStyles.content} enter`} style={{ "--reveal-order": 1 } as Record<string, number>}>
        {children}
      </div>
    </SetupShell>
  );
}
