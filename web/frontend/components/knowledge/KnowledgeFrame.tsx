"use client";

import Link from "next/link";
import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SetupShell } from "@/components/setup/SetupShell";
import setupStyles from "@/components/setup/setup.module.css";
import type { CurrentUser } from "@/lib/api";

import { GuildNav, type GuildSection } from "./GuildNav";
import styles from "./knowledge.module.css";

type KnowledgeFrameProps = {
  guildId: string;
  section: GuildSection;
  heading: string;
  lead: string;
  user: CurrentUser | null;
  onSignedOut: () => void;
  children: ReactNode;
};

/** The frame of the knowledge, review and data pages: the account menu, the heading, the server's areas. */
export function KnowledgeFrame({ guildId, section, heading, lead, user, onSignedOut, children }: KnowledgeFrameProps) {
  const { translate } = useTranslation();
  return (
    <SetupShell user={user} onSignedOut={onSignedOut}>
      <Link className={setupStyles.backLink} href="/setup">
        {translate("setup_back_to_overview")}
      </Link>
      <header className={`${setupStyles.header} enter`}>
        <h1>{heading}</h1>
        <p className={styles.muted}>{lead}</p>
      </header>
      <GuildNav guildId={guildId} current={section} />
      {children}
    </SetupShell>
  );
}
