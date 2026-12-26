"use client";

import Link from "next/link";
import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SetupShell } from "@/components/setup/SetupShell";
import { Icon } from "@/components/ui/Icon";
import { guildInitial, type CurrentUser } from "@/lib/api";
import { cleanDisplayText } from "@/lib/displayText";

import { GuildNav, type GuildSection } from "./GuildNav";
import styles from "./knowledge.module.css";

type KnowledgeFrameProps = {
  guildId: string;
  guildName?: string | null;
  section: GuildSection;
  heading: string;
  lead?: string;
  user: CurrentUser | null;
  onSignedOut: () => void;
  badge?: ReactNode;
  children: ReactNode;
};

/** Server data always comes from the current view, never from the previous selection. */
export function KnowledgeFrame({
  guildId, guildName, section, heading, lead, user, onSignedOut, badge, children,
}: KnowledgeFrameProps) {
  const { translate } = useTranslation();
  const name = user && guildName ? cleanDisplayText(guildName, translate("guild_name_fallback")) : null;
  return (
    <SetupShell user={user} onSignedOut={onSignedOut}>
      <div className={styles.workspace}>
        <aside className={styles.rail}>
          <Link className={styles.server} href="/setup" title={translate("setup_back_to_overview")}>
            <span aria-hidden="true">{name ? guildInitial(name) : <Icon name="server" />}</span>
            <bdi>{name ?? translate("my_servers")}</bdi>
            <Icon name="down" size={16} />
            <span className="visually-hidden">{translate("setup_back_to_overview")}</span>
          </Link>
          <GuildNav guildId={guildId} current={section} />
        </aside>
        <div className={styles.work}>
          <header className={styles.workhead}>
            <p className="eyebrow"><bdi>{name ?? translate("dashboard_heading")}</bdi></p>
            <div><h1>{heading}</h1>{badge}</div>
            {lead && <p className={styles.muted}>{lead}</p>}
          </header>
          {children}
        </div>
      </div>
    </SetupShell>
  );
}
