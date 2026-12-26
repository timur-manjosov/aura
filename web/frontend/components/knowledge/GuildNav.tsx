"use client";

import Link from "next/link";

import { useTranslation } from "@/components/i18n/LocaleProvider";

import { Icon, type IconName } from "@/components/ui/Icon";

import styles from "./knowledge.module.css";

/** The server overview and its five dedicated areas. */
export type GuildSection = "overview" | "setup" | "knowledge" | "review" | "data" | "plan";

export const GUILD_SECTIONS: readonly GuildSection[] = ["overview", "knowledge", "review", "setup", "data", "plan"];

export const SECTION_LABEL_KEYS: Readonly<Record<GuildSection, string>> = {
  overview: "nav_section_overview",
  setup: "nav_section_setup",
  knowledge: "nav_section_knowledge",
  review: "nav_section_review",
  data: "nav_section_data",
  plan: "nav_section_plan",
};

/** Whether `value` names one of the areas. */
export function isGuildSection(value: unknown): value is GuildSection {
  return typeof value === "string" && (GUILD_SECTIONS as readonly string[]).includes(value);
}

/** The address of one area of a server's dashboard; the setup is the server's plain address. */
export function guildSectionHref(guildId: string, section: GuildSection): string {
  const base = `/setup?guild=${encodeURIComponent(guildId)}`;
  return section === "setup" ? base : `${base}&section=${section}`;
}

const GLYPHS: Record<GuildSection, IconName> = {
  overview: "grid",
  knowledge: "book",
  review: "review",
  setup: "setup",
  data: "shield",
  plan: "card",
};

export function SectionGlyph({ section }: { section: GuildSection }) {
  return <Icon name={GLYPHS[section]} />;
}

export function GuildNav({ guildId, current }: { guildId: string; current: GuildSection }) {
  const { translate } = useTranslation();
  return (
    <nav aria-label={translate("nav_guild_label")}>
      <ul className={styles.navList}>
        {GUILD_SECTIONS.map((section) => (
          <li key={section}>
            <Link
              className={styles.navLink}
              href={guildSectionHref(guildId, section)}
              aria-current={section === current ? "page" : undefined}
            >
              <SectionGlyph section={section} />
              {translate(SECTION_LABEL_KEYS[section])}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
