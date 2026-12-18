"use client";

import Link from "next/link";

import { useTranslation } from "@/components/i18n/LocaleProvider";

import setupStyles from "@/components/setup/setup.module.css";

import styles from "./knowledge.module.css";

/** The five areas of one server's dashboard (the plan since Stufe 6b). */
export type GuildSection = "setup" | "knowledge" | "review" | "data" | "plan";

export const GUILD_SECTIONS: readonly GuildSection[] = ["setup", "knowledge", "review", "data", "plan"];

export const SECTION_LABEL_KEYS: Readonly<Record<GuildSection, string>> = {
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

/** An area's glyph, drawn from the brand's shapes; decoration only. */
export function SectionGlyph({ section }: { section: GuildSection }) {
  return <span className={`${setupStyles.kickerGlyph} ${setupStyles[`glyph_${section}`]}`} aria-hidden="true" />;
}

/**
 * The calm row of links between a server's areas; the current one is marked
 * for every reader (aria-current, a raised surface and its glyph in gold).
 * On a narrow screen the row scrolls sideways rather than wrapping.
 */
export function GuildNav({ guildId, current }: { guildId: string; current: GuildSection }) {
  const { translate } = useTranslation();
  return (
    <nav className={styles.nav} aria-label={translate("nav_guild_label")}>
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
