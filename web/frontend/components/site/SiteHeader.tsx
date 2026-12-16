"use client";

import Link from "next/link";
import type { ReactNode } from "react";

import { AuraMark } from "@/components/brand/AuraMark";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LinkButton } from "@/components/ui/Button";
import { LOGIN_PATH, REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import styles from "./SiteHeader.module.css";

type SiteHeaderProps = {
  /**
   * What sits at the right end of the header. Defaults to "Open dashboard",
   * which starts the Discord login; the dashboard replaces it with the
   * signed-in account.
   */
  action?: ReactNode;
};

/**
 * The header every page shares: the logo home, the landing page's sections,
 * GitHub, and the dashboard.
 *
 * On narrow screens the navigation moves to its own row and scrolls
 * sideways instead of collapsing into a menu button: four short links fit,
 * and a menu would need script and state for no gain.
 */
export function SiteHeader({ action }: SiteHeaderProps) {
  const { translate } = useTranslation();
  const sectionLinks = [
    { id: SECTION_IDS.features, key: "nav_features" },
    { id: SECTION_IDS.privacy, key: "nav_privacy" },
    { id: SECTION_IDS.pricing, key: "nav_pricing" },
  ];
  return (
    <header className={styles.header}>
      <div className={styles.inner}>
        <Link href="/" className={styles.brand}>
          <AuraMark size={28} />
          <span>{translate("app_name")}</span>
        </Link>
        <nav className={styles.nav} aria-label={translate("nav_label")}>
          <ul className={styles.links}>
            {sectionLinks.map((link) => (
              <li key={link.id}>
                {/* A plain anchor: on "/" it scrolls, elsewhere it loads "/" at the section. */}
                <a className={styles.link} href={`/#${link.id}`}>
                  {translate(link.key)}
                </a>
              </li>
            ))}
            <li>
              <a className={styles.link} href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">
                {translate("nav_github")}
                <span className="visually-hidden"> {translate("external_link_hint")}</span>
              </a>
            </li>
          </ul>
        </nav>
        <div className={styles.cta}>
          {action ?? (
            <LinkButton href={LOGIN_PATH} size="small" plain>
              {translate("nav_open_dashboard")}
            </LinkButton>
          )}
        </div>
      </div>
    </header>
  );
}
