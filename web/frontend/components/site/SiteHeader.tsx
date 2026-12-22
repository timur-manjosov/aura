"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type ReactNode } from "react";

import { AuraMark } from "@/components/brand/AuraMark";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LinkButton } from "@/components/ui/Button";
import { SUPPORTED_LOCALES } from "@/lib/i18n";
import { t } from "@/lib/locales";
import { LOGIN_PATH, REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import styles from "./SiteHeader.module.css";

/**
 * Which links the header carries: the landing page's sections for a visitor,
 * the signed-in areas for an admin.
 */
export type HeaderMode = "site" | "app";

type SiteHeaderProps = {
  /**
   * What sits at the right end of the header. Defaults to "Open dashboard",
   * which starts the Discord login; signed-in pages pass the account menu.
   */
  action?: ReactNode;
  mode?: HeaderMode;
};

type HeaderLink = { href: string; key: string; external?: boolean };

const SITE_LINKS: readonly HeaderLink[] = [
  // Plain anchors: on "/" they scroll, elsewhere they load "/" at the section.
  { href: `/#${SECTION_IDS.features}`, key: "nav_features" },
  { href: `/#${SECTION_IDS.privacy}`, key: "nav_privacy" },
  { href: `/#${SECTION_IDS.pricing}`, key: "nav_pricing" },
  { href: REPOSITORY_URL, key: "nav_github", external: true },
];

const APP_LINKS: readonly HeaderLink[] = [
  { href: "/", key: "nav_app_servers" },
  { href: "/setup", key: "nav_app_setup" },
  { href: REPOSITORY_URL, key: "nav_github", external: true },
];

/**
 * Whether the page has been scrolled past its first pixels, observed on a
 * one-pixel sentinel rather than on every scroll event.
 */
function useScrolledPast(): [boolean, React.RefObject<HTMLDivElement | null>] {
  const sentinel = useRef<HTMLDivElement>(null);
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const target = sentinel.current;
    if (target === null || typeof IntersectionObserver === "undefined") {
      return;
    }
    const observer = new IntersectionObserver(([entry]) => setScrolled(!entry.isIntersecting));
    observer.observe(target);
    return () => observer.disconnect();
  }, []);
  return [scrolled, sentinel];
}

/**
 * The header every page shares: the logo home, the links of the current
 * mode, and the action on the right.
 *
 * It is glass over the page: transparent at the top, and once the page
 * scrolls a blurred surface and a hairline fade in under it, so the header
 * separates itself only when there is something to separate from. On narrow
 * screens the links move to their own row and scroll sideways instead of
 * collapsing into a menu button: three or four short links fit, and a menu
 * would need script and state for no gain.
 */
export function SiteHeader({ action, mode = "site" }: SiteHeaderProps) {
  const { locale, chooseLocale, translate } = useTranslation();
  const [scrolled, sentinel] = useScrolledPast();
  const links = mode === "app" ? APP_LINKS : SITE_LINKS;
  return (
    <>
      <div ref={sentinel} className={styles.sentinel} aria-hidden="true" />
      <header className={styles.header} data-scrolled={scrolled}>
        <div className={styles.inner}>
          <Link href="/" className={styles.brand} aria-label={translate("home_link_label")}>
            <AuraMark size={26} />
            <span>{translate("app_name")}</span>
          </Link>
          <nav className={styles.nav} aria-label={translate("nav_label")}>
            <ul className={styles.links}>
              {links.map((link) => (
                <li key={link.key}>
                  {link.external ? (
                    <a className={styles.link} href={link.href} target="_blank" rel="noopener noreferrer">
                      {translate(link.key)}
                      <span className={styles.external} aria-hidden="true" />
                      <span className="visually-hidden"> {translate("external_link_hint")}</span>
                    </a>
                  ) : mode === "app" ? (
                    <Link className={styles.link} href={link.href}>
                      {translate(link.key)}
                    </Link>
                  ) : (
                    <a className={styles.link} href={link.href}>
                      {translate(link.key)}
                    </a>
                  )}
                </li>
              ))}
            </ul>
            <label className={styles.language} title={translate("site_language")}>
              <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
                strokeWidth="1.5" aria-hidden="true">
                <circle cx="10" cy="10" r="8" />
                <ellipse cx="10" cy="10" rx="3.5" ry="8" />
                <path d="M2 10h16" />
              </svg>
              <span aria-hidden="true">{locale.slice(0, 2).toUpperCase()}</span>
              <select
                aria-label={translate("site_language")}
                value={locale}
                onChange={(event) => chooseLocale(event.target.value)}
              >
                {SUPPORTED_LOCALES.map((code) => (
                  <option key={code} value={code} lang={code}>
                    {t("setup_language_name", code)}
                  </option>
                ))}
              </select>
            </label>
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
    </>
  );
}
