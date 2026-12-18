"use client";

import { AuraMark } from "@/components/brand/AuraMark";
import { CipherStrip } from "@/components/brand/CipherStrip";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Container } from "@/components/ui/Container";
import { REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import styles from "./SiteFooter.module.css";

const PRODUCT_LINKS = [
  { href: `/#${SECTION_IDS.features}`, key: "nav_features" },
  { href: `/#${SECTION_IDS.change}`, key: "footer_link_change" },
  { href: `/#${SECTION_IDS.privacy}`, key: "nav_privacy" },
  { href: `/#${SECTION_IDS.pricing}`, key: "nav_pricing" },
] as const;

/**
 * The footer: the name and its one line, the landing page's sections, the
 * source repository and its licence, and the note that name, logo and
 * images are not licensed.
 *
 * No legal links yet: the privacy policy, terms and imprint are not written
 * (docs/STATUS.md lists them as required before launch), and a link to a page
 * that does not exist would be worse than none.
 */
export function SiteFooter() {
  const { translate } = useTranslation();
  return (
    <footer className={styles.footer}>
      <Container className={styles.inner}>
        <div className={styles.brand}>
          <p className={styles.name}>
            <AuraMark size={24} />
            <span>{translate("app_name")}</span>
          </p>
          <p className={styles.tagline}>{translate("app_tagline")}</p>
          <p className={styles.note}>{translate("footer_advisory_note")}</p>
        </div>
        <nav className={styles.column} aria-labelledby="footer-product">
          <h2 id="footer-product" className={styles.heading}>
            {translate("footer_product_heading")}
          </h2>
          <ul className={styles.list}>
            {PRODUCT_LINKS.map((link) => (
              <li key={link.key}>
                <a className={styles.link} href={link.href}>
                  {translate(link.key)}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <div className={styles.column}>
          <h2 className={styles.heading}>{translate("footer_project_heading")}</h2>
          <a className={`${styles.link} ${styles.source}`} href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">
            {translate("footer_source")}
            <span className="visually-hidden"> {translate("external_link_hint")}</span>
          </a>
          <p className={styles.note}>{translate("footer_repository_note")}</p>
          <p className={styles.note}>{translate("footer_rights_note")}</p>
        </div>
        <div className={styles.cipherRow}>
          <CipherStrip className={styles.cipher} />
        </div>
      </Container>
    </footer>
  );
}
