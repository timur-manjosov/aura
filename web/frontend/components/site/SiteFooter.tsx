"use client";

import { AuraMark } from "@/components/brand/AuraMark";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Container } from "@/components/ui/Container";
import { REPOSITORY_URL } from "@/lib/site";

import styles from "./SiteFooter.module.css";

/**
 * The footer: the name, the one-line description and the source repository.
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
          <AuraMark size={24} />
          <div>
            <p className={styles.name}>{translate("app_name")}</p>
            <p className={styles.tagline}>{translate("app_tagline")}</p>
          </div>
        </div>
        <div className={styles.source}>
          <a className={styles.link} href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">
            {translate("footer_source")}
            <span className="visually-hidden"> {translate("external_link_hint")}</span>
          </a>
          <p className={styles.note}>{translate("footer_repository_note")}</p>
        </div>
      </Container>
    </footer>
  );
}
