"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Container } from "@/components/ui/Container";
import { Icon } from "@/components/ui/Icon";
import { REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import { HomeLink, ProductLinks } from "./SiteHeader";
import styles from "./SiteFooter.module.css";

export function SiteFooter() {
  const { translate } = useTranslation();
  return (
    <footer>
      <Container className={styles.inner}>
        <HomeLink />
        <nav aria-label={translate("footer_product_heading")}>
          <ProductLinks />
          <a href={`/#${SECTION_IDS.change}`}>{translate("footer_link_change")}</a>
          <a href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">
            {translate("nav_github")}<Icon name="up" size={14} />
            <span className="visually-hidden"> {translate("external_link_hint")}</span>
          </a>
        </nav>
        <small>© Lyvure</small>
        <div className={styles.notes}>
          <span>{translate("footer_advisory_note")}</span>
          <span>{translate("footer_repository_note")} · {translate("footer_rights_note")}</span>
        </div>
      </Container>
    </footer>
  );
}
