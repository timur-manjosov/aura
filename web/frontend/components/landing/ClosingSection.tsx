"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { DASHBOARD_PATH } from "@/lib/site";

import styles from "./landing.module.css";

/** The last call to action before the footer. */
export function ClosingSection() {
  const { translate } = useTranslation();
  return (
    <section className={styles.closing} aria-labelledby="closing-heading">
      <div className={styles.closingTexture}>
        <BrandPicture name="backgroundTexture" sizes="100vw" fill className={styles.closingTextureImage} />
      </div>
      <Container className={styles.closingInner}>
        <h2 id="closing-heading" className={styles.closingTitle}>
          {translate("closing_title")}
        </h2>
        <p className={styles.closingBody}>{translate("closing_body")}</p>
        <LinkButton href={DASHBOARD_PATH}>{translate("closing_cta")}</LinkButton>
      </Container>
    </section>
  );
}
