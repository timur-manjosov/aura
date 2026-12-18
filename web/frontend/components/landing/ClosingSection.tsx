"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

import styles from "./landing.module.css";

/**
 * The last call to action before the footer: the open ring, the promise in
 * one line, and the way in. The ring is drawn in CSS and hidden from
 * assistive technology; the heading carries the meaning.
 */
export function ClosingSection() {
  const { translate } = useTranslation();
  return (
    <section className={styles.closing} aria-labelledby="closing-heading">
      <div className={styles.closingTexture}>
        <BrandPicture name="backgroundTexture" sizes="100vw" fill className={styles.closingTextureImage} />
      </div>
      <Container>
        <div className={styles.closingInner} {...revealProps(0)}>
          <span className={styles.closingRing} aria-hidden="true" />
          <h2 id="closing-heading" className={styles.closingTitle}>
            {translate("closing_title")}
          </h2>
          <p className={styles.closingBody}>{translate("closing_body")}</p>
          <div className={styles.closingActions}>
            <LinkButton href={LOGIN_PATH} plain>
              {translate("closing_cta")}
            </LinkButton>
            <LinkButton href={`#${SECTION_IDS.pricing}`} variant="ghost" plain>
              {translate("closing_secondary")}
            </LinkButton>
          </div>
        </div>
      </Container>
    </section>
  );
}
