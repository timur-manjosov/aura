"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { LinkButton } from "@/components/ui/Button";
import { DASHBOARD_PATH, SECTION_IDS } from "@/lib/site";

import styles from "./Hero.module.css";

/**
 * The page's first screen and its only h1.
 *
 * hero-flat leaves its left ~45% empty for the headline (manifest note), so
 * on wide screens it is the section's background with the text on that free
 * side. On narrow screens there is no free side; the image moves below the
 * text instead of sitting behind it, so the text never needs an overlay to
 * stay readable.
 */
export function Hero() {
  const { translate } = useTranslation();
  return (
    <section className={styles.hero} aria-labelledby="hero-heading">
      <div className={styles.texture}>
        <BrandPicture name="backgroundTexture" sizes="100vw" fill className={styles.textureImage} />
      </div>
      <div className={styles.visual}>
        <BrandPicture name="hero" sizes="(max-width: 56rem) 100vw, 1920px" fill preload className={styles.visualImage} />
      </div>
      <div className={styles.content}>
        <p className={styles.eyebrow}>{translate("hero_eyebrow")}</p>
        <h1 id="hero-heading" className={styles.title}>
          {translate("hero_title")}
        </h1>
        <p className={styles.body}>{translate("hero_body")}</p>
        <div className={styles.actions}>
          <LinkButton href={DASHBOARD_PATH}>{translate("hero_cta_primary")}</LinkButton>
          <LinkButton href={`#${SECTION_IDS.features}`} variant="secondary" plain>
            {translate("hero_cta_secondary")}
          </LinkButton>
        </div>
        <p className={styles.note}>{translate("hero_note")}</p>
      </div>
    </section>
  );
}
