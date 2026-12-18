"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { PageShell } from "@/components/site/PageShell";
import { LinkButton } from "@/components/ui/Button";
import { SECTION_IDS } from "@/lib/site";
import { enterStyle } from "@/components/motion/useScrollReveal";
import { Container } from "@/components/ui/Container";

import styles from "./NotFoundView.module.css";

/** The 404 page: the square that left the ring, a way back and a way into the product. */
export function NotFoundView() {
  const { translate } = useTranslation();
  return (
    <PageShell>
      <Container className={styles.inner}>
        <div className={`${styles.visual} enter`}>
          <BrandPicture
            name="notFound"
            sizes="(max-width: 48rem) 100vw, 40rem"
            className={styles.image}
            preload
          />
        </div>
        <p className={`${styles.code} tabular enter`} style={enterStyle(1)}>
          <span className={styles.codeMark} aria-hidden="true" />
          {translate("not_found_code")}
        </p>
        <h1 className={`${styles.title} enter`} style={enterStyle(2)}>
          {translate("not_found_title")}
        </h1>
        <p className={`${styles.body} enter`} style={enterStyle(3)}>
          {translate("not_found_body")}
        </p>
        <div className={`${styles.actions} enter`} style={enterStyle(4)}>
          <LinkButton href="/">{translate("not_found_cta")}</LinkButton>
          <LinkButton href={`/#${SECTION_IDS.how}`} variant="ghost" plain>
            {translate("hero_cta_secondary")}
          </LinkButton>
        </div>
      </Container>
    </PageShell>
  );
}
