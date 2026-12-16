"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { PageShell } from "@/components/site/PageShell";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";

import styles from "./NotFoundView.module.css";

/** The 404 page: the square that left the ring, and a way back. */
export function NotFoundView() {
  const { translate } = useTranslation();
  return (
    <PageShell>
      <Container className={styles.inner}>
        <BrandPicture name="notFound" sizes="(max-width: 48rem) 100vw, 40rem" className={styles.image} />
        <p className={styles.code}>{translate("not_found_code")}</p>
        <h1 className={styles.title}>{translate("not_found_title")}</h1>
        <p className={styles.body}>{translate("not_found_body")}</p>
        <LinkButton href="/">{translate("not_found_cta")}</LinkButton>
      </Container>
    </PageShell>
  );
}
