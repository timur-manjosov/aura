"use client";

import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { PageShell } from "@/components/site/PageShell";
import { Button, LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";

import styles from "./NotFoundView.module.css";

type ErrorViewProps = {
  /** Re-render the part of the page that failed. */
  onRetry: () => void;
  /**
   * Whether to frame the message with the site's header and footer. The
   * root-level boundary renders without them: it is shown when the shell
   * itself may be what failed.
   */
  withShell: boolean;
};

/**
 * What a visitor sees when rendering failed: a plain message, a retry and a
 * way back to the start.
 *
 * The error itself is never shown. Its message is written for developers,
 * may name internals, and is not translated; Next.js already reports it to
 * the browser console in development and to the server log in production.
 */
export function ErrorView({ onRetry, withShell }: ErrorViewProps) {
  const { translate } = useTranslation();
  const content: ReactNode = (
    <Container className={styles.inner}>
      <h1 className={styles.title}>{translate("error_page_title")}</h1>
      <p className={styles.body}>{translate("error_page_body")}</p>
      <Button onClick={onRetry}>{translate("retry_button")}</Button>
      <LinkButton href="/" variant="secondary">
        {translate("not_found_cta")}
      </LinkButton>
    </Container>
  );
  if (!withShell) {
    return <main id="main">{content}</main>;
  }
  return <PageShell>{content}</PageShell>;
}
