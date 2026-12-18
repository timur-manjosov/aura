"use client";

import type { ReactNode } from "react";

import { AccountMenu } from "@/components/dashboard/AccountMenu";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { PageShell } from "@/components/site/PageShell";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { Notice } from "@/components/ui/Notice";
import { logout, type CurrentUser } from "@/lib/api";
import { cleanDisplayText } from "@/lib/displayText";
import { LOGIN_PATH } from "@/lib/site";

import styles from "./setup.module.css";

type SetupShellProps = {
  /** The signed-in user, or null while unknown or signed out. */
  user: CurrentUser | null;
  /** Called after signing out, so the page can show its signed-out view. */
  onSignedOut: () => void;
  children: ReactNode;
};

/** Discord's longest display name; a longer one is cut rather than shown in the header. */
const MAX_ACCOUNT_NAME_LENGTH = 32;

/** The frame of both setup views: the site's header with the account menu, and the content column. */
export function SetupShell({ user, onSignedOut, children }: SetupShellProps) {
  const headerAction =
    user === null ? undefined : (
      <AccountMenu
        name={cleanDisplayText(user.global_name ?? user.username, "", MAX_ACCOUNT_NAME_LENGTH)}
        onSignOut={() => {
          void logout().then(onSignedOut);
        }}
      />
    );
  return (
    <PageShell headerAction={headerAction} mode="app">
      <Container className={styles.page}>{children}</Container>
    </PageShell>
  );
}

/** What a visitor without a session sees: one sentence and the login. */
export function SignedOutNotice() {
  const { translate } = useTranslation();
  return (
    <Notice tone="info">
      <span>{translate("setup_signed_out")}</span>
      <LinkButton size="small" href={LOGIN_PATH} plain>
        {translate("login_button")}
      </LinkButton>
    </Notice>
  );
}
