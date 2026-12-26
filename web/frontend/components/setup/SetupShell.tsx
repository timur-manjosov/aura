"use client";

import type { ReactNode } from "react";

import { AccountMenu } from "@/components/dashboard/AccountMenu";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { PageShell } from "@/components/site/PageShell";
import { Icon } from "@/components/ui/Icon";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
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

/** What signing in does, in the order it happens; each line is true of the backend's login. */
const SIGN_IN_STEPS: readonly string[] = ["signin_step_scopes", "signin_step_servers", "signin_step_password"];

/**
 * What a visitor without a session sees, and what an admin sees whose
 * session ended mid-visit: what signing in does, and the login.
 *
 * Notes
 * -----
 * Both cases reach the page as the same answer ("not signed in"), so the
 * panel names both rather than guessing which one it is. The steps describe
 * the backend's Discord login as it is: the `identify` and `guilds` scopes,
 * only servers the user may manage, and no password through Lyvure.
 */
export function SignedOutNotice() {
  const { translate } = useTranslation();
  return (
    <section className={styles.signIn} aria-labelledby="sign-in-heading">
      <Icon name="server" size={32} />
      <div className={styles.signInBody}>
        <h2 id="sign-in-heading" className={styles.signInTitle}>
          {translate("signin_title")}
        </h2>
        <p className={styles.muted}>{translate("setup_signed_out")}</p>
        <ol className={styles.signInSteps}>
          {SIGN_IN_STEPS.map((key, index) => (
            <li key={key} className={styles.signInStep}>
              <span className={`${styles.signInIndex} tabular`} aria-hidden="true">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span>{translate(key)}</span>
            </li>
          ))}
        </ol>
        <div className={styles.signInActions}>
          <LinkButton href={LOGIN_PATH} plain>
            {translate("login_button")}
          </LinkButton>
        </div>
        <p className={styles.signInNote}>{translate("signin_expired_note")}</p>
      </div>
    </section>
  );
}
