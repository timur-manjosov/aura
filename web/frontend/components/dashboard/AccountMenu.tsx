"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button } from "@/components/ui/Button";

import styles from "./AccountMenu.module.css";

type AccountMenuProps = {
  name: string;
  onSignOut: () => void;
};

/** Who is signed in, and the way out. Sits in the header on the dashboard. */
export function AccountMenu({ name, onSignOut }: AccountMenuProps) {
  const { translate } = useTranslation();
  return (
    <div className={styles.account}>
      <span className={styles.name}>{translate("signed_in_as", { name })}</span>
      <Button variant="secondary" size="small" onClick={onSignOut}>
        {translate("logout_button")}
      </Button>
    </div>
  );
}
