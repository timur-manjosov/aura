"use client";

import Link from "next/link";
import type { ReactNode } from "react";

import { LyvureMark } from "@/components/brand/LyvureMark";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { Icon } from "@/components/ui/Icon";
import { SUPPORTED_LOCALES } from "@/lib/i18n";
import { t } from "@/lib/locales";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

import { HeaderMenu } from "./HeaderMenu";
import { ThemeSwitch } from "./ThemeSwitch";
import styles from "./SiteHeader.module.css";

export type HeaderMode = "site" | "app";

export function ProductLinks() {
  const { translate } = useTranslation();
  return (
    <>
      <a href={`/#${SECTION_IDS.features}`}>{translate("nav_features")}</a>
      <a href={`/#${SECTION_IDS.privacy}`}>{translate("nav_privacy")}</a>
      <a href={`/#${SECTION_IDS.pricing}`}>{translate("nav_pricing")}</a>
    </>
  );
}

export function HomeLink() {
  const { translate } = useTranslation();
  return <Link href="/" aria-label={translate("home_link_label")} className={styles.brand}><LyvureMark /></Link>;
}

function LanguageMenu() {
  const { locale, chooseLocale, translate } = useTranslation();
  return (
    <HeaderMenu
      kind="language"
      label={`${translate("site_language")} · ${t("setup_language_name", locale)}`}
      trigger={<><Icon name="globe" /><span>{locale.slice(0, 2).toUpperCase()}</span><Icon name="down" size={14} /></>}
    >
      {SUPPORTED_LOCALES.map((code) => (
        <button type="button" key={code} aria-pressed={locale === code} onClick={() => chooseLocale(code)}>
          <span lang={code}>{t("setup_language_name", code)}</span>
          {code === locale && <Icon name="check" size={16} />}
          <small>{code}</small>
        </button>
      ))}
    </HeaderMenu>
  );
}

export function SiteHeader({ action, mode = "site" }: { action?: ReactNode; mode?: HeaderMode }) {
  const { translate } = useTranslation();
  const app = mode === "app";
  return (
    <header className={styles.header}>
      <Container className={`${styles.inner} ${app ? styles.app : ""}`}>
        <HomeLink />
        {!app && <nav aria-label={translate("nav_label")}><ProductLinks /></nav>}
        <div className={styles.options}>
          {app && <Link className={styles.link} href="/setup"><Icon name="server" />{translate("my_servers")}</Link>}
          <ThemeSwitch />
          <LanguageMenu />
          <i aria-hidden="true" />
          {action ?? (app ? <span className={styles.placeholder} aria-hidden="true" /> : (
            <>
              <LinkButton href={LOGIN_PATH} className={styles.login} plain>
                <Icon name="discord" />{translate("nav_login")}
              </LinkButton>
              <HeaderMenu kind="menu" label={translate("nav_label")} trigger={<Icon name="menu" size={22} />}>
                <ProductLinks />
                <LinkButton href={LOGIN_PATH} plain><Icon name="discord" />{translate("login_button")}</LinkButton>
              </HeaderMenu>
            </>
          ))}
        </div>
      </Container>
    </header>
  );
}
