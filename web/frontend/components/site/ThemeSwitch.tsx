"use client";

import { useEffect, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Icon } from "@/components/ui/Icon";

import styles from "./SiteHeader.module.css";

export function ThemeSwitch() {
  const { translate } = useTranslation();
  const [dark, setDark] = useState(false);
  useEffect(() => setDark(document.documentElement.dataset.theme === "dark"), []);

  function toggle() {
    function apply() {
      const root = document.documentElement;
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
      if (meta) meta.content = next === "dark" ? "#080F10" : "#F1F7F5";
      setDark(next === "dark");
      try {
        localStorage.setItem("lyvure.theme", next);
      } catch {
        // Storage is optional. The selected theme still lasts for this document.
      }
    }
    if (document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      document.startViewTransition(apply);
    } else {
      apply();
    }
  }

  const label = translate(dark ? "theme_light" : "theme_dark");
  return (
    <button type="button" className={styles.toggle} onClick={toggle} aria-label={label} title={label}>
      <span className={styles.sun}><Icon name="sun" size={19} /></span>
      <span className={styles.moon}><Icon name="moon" size={19} /></span>
    </button>
  );
}
