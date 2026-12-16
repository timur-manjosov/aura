"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { StatusMark } from "@/components/ui/StatusMark";

import styles from "./landing.module.css";

/**
 * A replaced fact and its replacement, drawn in the shape language: the old
 * one dashed and struck through, the new one solid. The status is also
 * written out, so the meaning never rests on shape or colour alone.
 */
export function SupersessionExample() {
  const { translate } = useTranslation();
  return (
    <figure className={styles.example}>
      <figcaption className={styles.exampleLabel}>{translate("change_example_label")}</figcaption>
      <div className={styles.exampleFact}>
        <StatusMark status="outdated" label={translate("status_outdated")} showLabel />
        <p className={`${styles.exampleText} ${styles.exampleOld}`}>{translate("change_example_old")}</p>
      </div>
      <div className={styles.connector} aria-hidden="true" />
      <div className={styles.exampleFact}>
        <StatusMark status="current" label={translate("status_current")} showLabel />
        <p className={styles.exampleText}>{translate("change_example_new")}</p>
      </div>
    </figure>
  );
}
