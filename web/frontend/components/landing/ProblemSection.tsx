"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { Section } from "@/components/ui/Section";
import { StatusMark } from "@/components/ui/StatusMark";
import type { FactStatus } from "@/components/ui/StatusMark";

import styles from "./landing.module.css";

/** The four parts of the knowledge model, each with the mark that stands for it. */
const MODEL_PARTS: ReadonlyArray<{ key: string; mark: FactStatus }> = [
  { key: "model_fact", mark: "current" },
  { key: "model_time", mark: "open" },
  { key: "model_status", mark: "outdated" },
  { key: "model_link", mark: "current" },
];

/** Why Aura exists, and the four-part record that is its answer. */
export function ProblemSection() {
  const { translate } = useTranslation();
  return (
    <>
      <Section
        id="problem"
        eyebrow={translate("problem_eyebrow")}
        title={translate("problem_title")}
        subtitle={translate("problem_body")}
      >
        <h3 className={styles.subheading}>{translate("solution_title")}</h3>
        <p className={styles.subbody}>{translate("solution_body")}</p>
        <ul className={styles.modelList}>
          {MODEL_PARTS.map((part) => (
            <li key={part.key} className={styles.modelItem}>
              <h4 className={styles.modelTitle}>
                <StatusMark status={part.mark} label={null} />
                {translate(`${part.key}_title`)}
              </h4>
              <p className={styles.muted}>{translate(`${part.key}_body`)}</p>
            </li>
          ))}
        </ul>
      </Section>
      <div className={styles.band}>
        <BrandPicture name="cityNight" sizes="100vw" className={styles.bandImage} />
      </div>
    </>
  );
}
