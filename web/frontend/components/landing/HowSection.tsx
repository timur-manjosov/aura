"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { Section } from "@/components/ui/Section";
import { StatusMark } from "@/components/ui/StatusMark";
import type { FactStatus } from "@/components/ui/StatusMark";
import { SECTION_IDS } from "@/lib/site";

import { DistillScene } from "./DistillScene";
import styles from "./landing.module.css";

/** The four parts of the knowledge model, each with the mark that stands for it. */
const MODEL_PARTS: ReadonlyArray<{ key: string; mark: FactStatus | "link"; index: string }> = [
  { key: "model_fact", mark: "current", index: "01" },
  { key: "model_time", mark: "open", index: "02" },
  { key: "model_status", mark: "outdated", index: "03" },
  { key: "model_link", mark: "link", index: "04" },
];

/**
 * The answer to the problem: a record that knows what changed. First the
 * scene of a message becoming a fact, then the four parts every fact has.
 */
export function HowSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.how}
      index={2}
      eyebrow={translate("how_eyebrow")}
      title={translate("solution_title")}
      subtitle={translate("solution_body")}
    >
      <div {...revealProps(0)}>
        <DistillScene />
      </div>
      <ul className={styles.modelList}>
        {MODEL_PARTS.map((part, order) => (
          <li key={part.key} className={styles.modelItem} {...revealProps(order)}>
            <p className={styles.modelIndex} aria-hidden="true">
              {part.index}
            </p>
            <h3 className={styles.modelTitle}>
              {part.mark === "link" ? (
                <span className={styles.linkMark} aria-hidden="true" />
              ) : (
                <StatusMark status={part.mark} label={null} />
              )}
              {translate(`${part.key}_title`)}
            </h3>
            <p className={styles.muted}>{translate(`${part.key}_body`)}</p>
          </li>
        ))}
      </ul>
    </Section>
  );
}
