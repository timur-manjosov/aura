"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Section } from "@/components/ui/Section";
import { StatusMark } from "@/components/ui/StatusMark";
import { SECTION_IDS } from "@/lib/site";

import { FeatureCard } from "./FeatureCard";
import styles from "./landing.module.css";

/**
 * Review, deletion and export, encryption, logs and languages.
 *
 * The deletion and export commands exist but are switched off until the
 * privacy policy is published (docs/FEATURES.md, P7a), which is why the card
 * says so and shows no command; the encryption card says "optional" and "at
 * rest" because that is exactly what SQLCipher here is.
 */
export function ControlSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.privacy}
      tone="raised"
      eyebrow={translate("control_eyebrow")}
      title={translate("control_title")}
      subtitle={translate("control_subtitle")}
    >
      <ul className={styles.grid}>
        <FeatureCard
          title={translate("control_review_title")}
          body={translate("control_review_body")}
          image="review"
          command="/aura-pending"
        >
          <StatusMark status="open" label={translate("status_open")} showLabel />
        </FeatureCard>
        <FeatureCard
          title={translate("control_deletion_title")}
          body={translate("control_deletion_body")}
          image="privacy"
        />
        <FeatureCard
          title={translate("control_languages_title")}
          body={translate("control_languages_body")}
          image="languages"
        >
          <p className={styles.languages}>{translate("languages_list")}</p>
        </FeatureCard>
        <FeatureCard title={translate("control_encryption_title")} body={translate("control_encryption_body")} />
        <FeatureCard title={translate("control_logs_title")} body={translate("control_logs_body")} />
      </ul>
    </Section>
  );
}
