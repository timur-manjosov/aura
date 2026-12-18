"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { Section } from "@/components/ui/Section";
import { StatusMark } from "@/components/ui/StatusMark";
import { REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import { FeatureCard } from "./FeatureCard";
import styles from "./landing.module.css";

/**
 * Review, deletion and export, encryption, logs and languages, then the
 * licence.
 *
 * The deletion and export commands exist but are switched off until the
 * privacy policy is published (docs/FEATURES.md, P7a), which is why the card
 * says so and shows no command; the encryption card says "optional" and "at
 * rest" because that is exactly what SQLCipher here is. The open-source
 * block says only what the LICENSE file and the repository make true: the
 * code is public under AGPL-3.0-only and can be run by anyone; it promises no
 * price, no support and no help with running it. Name, logo and images are
 * excluded from the licence, and the block says so.
 */
export function ControlSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.privacy}
      tone="raised"
      index={5}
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
          order={0}
        >
          <StatusMark status="open" label={translate("status_open")} showLabel />
        </FeatureCard>
        <FeatureCard
          title={translate("control_deletion_title")}
          body={translate("control_deletion_body")}
          image="privacy"
          order={1}
        />
        <FeatureCard
          title={translate("control_languages_title")}
          body={translate("control_languages_body")}
          image="languages"
          order={2}
        >
          <p className={styles.languages}>{translate("languages_list")}</p>
        </FeatureCard>
      </ul>
      <ul className={`${styles.grid} ${styles.gridPair}`}>
        <FeatureCard
          title={translate("control_encryption_title")}
          body={translate("control_encryption_body")}
          order={0}
        />
        <FeatureCard title={translate("control_logs_title")} body={translate("control_logs_body")} order={1} />
      </ul>
      <div className={`${styles.split} ${styles.openSource}`} {...revealProps(0)}>
        <BrandPicture name="selfHosting" sizes="(max-width: 56rem) 100vw, 36rem" className={styles.splitImage} />
        <div className={styles.splitText}>
          <h3 className={styles.splitTitle}>{translate("control_open_source_title")}</h3>
          <p className={styles.muted}>{translate("control_open_source_body")}</p>
          <p>
            <a className={styles.textLink} href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer">
              {translate("control_open_source_link")}
              <span className="visually-hidden"> {translate("external_link_hint")}</span>
            </a>
          </p>
          <p className={styles.finePrint}>{translate("control_open_source_rights")}</p>
        </div>
      </div>
    </Section>
  );
}
