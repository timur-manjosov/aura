"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { CodeChip } from "@/components/ui/CodeChip";
import { Section } from "@/components/ui/Section";
import { SECTION_IDS } from "@/lib/site";

import { FeatureCard } from "./FeatureCard";
import styles from "./landing.module.css";
import { SupersessionExample } from "./SupersessionExample";

/** How the record keeps up with change: supersession, sources, links, history. */
export function ChangeSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.change}
      eyebrow={translate("change_eyebrow")}
      title={translate("change_title")}
      subtitle={translate("change_subtitle")}
    >
      <div className={styles.split}>
        <BrandPicture name="supersession" sizes="(max-width: 56rem) 100vw, 36rem" className={styles.splitImage} />
        <div className={styles.splitText}>
          <h3 className={styles.splitTitle}>{translate("change_supersession_title")}</h3>
          <p>
            <CodeChip command="/aura-supersede" />
          </p>
          <p className={styles.muted}>{translate("change_supersession_body")}</p>
          <SupersessionExample />
        </div>
      </div>
      <ul className={styles.grid}>
        <FeatureCard
          title={translate("change_sources_title")}
          body={translate("change_sources_body")}
          image="sources"
        />
        <FeatureCard
          title={translate("change_links_title")}
          body={translate("change_links_body")}
          image="linkedFacts"
          command="/aura-link"
        />
        <FeatureCard
          title={translate("change_backfill_title")}
          body={translate("change_backfill_body")}
          image="backfill"
          command="/aura-backfill"
        />
      </ul>
    </Section>
  );
}
