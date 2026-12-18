"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { CodeChip } from "@/components/ui/CodeChip";
import { Section } from "@/components/ui/Section";
import { SECTION_IDS } from "@/lib/site";

import { FeatureCard } from "./FeatureCard";
import { KnowledgeChain } from "./KnowledgeChain";
import styles from "./landing.module.css";
import { SupersessionExample } from "./SupersessionExample";

/**
 * How the record keeps up with change: supersession, sources, links, history.
 *
 * The knowledge-chain scene plays on a stage whose backdrop is the
 * supersession illustration, kept faint so the scene stays the subject; the
 * illustration keeps its alt text, so it is still described. Beside the
 * stage, the command and a worked example in words.
 */
export function ChangeSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.change}
      index={4}
      eyebrow={translate("change_eyebrow")}
      title={translate("change_title")}
      subtitle={translate("change_subtitle")}
    >
      <div className={styles.split} {...revealProps(0)}>
        <div className={styles.stage}>
          <BrandPicture
            name="supersession"
            sizes="(max-width: 56rem) 100vw, 36rem"
            className={styles.stageBackdrop}
          />
          <div className={styles.stageScene}>
            <KnowledgeChain caption={translate("hero_chain_caption")} />
          </div>
        </div>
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
          order={0}
        />
        <FeatureCard
          title={translate("change_links_title")}
          body={translate("change_links_body")}
          image="linkedFacts"
          order={1}
          command="/aura-link"
        />
        <FeatureCard
          title={translate("change_backfill_title")}
          body={translate("change_backfill_body")}
          image="backfill"
          order={2}
          command="/aura-backfill"
        />
      </ul>
    </Section>
  );
}
