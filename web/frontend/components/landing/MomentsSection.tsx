"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { Badge } from "@/components/ui/Badge";
import { Icon } from "@/components/ui/Icon";
import { Section } from "@/components/ui/Section";
import { SECTION_IDS } from "@/lib/site";

import styles from "./landing.module.css";

const FEATURES = [
  ["source", "change_sources", "demo_source", "moment_ask_body", "/lyvure-ask"],
  ["review", "control_review", "review_title", "setup_section_extraction_body", "/lyvure-pending"],
  ["bolt", "moment_proactive", "nav_section_setup", "setup_section_proactive_body", "/lyvure-setup"],
  ["chat", "moment_onboarding", "nav_section_setup", "setup_section_onboarding_body", "/lyvure-onboarding"],
  ["clock", "moment_digest", "digest_preview_label", "setup_section_digest_body", "/lyvure-digest"],
  ["globe", "control_languages", "setup_language", "setup_overview_lead", "/lyvure-config"],
] as const;

export function MomentsSection() {
  const { translate } = useTranslation();
  return (
    <Section id={SECTION_IDS.features} eyebrow={translate("nav_features")}
      title={`${translate("features_title")} ${translate("features_subtitle")}`}>
      <div className={styles.features}>
        {FEATURES.map(([icon, key, label, detail, command], i) => (
          <article className={styles.feature} key={key} {...revealProps(i % 2)}>
            <Icon name={icon} size={23} />
            <div>
              <h3>
                {translate(`${key}_title`)}
                {i > 0 && i < 5 && <Badge tone="accent">{translate("pricing_pro_title")}</Badge>}
              </h3>
              <p>{translate(`${key}_body`)}</p>
              <details>
                <summary>{translate(label)}<Icon name="right" size={15} /></summary>
                <p>{translate(detail)}</p>
                <code>{command}</code>
                {icon === "source" && <a href={`#${SECTION_IDS.how}`}>{translate("hero_cta_secondary")}</a>}
                {icon === "clock" && <p>{translate("digest_preview_note")}</p>}
              </details>
            </div>
          </article>
        ))}
      </div>
      <details className={styles.change} id={SECTION_IDS.change} {...revealProps()}>
        <summary>{translate("footer_link_change")}<Icon name="down" /></summary>
        <div className={styles.history}>
          <div>
            <h3>{translate("change_supersession_title")}</h3>
            <p>{translate("change_supersession_body")}</p>
            <code>/lyvure-supersede</code>
          </div>
          <div>
            <h3>{translate("change_links_title")}</h3>
            <p>{translate("change_links_body")}</p>
            <code>/lyvure-link</code>
          </div>
          <figure>
            <figcaption>{translate("distill_caption")}</figcaption>
            <p>{translate("distill_fact_old_meta")} · <s>{translate("distill_fact_old")}</s></p>
            <p>{translate("distill_fact_new_meta")} · {translate("distill_fact_new")}</p>
            <p>{translate("distill_fact_linked_meta")} · {translate("distill_fact_linked")}</p>
          </figure>
          <div>
            <h3>{translate("change_backfill_title")}</h3>
            <p>{translate("change_backfill_body")}</p>
            <code>/lyvure-backfill</code>
          </div>
        </div>
      </details>
    </Section>
  );
}
