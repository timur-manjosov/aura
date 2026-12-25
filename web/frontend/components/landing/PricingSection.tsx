"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { Badge } from "@/components/ui/Badge";
import { Card } from "@/components/ui/Card";
import { Section } from "@/components/ui/Section";
import { SECTION_IDS } from "@/lib/site";

import styles from "./landing.module.css";

type PlanKey = "free" | "pro" | "pro_plus";

type Plan = {
  key: PlanKey;
  /** Translation keys of the plan's lines, in the order they are shown. */
  items: readonly string[];
};

/**
 * What each plan includes, in words that hold whichever plan table the
 * operator runs (lyvure.plans.limits): Free always asks within a daily limit
 * and keeps facts by hand; Pro adds every trigger that runs on its own and a
 * higher /aura-ask limit; Pro Plus has everything in Pro with bigger limits
 * and the same AI. The Pro Plus lines are the ones the dashboard's plan page
 * already shows, so the two pages cannot drift apart. No prices and no
 * numbers: neither is set in this repository.
 */
const PLANS: readonly Plan[] = [
  {
    key: "free",
    items: ["pricing_free_item_ask", "pricing_free_item_manual", "pricing_free_item_maintain"],
  },
  {
    key: "pro",
    items: [
      "pricing_pro_item_proactive",
      "pricing_pro_item_extraction",
      "pricing_pro_item_digest",
      "pricing_pro_item_onboarding",
      "pricing_pro_item_backfill",
      "pricing_pro_item_ask",
    ],
  },
  {
    key: "pro_plus",
    items: [
      "plan_pro_plus_item_everything",
      "plan_pro_plus_item_answers",
      "plan_pro_plus_item_channels",
      "plan_pro_plus_item_same_ai",
    ],
  },
];

/** The plan shown as the one most servers will want, and drawn with the gold edge. */
const HIGHLIGHTED_PLAN: PlanKey = "pro";

/** The three plans, Free, Pro and Pro Plus, described by what they include. */
export function PricingSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.pricing}
      index={6}
      eyebrow={translate("pricing_eyebrow")}
      title={translate("pricing_title")}
      subtitle={translate("pricing_subtitle")}
    >
      <ul className={styles.plans}>
        {PLANS.map((plan, order) => {
          const highlighted = plan.key === HIGHLIGHTED_PLAN;
          return (
            <Card
              as="li"
              key={plan.key}
              tone={highlighted ? "highlight" : "plain"}
              className={`${styles.planCard} ${highlighted ? styles.planHighlighted : ""}`.trim()}
              revealOrder={order}
            >
              <div className={styles.planHeader}>
                <h3 className={styles.planTitle}>
                  <span className={styles.planMark} data-plan={plan.key} aria-hidden="true" />
                  <Badge tone={plan.key === "free" ? "neutral" : "gold"}>
                    {translate(`pricing_${plan.key}_title`)}
                  </Badge>
                </h3>
                <p className={styles.muted}>{translate(`pricing_${plan.key}_intro`)}</p>
              </div>
              <ul className={styles.planList}>
                {plan.items.map((item) => (
                  <li key={item} className={styles.planItem}>
                    {translate(item)}
                  </li>
                ))}
              </ul>
            </Card>
          );
        })}
      </ul>
      <div className={styles.pricingFoot} {...revealProps(1)}>
        <BrandPicture name="pricingTiers" sizes="(max-width: 56rem) 100vw, 28rem" className={styles.pricingImage} />
        <p className={styles.finePrint}>{translate("pricing_footnote")}</p>
      </div>
    </Section>
  );
}
