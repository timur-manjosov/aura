"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { Badge } from "@/components/ui/Badge";
import { Card } from "@/components/ui/Card";
import { Section } from "@/components/ui/Section";
import { SECTION_IDS } from "@/lib/site";

import styles from "./landing.module.css";

type Plan = {
  key: "free" | "pro";
  items: readonly string[];
};

/**
 * What each plan includes, as enforced by aura.billing.plan_gate: Free asks
 * (within a daily cap) and maintains facts by hand; Pro adds every trigger
 * that runs on its own and a higher /aura-ask cap. No prices: they are not
 * set yet.
 */
const PLANS: readonly Plan[] = [
  { key: "free", items: ["ask", "manual", "maintain"] },
  { key: "pro", items: ["proactive", "extraction", "digest", "onboarding", "backfill", "ask"] },
];

/** The two plans, described by what they include. */
export function PricingSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.pricing}
      index={5}
      eyebrow={translate("pricing_eyebrow")}
      title={translate("pricing_title")}
      subtitle={translate("pricing_subtitle")}
    >
      <div className={styles.split} {...revealProps(0)}>
        <BrandPicture name="pricingTiers" sizes="(max-width: 56rem) 100vw, 36rem" className={styles.splitImage} />
        <ul className={styles.gridTwo}>
          {PLANS.map((plan) => (
            <Card as="li" key={plan.key} className={styles.planCard}>
              <div className={styles.planHeader}>
                <h3 className={styles.splitTitle}>
                  <Badge tone={plan.key === "pro" ? "gold" : "neutral"}>
                    {translate(`pricing_${plan.key}_title`)}
                  </Badge>
                </h3>
                <p className={styles.muted}>{translate(`pricing_${plan.key}_intro`)}</p>
              </div>
              <ul className={styles.planList}>
                {plan.items.map((item) => (
                  <li key={item} className={styles.planItem}>
                    {translate(`pricing_${plan.key}_item_${item}`)}
                  </li>
                ))}
              </ul>
            </Card>
          ))}
        </ul>
      </div>
    </Section>
  );
}
