"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { LinkButton } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { Section } from "@/components/ui/Section";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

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
 * higher /lyvure-ask limit; Pro Plus has everything in Pro with bigger limits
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
      "pricing_pro_item_ask",
      "pricing_pro_item_extraction",
      "pricing_pro_item_proactive",
      "pricing_pro_item_digest",
      "pricing_pro_item_onboarding",
      "pricing_pro_item_backfill",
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

export function PricingSection() {
  const { translate } = useTranslation();
  return (
    <Section id={SECTION_IDS.pricing} eyebrow={translate("nav_pricing")}
      title={translate("pricing_title")} subtitle={translate("pricing_subtitle")}>
      <ul className={styles.plans}>
        {PLANS.map((plan, order) => {
          const highlighted = plan.key === "pro";
          const title = translate(`pricing_${plan.key}_title`);
          return (
            <li key={plan.key} className={`${styles.plan} ${highlighted ? "island" : ""}`} {...revealProps(order)}>
              <h3>
                {title}
                <span className={styles.tier} aria-hidden="true">
                  {Array.from({ length: order + 1 }, (_, i) => <i key={i} />)}
                </span>
              </h3>
              <p>{translate(`pricing_${plan.key}_intro`)}</p>
              <ul>
                {plan.items.map((item) => <li key={item}><Icon name="check" size={16} />{translate(item)}</li>)}
              </ul>
              <LinkButton href={LOGIN_PATH} variant={highlighted ? "primary" : "secondary"} plain>
                {translate("plan_choose_button", { plan: title })}<Icon name="right" />
              </LinkButton>
            </li>
          );
        })}
      </ul>
    </Section>
  );
}
