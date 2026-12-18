"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Section } from "@/components/ui/Section";
import type { ImageName } from "@/lib/images";
import { SECTION_IDS } from "@/lib/site";

import { AskDemo } from "./AskDemo";
import { FeatureCard } from "./FeatureCard";
import styles from "./landing.module.css";

/**
 * The four triggers of CLAUDE.md, each with the command that starts or
 * configures it: /aura-ask asks, /aura-config switches proactive help on per
 * channel, /aura-onboarding and /aura-digest configure the other two.
 */
const MOMENTS: ReadonlyArray<{ key: string; image: ImageName; command: string }> = [
  { key: "moment_ask", image: "ask", command: "/aura-ask" },
  { key: "moment_proactive", image: "proactive", command: "/aura-config" },
  { key: "moment_onboarding", image: "onboarding", command: "/aura-onboarding" },
  { key: "moment_digest", image: "digest", command: "/aura-digest" },
];

/** The four ways the same record is used, then an example of the first one to try. */
export function MomentsSection() {
  const { translate } = useTranslation();
  return (
    <Section
      id={SECTION_IDS.features}
      tone="raised"
      index={3}
      eyebrow={translate("moments_eyebrow")}
      title={translate("moments_title")}
      subtitle={translate("moments_subtitle")}
    >
      <ul className={`${styles.grid} ${styles.gridFour}`}>
        {MOMENTS.map((moment, order) => (
          <FeatureCard
            key={moment.key}
            order={order}
            title={translate(`${moment.key}_title`)}
            body={translate(`${moment.key}_body`)}
            image={moment.image}
            command={moment.command}
          />
        ))}
      </ul>
      <AskDemo />
    </Section>
  );
}
