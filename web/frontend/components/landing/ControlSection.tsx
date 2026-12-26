"use client";

import { Diagram } from "@/components/brand/Diagram";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { Container } from "@/components/ui/Container";
import { Icon } from "@/components/ui/Icon";
import { REPOSITORY_URL, SECTION_IDS } from "@/lib/site";

import styles from "./landing.module.css";

export function ControlSection() {
  const { translate } = useTranslation();
  return (
    <Container>
      <section id={SECTION_IDS.privacy} className={`island ${styles.privacy}`} aria-labelledby="privacy-title">
        <div><Diagram /></div>
        <div {...revealProps()}>
          <p className="eyebrow">{translate("nav_privacy")}</p>
          <h2 id="privacy-title">{translate("control_title")}</h2>
          <p>{translate("control_subtitle")}</p>
          <details>
            <summary>{translate("data_title")}<Icon name="right" /></summary>
            {["deletion", "encryption", "logs", "open_source"].map((item) => (
              <div key={item}>
                <h3>{translate(`control_${item}_title`)}</h3>
                <p>{translate(`control_${item}_body`)}</p>
              </div>
            ))}
            <code>/lyvure-privacy</code>
            <a href={REPOSITORY_URL}>{translate("control_open_source_link")}</a>
          </details>
        </div>
      </section>
    </Container>
  );
}
