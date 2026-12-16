import type { ReactNode } from "react";

import { Container } from "./Container";
import styles from "./Section.module.css";

type SectionProps = {
  /** Anchor target for in-page navigation; also ties the heading to the region. */
  id: string;
  title: string;
  subtitle?: string;
  /** A short mono label above the title, e.g. the section's number or topic. */
  eyebrow?: string;
  children: ReactNode;
  tone?: "plain" | "raised";
};

/**
 * One landing-page section: an `h2` with an optional eyebrow and subtitle,
 * then its content. `aria-labelledby` names the region after its heading, so
 * a screen reader's landmark list reads the same titles a sighted user sees.
 */
export function Section({ id, title, subtitle, eyebrow, children, tone = "plain" }: SectionProps) {
  const headingId = `${id}-heading`;
  return (
    <section
      id={id}
      aria-labelledby={headingId}
      className={`${styles.section} ${tone === "raised" ? styles.raised : ""}`.trim()}
    >
      <Container>
        <header className={styles.header}>
          {eyebrow && <p className={styles.eyebrow}>{eyebrow}</p>}
          <h2 id={headingId} className={styles.title}>
            {title}
          </h2>
          {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
        </header>
        {children}
      </Container>
    </section>
  );
}
