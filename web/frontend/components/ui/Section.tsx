import type { ReactNode } from "react";

import { revealProps } from "@/components/motion/useScrollReveal";

import { Container } from "./Container";
import styles from "./Section.module.css";

type SectionProps = {
  /** Anchor target for in-page navigation; also ties the heading to the region. */
  id: string;
  title: string;
  subtitle?: string;
  /** A short mono label above the title: the section's topic. */
  eyebrow?: string;
  /** The section's number on the page, shown as "01" before the eyebrow. */
  index?: number;
  children?: ReactNode;
  tone?: "plain" | "raised";
  /**
   * Something shown beside the header on a wide screen and under it on a
   * narrow one, e.g. a decorative picture of the section's point.
   */
  aside?: ReactNode;
};

/** Width of a section number: "01" through "99". */
const SECTION_NUMBER_DIGITS = 2;

/**
 * One landing-page section: an `h2` with an optional numbered eyebrow and a
 * subtitle, then its content. `aria-labelledby` names the region after its
 * heading, so a screen reader's landmark list reads the same titles a sighted
 * user sees. The number is decoration, hidden from assistive technology. The
 * header and the content fade in on scroll (useScrollReveal).
 */
export function Section({ id, title, subtitle, eyebrow, index, children, tone = "plain", aside }: SectionProps) {
  const headingId = `${id}-heading`;
  return (
    <section
      id={id}
      aria-labelledby={headingId}
      className={`${styles.section} ${tone === "raised" ? styles.raised : ""}`.trim()}
    >
      <Container>
        <div className={aside === undefined ? undefined : styles.headerRow}>
          <header className={styles.header} {...revealProps(0)}>
            {(eyebrow || index !== undefined) && (
              <p className={styles.eyebrow}>
                {index !== undefined && (
                  <span className={`${styles.index} tabular`} aria-hidden="true">
                    {String(index).padStart(SECTION_NUMBER_DIGITS, "0")}
                  </span>
                )}
                {eyebrow}
              </p>
            )}
            <h2 id={headingId} className={styles.title}>
              {title}
            </h2>
            {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
          </header>
          {aside}
        </div>
        {children}
      </Container>
    </section>
  );
}
