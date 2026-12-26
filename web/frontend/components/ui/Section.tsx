import type { ReactNode } from "react";

import { revealProps } from "@/components/motion/useScrollReveal";

import { Container } from "./Container";
import styles from "./Section.module.css";

type SectionProps = {
  id: string;
  title: string;
  eyebrow: string;
  subtitle?: string;
  children: ReactNode;
};

export function Section({ id, title, subtitle, eyebrow, children }: SectionProps) {
  return (
    <section id={id} aria-labelledby={`${id}-heading`} className={styles.section}>
      <Container>
        <header {...revealProps()}>
          <p className="eyebrow">{eyebrow}</p>
          <h2 id={`${id}-heading`}>{title}</h2>
          {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
        </header>
        {children}
      </Container>
    </section>
  );
}
