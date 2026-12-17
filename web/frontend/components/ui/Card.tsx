import type { ReactNode } from "react";

import { revealProps } from "@/components/motion/useScrollReveal";

import styles from "./Card.module.css";

type CardProps = {
  children: ReactNode;
  /** Rendered as an article when it stands on its own, as a div inside a list item. */
  as?: "article" | "div" | "li";
  className?: string;
  /**
   * The card's place in a group that fades in on scroll (see
   * useScrollReveal), or undefined for a card that is simply there.
   */
  revealOrder?: number;
};

/** A raised surface with a fine gold border; a gold hairline marks it on hover and focus. */
export function Card({ children, as: Element = "div", className, revealOrder }: CardProps) {
  const reveal = revealOrder === undefined ? {} : revealProps(revealOrder);
  return (
    <Element className={`${styles.card} ${className ?? ""}`.trim()} {...reveal}>
      {children}
    </Element>
  );
}
