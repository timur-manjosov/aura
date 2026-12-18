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
  /**
   * `plain` for most cards; `highlight` gives the one card of a group that
   * should be seen first (Pro, the example) a gold edge; `quiet` drops the
   * raised surface for cards that sit inside a panel.
   */
  tone?: "plain" | "highlight" | "quiet";
};

/** A raised surface with a fine gold border; a gold hairline marks it on hover and focus. */
export function Card({ children, as: Element = "div", className, revealOrder, tone = "plain" }: CardProps) {
  const reveal = revealOrder === undefined ? {} : revealProps(revealOrder);
  const classes = [styles.card, tone === "plain" ? "" : styles[tone], className ?? ""].filter(Boolean).join(" ");
  return (
    <Element className={classes} {...reveal}>
      {children}
    </Element>
  );
}
