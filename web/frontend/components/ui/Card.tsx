import type { ReactNode } from "react";

import styles from "./Card.module.css";

type CardProps = {
  children: ReactNode;
  /** Rendered as an article when it stands on its own, as a div inside a list item. */
  as?: "article" | "div" | "li";
  className?: string;
};

/** A raised surface with a fine gold border. */
export function Card({ children, as: Element = "div", className }: CardProps) {
  return <Element className={`${styles.card} ${className ?? ""}`.trim()}>{children}</Element>;
}
