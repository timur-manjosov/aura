import type { ReactNode } from "react";

import styles from "./Badge.module.css";

type BadgeProps = {
  children: ReactNode;
  /** `accent` for the one thing a reader should notice first, e.g. a Pro plan. */
  tone?: "neutral" | "accent";
};

/** A small inline label. */
export function Badge({ children, tone = "neutral" }: BadgeProps) {
  return <span className={`${styles.badge} ${styles[tone]}`}>{children}</span>;
}
