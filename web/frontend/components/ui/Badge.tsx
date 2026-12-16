import type { ReactNode } from "react";

import styles from "./Badge.module.css";

type BadgeProps = {
  children: ReactNode;
  /** `gold` for the one thing a reader should notice first, e.g. a Pro plan. */
  tone?: "neutral" | "gold";
};

/** A small inline label. */
export function Badge({ children, tone = "neutral" }: BadgeProps) {
  return <span className={`${styles.badge} ${styles[tone]}`}>{children}</span>;
}
