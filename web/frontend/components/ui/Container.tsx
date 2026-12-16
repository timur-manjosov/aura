import type { ReactNode } from "react";

import styles from "./Container.module.css";

type ContainerProps = {
  children: ReactNode;
  /** `narrow` for running text, where a full-width line would be too long to read. */
  width?: "default" | "narrow";
  className?: string;
};

/** Centres content and gives it the page's horizontal padding. */
export function Container({ children, width = "default", className }: ContainerProps) {
  const classes = [styles.container, width === "narrow" ? styles.narrow : "", className ?? ""];
  return <div className={classes.join(" ").trim()}>{children}</div>;
}
