import type { ReactNode } from "react";

import styles from "./Notice.module.css";

type NoticeProps = {
  children: ReactNode;
  tone?: "info" | "success" | "warning" | "danger";
  /**
   * Announce the notice when it appears. Only for something that happens in
   * response to the user (a failed action, a finished checkout), never for
   * text that is simply part of the page.
   */
  live?: boolean;
};

/**
 * A short message in a bordered box, marked by what kind of news it is.
 *
 * The tone is carried three ways, so colour is never the only one: the
 * words themselves, the colour of the edge, and the shape of the mark (a
 * ring for information, a solid square for success, an outlined square for
 * a warning, a square on its corner for an error).
 */
export function Notice({ children, tone = "info", live = false }: NoticeProps) {
  return (
    <div
      className={`${styles.notice} ${styles[tone]}`}
      role={live ? (tone === "danger" ? "alert" : "status") : undefined}
    >
      <span className={styles.mark} aria-hidden="true" />
      <div className={styles.body}>{children}</div>
    </div>
  );
}
