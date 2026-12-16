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

/** A short message in a bordered box, coloured by what kind of news it is. */
export function Notice({ children, tone = "info", live = false }: NoticeProps) {
  return (
    <div
      className={`${styles.notice} ${styles[tone]}`}
      role={live ? (tone === "danger" ? "alert" : "status") : undefined}
    >
      {children}
    </div>
  );
}
