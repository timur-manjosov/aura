import type { ReactNode } from "react";

import { StatusMark } from "@/components/ui/StatusMark";

import styles from "./setup.module.css";

/** Whether a feature is on as Lyvure has it, off, or changed on this page and not applied yet. */
export type SectionStatus = "on" | "off" | "changed";

const MARK_OF_STATUS = { on: "current", off: "open", changed: "outdated" } as const;

type SetupSectionProps = {
  id: string;
  title: string;
  body: string;
  status: SectionStatus;
  statusLabel: string;
  children: ReactNode;
};

/**
 * One of the four settings. Its mark follows the shape language: a solid
 * square while the feature is on, an outlined one while it is off, a dashed
 * one while this page holds a change to it that is not applied yet.
 */
export function SetupSection({ id, title, body, status, statusLabel, children }: SetupSectionProps) {
  return (
    <section className={`${styles.section} enter`} aria-labelledby={id}>
      <div className={styles.sectionHeader}>
        <h2 id={id}>{title}</h2>
        <StatusMark status={MARK_OF_STATUS[status]} label={statusLabel} showLabel />
      </div>
      <p className={styles.muted}>{body}</p>
      {children}
    </section>
  );
}
