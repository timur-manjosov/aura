import type { ReactNode } from "react";

import { Icon } from "./Icon";
import styles from "./EmptyState.module.css";

type EmptyStateProps = {
  title: string;
  body: string;
  children?: ReactNode;
  headingLevel?: "h2" | "h3";
};

export function EmptyState({ title, body, children, headingLevel: Heading = "h3" }: EmptyStateProps) {
  return (
    <div className={styles.empty}>
      <Icon name="stack" size={28} />
      <Heading>{title}</Heading>
      <p>{body}</p>
      {children}
    </div>
  );
}
