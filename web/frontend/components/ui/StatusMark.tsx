import styles from "./StatusMark.module.css";

/**
 * The three states of a fact in Lyvure's shape language:
 *  - current: a solid accent square, a fact that holds now;
 *  - outdated: a dashed square, a fact that was replaced by a newer one;
 *  - open: an outlined square, a question or a candidate nobody confirmed yet.
 */
export type FactStatus = "current" | "outdated" | "open";

type StatusMarkProps = {
  status: FactStatus;
  /**
   * The status in words, because the shape alone tells a screen reader
   * nothing; pass the translated label of the status. `null` only where the
   * mark is pure decoration next to text that already says what it means.
   */
  label: string | null;
  /** Show the label next to the mark instead of only to assistive technology. */
  showLabel?: boolean;
};

/** A small square that shows whether a fact is current, outdated or open. */
export function StatusMark({ status, label, showLabel = false }: StatusMarkProps) {
  return (
    <span className={styles.wrapper}>
      <span className={`${styles.mark} ${styles[status]}`} aria-hidden="true" />
      {label !== null && <span className={showLabel ? styles.label : "visually-hidden"}>{label}</span>}
    </span>
  );
}
