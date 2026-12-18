import styles from "./Skeleton.module.css";

type SkeletonProps = {
  /** The translated "Loading…", announced politely and shown beside the shapes. */
  label: string;
  /** How many placeholder rows to draw. */
  rows?: number;
  /** `row` for list entries (facts, channels), `panel` for a stack of tall panels. */
  shape?: "row" | "panel";
};

/** The most placeholder rows drawn; more would only paint shapes nobody reads. */
const MAX_ROWS = 8;

/**
 * A loading state in the shape of what is coming: dashed squares (a fact not
 * yet there) and grey bars where the text will be, with a slow light passing
 * over them. Keeps roughly the height of the content, so the page does not
 * jump when it arrives. The shapes are decoration; the label carries the
 * meaning.
 */
export function Skeleton({ label, rows = 4, shape = "row" }: SkeletonProps) {
  const count = Math.max(1, Math.min(Math.trunc(rows), MAX_ROWS));
  return (
    <div className={styles.skeleton} role="status">
      <span className={styles.label}>{label}</span>
      <div className={shape === "panel" ? styles.panels : styles.rows} aria-hidden="true">
        {Array.from({ length: count }, (_, index) => (
          <div key={index} className={shape === "panel" ? styles.panel : styles.row}>
            <span className={styles.mark} />
            <span className={styles.lines}>
              <span className={styles.line} />
              <span className={`${styles.line} ${styles.short}`} />
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
