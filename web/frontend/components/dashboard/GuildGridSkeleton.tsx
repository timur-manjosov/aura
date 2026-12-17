import styles from "./GuildGridSkeleton.module.css";

type GuildGridSkeletonProps = {
  /** The translated "Loading…", announced to assistive technology. */
  label: string;
  /** How many placeholder cards to show. */
  count?: number;
};

/** A few placeholder cards fill a row on most screens without suggesting a server count. */
const DEFAULT_PLACEHOLDER_COUNT = 3;

/**
 * The list's loading state: placeholder cards in the shape of the real ones
 * (a dashed square where the icon goes, two quiet bars), so the page keeps
 * its layout while the servers load instead of showing a spinner. The
 * placeholders are hidden from assistive technology; the label is announced.
 */
export function GuildGridSkeleton({ label, count = DEFAULT_PLACEHOLDER_COUNT }: GuildGridSkeletonProps) {
  return (
    <div className={styles.wrapper}>
      <p className="visually-hidden" role="status">
        {label}
      </p>
      <ul className={styles.grid} aria-hidden="true">
        {Array.from({ length: count }, (_, index) => (
          <li key={index} className={styles.card}>
            <span className={styles.icon} />
            <span className={styles.lines}>
              <span className={styles.bar} />
              <span className={`${styles.bar} ${styles.short}`} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
