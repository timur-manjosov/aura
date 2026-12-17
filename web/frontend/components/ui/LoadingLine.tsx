import styles from "./LoadingLine.module.css";

type LoadingLineProps = {
  /** The translated "Loading…". */
  label: string;
};

/**
 * A short loading state in the shape language: a dashed square (a fact not
 * yet there) next to the word, announced politely to assistive technology.
 */
export function LoadingLine({ label }: LoadingLineProps) {
  return (
    <p className={styles.loading} role="status">
      <span className={styles.mark} aria-hidden="true" />
      {label}
    </p>
  );
}
