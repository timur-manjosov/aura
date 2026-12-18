import styles from "./OverviewSummary.module.css";

/** One figure of the summary, with the brand shape that stands for it. */
export type SummaryFigure = {
  key: string;
  label: string;
  value: number;
  /**
   * ring: servers; solid: a paid plan or a fact that holds; outline: Free;
   * dashed: a replaced fact or an open candidate; link: links; warning:
   * something to check.
   */
  mark: "ring" | "solid" | "outline" | "dashed" | "link" | "warning";
};

/**
 * A row of counts at the top of an overview, each derived from what the page
 * already loaded. Purely presentational; a figure of 0 is still shown, so the
 * row never changes shape between servers.
 */
export function OverviewSummary({ label, figures }: { label: string; figures: readonly SummaryFigure[] }) {
  return (
    <dl className={styles.summary} aria-label={label}>
      {figures.map((figure) => (
        <div key={figure.key} className={styles.figure} data-mark={figure.mark} data-zero={figure.value === 0}>
          <dt className={styles.label}>
            <span className={styles.mark} aria-hidden="true" />
            {figure.label}
          </dt>
          <dd className={`${styles.value} tabular`}>{figure.value}</dd>
        </div>
      ))}
    </dl>
  );
}
