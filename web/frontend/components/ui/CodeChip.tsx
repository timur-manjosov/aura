import styles from "./CodeChip.module.css";

type CodeChipProps = {
  /** A command exactly as a member types it in Discord, e.g. `/lyvure-ask`. */
  command: string;
};

/** A slash command, set in mono. The command itself is never translated. */
export function CodeChip({ command }: CodeChipProps) {
  return <code className={styles.chip}>{command}</code>;
}
