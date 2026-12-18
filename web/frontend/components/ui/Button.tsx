import Link from "next/link";
import type { ButtonHTMLAttributes, ReactNode } from "react";

import styles from "./Button.module.css";

/**
 * `primary`: the one gold action of a view. `secondary`: outlined, for the
 * actions beside it. `ghost`: a quiet text action in dense rows (a list's
 * "details"). `danger`: an action that cannot be undone on the web.
 */
type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "default" | "small";

type CommonProps = {
  children: ReactNode;
  variant?: Variant;
  size?: Size;
  className?: string;
};

type ButtonProps = CommonProps &
  Omit<ButtonHTMLAttributes<HTMLButtonElement>, "className" | "children"> & {
    /**
     * The action is under way: a turning ring before the label, and
     * `aria-busy`. The caller still decides whether the button is disabled
     * and what its label says.
     */
    busy?: boolean;
  };

type LinkButtonProps = CommonProps & {
  href: string;
  /** Opens outside the site: adds rel="noopener noreferrer" and a new tab. */
  external?: boolean;
  /**
   * A plain <a> instead of next/link. Needed for routes the frontend does not
   * own, such as /api/auth/login: those answer with a redirect, and a
   * client-side transition would fetch them instead of navigating.
   */
  plain?: boolean;
};

function buttonClasses(
  variant: Variant = "primary",
  size: Size = "default",
  className?: string,
): string {
  return [styles.button, styles[variant], size === "small" ? styles.small : "", className ?? ""]
    .filter(Boolean)
    .join(" ");
}

/** A button. Defaults to `type="button"` so it never submits a form by accident. */
export function Button({ children, variant, size, className, type = "button", busy = false, ...rest }: ButtonProps) {
  return (
    <button
      type={type}
      className={buttonClasses(variant, size, className)}
      aria-busy={busy || undefined}
      {...rest}
    >
      {busy && <span className={styles.spinner} aria-hidden="true" />}
      {children}
    </button>
  );
}

/** A link that looks like a button. */
export function LinkButton({
  children,
  variant,
  size,
  className,
  href,
  external = false,
  plain = false,
}: LinkButtonProps) {
  const classes = buttonClasses(variant, size, className);
  if (external) {
    return (
      <a className={classes} href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  }
  if (plain) {
    return (
      <a className={classes} href={href}>
        {children}
      </a>
    );
  }
  return (
    <Link className={classes} href={href}>
      {children}
    </Link>
  );
}
