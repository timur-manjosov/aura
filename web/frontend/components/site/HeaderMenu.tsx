"use client";

import { useEffect, useId, useRef, useState, type ReactNode } from "react";

import styles from "./SiteHeader.module.css";

type MenuProps = {
  label: string;
  trigger: ReactNode;
  children: ReactNode;
  kind: "language" | "menu" | "account";
};

/** A disclosure with ordinary tab order. Escape and a completed selection restore focus. */
export function HeaderMenu({ label, trigger, children, kind }: MenuProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    function outside(event: PointerEvent) {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);

  function close() {
    setOpen(false);
    button.current?.focus({ preventScroll: true });
  }
  return (
    <div
      ref={root}
      className={styles[kind]}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape" && open) close();
      }}
    >
      <button type="button" ref={button} aria-controls={id} aria-expanded={open}
        className={styles.toggle} onClick={() => setOpen(!open)} aria-label={label}>
        {trigger}
      </button>
      <div id={id} hidden={!open} className={styles.pop} onClick={(event) => {
        if ((event.target as Element).closest("a, button")) close();
      }}>
        <p>{label}</p>
        {children}
      </div>
    </div>
  );
}
