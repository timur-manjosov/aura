"use client";

import { useEffect, useId, useRef, useState } from "react";

import styles from "./KnowledgeChain.module.css";

type KnowledgeChainProps = {
  /** The visible sentence under the scene that says what it shows. */
  caption: string;
};

/**
 * The hero's small scene of the knowledge model, drawn in the shape language.
 *
 * Three current facts (solid squares) are joined by thin lines and lead into
 * the ring. A new fact arrives above the middle one; the middle one becomes
 * superseded (its fill fades and its dashed outline stays), the line to its
 * successor draws, and the chain continues through the new fact. Then the
 * scene rests, fades back and repeats: one cycle is 10 seconds.
 *
 * Notes
 * -----
 * Decoration only: the SVG is `aria-hidden`, and the caption next to it says
 * in words what it shows. Only `opacity` and `transform` are animated, all
 * inside a `prefers-reduced-motion: no-preference` query; without it the
 * elements' base styles are the scene's end state, so a reader who asked for
 * less motion sees the finished picture. An IntersectionObserver pauses the
 * animation while the scene is off screen. The SVG's box is fixed by its
 * viewBox, so nothing moves when it renders.
 */
export function KnowledgeChain({ caption }: KnowledgeChainProps) {
  const sceneRef = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(true);
  const gradientId = `knowledge-chain-gold-${useId().replace(/:/g, "")}`;

  useEffect(() => {
    const scene = sceneRef.current;
    if (scene === null || typeof IntersectionObserver === "undefined") {
      return;
    }
    const observer = new IntersectionObserver(([entry]) => setPlaying(entry?.isIntersecting ?? false));
    observer.observe(scene);
    return () => observer.disconnect();
  }, []);

  const gold = `url(#${gradientId})`;
  return (
    <figure className={styles.figure}>
      <div ref={sceneRef} className={styles.scene} data-playing={playing ? "true" : "false"}>
        <svg className={styles.svg} viewBox="0 0 560 140" aria-hidden="true" focusable="false">
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#f5c542" />
              <stop offset="1" stopColor="#b8860b" />
            </linearGradient>
          </defs>

          {/* The chain's links. The middle one stays as a faint dashed trace
              once the solid link above it has faded. */}
          <line className={styles.link} x1="57" y1="104" x2="159" y2="104" />
          <line className={styles.linkTrace} x1="177" y1="104" x2="279" y2="104" />
          <line className={`${styles.link} ${styles.oldLink}`} x1="177" y1="104" x2="279" y2="104" />
          <line className={styles.link} x1="297" y1="104" x2="430" y2="104" />
          <line className={`${styles.link} ${styles.successorLink}`} x1="168" y1="93" x2="168" y2="47" />
          <line className={`${styles.link} ${styles.newLink}`} x1="177" y1="42" x2="280" y2="96" />

          {/* Facts: A and C stay current; B is replaced by N. */}
          <rect className={styles.fact} x="39" y="95" width="18" height="18" rx="1.5" fill={gold} />
          <rect className={styles.superseded} x="159.75" y="95.75" width="16.5" height="16.5" rx="1.5" />
          <rect className={`${styles.fact} ${styles.replacedFill}`} x="159" y="95" width="18" height="18" rx="1.5" fill={gold} />
          <rect className={styles.fact} x="279" y="95" width="18" height="18" rx="1.5" fill={gold} />
          <rect className={`${styles.fact} ${styles.newFact}`} x="159" y="29" width="18" height="18" rx="1.5" fill={gold} />

          {/* The ring: Aura, holding the record. */}
          <g className={styles.ring}>
            <path
              d="M501.95 92.37 A34 34 0 1 1 481.63 72.05"
              fill="none"
              stroke={gold}
              strokeWidth="5"
            />
            <rect
              x="489.54"
              y="75.46"
              width="9"
              height="9"
              transform="rotate(45 494.04 79.96)"
              fill={gold}
            />
          </g>
        </svg>
      </div>
      <figcaption className={styles.caption}>{caption}</figcaption>
    </figure>
  );
}
