"use client";

import { useEffect, useRef, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";

import styles from "./DistillScene.module.css";

/** The invented channel messages of the scene, in reading order; the second one is distilled. */
const MESSAGES = [
  { key: "distill_message_1", width: "long" },
  { key: "distill_message_2", width: "long", source: true },
  { key: "distill_message_3", width: "short" },
] as const;

/**
 * How Aura works, as one scene: messages in a channel on the left, the
 * record on the right.
 *
 * One message is picked out, a small square travels from it to the record,
 * the new fact appears there, a thin line links a related fact to it, and
 * the fact it replaces loses its fill and is struck through: it stays in
 * the record, superseded, below the facts that hold. One cycle is 11 seconds; then it rests on the end state.
 *
 * Notes
 * -----
 * The figure's caption says in words what the scene shows, and the scene
 * itself is `aria-hidden`: its sentences are an invented example, labelled
 * as one. Only `opacity` and `transform` are animated, inside a
 * `prefers-reduced-motion: no-preference` query; the base styles are the
 * end state. An IntersectionObserver pauses the cycle while the scene is
 * off screen. The layout is fixed before anything moves, so nothing shifts.
 */
export function DistillScene() {
  const { translate } = useTranslation();
  const sceneRef = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    const scene = sceneRef.current;
    if (scene === null || typeof IntersectionObserver === "undefined") {
      return;
    }
    const observer = new IntersectionObserver(([entry]) => setPlaying(entry?.isIntersecting ?? false), {
      threshold: 0.25,
    });
    observer.observe(scene);
    return () => observer.disconnect();
  }, []);

  return (
    <figure className={styles.figure}>
      <div ref={sceneRef} className={styles.scene} data-playing={playing ? "true" : "false"} aria-hidden="true">
        <div className={styles.channel}>
          <p className={styles.panelLabel}>
            <span className={styles.hash}>#</span>
            {translate("distill_channel")}
          </p>
          <ul className={styles.messages}>
            {MESSAGES.map((message) => (
              <li
                key={message.key}
                className={`${styles.message} ${"source" in message ? styles.sourceMessage : ""}`}
              >
                <span className={styles.avatar} />
                <span className={styles.messageBody}>
                  <span className={`${styles.nameBar} ${message.width === "short" ? styles.nameShort : ""}`} />
                  <span className={styles.messageText} dir="auto">
                    {translate(message.key)}
                  </span>
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className={styles.bridge}>
          <span className={styles.bridgeLine} />
          <span className={styles.packet} />
          <span className={styles.ring} />
        </div>

        <div className={styles.record}>
          <p className={styles.panelLabel}>
            <span className={styles.recordRing} />
            {translate("distill_record")}
            <span className={styles.example}>{translate("hero_record_label")}</span>
          </p>
          <ul className={styles.facts}>
            <li className={`${styles.fact} ${styles.newFact}`}>
              <span className={styles.mark} />
              <span className={styles.factBody}>
                <span className={styles.factMeta}>{translate("distill_fact_new_meta")}</span>
                <span className={styles.factText} dir="auto">
                  {translate("distill_fact_new")}
                </span>
              </span>
            </li>
            <li className={`${styles.fact} ${styles.linkedFact}`}>
              <span className={styles.linkLine} />
              <span className={styles.mark} />
              <span className={styles.factBody}>
                <span className={styles.factMeta}>{translate("distill_fact_linked_meta")}</span>
                <span className={styles.factText} dir="auto">
                  {translate("distill_fact_linked")}
                </span>
              </span>
            </li>
            <li className={`${styles.fact} ${styles.oldFact}`}>
              <span className={styles.markFrame}>
                <span className={`${styles.mark} ${styles.oldFill}`} />
              </span>
              <span className={styles.factBody}>
                <span className={styles.factMeta}>
                  <span className={styles.metaCurrent}>{translate("distill_fact_old_meta_before")}</span>
                  <span className={styles.metaReplaced}>{translate("distill_fact_old_meta")}</span>
                </span>
                <span className={styles.factText} dir="auto">
                  {translate("distill_fact_old")}
                  <span className={styles.strike} />
                </span>
              </span>
            </li>
          </ul>
        </div>
      </div>
      <figcaption className={styles.caption}>{translate("distill_caption")}</figcaption>
    </figure>
  );
}
