"use client";

import { useId, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { StatusMark } from "@/components/ui/StatusMark";
import { formatDate } from "@/lib/knowledgeText";

import styles from "./AskDemo.module.css";

/** One cited source of an example answer: a channel and the day it was recorded. */
type DemoSource = { channelKey: string; recordedOn: string };

/** One example question and the answer Aura would give from an invented record. */
type DemoExample = {
  id: string;
  questionKey: string;
  leadKey: string;
  sources: readonly DemoSource[];
  /** A fact the answer's fact replaced, shown struck through. */
  earlier?: { textKey: string; replacedOn: string };
  /** What the record does not hold, said plainly instead of guessed. */
  notRecordedKey?: string;
};

/**
 * The three examples: a fact that was replaced, two linked facts in one
 * answer, and a question the record only partly covers. Together they show
 * the four parts of the knowledge model without a single real server, member
 * or message: every sentence is a translation key, every date a fixed day.
 */
export const DEMO_EXAMPLES: readonly DemoExample[] = [
  {
    id: "changed",
    questionKey: "demo_q_changed",
    leadKey: "demo_a_changed",
    sources: [{ channelKey: "demo_channel_announcements", recordedOn: "2026-11-12T12:00:00Z" }],
    earlier: { textKey: "demo_earlier_changed", replacedOn: "2026-11-12T12:00:00Z" },
  },
  {
    id: "linked",
    questionKey: "demo_q_linked",
    leadKey: "demo_a_linked",
    sources: [
      { channelKey: "demo_channel_mentoring", recordedOn: "2026-10-03T12:00:00Z" },
      { channelKey: "demo_channel_rules", recordedOn: "2026-10-20T12:00:00Z" },
    ],
  },
  {
    id: "partial",
    questionKey: "demo_q_partial",
    leadKey: "demo_a_partial",
    sources: [{ channelKey: "demo_channel_events", recordedOn: "2026-11-28T12:00:00Z" }],
    notRecordedKey: "demo_not_recorded_partial",
  },
];

/**
 * An example of /aura-ask: pick a question, see the answer card.
 *
 * Labelled as an example twice -- above the questions and on the card -- so
 * nobody reads it as a real server's answer. The card follows the Discord
 * card's grammar (docs/DESIGN.md, "Stufe 6d"): the open ring for an answer,
 * numbered sources with channel and day, a replaced fact dashed and struck
 * through, what is not recorded said in words, "AI-generated" at the foot.
 *
 * Notes
 * -----
 * All three cards sit in one grid cell, so the stage always has the height
 * of the tallest and nothing below it moves when the question changes. The
 * hidden ones are `visibility: hidden` (and so out of the accessibility
 * tree); the shown one fades in, inside a `prefers-reduced-motion:
 * no-preference` query only. Nothing plays by itself: the reader chooses.
 */
export function AskDemo() {
  const { locale, translate } = useTranslation();
  const [selected, setSelected] = useState<string>(DEMO_EXAMPLES[0]?.id ?? "");
  const idPrefix = useId();
  const labelId = `${idPrefix}-label`;

  return (
    <div className={styles.demo} {...revealProps(1)}>
      <div className={styles.intro}>
        <p id={labelId} className={styles.label}>
          {translate("demo_label")}
        </p>
        <h3 className={styles.title}>{translate("demo_title")}</h3>
        <p className={styles.note}>{translate("demo_note")}</p>
        <div className={styles.questions} role="group" aria-labelledby={labelId}>
          {DEMO_EXAMPLES.map((example) => (
            <button
              key={example.id}
              type="button"
              className={styles.question}
              aria-pressed={example.id === selected}
              aria-controls={`${idPrefix}-${example.id}`}
              onClick={() => setSelected(example.id)}
            >
              <span className={styles.questionMark} aria-hidden="true" />
              <span dir="auto">{translate(example.questionKey)}</span>
            </button>
          ))}
        </div>
      </div>
      <div className={styles.stage} aria-live="polite">
        {DEMO_EXAMPLES.map((example) => {
          const shown = example.id === selected;
          return (
            <article
              key={example.id}
              id={`${idPrefix}-${example.id}`}
              className={styles.card}
              data-shown={shown ? "true" : "false"}
              aria-hidden={shown ? undefined : true}
            >
              <p className={styles.asked}>
                <span className={styles.command}>/aura-ask</span>
                <span dir="auto">{translate(example.questionKey)}</span>
              </p>
              <div className={styles.answer}>
                <p className={styles.kind}>
                  <span className={styles.ring} aria-hidden="true" />
                  <span>{translate("demo_card_kind")}</span>
                  <span className={styles.exampleTag}>{translate("demo_card_example")}</span>
                </p>
                <p className={styles.lead} dir="auto">
                  {translate(example.leadKey)}
                </p>
                {example.notRecordedKey !== undefined && (
                  <p className={styles.gap}>
                    <StatusMark status="open" label={null} />
                    <span>{translate("demo_not_recorded", { topic: translate(example.notRecordedKey) })}</span>
                  </p>
                )}
                {example.earlier !== undefined && (
                  <p className={styles.earlier}>
                    <StatusMark status="outdated" label={translate("status_outdated")} />
                    <span>
                      <span className={styles.earlierText}>{translate(example.earlier.textKey)}</span>{" "}
                      <span className={styles.meta}>
                        {translate("demo_replaced_on", { date: formatDate(example.earlier.replacedOn, locale) })}
                      </span>
                    </span>
                  </p>
                )}
                <ol className={styles.sources} aria-label={translate("demo_sources_label")}>
                  {example.sources.map((source, index) => (
                    <li key={source.channelKey} className={styles.source}>
                      <span className={styles.number}>{index + 1}</span>
                      <StatusMark status="current" label={translate("status_current")} />
                      <span>{translate(source.channelKey)}</span>
                      <span aria-hidden="true">·</span>
                      <span>{formatDate(source.recordedOn, locale)}</span>
                    </li>
                  ))}
                </ol>
                <p className={styles.footer}>{translate("demo_card_footer")}</p>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
