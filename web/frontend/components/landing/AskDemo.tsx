"use client";

import { useRef, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Icon } from "@/components/ui/Icon";
import { SECTION_IDS } from "@/lib/site";

import { DistillScene } from "./DistillScene";
import type { useDemo } from "./useDemo";
import styles from "./AskDemo.module.css";

const EXAMPLES = [
  {
    label: "demo_event", name: "Mika", question: "demo_event_question", answer: "demo_event_answer",
    source: { channel: "#events", time: "2026-05-14T18:04:00Z", message: "demo_event_message" },
  },
  {
    label: "moment_onboarding_title", name: "Lou", question: "demo_intro_question", answer: "demo_intro_answer",
    source: { channel: "#welcome", time: "2026-05-12T09:15:00Z", message: "demo_intro_answer" },
  },
  {
    label: "demo_gap", name: "Sam", question: "demo_gap_question", answer: "demo_gap_answer", source: null,
  },
];

function Stamp({ time }: { time: string }) {
  const { locale } = useTranslation();
  const date = new Intl.DateTimeFormat(locale, { day: "numeric", month: "short", timeZone: "UTC" });
  return <time dateTime={time}>{date.format(new Date(time))} · {time.slice(11, 16)}</time>;
}

export function AskDemo({ demo }: { demo: ReturnType<typeof useDemo> }) {
  const { translate } = useTranslation();
  const [index, setIndex] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  const { step, running, playing, reduced, seek } = demo;
  const { source } = EXAMPLES[index];
  const steps = ["demo_question", "demo_check", source ? "demo_answer" : "demo_gap", source ? "demo_source" : "demo_unchanged"];
  const control = reduced ? "demo_next" : running ? "demo_pause" : step === 3 ? "demo_again" : "demo_play";

  function choose(value: number) {
    setIndex(value);
    seek(reduced ? 3 : 0, !reduced);
  }

  function showSource() {
    seek(3);
    dialog.current?.showModal();
  }

  return (
    <section ref={demo.panel} id={SECTION_IDS.how} aria-label={translate("demo_label")}
      className={`island ${styles.stage}`} data-playing={playing} data-step={step} tabIndex={-1}>
      <div className={styles.head}>
        <span className={styles.live}>{translate("demo_label")}</span>
        <label className={styles.picker}>
          <select aria-label={translate("demo_title")} value={index} onChange={(e) => choose(Number(e.target.value))}>
            {EXAMPLES.map((example, i) => <option value={i} key={example.name}>{translate(example.label)}</option>)}
          </select>
          <Icon name="down" size={14} />
        </label>
      </div>
      <div className={styles.process}>
        <div className={styles.stack}>
          {EXAMPLES.map((example, i) => (
            <article key={example.name} className={styles.message} aria-hidden={i !== index}>
              <div className={styles.chat}>
                <span className={styles.avatar}><Icon name="discord" size={19} /></span>
                <b>{example.name}</b><small>14:26</small>
              </div>
              <p><code>/lyvure-ask</code> {translate(example.question)}</p>
            </article>
          ))}
        </div>
        <DistillScene />
        <div className={styles.stack}>
          {EXAMPLES.map((example, i) => (
            <article key={example.name} aria-label={translate("demo_card_kind")} className={`${styles.message} ${styles.answer}`} aria-hidden={i !== index}>
              <div className={styles.chat}>
                <svg aria-hidden="true" className={styles.avatar} viewBox="0 0 64 64">
                  <path fill="#F1F7F5" fillRule="evenodd" d="M8 15H19.5L32 34.5L33 32.94L47.183 27.065L37 41V55H27V41Z" />
                  <path fill="#51EFBA" d="M37.25 26.31L44.5 15H56L52.286 20.082Z" />
                </svg>
                <b>{translate("app_name")}</b><span className={styles.flag}>{translate("demo_card_example")}</span>
                <small>{step >= 2 && example.source ? <><Icon name="check" size={14} />{translate("demo_verified")}</> : "14:26"}</small>
              </div>
              <div className={styles.stack}>
                <div className={styles.result} aria-hidden={step < 2}>
                  <p>{translate(example.answer)}</p>
                  {example.source ? (
                    <button className={styles.cite} onClick={showSource} type="button" aria-haspopup="dialog">
                      <Icon name="source" size={14} />{example.source.channel}
                      <Stamp time={example.source.time} /><Icon name="up" size={13} />
                    </button>
                  ) : <span className={styles.cite}><Icon name="search" size={15} />{translate("demo_gap")}</span>}
                </div>
                <div className={styles.waiting} aria-hidden={step >= 2}>
                  <span><Icon name={step ? "search" : "chat"} size={16} />{translate(step ? "demo_check" : "demo_received")}</span>
                  {step === 1 && example.source && <small>{example.source.channel} · <Stamp time={example.source.time} /></small>}
                </div>
              </div>
            </article>
          ))}
        </div>
      </div>
      <span className="visually-hidden" role="status">
        {translate(steps[step])} · {translate(step >= 2 ? EXAMPLES[index].answer : EXAMPLES[index].question)}
      </span>
      <div className={styles.controls}>
        <button type="button" aria-label={translate(control)} onClick={demo.toggle}>
          <Icon name={reduced ? "forward" : control === "demo_again" ? "replay" : running ? "pause" : "play"} size={16} />
        </button>
        <div className={styles.steps}>
          {steps.map((key, i) => (
            <button type="button" key={key} aria-label={`${i + 1} · ${translate(key)}`} aria-pressed={i === step}
              onClick={() => i === 3 && source ? showSource() : seek(i)}>
              <span>0{i + 1}</span><b>{translate(key)}</b>
            </button>
          ))}
        </div>
        <button type="button" aria-label={`${translate("demo_next")} · ${translate(EXAMPLES[(index + 1) % EXAMPLES.length].label)}`}
          onClick={() => choose((index + 1) % EXAMPLES.length)}>
          <Icon name="next" size={17} />
        </button>
      </div>
      <div ref={demo.progress} className={styles.progress} aria-hidden="true" />
      <dialog ref={dialog} className={styles.source} aria-labelledby="sample-source">
        <h2 id="sample-source">{source?.channel}</h2>
        {source && (
          <>
            <small>{translate("demo_label")} · <Stamp time={source.time} /></small>
            <blockquote>{translate(source.message)}</blockquote>
          </>
        )}
        <button type="button" onClick={() => dialog.current?.close()}>{translate("close_button")}</button>
      </dialog>
    </section>
  );
}
