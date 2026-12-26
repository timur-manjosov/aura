"use client";

import { useEffect, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LoadingLine } from "@/components/ui/LoadingLine";
import type { ApiResult } from "@/lib/api";
import { fetchFactDetail } from "@/lib/knowledgeApi";
import type { FactDetail as Detail, KnowledgeFact } from "@/lib/knowledgeShapes";
import { formatDate } from "@/lib/knowledgeText";

import { FactMark, FactText } from "./FactText";
import { KnowledgeError } from "./KnowledgeError";
import styles from "./knowledge.module.css";

type DetailState = { status: "loading" } | { status: "error"; code: string } | { status: "ready"; detail: Detail };

/**
 * One fact's history and links, read when it is opened.
 *
 * The history runs oldest first: what the fact replaced, the fact, what
 * replaced it. It is drawn as a chain on one thin line: every step says
 * which version it is and which fact it replaced on which day, a replaced
 * fact has a dashed frame, the opened one a accent frame; linked facts hang
 * off a thin line.
 */
export function FactDetail({ guildId, factId, id }: { guildId: string; factId: number; id: string }) {
  const { locale, translate } = useTranslation();
  const [state, setState] = useState<DetailState>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    void fetchFactDetail(guildId, factId)
      .catch((): ApiResult<Detail> => ({ kind: "error", code: "error_generic" }))
      .then((result) => {
        if (current) {
          setState(result.kind === "ok" ? { status: "ready", detail: result.value } : { status: "error", code: result.code });
        }
      });
    return () => {
      current = false;
    };
  }, [guildId, factId, attempt]);

  return (
    <div id={id} className={styles.detail}>
      {state.status === "loading" && <LoadingLine label={translate("loading")} />}
      {state.status === "error" && (
        <KnowledgeError
          code={state.code}
          onRetry={() => {
            setState({ status: "loading" });
            setAttempt((value) => value + 1);
          }}
        />
      )}
      {state.status === "ready" && (
        <>
          <section>
            <h3>{translate("knowledge_history_heading")}</h3>
            {state.detail.history.length <= 1 ? (
              <p className={`${styles.muted} ${styles.small}`}>{translate("knowledge_history_none")}</p>
            ) : (
              <ol className={styles.timeline}>
                {state.detail.history.map((item, index, history) => (
                  <li
                    key={item.id}
                    className={[
                      styles.timelineItem,
                      item.status === "superseded" ? styles.superseded : "",
                      item.id === factId ? styles.here : "",
                    ].join(" ")}
                    aria-current={item.id === factId ? "true" : undefined}
                  >
                    <FactMark fact={item} />
                    <div className={styles.factBody}>
                      <p className={styles.step}>
                        <span>
                          {translate("knowledge_history_step", { position: index + 1, total: history.length })}
                        </span>
                        {item.id === factId && <span className={styles.stepHere}>{translate("knowledge_history_this")}</span>}
                      </p>
                      <ReplacedLine previous={history[index - 1]} locale={locale} />
                      <FactText fact={item} />
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </section>
          <section>
            <h3>{translate("knowledge_linked_heading")}</h3>
            {state.detail.linked.length === 0 ? (
              <p className={`${styles.muted} ${styles.small}`}>{translate("knowledge_linked_none")}</p>
            ) : (
              <ul className={styles.linkedList}>
                {state.detail.linked.map((item) => (
                  <li key={item.id} className={`${styles.linkedItem} ${item.status === "superseded" ? styles.superseded : ""}`}>
                    <FactMark fact={item} />
                    <div className={styles.factBody}>
                      <FactText fact={item} />
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      )}
    </div>
  );
}

/**
 * "Replaced #12 on 3 Oct 2026" above a step of the chain, from the step
 * before it; nothing for the first step. The day is the one the previous
 * fact was marked replaced, and is left out when that is not recorded.
 */
function ReplacedLine({ previous, locale }: { previous: KnowledgeFact | undefined; locale: string }) {
  const { translate } = useTranslation();
  if (previous === undefined) {
    return null;
  }
  const date = previous.superseded_at === null ? "" : formatDate(previous.superseded_at, locale);
  return (
    <p className={styles.replaced}>
      <span className={styles.replacedArrow} aria-hidden="true" />
      <span>
        {date === ""
          ? translate("knowledge_history_replaced_undated", { id: previous.id })
          : translate("knowledge_history_replaced", { id: previous.id, date })}
      </span>
    </p>
  );
}
