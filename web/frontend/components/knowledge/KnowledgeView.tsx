"use client";

/**
 * What Aura knows about one server: its facts, newest first, read only.
 *
 * A filter (holds now, replaced, all), a search over the sentences, and a
 * page of facts at a time. Opening a fact reads its history and links. The
 * page changes nothing and keeps nothing: the filter and the search live in
 * React state and are gone with the tab.
 */

import { useCallback, useId, useRef, useState, type FormEvent } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { SignedOutNotice } from "@/components/setup/SetupShell";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { Skeleton } from "@/components/ui/Skeleton";
import { MAX_SEARCH_LENGTH, fetchFactPage } from "@/lib/knowledgeApi";
import type { FactFilter, KnowledgeFact } from "@/lib/knowledgeShapes";
import { FILTER_KEYS } from "@/lib/knowledgeText";

import { FactDetail } from "./FactDetail";
import { FactMark, FactText, SourceLink } from "./FactText";
import { KnowledgeError } from "./KnowledgeError";
import { KnowledgeFrame } from "./KnowledgeFrame";
import { KnowledgeSummary } from "./KnowledgeSummary";
import { useSignedInRead } from "./useSignedInRead";
import styles from "./knowledge.module.css";

const FILTERS: readonly FactFilter[] = ["active", "superseded", "all"];

/** How many placeholder rows the list shows while its first page loads. */
const LOADING_ROWS = 5;

/** Facts read with "Load more", kept apart from the first page so a new filter drops them at once. */
type More = { facts: KnowledgeFact[]; next: number | null; generation: number };

export function KnowledgeView({ guildId }: { guildId: string }) {
  const { translate } = useTranslation();
  const idPrefix = useId();
  const [filter, setFilter] = useState<FactFilter>("active");
  const [typed, setTyped] = useState("");
  const [query, setQuery] = useState("");
  const [more, setMore] = useState<More | null>(null);
  const [moreState, setMoreState] = useState<"idle" | "loading" | { code: string }>("idle");
  const [openId, setOpenId] = useState<number | null>(null);
  const [guildName, setGuildName] = useState<string | null>(null);
  // Bumped whenever the filter or the search changes: a "Load more" answer
  // for an older list is dropped, never appended under the new one.
  const listGeneration = useRef(0);

  const load = useCallback(() => fetchFactPage(guildId, { status: filter, query, cursor: null }), [guildId, filter, query]);
  const { user, state, setState, reload } = useSignedInRead(load);

  const page = state.status === "ready" ? state.value : null;
  if (page !== null && page.guild.name !== guildName) {
    setGuildName(page.guild.name);
  }
  const appended = more !== null && more.generation === listGeneration.current ? more : null;
  const facts = page === null ? [] : dedupe([...page.facts, ...(appended?.facts ?? [])]);
  const nextCursor = appended !== null ? appended.next : (page?.next_cursor ?? null);

  const restart = (change: () => void) => {
    listGeneration.current += 1;
    setMore(null);
    setMoreState("idle");
    setOpenId(null);
    change();
  };

  const submitSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const next = typed.trim().slice(0, MAX_SEARCH_LENGTH);
    if (next !== query) {
      restart(() => setQuery(next));
    }
  };

  const loadMore = async () => {
    if (nextCursor === null || moreState === "loading") {
      return;
    }
    const generation = listGeneration.current;
    setMoreState("loading");
    const result = await fetchFactPage(guildId, { status: filter, query, cursor: nextCursor });
    if (generation !== listGeneration.current) {
      return;
    }
    if (result.kind === "ok") {
      setMore({ facts: [...(appended?.facts ?? []), ...result.value.facts], next: result.value.next_cursor, generation });
      setMoreState("idle");
    } else if (result.code === "not_authenticated") {
      setState({ status: "signed-out" });
    } else {
      setMoreState({ code: result.code });
    }
  };

  const searching = query !== "" || filter !== "active";

  return (
    <KnowledgeFrame
      guildId={guildId}
      section="knowledge"
      heading={guildName === null ? translate("nav_section_knowledge") : translate("knowledge_page_heading", { name: guildName })}
      lead={translate("knowledge_page_lead")}
      user={user}
      onSignedOut={() => setState({ status: "signed-out" })}
    >
      {state.status === "signed-out" ? (
        <SignedOutNotice />
      ) : (
        <>
          <KnowledgeSummary guildId={guildId} />
          {/* The filter and the search only once the server has answered:
              a switched-off or refused page offers nothing to filter. */}
          {guildName !== null && (
          <div className={styles.toolbar}>
            <div className={styles.filters} role="group" aria-label={translate("knowledge_filter_label")}>
              {FILTERS.map((value) => (
                <button
                  key={value}
                  type="button"
                  className={styles.filterButton}
                  aria-pressed={filter === value}
                  onClick={() => {
                    if (value !== filter) {
                      restart(() => setFilter(value));
                    }
                  }}
                >
                  {translate(FILTER_KEYS[value])}
                </button>
              ))}
            </div>
            <form className={styles.search} role="search" onSubmit={submitSearch}>
              <div className={styles.searchField}>
                <label htmlFor={`${idPrefix}-search`}>{translate("knowledge_search_label")}</label>
                <input
                  id={`${idPrefix}-search`}
                  type="search"
                  value={typed}
                  maxLength={MAX_SEARCH_LENGTH}
                  autoComplete="off"
                  spellCheck={false}
                  onChange={(event) => setTyped(event.target.value)}
                />
              </div>
              <Button type="submit" variant="secondary">
                {translate("knowledge_search_button")}
              </Button>
            </form>
          </div>
          )}

          {state.status === "loading" && <Skeleton label={translate("loading")} rows={LOADING_ROWS} />}
          {state.status === "error" && <KnowledgeError code={state.code} onRetry={() => void reload()} />}
          {page !== null && facts.length === 0 && !searching && (
            <EmptyState
              title={translate("knowledge_empty_title")}
              body={translate("knowledge_empty_body")}
              imageAlt={translate("image_alt_empty")}
              headingLevel="h2"
            />
          )}
          {page !== null && facts.length === 0 && searching && (
            <p className={styles.muted} role="status">
              {translate("knowledge_no_match")}
            </p>
          )}
          {facts.length > 0 && (
            <>
              <div className={styles.listHead}>
                <h2 className={styles.listTitle}>{translate("knowledge_list_heading")}</h2>
                <p className={`${styles.listCount} tabular`} aria-live="polite">
                  {translate(nextCursor === null ? "knowledge_shown_count" : "knowledge_shown_count_more", {
                    count: facts.length,
                  })}
                </p>
              </div>
              <ul className={styles.factList}>
                {facts.map((fact) => {
                  const detailId = `${idPrefix}-detail-${fact.id}`;
                  const open = openId === fact.id;
                  return (
                    <li key={fact.id} className={`${styles.fact} ${fact.status === "superseded" ? styles.superseded : ""}`}>
                      <div className={styles.factHead}>
                        <FactMark fact={fact} />
                        <div className={styles.factBody}>
                          <FactText fact={fact} showSource={false} clamped={!open} />
                          <div className={styles.factActions}>
                            {fact.source_url !== null && <SourceLink url={fact.source_url} />}
                            <Button
                              size="small"
                              variant="ghost"
                              aria-expanded={open}
                              aria-controls={open ? detailId : undefined}
                              onClick={() => setOpenId(open ? null : fact.id)}
                            >
                              {translate(open ? "knowledge_hide_details" : "knowledge_show_details")}
                            </Button>
                          </div>
                        </div>
                      </div>
                      {open && <FactDetail guildId={guildId} factId={fact.id} id={detailId} />}
                    </li>
                  );
                })}
              </ul>
              {typeof moreState === "object" && (
                <KnowledgeError code={moreState.code} onRetry={() => void loadMore()} live />
              )}
              {nextCursor !== null && (
                <div className={styles.moreRow}>
                  <Button variant="secondary" busy={moreState === "loading"} disabled={moreState === "loading"} onClick={() => void loadMore()}>
                    {translate(moreState === "loading" ? "loading" : "knowledge_load_more")}
                  </Button>
                </div>
              )}
            </>
          )}
        </>
      )}
    </KnowledgeFrame>
  );
}

/** The facts in order, each once: a fact that moved between two pages is not shown twice. */
function dedupe(facts: readonly KnowledgeFact[]): KnowledgeFact[] {
  const seen = new Set<number>();
  return facts.filter((fact) => (seen.has(fact.id) ? false : (seen.add(fact.id), true)));
}
