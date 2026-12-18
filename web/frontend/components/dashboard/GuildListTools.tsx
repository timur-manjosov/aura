"use client";

import { useId, useMemo, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button } from "@/components/ui/Button";
import { matchesFilter } from "@/lib/displayText";

import styles from "./GuildListTools.module.css";

/** From this many servers on, the list gets a filter field. Below it, a filter is clutter. */
export const GUILD_FILTER_MIN_COUNT = 9;

/** How many servers are shown before "Show more"; one more page per press. */
export const GUILD_PAGE_SIZE = 24;

/** The longest filter text accepted; no server name is longer than 100 characters. */
const MAX_FILTER_LENGTH = 100;

type Named = { name: string };

type GuildList<T> = {
  /** The servers to render now: filtered, then cut to the pages shown. */
  shown: readonly T[];
  /** How many servers match the filter. */
  matching: number;
  /** How many matching servers are not rendered yet. */
  remaining: number;
  filter: string;
  setFilter: (value: string) => void;
  showMore: () => void;
};

/**
 * A server list's filter and paging. Changing the filter starts again at the
 * first page, so a narrowed list never opens half-way down.
 *
 * Notes
 * -----
 * Paging is only what is drawn: every server is already in memory, the
 * backend is asked nothing more. With hundreds of servers it keeps the first
 * paint small and the page's keyboard order short.
 */
export function useGuildList<T extends Named>(guilds: readonly T[]): GuildList<T> {
  const [filter, setFilterValue] = useState("");
  const [pages, setPages] = useState(1);
  const matching = useMemo(() => guilds.filter((guild) => matchesFilter(guild.name, filter)), [guilds, filter]);
  const limit = pages * GUILD_PAGE_SIZE;
  return {
    shown: matching.slice(0, limit),
    matching: matching.length,
    remaining: Math.max(0, matching.length - limit),
    filter,
    setFilter: (value: string) => {
      setFilterValue(value);
      setPages(1);
    },
    showMore: () => setPages((previous) => previous + 1),
  };
}

type GuildListToolbarProps = {
  total: number;
  list: Pick<GuildList<Named>, "filter" | "setFilter" | "matching">;
};

/**
 * The line above a server list: how many there are and, from
 * `GUILD_FILTER_MIN_COUNT` on, a filter field. The count says "x of y" while
 * a filter narrows the list, and is announced politely when it changes.
 */
export function GuildListToolbar({ total, list }: GuildListToolbarProps) {
  const { translate } = useTranslation();
  const filterId = useId();
  const filtering = list.filter.trim() !== "";
  return (
    <div className={styles.toolbar}>
      {total >= GUILD_FILTER_MIN_COUNT && (
        <div className={styles.filter}>
          <label htmlFor={filterId}>{translate("guilds_filter_label")}</label>
          <span className={styles.field}>
            <span className={styles.searchMark} aria-hidden="true" />
            <input
              id={filterId}
              type="search"
              value={list.filter}
              maxLength={MAX_FILTER_LENGTH}
              autoComplete="off"
              spellCheck={false}
              onChange={(event) => list.setFilter(event.target.value)}
            />
          </span>
        </div>
      )}
      <p className={`${styles.count} tabular`} aria-live="polite">
        {filtering
          ? translate("guilds_showing", { shown: list.matching, total })
          : translate("guilds_count", { count: total })}
      </p>
    </div>
  );
}

/** "Show more" under a paged list, naming how many are left; nothing when all are shown. */
export function GuildListMore({ remaining, onMore }: { remaining: number; onMore: () => void }) {
  const { translate } = useTranslation();
  if (remaining === 0) {
    return null;
  }
  return (
    <div className={styles.more}>
      <Button variant="secondary" onClick={onMore}>
        {translate("guilds_show_more", { count: Math.min(remaining, GUILD_PAGE_SIZE) })}
      </Button>
      <p className={`${styles.moreNote} tabular`}>{translate("guilds_remaining", { count: remaining })}</p>
    </div>
  );
}
