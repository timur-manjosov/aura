"use client";

import { useMemo, useState } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { matchesFilter } from "@/lib/displayText";

import styles from "./GuildListTools.module.css";

export const GUILD_FILTER_MIN_COUNT = 9;
export const GUILD_PAGE_SIZE = 24;
const MAX_FILTER_LENGTH = 100;

type Named = { name: string };
type Filters<T> = Partial<Record<string, (item: T) => boolean>>;

/** Only filtering resets the page. A different layout costs no requests and keeps all results. */
export function useGuildList<T extends Named>(guilds: readonly T[], filters: Filters<T>) {
  const [filter, setFilterValue] = useState("");
  const [scope, setScopeValue] = useState("");
  const [compact, setCompact] = useState(false);
  const [pages, setPages] = useState(1);
  const predicate = filters[scope];
  const matching = useMemo(
    () => guilds.filter((guild) => (!predicate || predicate(guild)) && matchesFilter(guild.name, filter)),
    [guilds, filter, predicate],
  );
  const limit = pages * GUILD_PAGE_SIZE;
  return {
    shown: matching.slice(0, limit),
    matching: matching.length,
    remaining: Math.max(0, matching.length - limit),
    filter,
    scope: predicate ? scope : "",
    options: Object.keys(filters),
    compact,
    setCompact,
    setFilter: (value: string) => {
      setFilterValue(value);
      setPages(1);
    },
    setScope: (value: string) => {
      setScopeValue(value);
      setPages(1);
    },
    showMore: () => setPages((previous) => previous + 1),
  };
}

type GuildListToolbarProps = {
  total: number;
  list: ReturnType<typeof useGuildList>;
};

export function GuildListToolbar({ total, list }: GuildListToolbarProps) {
  const { translate } = useTranslation();
  const filtering = list.filter.trim() !== "" || list.scope !== "";
  return (
    <div className={styles.toolbar}>
      {total >= GUILD_FILTER_MIN_COUNT && (
        <label className={styles.field}>
          <Icon name="search" size={17} />
          <input type="search" aria-label={translate("guilds_filter_label")}
            placeholder={translate("guilds_filter_label")} value={list.filter}
            maxLength={MAX_FILTER_LENGTH} autoComplete="off" spellCheck={false}
            onChange={(event) => list.setFilter(event.target.value)} />
        </label>
      )}
      {list.options.length > 0 && (
        <div className={styles.segment} role="group" aria-label={translate("nav_app_servers")}>
          {["", ...list.options].map((key) => (
            <button type="button" key={key} aria-pressed={key === list.scope} onClick={() => list.setScope(key)}>
              {translate(key || "knowledge_filter_all")}
            </button>
          ))}
        </div>
      )}
      <div className={`${styles.segment} ${styles.view}`} role="group" aria-label={translate("guilds_view")}>
        {[false, true].map((compact) => {
          const label = translate(compact ? "guilds_list" : "guilds_cards");
          return (
            <button type="button" key={label} aria-label={label} title={label}
              aria-pressed={list.compact === compact} onClick={() => list.setCompact(compact)}>
              <Icon name={compact ? "list" : "grid"} size={16} /><span>{label}</span>
            </button>
          );
        })}
      </div>
      <p className="visually-hidden" aria-live="polite">
        {filtering
          ? translate("guilds_showing", { shown: list.matching, total })
          : translate("guilds_count", { count: total })}
      </p>
      {filtering && list.matching === 0 && (
        <Button size="small" variant="ghost" onClick={() => { list.setFilter(""); list.setScope(""); }}>
          {translate("guilds_reset")}
        </Button>
      )}
    </div>
  );
}

export function GuildListMore({ remaining, onMore }: { remaining: number; onMore: () => void }) {
  const { translate } = useTranslation();
  if (remaining === 0) return null;
  return (
    <div className={styles.more}>
      <Button variant="secondary" onClick={onMore}>
        {translate("guilds_show_more", { count: Math.min(remaining, GUILD_PAGE_SIZE) })}
      </Button>
      <p className="tabular">{translate("guilds_remaining", { count: remaining })}</p>
    </div>
  );
}
