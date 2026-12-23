"use client";

import { useId, useMemo, useState, type ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button } from "@/components/ui/Button";
import { fetchDigestPreview } from "@/lib/knowledgeApi";
import { sourceLink, type DigestPreview as Preview } from "@/lib/knowledgeShapes";

import styles from "./setup.module.css";

// Interpret only the tokens the summary renderer owns. Text stays in React text nodes.
// Consume escaped punctuation before considering a link or other formatting.
const PARTS = /\\(.)|\[((?:\\.|[^\]\\])*)\]\((https:\/\/discord\.com\/channels\/\d+\/\d+\/\d+)\)|<t:(\d{1,12}):d>|~~((?:\\.|[^~\\])+)~~|\*\*([^*]+)\*\*|^-# /gmu;

function unescapeLabel(text: string): string {
  return text.replace(/\\(.)/gu, "$1");
}

function renderBlock(text: string, guild: string, dates: Intl.DateTimeFormat): ReactNode[] {
  const pieces: ReactNode[] = [];
  let from = 0;
  for (const match of text.matchAll(PARTS)) {
    const [token, literal, label, url, seconds, previous, bold] = match;
    pieces.push(text.slice(from, match.index));
    from = match.index + token.length;
    if (literal) {
      pieces.push(literal);
    } else if (url) {
      const href = sourceLink(url, guild);
      pieces.push(href === null ? unescapeLabel(label) : (
        <a key={from} href={href} target="_blank" rel="noopener noreferrer">{unescapeLabel(label)}</a>
      ));
    } else if (seconds) {
      const date = new Date(Number(seconds) * 1000);
      pieces.push(<time key={from} dateTime={date.toISOString()}>{dates.format(date)}</time>);
    } else if (previous) {
      pieces.push(<del key={from}>{unescapeLabel(previous)}</del>);
    } else if (bold) {
      pieces.push(<strong key={from}>{bold}</strong>);
    }
  }
  pieces.push(text.slice(from));
  return pieces;
}

const MESSAGES = {
  empty: "digest_preview_empty",
  off: "digest_preview_off",
  plan: "digest_preview_plan",
  changed: "digest_preview_changed",
  unavailable: "digest_preview_unavailable",
} as const;

export function DigestPreview({ guildId }: { guildId: string }) {
  const { translate, locale } = useTranslation();
  const id = useId();
  const [preview, setPreview] = useState<Preview | "unavailable" | "loading" | null>(null);
  const loading = preview === "loading";

  async function show() {
    setPreview("loading");
    try {
      const answer = await fetchDigestPreview(guildId);
      setPreview(answer.kind === "ok" ? answer.value : "unavailable");
    } catch {
      setPreview("unavailable");
    }
  }

  const dates = useMemo(() => new Intl.DateTimeFormat(locale, { dateStyle: "medium" }), [locale]);
  return (
    <div className={styles.preview}>
      <Button type="button" size="small" variant="secondary" onClick={show} busy={loading}
        disabled={loading} aria-controls={id}>
        {translate("digest_preview_button")}
      </Button>
      <div id={id} role="status" aria-busy={loading}>
        {preview === "loading" ? translate("loading") :
          preview === "unavailable" ? translate(MESSAGES.unavailable) :
          preview?.status === "ready" ? (
            <>
              <p className={styles.muted}>{translate("digest_preview_note")}</p>
              <div className={styles.summary}>
                {preview.blocks.map((block, index) => (
                  <p key={index} dir="auto">{renderBlock(block, guildId, dates)}</p>
                ))}
              </div>
            </>
          ) : preview ? translate(MESSAGES[preview.status]) : null}
      </div>
    </div>
  );
}
