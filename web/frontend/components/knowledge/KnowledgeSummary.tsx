"use client";

import { useEffect, useState } from "react";

import { OverviewSummary, type SummaryFigure } from "@/components/dashboard/OverviewSummary";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { fetchDataOverview } from "@/lib/knowledgeApi";
import type { DataCounts } from "@/lib/knowledgeShapes";

/**
 * What the server's record holds right now, in four counts: facts that hold,
 * facts replaced, links, and candidates waiting for review.
 *
 * Notes
 * -----
 * The counts come from the data overview route the Data page already reads;
 * nothing new is asked of the backend. The summary is extra: while it loads,
 * or if that read fails for any reason, it shows nothing, and the fact list
 * below never waits for it or depends on it.
 */
export function KnowledgeSummary({ guildId }: { guildId: string }) {
  const { translate } = useTranslation();
  const [counts, setCounts] = useState<DataCounts | null>(null);

  useEffect(() => {
    let current = true;
    void fetchDataOverview(guildId)
      .then((result) => {
        if (current && result.kind === "ok") {
          setCounts(result.value.counts);
        }
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, [guildId]);

  if (counts === null) {
    return null;
  }
  const figures: SummaryFigure[] = [
    { key: "active", label: translate("data_count_facts_active"), value: counts.facts_active, mark: "solid" },
    { key: "superseded", label: translate("data_count_facts_superseded"), value: counts.facts_superseded, mark: "dashed" },
    { key: "links", label: translate("data_count_links"), value: counts.links, mark: "link" },
    { key: "open", label: translate("data_count_candidates_open"), value: counts.candidates_open, mark: "outline" },
  ];
  return <OverviewSummary label={translate("knowledge_summary_label")} figures={figures} />;
}
