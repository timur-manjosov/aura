"use client";

import { useEffect, useState } from "react";

import { OverviewSummary, type SummaryFigure } from "@/components/dashboard/OverviewSummary";
import { useTranslation } from "@/components/i18n/LocaleProvider";
import { fetchDataOverview } from "@/lib/knowledgeApi";
import type { DataCounts } from "@/lib/knowledgeShapes";

/**
 * Reserve the four counts from the first render so loading the optional
 * summary never moves the search field. A dash means no count was received.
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

  const figures: SummaryFigure[] = [
    { key: "active", label: translate("data_count_facts_active"), value: counts?.facts_active ?? null },
    { key: "superseded", label: translate("data_count_facts_superseded"), value: counts?.facts_superseded ?? null },
    { key: "links", label: translate("data_count_links"), value: counts?.links ?? null },
    { key: "open", label: translate("data_count_candidates_open"), value: counts?.candidates_open ?? null },
  ];
  return <OverviewSummary label={translate("knowledge_summary_label")} figures={figures} />;
}
