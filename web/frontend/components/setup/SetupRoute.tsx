"use client";

import { useSearchParams } from "next/navigation";

import { ServerOverview } from "@/components/dashboard/ServerOverview";
import { DataView } from "@/components/knowledge/DataView";
import { isGuildSection } from "@/components/knowledge/GuildNav";
import { KnowledgeView } from "@/components/knowledge/KnowledgeView";
import { ReviewView } from "@/components/knowledge/ReviewView";
import { PlanView } from "@/components/plan/PlanView";
import { isSnowflake } from "@/lib/apiShapes";

import { GuildSetup } from "./GuildSetup";
import { SetupOverview } from "./SetupOverview";

/**
 * Show the overview, or one area of one server when the address names a
 * valid server ID: its setup (no `section`), its knowledge, its review inbox,
 * its data or its plan.
 */
export function SetupRoute() {
  const params = useSearchParams();
  const guild = params.get("guild");
  // An ID that is not a canonical snowflake is never sent anywhere: the
  // overview is the answer to a malformed address. An unknown section is the
  // server's setup, the area every server has.
  if (guild === null || !isSnowflake(guild)) {
    return <SetupOverview />;
  }
  const raw = params.get("section");
  const section = isGuildSection(raw) ? raw : "setup";
  switch (section) {
    case "overview":
      return <ServerOverview key={guild} guildId={guild} />;
    case "knowledge":
      return <KnowledgeView key={guild} guildId={guild} />;
    case "review":
      return <ReviewView key={guild} guildId={guild} />;
    case "data":
      return <DataView key={guild} guildId={guild} />;
    case "plan":
      return <PlanView key={guild} guildId={guild} />;
    case "setup":
      return <GuildSetup key={guild} guildId={guild} />;
  }
}
