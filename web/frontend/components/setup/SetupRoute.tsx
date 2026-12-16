"use client";

import { useSearchParams } from "next/navigation";

import { isSnowflake } from "@/lib/apiShapes";

import { GuildSetup } from "./GuildSetup";
import { SetupOverview } from "./SetupOverview";

/** Show the overview, or one server's setup when the address names a valid server ID. */
export function SetupRoute() {
  const guild = useSearchParams().get("guild");
  // An ID that is not a canonical snowflake is never sent anywhere: the
  // overview is the answer to a malformed address.
  return guild !== null && isSnowflake(guild) ? <GuildSetup key={guild} guildId={guild} /> : <SetupOverview />;
}
