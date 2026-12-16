/**
 * The words of the setup page: change lines, reasons, cadences.
 *
 * Built from the same catalogue keys the bot's wizard uses for its summary
 * (`setup_change_*`, `setup_problem_*`, `digest_interval_*`), copied into the
 * web catalogues, so a change reads the same in Discord and on the web.
 * Pure: every text goes through the `translate` it is given.
 */

import type { ChangeKind, ChannelProblem, SetupChannel } from "./api";
import type { Translate } from "./locales";
import type { SetupChange } from "./setupChanges";

/** The cadences with a name of their own, as the bot's `DigestInterval`. */
const NAMED_INTERVALS: ReadonlyMap<number, string> = new Map([
  [86_400, "digest_interval_daily"],
  [604_800, "digest_interval_weekly"],
  [1_209_600, "digest_interval_biweekly"],
  [2_592_000, "digest_interval_monthly"],
]);

/** The problems that are a missing permission, in the order the bot lists them. */
const PERMISSION_PROBLEMS: readonly ChannelProblem[] = ["view_channel", "send_messages", "embed_links"];

/** How a list of permissions is joined; the separator itself is not language. */
const LIST_SEPARATOR = ", ";

/** A digest cadence in words. */
export function intervalLabel(seconds: number, translate: Translate): string {
  const key = NAMED_INTERVALS.get(seconds);
  return key === undefined ? translate("digest_interval_custom", { seconds }) : translate(key);
}

/** The channel as it is shown in a line: "#name", or its ID when it no longer exists. */
export function channelLabel(
  channelId: string,
  channelsById: ReadonlyMap<string, SetupChannel>,
  translate: Translate,
): string {
  const channel = channelsById.get(channelId);
  return channel === undefined ? translate("setup_channel_unknown", { id: channelId }) : `#${channel.name}`;
}

/** Why a channel cannot be used, in words, or null when nothing stops it. */
export function problemReason(problems: readonly ChannelProblem[], translate: Translate): string | null {
  if (problems.includes("not_found")) {
    return translate("setup_problem_not_found");
  }
  if (problems.includes("not_text")) {
    return translate("setup_problem_not_text");
  }
  const missing = PERMISSION_PROBLEMS.filter((problem) => problems.includes(problem));
  if (missing.length === 0) {
    return null;
  }
  const permissions = missing.map((problem) => translate(`setup_permission_${problem}`)).join(LIST_SEPARATOR);
  return translate("setup_problem_missing_permissions", { permissions });
}

/** One change as a line of the review or result list. */
export function changeLine(
  change: SetupChange,
  channelsById: ReadonlyMap<string, SetupChannel>,
  translate: Translate,
): string {
  const params: Record<string, string> = {
    channel: channelLabel(change.channel_id, channelsById, translate),
  };
  if (change.interval_seconds !== null) {
    params.interval = intervalLabel(change.interval_seconds, translate);
  }
  const key: `setup_change_${ChangeKind}` = `setup_change_${change.kind}`;
  return translate(key, params);
}
