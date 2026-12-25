/**
 * The review list of the setup page: which changes a desired setup makes.
 *
 * A mirror of the bot's `lyvure.setup_flow.compute_changes`, `requires_pro` and
 * `check_changes`, kept to the same order and the same rules so the list an
 * admin reviews here reads exactly like the bot wizard's summary. It decides
 * nothing: the bot computes the changes again from its own current state when
 * the admin presses Apply, checks every channel again, and its answer -- one
 * result per change -- is what the page shows afterwards. A test runs this
 * module through node against the Python functions on the same inputs (see
 * tests/test_web_setup_changes_parity.py).
 *
 * Pure functions with only type imports, so node can run the file on its own.
 */

import type { ChangeKind, ChangeResult, ChannelProblem, SetupChannel, SetupFeature, SetupState, SetupView } from "./api";

/** One concrete thing applying would do, as the bot's `SetupChange`. */
export type SetupChange = {
  kind: ChangeKind;
  channel_id: string;
  interval_seconds: number | null;
};

/** A change and what would stop it, if anything, from what the page last read. */
export type PreviewedChange = SetupChange & { problems: ChannelProblem[] };

/** The feature each change kind configures. */
export const FEATURE_OF_KIND: Readonly<Record<ChangeKind, SetupFeature>> = {
  extraction_on: "extraction",
  extraction_off: "extraction",
  digest_on: "digest",
  digest_update: "digest",
  digest_off: "digest",
  onboarding_on: "onboarding",
  onboarding_update: "onboarding",
  onboarding_off: "onboarding",
  proactive_on: "proactive",
  proactive_off: "proactive",
};

/** The kinds after which their feature is off. Other changes need the feature capability. */
const SWITCH_OFF_KINDS: ReadonlySet<ChangeKind> = new Set([
  "extraction_off",
  "digest_off",
  "onboarding_off",
  "proactive_off",
]);

/**
 * Order two snowflakes as the numbers they are.
 *
 * They are kept as strings (they exceed 2^53), and a plain string comparison
 * would put "9" after "10"; canonical snowflakes have no leading zero, so the
 * shorter one is the smaller.
 */
export function compareSnowflakes(left: string, right: string): number {
  if (left.length !== right.length) {
    return left.length - right.length;
  }
  return left < right ? -1 : left > right ? 1 : 0;
}

function sortedDifference(from: readonly string[], without: readonly string[]): string[] {
  const excluded = new Set(without);
  return [...new Set(from)].filter((id) => !excluded.has(id)).sort(compareSnowflakes);
}

function channelSetChanges(
  current: readonly string[],
  desired: readonly string[],
  on: ChangeKind,
  off: ChangeKind,
): SetupChange[] {
  const turnedOn = sortedDifference(desired, current).map((id) => change(on, id));
  const turnedOff = sortedDifference(current, desired).map((id) => change(off, id));
  return [...turnedOn, ...turnedOff];
}

function change(kind: ChangeKind, channelId: string, interval: number | null = null): SetupChange {
  return { kind, channel_id: channelId, interval_seconds: interval };
}

function digestChanges(current: SetupState, desired: SetupState): SetupChange[] {
  if (desired.digest_channel_id === null) {
    return current.digest_channel_id === null
      ? []
      : [change("digest_off", current.digest_channel_id, current.digest_interval_seconds)];
  }
  let kind: ChangeKind;
  if (current.digest_channel_id === null) {
    kind = "digest_on";
  } else if (
    current.digest_channel_id !== desired.digest_channel_id ||
    current.digest_interval_seconds !== desired.digest_interval_seconds
  ) {
    kind = "digest_update";
  } else {
    return [];
  }
  return [change(kind, desired.digest_channel_id, desired.digest_interval_seconds)];
}

function onboardingChanges(current: SetupState, desired: SetupState): SetupChange[] {
  if (desired.onboarding_channel_id === current.onboarding_channel_id) {
    return [];
  }
  if (desired.onboarding_channel_id === null) {
    // They differ, so the current one is set.
    return [change("onboarding_off", current.onboarding_channel_id as string)];
  }
  const kind: ChangeKind = current.onboarding_channel_id === null ? "onboarding_on" : "onboarding_update";
  return [change(kind, desired.onboarding_channel_id)];
}

/**
 * Return the changes that turn `current` into `desired`, in the bot's order.
 *
 * Learning, digest, welcome, proactive; within a feature switches on before
 * switches off, each by channel ID. Empty when nothing differs.
 */
export function computeChanges(current: SetupState, desired: SetupState): SetupChange[] {
  return [
    ...channelSetChanges(
      current.extraction_channel_ids,
      desired.extraction_channel_ids,
      "extraction_on",
      "extraction_off",
    ),
    ...digestChanges(current, desired),
    ...onboardingChanges(current, desired),
    ...channelSetChanges(
      current.proactive_channel_ids,
      desired.proactive_channel_ids,
      "proactive_on",
      "proactive_off",
    ),
  ];
}

/** Whether the change leaves its feature switched on (all four are Pro features). */
export function leavesFeatureOn(candidate: SetupChange): boolean {
  return !SWITCH_OFF_KINDS.has(candidate.kind);
}

/** Legacy rule when tiers are disabled. The live preview uses setupRefusal. */
export function requiresPro(changes: readonly SetupChange[]): boolean {
  return changes.some(leavesFeatureOn);
}

/** Preview the accepted changes in one pass. Removing a channel is always allowed. */
export function setupRefusal(
  current: SetupState,
  changes: readonly SetupChange[],
  plan: Pick<SetupView["plan"], "allowed_features" | "capture_channel_limit">,
): "feature" | "capture_limit" | null {
  const enabled = new Set(current.extraction_channel_ids);
  let added = false;
  for (const change of changes) {
    if (leavesFeatureOn(change) && !plan.allowed_features.includes(FEATURE_OF_KIND[change.kind])) {
      return "feature";
    }
    if (change.kind === "extraction_off") {
      enabled.delete(change.channel_id);
    } else if (change.kind === "extraction_on" && !enabled.has(change.channel_id)) {
      added = true;
      enabled.add(change.channel_id);
    }
  }
  return added && plan.capture_channel_limit !== null && enabled.size > plan.capture_channel_limit
    ? "capture_limit"
    : null;
}

/**
 * Attach to each change what would stop it, judged from the channel list read.
 *
 * A switch-off is never stopped, even for a channel that no longer exists; a
 * change that leaves a feature on in a channel the list does not contain is
 * `not_found`, as in the bot's check.
 */
export function previewChanges(
  changes: readonly SetupChange[],
  channels: readonly SetupChannel[],
): PreviewedChange[] {
  const byId = new Map(channels.map((channel) => [channel.id, channel]));
  return changes.map((candidate) => {
    if (!leavesFeatureOn(candidate)) {
      return { ...candidate, problems: [] };
    }
    const channel = byId.get(candidate.channel_id);
    const problems: ChannelProblem[] =
      channel === undefined ? ["not_found"] : [...channel.problems[FEATURE_OF_KIND[candidate.kind]]];
    return { ...candidate, problems };
  });
}

/** Never submit edits shown as skipped. Keep them for the result summary. */
export function reviewedChanges(
  current: SetupState,
  previewed: readonly PreviewedChange[],
  locale: SetupState["locale"],
): { accepted: SetupChange[]; skipped: ChangeResult[]; desired: SetupState } {
  const accepted: SetupChange[] = [];
  const skipped: ChangeResult[] = [];
  for (const change of previewed) {
    if (change.problems.length > 0) {
      skipped.push({ ...change, status: "skipped" });
    } else {
      accepted.push(change);
    }
  }
  return { accepted, skipped, desired: withChanges(current, accepted, locale) };
}

/** Whether two setups make no change to each other (channel order ignored). */
export function sameSetup(left: SetupState, right: SetupState): boolean {
  return left.locale === right.locale && computeChanges(left, right).length === 0;
}

/**
 * Return `state` with `changes` made to it.
 *
 * Used when the setup changed underneath the page: the admin's own edits
 * (the changes from the setup they started from to the one they chose) are
 * made again on top of the setup as it is now, so neither their edits nor
 * the other person's are dropped without being shown.
 */
export function withChanges(
  state: SetupState,
  changes: readonly SetupChange[],
  locale?: SetupState["locale"],
): SetupState {
  const extraction = new Set(state.extraction_channel_ids);
  const proactive = new Set(state.proactive_channel_ids);
  let next: SetupState = locale === undefined ? { ...state } : { ...state, locale };
  for (const candidate of changes) {
    switch (candidate.kind) {
      case "extraction_on":
        extraction.add(candidate.channel_id);
        break;
      case "extraction_off":
        extraction.delete(candidate.channel_id);
        break;
      case "proactive_on":
        proactive.add(candidate.channel_id);
        break;
      case "proactive_off":
        proactive.delete(candidate.channel_id);
        break;
      case "digest_on":
      case "digest_update":
        next = {
          ...next,
          digest_channel_id: candidate.channel_id,
          digest_interval_seconds: candidate.interval_seconds ?? next.digest_interval_seconds,
        };
        break;
      case "digest_off":
        next = { ...next, digest_channel_id: null };
        break;
      case "onboarding_on":
      case "onboarding_update":
        next = { ...next, onboarding_channel_id: candidate.channel_id };
        break;
      case "onboarding_off":
        next = { ...next, onboarding_channel_id: null };
        break;
    }
  }
  return {
    ...next,
    extraction_channel_ids: [...extraction].sort(compareSnowflakes),
    proactive_channel_ids: [...proactive].sort(compareSnowflakes),
  };
}
