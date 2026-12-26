/**
 * The browser's calls to the knowledge, review and data routes.
 *
 * The same rules as lib/api: same-origin, the session cookie only, errors as
 * backend codes, reads tried at most twice, writes sent exactly once. A
 * server ID that is not a canonical snowflake, or a row ID that is not a
 * positive safe integer, is never sent anywhere.
 *
 * Nothing here keeps state: no decision, cursor or draft is written to
 * browser storage or the address.
 */

import {
  SETUP_REQUEST_HEADER,
  SETUP_REQUEST_HEADER_VALUE,
  requestParsed,
  type ApiResult,
} from "./api";
import { isSnowflake } from "./apiShapes";
import {
  isRowId,
  parseCandidatePage,
  parseDataOverview,
  parseDigestPreview,
  type DigestPreview,
  parseDecision,
  parseFactDetail,
  parseFactPage,
  type CandidatePage,
  type DataOverview,
  type Decision,
  type FactDetail,
  type FactFilter,
  type FactPage,
} from "./knowledgeShapes";

/** The longest search the backend accepts, in characters. */
export const MAX_SEARCH_LENGTH = 100;

const INVALID: ApiResult<never> = { kind: "error", code: "invalid_request" };

function knowledgePath(guildId: string, suffix: string): string | null {
  return isSnowflake(guildId) ? `/api/knowledge/guilds/${guildId}${suffix}` : null;
}

/** A page of a server's facts, newest first, from after `cursor` when given. */
export function fetchFactPage(
  guildId: string,
  { status, query, cursor }: { status: FactFilter; query: string; cursor: number | null },
): Promise<ApiResult<FactPage>> {
  const path = knowledgePath(guildId, "/facts");
  if (path === null || (cursor !== null && !isRowId(cursor))) {
    return Promise.resolve(INVALID);
  }
  const params = new URLSearchParams({ status });
  const search = query.trim();
  if (search !== "") {
    params.set("q", search.slice(0, MAX_SEARCH_LENGTH));
  }
  if (cursor !== null) {
    params.set("cursor", String(cursor));
  }
  return requestParsed(`${path}?${params.toString()}`, (value) => parseFactPage(value, guildId));
}

/** One fact of a server, with its replacement history and its linked facts. */
export function fetchFactDetail(guildId: string, factId: number): Promise<ApiResult<FactDetail>> {
  const path = knowledgePath(guildId, `/facts/${factId}`);
  if (path === null || !isRowId(factId)) {
    return Promise.resolve(INVALID);
  }
  return requestParsed(path, (value) => parseFactDetail(value, guildId, factId));
}

/** The number of open candidates and a page of them, oldest first. */
export function fetchCandidatePage(guildId: string, cursor: number | null): Promise<ApiResult<CandidatePage>> {
  const path = knowledgePath(guildId, "/candidates");
  if (path === null || (cursor !== null && !isRowId(cursor))) {
    return Promise.resolve(INVALID);
  }
  const suffix = cursor === null ? "" : `?cursor=${cursor}`;
  return requestParsed(`${path}${suffix}`, (value) => parseCandidatePage(value, guildId));
}

/** What Lyvure keeps for a server, counted, and how long. */
export function fetchDataOverview(guildId: string): Promise<ApiResult<DataOverview>> {
  const path = knowledgePath(guildId, "/data");
  if (path === null) {
    return Promise.resolve(INVALID);
  }
  return requestParsed(path, (value) => parseDataOverview(value, guildId));
}

export function fetchDigestPreview(guildId: string): Promise<ApiResult<DigestPreview>> {
  const path = knowledgePath(guildId, "/digest-preview");
  if (path === null) return Promise.resolve(INVALID);
  return requestParsed(path, (value) => parseDigestPreview(value, guildId));
}

function decide(guildId: string, pendingId: number, action: "confirm" | "discard", body: object): Promise<ApiResult<Decision>> {
  const path = knowledgePath(guildId, `/candidates/${pendingId}/${action}`);
  if (path === null || !isRowId(pendingId)) {
    return Promise.resolve(INVALID);
  }
  return requestParsed(path, parseDecision, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      [SETUP_REQUEST_HEADER]: SETUP_REQUEST_HEADER_VALUE,
    },
    body: JSON.stringify(body),
  });
}

/**
 * Confirm one candidate, which makes it a fact.
 *
 * `acknowledgeContradiction` must be true for a candidate that contradicts
 * an existing fact; the page sets it only after the second, explicit step.
 */
export function confirmCandidate(
  guildId: string,
  pendingId: number,
  acknowledgeContradiction: boolean,
): Promise<ApiResult<Decision>> {
  return decide(guildId, pendingId, "confirm", { acknowledge_contradiction: acknowledgeContradiction });
}

/** Discard one candidate. */
export function discardCandidate(guildId: string, pendingId: number): Promise<ApiResult<Decision>> {
  return decide(guildId, pendingId, "discard", {});
}
