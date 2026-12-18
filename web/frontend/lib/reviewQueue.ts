/**
 * The order of the review inbox's queue in this browser.
 *
 * Pure and free of imports beyond types, so the Python test suite runs it
 * through node as shipped (web/backend/tests/test_frontend_design_6d.py).
 * Skipping a candidate only changes this order; nothing is sent or stored.
 */

import type { Candidate } from "./knowledgeShapes";

/**
 * The candidates in the order to show them: the ones not skipped first, in
 * the order the backend sent them, then the skipped ones in the order they
 * were skipped. Every candidate appears exactly once; a skipped ID that is
 * no longer in `candidates` is ignored.
 */
export function reviewOrder(candidates: readonly Candidate[], skipped: readonly number[]): Candidate[] {
  const skippedRank = new Map<number, number>();
  skipped.forEach((id, rank) => skippedRank.set(id, rank));
  const fresh = candidates.filter((candidate) => !skippedRank.has(candidate.id));
  const later = candidates
    .filter((candidate) => skippedRank.has(candidate.id))
    .sort((left, right) => (skippedRank.get(left.id) ?? 0) - (skippedRank.get(right.id) ?? 0));
  return [...fresh, ...later];
}

/** `skipped` with `id` moved to its end: the most recently skipped candidate comes last. */
export function skipCandidate(skipped: readonly number[], id: number): number[] {
  return [...skipped.filter((other) => other !== id), id];
}
