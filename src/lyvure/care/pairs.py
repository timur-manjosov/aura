"""Choosing which pairs of active facts are worth a closer look, without a model.

Pure: numpy and `lyvure.retrieval.lexical`'s tokenizer only; no database, no
model call. Given every active fact of one server, this module answers two
questions in a worker thread, cheaply enough for 2,000 facts:

* **Which pairs say the same thing?** (`duplicate_pairs`) Two facts whose
  claims match after removing at most one neutral introductory label.
  Decided here, in code: a duplicate is a matter of wording, and the judge has
  no category for it.
* **Which pairs might replace or contradict each other?**
  (`judge_candidates`) Pairs close in meaning or sharing a rare subject word.
  Only these, ranked and capped, ever reach the paid supersession judge; it is
  never "every fact against every other".

Notes
-----
Two signals, because neither alone finds the pairs that matter. The embedding
scores "the Stammtisch meets at the cafe" against "the Stammtisch has moved
to the community hall" at 0.39 -- below every useful bar -- while their one
rare shared word, the subject, is exactly what a moderator would look at.
Conversely two events on one weekday share every common word and only the
embedding (and then the judge) tells them apart. The subject overlap is
IDF-weighted over the server's own facts, so a word every fact contains (the
server's name, "Uhr") counts for almost nothing.

Words are compared by a short prefix key (the first `_STEM_LENGTH` letters of
a Latin-script word, the character bigrams of a spaceless-script run, digits
as they are): crude, but language-free, and it makes "Stammtisch" and
"Stammtisches" one key without a stemmer per language.
"""

from __future__ import annotations

import heapq
import logging
import math
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from lyvure.retrieval.lexical import is_spaceless_script, tokenize
from lyvure.text_normalization import comparable, join_unsegmented, normalize

logger: Final = logging.getLogger(__name__)

# --- duplicate test ---------------------------------------------------------

# Embedding floor for a duplicate: a safety net under the word test, which
# alone decides.
DUPLICATE_MIN_SIMILARITY: Final = 0.75

# The shorter fact must carry at least this share of the longer one's length:
# "Quiz on Friday." inside a five-sentence fact is a part, not a duplicate.
DUPLICATE_MIN_LENGTH_RATIO: Final = 0.45

# Only known labels before a separator are presentation. A new condition in
# any language, even a single suffix without a space, stays available for review.
_NOTICE: Final = re.compile(
    r"(?:(?:quick |friendly )?(?:reminder|notice)(?: from (?:the )?(?:mods|team|moderators))?|"
    r"(?:kurz zur |kurze )?erinnerung|(?:kurzer )?hinweis(?: vom (?:orga-)?team)?|"
    r"recordatorio(?: del equipo)?|lembrete(?: da moderacao)?|"
    r"(?:petit )?rappel(?: de l['’]equipe)?|"
    r"(?:moderatorlerden )?(?:kisa )?hatirlatma|"
    r"(?:krotkie )?przypomnienie(?: od moderacji)?|"
    r"念のため|(?:運営からの)?お知らせ|(?:운영진)?안내)"
)


def _body(text: str) -> str:
    """Preserve claim punctuation, order, accents, numbers and conditions."""
    return join_unsegmented(" ".join(comparable(text).split())).rstrip(".。!")


def added_words(shorter: str, longer: str) -> str | None:
    """Return a leading label if the two bodies are otherwise identical.

    Notes
    -----
    Both inputs are normalized by the caller. A suffix, including an
    exception after the shared sentence, is never discarded as boilerplate.
    """
    if not shorter:
        return None
    if shorter == longer:
        return ""
    label, separator, body = longer.partition(":")
    if separator and body.lstrip() == shorter and label.strip():
        return normalize(label.strip())
    return None


# The longest fact text the code compares word by word. Extraction writes one
# sentence; a fact added by hand holds at most one Discord message (4,000
# characters). Anything longer is left to the judge (which reads the first
# 1,000 characters), so a hand-edited row cannot make the scan's worker
# thread tokenize megabytes.
MAX_COMPARED_CHARS: Final = 4000


def _wording(text: str) -> tuple[str, str]:
    """Return a full claim and the one shorter claim it could safely duplicate."""
    if len(text) > MAX_COMPARED_CHARS:
        return "", ""
    full = _body(text)
    _, separator, suffix = full.partition(":")
    shorter = suffix.lstrip()
    if not separator or not shorter or len(shorter) / len(full) < DUPLICATE_MIN_LENGTH_RATIO:
        return full, ""
    label = added_words(shorter, full)
    return full, shorter if label and _NOTICE.fullmatch(label) else ""


def is_duplicate(first: str, second: str, similarity: float) -> bool:
    """Report whether one fact is the other with an introduction or a closing added.

    Parameters
    ----------
    first, second
        Two facts.
    similarity
        Their embedding similarity.

    Returns
    -------
    bool
        True for the same bounded claim, optionally prefixed by a known
        reminder label, at or above the embedding and length floors.

    Notes
    -----
    Measured against looser tests and rejected: a share of shared words or
    characters (0.85) merged "registration for the yoga tournament" with
    "registration for the yoga mentoring" -- in a template-heavy server of
    2,000 invented facts, 298 such false merges -- because one changed subject
    word in a short sentence and one changed verb in a duplicate produce the
    same share. Two facts worded differently are left to the judge.
    """
    if not math.isfinite(similarity) or similarity < DUPLICATE_MIN_SIMILARITY:
        return False
    left, short_left = _wording(first)
    right, short_right = _wording(second)
    # Do not strip labels from both sides of the comparison.
    return bool(left and right and (left in (right, short_right) or short_left == right))


# --- judge candidates -------------------------------------------------------

# Embedding similarity at or above which a pair is a candidate on its own --
# the extraction dedup bar (EXTRACTION_DEDUP_SIMILARITY_THRESHOLD's measured
# 0.53), reused so the scan and the extraction path agree on "similar".
DEFAULT_PAIR_SIMILARITY: Final = 0.53

# A pair below that bar is still a candidate when its IDF-weighted subject
# overlap reaches this and its similarity is not noise.
DEFAULT_SUBJECT_OVERLAP: Final = 0.15
DEFAULT_SUBJECT_SIMILARITY_FLOOR: Final = 0.30

# Each fact contributes at most this many partners (its best-ranked), which
# bounds the candidates at FACTS * K / 2 whatever the server looks like.
DEFAULT_NEIGHBOURS_PER_FACT: Final = 3

# A key in more than this share of the facts is too common to mark a subject
# (and skipping it bounds the inverted-index work).
_MAX_KEY_SHARE: Final = 0.05
_MIN_KEY_CAP: Final = 3

# Look ahead this far per row before refilling against the remaining capacity.
_LOOKAHEAD: Final = 16
_SIMILARITY_BLOCK_ROWS: Final = 16

_STEM_LENGTH: Final = 6
_MIN_WORD_LENGTH: Final = 4


@dataclass(frozen=True)
class CareFact:
    """The parts of one active fact the pair choice reads.

    Attributes
    ----------
    fact_id
        The fact's ID.
    content
        Its sentence.
    vector
        Its embedding, any length shared by all facts of the call.
    """

    fact_id: int
    content: str
    vector: np.ndarray


@dataclass(frozen=True)
class FactPair:
    """Two facts, the older first, and why they were chosen.

    Attributes
    ----------
    older_id, newer_id
        The two facts; `older_id` < `newer_id` (IDs grow with time).
    similarity
        Cosine similarity of their embeddings.
    subject_overlap
        IDF-weighted share of the smaller fact's subject keys the other
        contains, in [0, 1].
    """

    older_id: int
    newer_id: int
    similarity: float
    subject_overlap: float

    @property
    def priority(self) -> float:
        """Return the rank key: higher is looked at first."""
        return self.similarity + 0.5 * self.subject_overlap


def _subject_keys(text: str) -> frozenset[str]:
    """Return the prefix keys of a fact's words (see the module notes), its first part only."""
    keys: set[str] = set()
    for token in tokenize(text[:MAX_COMPARED_CHARS]):
        if is_spaceless_script(token):
            if len(token) >= 2:
                keys.update(token[index : index + 2] for index in range(len(token) - 1))
        elif token.isdigit():
            continue  # numbers differ exactly where a replacement does
        elif len(token) >= _MIN_WORD_LENGTH:
            keys.add(token[:_STEM_LENGTH])
    return frozenset(keys)


def _normalized_matrix(facts: Sequence[CareFact]) -> np.ndarray:
    """Return the facts' vectors as unit rows (zero rows stay zero)."""
    matrix = np.vstack([np.asarray(fact.vector, dtype=np.float32) for fact in facts])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(norms > 0, matrix / np.where(norms > 0, norms, 1.0), 0.0)
    return np.nan_to_num(unit, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class _Subjects:
    """A posting list per rare key. Never expand a list into all of its pairs."""

    def __init__(self, facts: Sequence[CareFact]) -> None:
        count = len(facts)
        keys = [sorted(_subject_keys(fact.content)) for fact in facts]
        rows: dict[str, list[int]] = defaultdict(list)
        for index, terms in enumerate(keys):
            for term in terms:
                rows[term].append(index)
        cap = max(_MIN_KEY_CAP, int(count * _MAX_KEY_SHARE))
        idf = {k: math.log((count + 1) / (len(v) + 0.5)) for k, v in rows.items()}
        self.weight = np.array([sum(idf[k] for k in terms) for terms in keys], dtype=np.float64)
        postings = {k: (np.array(v), idf[k]) for k, v in rows.items() if 2 <= len(v) <= cap}
        self.hits = [[postings[k] for k in terms if k in postings] for terms in keys]

    def overlap(self, row: int) -> np.ndarray:
        """Calculate just one row in the same key order on every hash seed.

        Notes
        -----
        A dense vocabulary can connect every pair. Keep one O(n) accumulator
        and reuse the postings instead of storing all intersections.
        """
        shared = np.zeros_like(self.weight)
        if self.hits[row]:
            for indices, value in self.hits[row]:
                shared[indices] += value
            smaller = np.minimum(self.weight[row], self.weight)
            np.divide(shared, smaller, out=shared, where=smaller > 0)
            np.minimum(shared, 1.0, out=shared)
        return shared


@dataclass(frozen=True)
class DuplicateWindow:
    """A live scan can offer only disjoint, previously unseen duplicate pairs."""

    budget: int
    occupied: frozenset[int] = frozenset()
    known: frozenset[tuple[int, int]] = frozenset()


@dataclass(frozen=True)
class _Scores:
    """Shared, immutable data for both rankings, in increasing fact ID order."""

    ids: list[int]
    unit: np.ndarray
    full: np.ndarray
    short: np.ndarray
    repeated: np.ndarray
    subjects: _Subjects
    similarity: float
    overlap: float
    floor: float

    def duplicate_text(self, row: int) -> np.ndarray:
        """Use exact string interning, including the scalar test's length and label gates.

        Notes
        -----
        Integer equality is exact for interned strings. Zero denotes an
        ineligible key and must never establish a match.
        """
        return (
            (self.full[row] != 0)
            & (self.full != 0)
            & (
                (self.full[row] == self.full)
                | (self.short[row] == self.full)
                | (self.full[row] == self.short)
            )
        )


# The first three fields are the exact global sort key. The last two
# preserve both components of the score for the judge.
type _Edge = tuple[float, int, int, float, float]


def _first(indices: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Select a page including deterministic low-ID ties at the partition boundary."""
    values = scores[indices]
    if indices.size > _LOOKAHEAD:
        cutoff = np.partition(values, -_LOOKAHEAD)[-_LOOKAHEAD]
        above = indices[values > cutoff]
        tied = indices[values == cutoff][: _LOOKAHEAD - len(above)]
        indices = np.concatenate((above, tied))
    return indices[np.argsort(-scores[indices], kind="stable")]


@dataclass
class _Ranking:
    """Merge a page per row in global order, skipping only permanently full endpoints.

    Notes
    -----
    Capacity can only fall. Once a page is consumed, each edge on it has
    either been accepted (recorded in `used`) or touches a full endpoint.
    Hence a refill finds exactly the next live edge, including when a row's
    first several pages all lost their partners to higher-ranked rows.
    """

    scores: _Scores
    remaining: np.ndarray
    duplicates: bool
    used: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))

    start: int = -1
    block: np.ndarray | None = None

    def _similarity(self, i: int) -> np.ndarray:
        """Use one bounded matrix block and the same BLAS reduction on every refill."""
        start = i - i % _SIMILARITY_BLOCK_ROWS
        if start != self.start or self.block is None:
            unit = self.scores.unit
            # Only the upper triangle can contribute. Keep absolute column
            # indices so the subject postings, ties and discarded IDs agree.
            rows = unit[start : start + _SIMILARITY_BLOCK_ROWS]
            self.block = np.zeros((len(rows), len(unit)), dtype=unit.dtype)
            np.matmul(rows, unit[start:].T, out=self.block[:, start:])
            self.start = start
        return self.block[i - start]

    def _page(self, i: int) -> tuple[list[_Edge], bool]:
        data = self.scores
        if self.duplicates and not data.repeated[i]:
            return [], False
        cosines = self._similarity(i)
        minimum = DUPLICATE_MIN_SIMILARITY if self.duplicates else min(data.similarity, data.floor)
        if float(cosines[i + 1 :].max()) < minimum:
            return [], False
        available = self.remaining > 0
        available[: i + 1] = False
        if i in self.used:
            available[list(self.used[i])] = False
        similarity = cosines.astype(np.float64)
        overlap = data.subjects.overlap(i)
        if self.duplicates:
            eligible = data.duplicate_text(i) & (similarity >= DUPLICATE_MIN_SIMILARITY)
            priority = similarity
        else:
            eligible = (similarity >= data.similarity) | (
                (overlap >= data.overlap) & (similarity >= data.floor)
            )
            if data.repeated[i]:
                eligible &= ~(data.duplicate_text(i) & (similarity >= DUPLICATE_MIN_SIMILARITY))
            priority = similarity + 0.5 * overlap
        indices = np.flatnonzero(available & eligible)
        page = [
            (-float(priority[j]), i, int(j), float(similarity[j]), float(overlap[j]))
            for j in _first(indices, priority)
        ]
        return page, len(indices) > len(page)

    def _row(self, i: int) -> Iterator[_Edge]:
        """Retain only a small page across yields, never a dense score vector."""
        while self.remaining[i]:
            page, more = self._page(i)
            for edge in page:
                if not self.remaining[i]:
                    return
                if self.remaining[edge[2]]:
                    yield edge
            if not more:
                return

    def select(self, budget: int | None = None) -> tuple[FactPair, ...]:
        """Admit an edge at the heap head only if both endpoints still have room.

        Notes
        -----
        A row may lose all its best neighbours to earlier decisions. Refill
        it lazily to preserve global order without keeping the dense graph.
        """
        if (budget is not None and budget <= 0) or (
            self.duplicates and not self.scores.repeated.any()
        ):
            return ()
        ids = self.scores.ids
        rows = (self._row(i) for i in range(len(ids) - 1))
        result: list[FactPair] = []
        for _, i, j, sim, overlap in heapq.merge(*rows):
            if self.remaining[i] and self.remaining[j]:
                self.used[i].add(j)
                self.remaining[i] -= 1
                self.remaining[j] -= 1
                result.append(FactPair(ids[i], ids[j], sim, overlap))
                if len(result) == budget:
                    break
        return tuple(result)


@dataclass(frozen=True)
class PairChoice:
    """What one pass over a server's facts found.

    Attributes
    ----------
    duplicates
        Pairs that say the same thing, best first.
    candidates
        Pairs for the judge, best first, duplicates excluded.
    """

    duplicates: tuple[FactPair, ...]
    candidates: tuple[FactPair, ...]


def choose_pairs(
    facts: Sequence[CareFact],
    *,
    pair_similarity: float = DEFAULT_PAIR_SIMILARITY,
    subject_overlap: float = DEFAULT_SUBJECT_OVERLAP,
    subject_similarity_floor: float = DEFAULT_SUBJECT_SIMILARITY_FLOOR,
    neighbours_per_fact: int = DEFAULT_NEIGHBOURS_PER_FACT,
    duplicate_window: DuplicateWindow | None = None,
) -> PairChoice:
    """Find the duplicate pairs and the judge candidates among a server's facts.

    Parameters
    ----------
    facts
        Active facts of one server. Compare only the most common nonempty
        vector dimension. Ties use the most recent fact ID, independent of order.
    pair_similarity
        Similarity that makes a pair a candidate on its own.
    subject_overlap, subject_similarity_floor
        Subject overlap that makes a pair a candidate below `pair_similarity`,
        as long as its similarity reaches the floor.
    neighbours_per_fact
        How many partners each fact may contribute (at least 1).
    duplicate_window
        Limit duplicate output to actionable suggestions in the live scan.
        The default returns every duplicate for offline analysis.

    Returns
    -------
    PairChoice
        Never raises for any text; NaN or zero vectors score 0.0.

    Raises
    ------
    ValueError
        If `neighbours_per_fact` is below 1.

    Notes
    -----
    CPU-bound. Run in a worker. For N facts of width D with T terms,
    storage is O(N * (D + page size) + T + history + output). There is
    no quadratic intermediate graph. The first pass costs O(N² D) plus
    posting-list visits. A refill scores at most one fixed-size block
    and permanently retires a page of edges, even under saturation.
    """
    if neighbours_per_fact < 1:
        raise ValueError("neighbours_per_fact must be at least 1")
    # Care has no query vector to define the dimension. A single legacy row
    # must neither choose it for the guild nor cancel the independent date pass.
    groups: dict[int, list[CareFact]] = defaultdict(list)
    for fact in facts:
        vector = np.asarray(fact.vector)
        if vector.ndim == 1 and vector.size:
            groups[vector.size].append(fact)
    compatible = max(
        groups.values(), key=lambda group: (len(group), max(f.fact_id for f in group)), default=[]
    )
    if len(compatible) != len(facts):
        logger.warning("Care skipped %d incompatible fact vector(s)", len(facts) - len(compatible))
    facts = compatible
    if len(facts) < 2:
        return PairChoice(duplicates=(), candidates=())

    ordered = sorted(facts, key=lambda f: f.fact_id)
    ids = [f.fact_id for f in ordered]
    count = len(ids)
    terms: dict[str, int] = {"": 0}
    labels = np.array(
        [
            [terms.setdefault(word, len(terms)) for word in _wording(fact.content)]
            for fact in ordered
        ]
    )
    full, short = labels.T.copy()
    frequency = np.bincount(full, minlength=len(terms))
    stripped = np.bincount(short, minlength=len(terms))
    repeated = (full != 0) & (
        (frequency[full] > 1) | (stripped[full] > 0) | ((short != 0) & (frequency[short] > 0))
    )
    scores = _Scores(
        ids,
        _normalized_matrix(ordered),
        full,
        short,
        repeated,
        _Subjects(ordered),
        pair_similarity,
        subject_overlap,
        subject_similarity_floor,
    )

    # Offline analysis can request all duplicates. A real scan never has
    # room to present a quadratic list of offers to its moderators.
    if duplicate_window is None:
        duplicates = _Ranking(scores, np.full(count, count), True).select()
    else:
        positions = {identifier: i for i, identifier in enumerate(ids)}
        room = np.array([int(key not in duplicate_window.occupied) for key in ids])
        matching = _Ranking(scores, room, True)
        for a, b in duplicate_window.known:
            if a in positions and b in positions:
                matching.used[positions[a]].add(positions[b])
        duplicates = matching.select(duplicate_window.budget)
    candidates = _Ranking(scores, np.full(count, neighbours_per_fact), False).select()
    return PairChoice(duplicates=duplicates, candidates=candidates)
