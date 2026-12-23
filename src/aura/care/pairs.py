"""Choosing which pairs of active facts are worth a closer look, without a model.

Pure: numpy and `aura.retrieval.lexical`'s tokenizer only; no database, no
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

import logging
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from aura.retrieval.lexical import is_spaceless_script, tokenize
from aura.text_normalization import comparable, join_unsegmented, normalize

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
    if len(first) > MAX_COMPARED_CHARS or len(second) > MAX_COMPARED_CHARS:
        return False
    shorter, longer = sorted((_body(first), _body(second)), key=len)
    if not longer or len(shorter) / len(longer) < DUPLICATE_MIN_LENGTH_RATIO:
        return False
    label = added_words(shorter, longer)
    return label is not None and (not label or _NOTICE.fullmatch(label) is not None)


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

# Rows of the similarity matrix computed at once.
_SIMILARITY_BLOCK_ROWS: Final = 256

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


def _subject_overlaps(facts: Sequence[CareFact]) -> dict[tuple[int, int], float]:
    """Return the IDF-weighted subject overlap of every pair sharing a rare key."""
    count = len(facts)
    keys = [_subject_keys(fact.content) for fact in facts]
    postings: dict[str, list[int]] = defaultdict(list)
    for index, fact_keys in enumerate(keys):
        for key in fact_keys:
            postings[key].append(index)
    cap = max(_MIN_KEY_CAP, int(count * _MAX_KEY_SHARE))
    idf = {key: math.log((count + 1) / (len(rows) + 0.5)) for key, rows in postings.items()}
    weight = [sum(max(idf[key], 0.0) for key in fact_keys) for fact_keys in keys]
    shared: dict[tuple[int, int], float] = defaultdict(float)
    for key, rows in postings.items():
        if len(rows) < 2 or len(rows) > cap:
            continue
        value = max(idf[key], 0.0)
        for position, first in enumerate(rows):
            for second in rows[position + 1 :]:
                shared[(first, second)] += value
    overlaps: dict[tuple[int, int], float] = {}
    for (first, second), total in shared.items():
        smaller = min(weight[first], weight[second])
        if smaller > 0:
            overlaps[(first, second)] = min(1.0, total / smaller)
    return overlaps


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
    CPU-bound (a FACTS x FACTS matrix product): call it in a worker thread.
    Memory stays at 256 rows of the similarity matrix at a time.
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

    unit = _normalized_matrix(facts)
    overlaps = _subject_overlaps(facts)
    count = len(facts)
    duplicate_floor = min(DUPLICATE_MIN_SIMILARITY, pair_similarity)
    pair_similarities: dict[tuple[int, int], float] = {}
    # Row blocks, so memory stays at BLOCK x FACTS floats however many facts
    # there are (a full FACTS x FACTS matrix at 5,000 facts is 100 MB).
    for start in range(0, count, _SIMILARITY_BLOCK_ROWS):
        block = unit[start : start + _SIMILARITY_BLOCK_ROWS] @ unit.T
        rows, cols = np.nonzero(block >= duplicate_floor)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
            first = start + row
            if col > first:
                pair_similarities[(first, col)] = float(block[row, col])
    for (first, second), overlap in overlaps.items():
        if overlap < subject_overlap or (first, second) in pair_similarities:
            continue
        value = float(unit[first] @ unit[second])
        if value >= subject_similarity_floor:
            pair_similarities[(first, second)] = value
    duplicates: list[FactPair] = []
    scored: list[FactPair] = []
    for (first, second), sim in pair_similarities.items():
        if not math.isfinite(sim):
            continue
        a, b = facts[first], facts[second]
        older, newer = (a, b) if a.fact_id < b.fact_id else (b, a)
        pair = FactPair(older.fact_id, newer.fact_id, sim, overlaps.get((first, second), 0.0))
        if is_duplicate(older.content, newer.content, sim):
            duplicates.append(pair)
            continue
        if sim >= pair_similarity or (
            pair.subject_overlap >= subject_overlap and sim >= subject_similarity_floor
        ):
            scored.append(pair)

    scored.sort(key=lambda pair: (-pair.priority, pair.older_id, pair.newer_id))
    taken: dict[int, int] = defaultdict(int)
    candidates: list[FactPair] = []
    for pair in scored:
        if (
            taken[pair.older_id] >= neighbours_per_fact
            or taken[pair.newer_id] >= neighbours_per_fact
        ):
            continue
        taken[pair.older_id] += 1
        taken[pair.newer_id] += 1
        candidates.append(pair)
    duplicates.sort(key=lambda pair: (-pair.similarity, pair.older_id, pair.newer_id))
    return PairChoice(duplicates=tuple(duplicates), candidates=tuple(candidates))
