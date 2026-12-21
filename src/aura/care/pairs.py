"""Choosing which pairs of active facts are worth a closer look, without a model.

Pure: numpy and `aura.retrieval.lexical`'s tokenizer only; no database, no
model call. Given every active fact of one server, this module answers two
questions in a worker thread, cheaply enough for 2,000 facts:

* **Which pairs say the same thing?** (`duplicate_pairs`) Two facts whose
  characters overlap almost completely -- one is the other with an
  introduction added, or a word changed -- and that name the same numbers.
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
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from aura.retrieval.lexical import is_spaceless_script, tokenize

logger: Final = logging.getLogger(__name__)

# --- duplicate test ---------------------------------------------------------

# Embedding floor for a duplicate: a safety net under the word test, which
# alone decides.
DUPLICATE_MIN_SIMILARITY: Final = 0.75

# The shorter fact must carry at least this share of the longer one's length:
# "Quiz on Friday." inside a five-sentence fact is a part, not a duplicate.
DUPLICATE_MIN_LENGTH_RATIO: Final = 0.45

# Words that turn "the same text with something added" into a different
# claim: a negation, a cancellation, a move. Folded (see aura.retrieval.lexical
# .normalize). Spaceless-script entries are matched as substrings.
_CHANGE_WORDS: Final[frozenset[str]] = frozenset(
    {
        # de
        "nicht",
        "kein",
        "keine",
        "keinen",
        "nie",
        "niemals",
        "abgesagt",
        "fallt",
        "faellt",
        "ausgefallen",
        "verschoben",
        "verlegt",
        "geandert",
        "mehr",
        "statt",
        "stattdessen",
        "nur",
        "ausser",
        # en
        "not",
        "no",
        "never",
        "cancelled",
        "canceled",
        "postponed",
        "moved",
        "longer",
        "instead",
        "only",
        "except",
        "isn",
        "aren",
        "won",
        "don",
        "doesn",
        # es / pt
        "nunca",
        "cancelado",
        "cancelada",
        "suspendido",
        "suspendida",
        "aplazado",
        "aplazada",
        "trasladado",
        "trasladada",
        "nao",
        "adiado",
        "adiada",
        "solo",
        "so",
        "apenas",
        "excepto",
        "exceto",
        "mas",
        # fr
        "ne",
        "pas",
        "plus",
        "jamais",
        "annule",
        "annulee",
        "reporte",
        "reportee",
        "deplace",
        "deplacee",
        "seulement",
        "sauf",
        # tr
        "degil",
        "yok",
        "iptal",
        "ertelendi",
        "ertelenmistir",
        "sadece",
        "haric",
        # pl
        "odwolany",
        "odwolane",
        "odwolana",
        "przeniesiony",
        "przeniesione",
        "tylko",
        "oprocz",
    }
)
_SPACELESS_CHANGE_WORDS: Final[tuple[str, ...]] = (
    "ない",
    "ません",
    "中止",
    "延期",
    "休み",
    "変更",
    "のみ",
    "だけ",
    "안 ",
    "않",
    "취소",
    "연기",
    "없",
    "변경",
    "만 ",
)


def _flat(text: str) -> str:
    """Return a fact's words joined by single spaces, normalized."""
    return " ".join(tokenize(text))


def _without_spaces(flat: str) -> str:
    """Return the flat form with every space removed (for spaceless scripts)."""
    return flat.replace(" ", "")


def added_words(shorter: str, longer: str) -> str | None:
    """Return what `longer` adds around the whole of `shorter`, or None if it is not inside.

    Parameters
    ----------
    shorter, longer
        Two facts.

    Returns
    -------
    str or None
        The longer fact's remaining words (flat form) when the shorter fact's
        words occur in it as one contiguous run, else None. A fact that is
        entirely in a spaceless script is compared without spaces.
    """
    short_flat, long_flat = _flat(shorter), _flat(longer)
    if not short_flat or not long_flat:
        return None
    padded_long = f" {long_flat} "
    needle = f" {short_flat} "
    if needle in padded_long:
        return padded_long.replace(needle, " ", 1).strip()
    short_dense, long_dense = _without_spaces(short_flat), _without_spaces(long_flat)
    if is_spaceless_script(short_dense) and short_dense in long_dense:
        return long_dense.replace(short_dense, " ", 1).strip()
    return None


def _changes_the_claim(extra: str) -> bool:
    """Report whether added words negate, cancel or limit the shared text."""
    if any(word in _CHANGE_WORDS for word in extra.split()):
        return True
    spaced = f"{extra} "
    return any(marker in spaced for marker in _SPACELESS_CHANGE_WORDS)


def _numbers(text: str) -> frozenset[str]:
    """Return the numbers a fact names (dates, times, limits), leading zeros dropped."""
    folded = unicodedata.normalize("NFKC", text)
    return frozenset(number.lstrip("0") or "0" for number in _DIGITS.findall(folded))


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
        False for a fact longer than `MAX_COMPARED_CHARS`. Otherwise True
        when every word of the shorter fact occurs, as one run in the
        same order, in the longer; the words the longer adds hold no negation,
        cancellation, move or limit ("nicht", "fällt aus", "only", "中止");
        both name the same numbers; their lengths are similar; and their
        similarity reaches `DUPLICATE_MIN_SIMILARITY`.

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
    if _numbers(first) != _numbers(second):
        return False
    shorter, longer = sorted((first, second), key=lambda text: len(_flat(text)))
    short_length, long_length = len(_flat(shorter)), len(_flat(longer))
    if long_length == 0 or short_length / long_length < DUPLICATE_MIN_LENGTH_RATIO:
        return False
    extra = added_words(shorter, longer)
    if extra is None:
        return False
    return not _changes_the_claim(extra)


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

_DIGITS: Final = re.compile(r"\d+")
_WHITESPACE: Final = re.compile(r"\s+")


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
