"""A language-agnostic lexical relevance signal for the quality diagnosis (2026-10-02).

Evaluation code only -- nothing in `src/lyvure` imports this, and it is not a
proposal for the final production module's exact shape. It exists so the
diagnosis can measure what a cheap, local, deterministic lexical signal adds to
embedding retrieval, with every rule stated in one place and testable without
a model.

The signal is "IDF-weighted fuzzy coverage": how much of what a query is about,
weighted by how rare each query word is among this guild's facts, appears in
one fact. Words are compared by character n-gram containment, which makes
German inflection and compounds ("Turniere" vs "Turnier", "Wartung" vs
"Serverwartung") match without a stemmer per language, and by a single-edit
distance for typos. Scripts written without spaces (Japanese, Chinese) use
character bigrams over the whole run.

Invariants
----------
* Pure functions of their inputs: no I/O, no model, no global state.
* Never raises on any string, including empty, whitespace-only, emoji-only and
  very long input; such input simply yields no content tokens.
* Bounded work: query content tokens are capped at `MAX_QUERY_TOKENS`, so an
  oversized query costs O(cap x fact tokens), not O(len(query)).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

# Fixed before the evaluation was run and not edited afterwards, so the
# measured numbers are not the product of tuning a list to the test set.
# German and English only, because the guild under study writes German and the
# set includes a few English queries; production would need one such list per
# supported locale (a data file, per CLAUDE.md's "new language -> one file").
_STOPWORDS_RAW: Final[str] = """
der die das den dem des ein eine einen einem einer eines kein keine keinen
und oder aber doch denn auch noch schon nur sehr mal ja nein nicht nichts
ist sind war waren bin bist sei seid wird werden wurde wurden hat haben hatte
hast habe gibt gibts geben gab es er sie ihr wir ich du man mich mir dich dir
uns euch sich mein meine dein deine sein seine unser unsere euer
was wer wie wo wann warum wieso weshalb welche welcher welches welchen woher
wohin womit wofür worum wozu kann kannst können darf darfst dürfen muss musst
müssen soll sollst sollen will willst wollen mag möchte möchten
mit von vom zu zum zur für bei beim im in am an auf aus über unter nach vor
seit bis um durch gegen ohne als wenn ob dass weil so da dort hier heute
morgen gestern jetzt gerade eigentlich bitte danke hallo hi hey los passiert
passieren geht gehen läuft machen macht mache findet finden statt stattfinden
diese dieser dieses diesen diesem alle allen jede jeder jedes jeden etwas
infos info information informationen erzähl erzähle erzählen sag sage sagen
weißt wissen weiß thema bezüglich
the a an and or but is are was were be been am do does did to of in on at for
with by from about what who when where why how which can could may might
should would will shall i you he she it we they me my your our their this
that these those there here please thanks hi hello hey any some get got tell
know info information whats
"""

# A token shorter than this carries too little to match on safely ("ab", "ip").
MIN_TOKEN_LENGTH: Final = 3
# Digits are allowed shorter, because a day of the month is a real anchor.
MIN_DIGIT_TOKEN_LENGTH: Final = 2
# Containment at or above this counts as the same word. Swept 0.6 / 0.7 / 0.8 in
# the diagnosis: 0.6 admitted two sound-alike false positives ("Mentos"-style
# 4-of-6 trigram overlaps), 0.8 changed nothing measurable.
DEFAULT_MATCH_THRESHOLD: Final = 0.7
# A single edit (insert, delete, swap two neighbours) is a typo only on words
# of at least MIN_TYPO_LENGTH; a substitution only from MIN_SUBSTITUTION_LENGTH,
# because short real-word pairs one substitution apart are common in German
# ("Regel"/"Kegel"). Known limit: a real-word pair one insertion apart
# ("Turner"/"Turnier") still matches; IDF weighting and the embedding floor are
# what bound the damage.
MIN_TYPO_LENGTH: Final = 5
MIN_SUBSTITUTION_LENGTH: Final = 7
TYPO_MATCH_SCORE: Final = 0.9
# The reverse direction (a fact word inside a longer query word, as in a
# compound the user wrote) only for fact words long enough to be specific.
MIN_REVERSE_CONTAINMENT_LENGTH: Final = 5
MAX_QUERY_TOKENS: Final = 32
# A "word" longer than this is not a word but a pasted blob; it would contain,
# and therefore match, almost any fact word (found by this diagnosis's own
# attack pass: one fact word repeated 1,000 times matched with coverage 1.0).
MAX_TOKEN_LENGTH: Final = 40

_TOKEN_PATTERN: Final = re.compile(r"\w+")
_SPACELESS_SCRIPT_RANGES: Final = (
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
)


def normalize(text: str) -> str:
    """Return text in the one comparison form every other function here uses.

    Parameters
    ----------
    text
        Any string.

    Returns
    -------
    str
        NFKC-normalized, case-folded, with invisible format characters
        (category Cf: zero-width space, joiners, BOM) removed, and with
        diacritics removed from Latin letters only ("Ü" -> "u", "ß" -> "ss"),
        so users who type without umlauts still match. Other scripts keep
        their marks: removing a Japanese voicing mark would merge two
        different syllables.

    Notes
    -----
    Removing Cf characters keeps "Turnier<ZWSP>e" one word; without it the
    zero-width space split the word and the match dropped (attack pass).
    """
    visible = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    folded = unicodedata.normalize("NFKC", visible).casefold()
    out: list[str] = []
    for character in unicodedata.normalize("NFD", folded):
        if unicodedata.category(character) == "Mn" and out and _is_latin(out[-1]):
            continue
        out.append(character)
    return unicodedata.normalize("NFC", "".join(out))


def _is_latin(character: str) -> bool:
    """Report whether a character is a Latin letter."""
    try:
        return unicodedata.name(character).startswith("LATIN")
    except ValueError:
        return False


def is_spaceless_script(token: str) -> bool:
    """Report whether a token contains a character from a script written without spaces.

    Parameters
    ----------
    token
        One token.

    Returns
    -------
    bool
        True when any character is Kana, a CJK ideograph or a Hangul syllable.
    """
    return any(low <= ord(ch) <= high for ch in token for low, high in _SPACELESS_SCRIPT_RANGES)


STOPWORDS: Final[frozenset[str]] = frozenset(normalize(word) for word in _STOPWORDS_RAW.split())


def tokenize(text: str) -> list[str]:
    """Split text into normalized word tokens.

    Parameters
    ----------
    text
        Any string.

    Returns
    -------
    list[str]
        Every run of word characters, in order, normalized. Possibly empty.
    """
    return _TOKEN_PATTERN.findall(normalize(text))


def content_tokens(text: str) -> list[str]:
    """Return the tokens of a query that can carry its subject.

    Parameters
    ----------
    text
        The user's query.

    Returns
    -------
    list[str]
        Distinct tokens, in first-seen order, without stopwords, without
        tokens too short to match on or longer than `MAX_TOKEN_LENGTH`, capped
        at `MAX_QUERY_TOKENS`.
    """
    seen: dict[str, None] = {}
    for token in tokenize(text):
        if token in STOPWORDS or token in seen or len(token) > MAX_TOKEN_LENGTH:
            continue
        if is_spaceless_script(token):
            seen[token] = None
        elif token.isdigit():
            if len(token) >= MIN_DIGIT_TOKEN_LENGTH:
                seen[token] = None
        elif len(token) >= MIN_TOKEN_LENGTH:
            seen[token] = None
        if len(seen) >= MAX_QUERY_TOKENS:
            break
    return list(seen)


def char_ngrams(token: str) -> frozenset[str]:
    """Return a token's character n-grams: padded trigrams, or bigrams for spaceless scripts.

    Parameters
    ----------
    token
        One normalized token.

    Returns
    -------
    frozenset[str]
        The n-gram set. A one-character spaceless token yields itself.
    """
    if is_spaceless_script(token):
        if len(token) < 2:
            return frozenset({token})
        return frozenset(token[i : i + 2] for i in range(len(token) - 1))
    padded = f"#{token}#"
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def within_one_edit(a: str, b: str) -> bool:
    """Report whether two strings differ by at most one typo-shaped edit.

    Parameters
    ----------
    a, b
        Two strings.

    Returns
    -------
    bool
        True for equal strings, one insertion or deletion, one swap of two
        neighbouring characters, or one substitution when both strings have at
        least `MIN_SUBSTITUTION_LENGTH` characters.
    """
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diffs) == 1:
            return len(a) >= MIN_SUBSTITUTION_LENGTH
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    return any(longer[:i] + longer[i + 1 :] == shorter for i in range(len(longer)))


def token_match(query_token: str, fact_token: str) -> float:
    """Score how strongly a query word refers to a fact word, in [0, 1].

    Parameters
    ----------
    query_token, fact_token
        Two normalized tokens.

    Returns
    -------
    float
        1.0 for identical tokens; otherwise the larger of the query word's
        n-gram containment in the fact word and, for a fact word of at least
        `MIN_REVERSE_CONTAINMENT_LENGTH`, the fact word's containment in the
        query word; or `TYPO_MATCH_SCORE` for a single edit between two words
        of at least `MIN_TYPO_LENGTH`, whichever is higher.
    """
    if query_token == fact_token:
        return 1.0
    query_grams = char_ngrams(query_token)
    fact_grams = char_ngrams(fact_token)
    shared = len(query_grams & fact_grams)
    score = shared / len(query_grams) if query_grams else 0.0
    if len(fact_token) >= MIN_REVERSE_CONTAINMENT_LENGTH and fact_grams:
        score = max(score, shared / len(fact_grams))
    if (
        min(len(query_token), len(fact_token)) >= MIN_TYPO_LENGTH
        and not is_spaceless_script(query_token)
        and within_one_edit(query_token, fact_token)
    ):
        score = max(score, TYPO_MATCH_SCORE)
    return score


@dataclass(frozen=True)
class LexicalIndex:
    """One guild's facts, pre-tokenized for lexical scoring.

    Attributes
    ----------
    fact_tokens
        Distinct normalized tokens per fact ID.
    match_threshold
        Containment at or above which two words count as the same word.
    """

    fact_tokens: dict[int, frozenset[str]]
    match_threshold: float = DEFAULT_MATCH_THRESHOLD

    @classmethod
    def build(
        cls, facts: Iterable[tuple[int, str]], match_threshold: float = DEFAULT_MATCH_THRESHOLD
    ) -> LexicalIndex:
        """Tokenize every fact once.

        Parameters
        ----------
        facts
            (fact ID, content) pairs.
        match_threshold
            See the attribute of the same name.

        Returns
        -------
        LexicalIndex
            The index.
        """
        return cls(
            fact_tokens={fact_id: frozenset(tokenize(content)) for fact_id, content in facts},
            match_threshold=match_threshold,
        )

    def best_match(self, query_token: str, fact_id: int) -> float:
        """Return the strongest match between one query word and any word of one fact.

        Parameters
        ----------
        query_token
            A normalized query content token.
        fact_id
            A fact in this index.

        Returns
        -------
        float
            The best `token_match` score, or 0.0 for a fact with no tokens.
        """
        return max(
            (token_match(query_token, token) for token in self.fact_tokens[fact_id]), default=0.0
        )

    def coverage(self, query: str) -> dict[int, float]:
        """Score every fact by the IDF-weighted share of the query's subject it contains.

        Parameters
        ----------
        query
            The user's query.

        Returns
        -------
        dict[int, float]
            Coverage in [0, 1] per fact ID. All zeros when the query has no
            content tokens (only stopwords, punctuation or emoji) or the index
            is empty.

        Notes
        -----
        A query word matching many facts (low IDF) counts for less than one
        matching few, and a query word matching no fact at all counts at full
        weight in the denominator: "Owner vom Server" covers a server fact only
        partly, because "Owner" is not in it.
        """
        tokens = content_tokens(query)
        fact_ids = list(self.fact_tokens)
        if not tokens or not fact_ids:
            return dict.fromkeys(fact_ids, 0.0)
        total_facts = len(fact_ids)
        matches = {
            token: {fact_id: self.best_match(token, fact_id) for fact_id in fact_ids}
            for token in tokens
        }
        weights: dict[str, float] = {}
        for token in tokens:
            document_frequency = sum(
                1 for score in matches[token].values() if score >= self.match_threshold
            )
            weights[token] = math.log(
                1 + (total_facts - document_frequency + 0.5) / (document_frequency + 0.5)
            )
        denominator = sum(weights.values())
        return {
            fact_id: sum(
                weights[token] * min(matches[token][fact_id], 1.0)
                for token in tokens
                if matches[token][fact_id] >= self.match_threshold
            )
            / denominator
            for fact_id in fact_ids
        }
