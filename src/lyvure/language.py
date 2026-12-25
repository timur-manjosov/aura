"""Language decisions for answers and single-source capture.

Notes
-----
Only member wording may select a language. Evidence can be in any language.
Never send a second prompt to detect a language. Prefer the configured
locale for ambiguous, mixed or keyword-only requests. The independent
checker judges prose where a script alone cannot identify its language.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from lyvure.i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES
from lyvure.text_normalization import comparable, join_unsegmented, normalize

_KANA: Final = re.compile(r"[ぁ-んァ-ヺ]")
_JAPANESE: Final = re.compile(r"[ぁ-んァ-ヺ一-鿿]")
_HANGUL: Final = re.compile(r"[가-힣]")
_LATIN_WORD: Final = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]{2,}")
# A Discord mention ends at ">" even when the next word has no leading space.
_MASK_NAME: Final = re.compile(r"<(?:#|@[!&]?)\d+>|[#@]\S+|\x60[^\x60]*\x60")
_MIN_PROSE_WORDS: Final = 3
_MIN_DENSE_LETTERS: Final = 2
_MAX_SAMPLE: Final = 1000
# Look for a request, never just a foreign title, name or product code.
_MARKERS: Final = {
    "en-US": (
        r"when|what|who|where|why|which|how|can i|do (?:i|we|you|they)|is there|are there|"
        r"^(?:is|are|may|could|should|must|does) [^\W\d_]+"
    ),
    "es-ES": (
        r"cuándo|cuando|dónde|donde|qué|a que hora|cuánt[oa]s?|cuál|puedo|pueden?|"
        r"necesito|qui[eé]n(?:es)?"
    ),
    "pt-BR": (
        r"quando|onde|quem|quant[oa]s?|posso|podem|preciso|qual|quais|(?:que|q) horas|"
        r"ainda é|^é (?:obrigatório|permitido|necessário)"
    ),
    "de": (
        r"wann|wo|wer|wie|welche[nrsm]?|darf|dürfen|ist (?:der|die|das)|gibt es|"
        r"(?:kann|muss) (?:ich|man)|(?:können|müssen) wir|was (?:muss|soll|ist|kostet|gibt)"
    ),
    "fr": (
        r"quand|où|comment|combien|quel(?:le)?s?|puis-je|est-ce|faut-il|qui|"
        r"(?:est|sont|peut|peuvent)-(?:ils?|elles?)|(?:peut|doit)-on|dois-je|pouvons-nous|pouvez-vous"
    ),
    "tr": (
        r"ne zaman|nerede|nereye|nas[ıi]l|hangi|ka[çc](?:ta)?|ne kadar|ne gerekiyor|"
        r"\w+ (?:mi|mı|mu|mü|ne)(?=\s*[?？]?\s*$)"
    ),
    "pl": (
        r"kiedy|gdzie|kto|co (?:mam|trzeba|jest|nale[zż]y)|kt[óo]r(?:y|a|e|ej|ym|ych)|"
        r"czy|jak(?:i|a|ie|ich|im)?|^ile|mog[ęe]|mo[żz]na"
    ),
}
# "Can" and "Kim" can be names. Prefer explicit questions. Otherwise look
# for a subject and verb after "can", or a Turkish predicate near "kim".
_ENGLISH_CAN: Final = re.compile(r"^can [^\W\d_]+ [^\W\d_]+")
_TURKISH_WHO: Final = re.compile(r"\bkim (?:\w+ ){0,3}\w+(?:[aeıiöouü]r|[dt][ıiuü]|[ae]c[ae]k)\b")
_ASK: Final = {locale: re.compile(rf"\b(?:{words})\b") for locale, words in _MARKERS.items()}
_EAST_ASIAN: Final = {"ko": _HANGUL, "ja": _JAPANESE}
_TOPIC: Final = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+)*")


def question_locale(question: str, fallback: str) -> str:
    """Prefer one clear question language, keeping keywords in the reader's locale.

    Notes
    -----
    Inspect only the bounded prompt input. A lone foreign channel name,
    quoted fragment or formatting marker is insufficient to switch languages.
    """
    default = fallback if fallback in SUPPORTED_LOCALES else DEFAULT_LOCALE
    # Unicode case folding maps Turkish capital İ to i + a combining dot,
    # splitting words at a regex boundary. Keep other accents distinctive.
    folded = comparable(question[:_MAX_SAMPLE]).replace("i\u0307", "i")
    text = " ".join(_MASK_NAME.sub(" ", folded).split())
    languages = {locale for locale, pattern in _ASK.items() if pattern.search(text)}
    if text.lstrip().startswith("¿"):
        return "es-ES"
    if _HANGUL.search(text) and len(_HANGUL.findall(text)) >= _MIN_DENSE_LETTERS:
        languages.add("ko")
    if _KANA.search(text) and len(_JAPANESE.findall(text)) >= _MIN_DENSE_LETTERS:
        languages.add("ja")
    if len(languages) == 1:
        return next(iter(languages))
    if not languages:
        if _ENGLISH_CAN.search(text):
            return "en-US"
        if _TURKISH_WHO.search(text):
            return "tr"
    return default


# Strong disbelief constructions, at the beginning of a single utterance.
# A bare "who", German "schon" (already), etc. can be ordinary questions.
_DISBELIEF: Final = re.compile(
    r"who in (?:their|his|her) right mind\b|who even needs .+, right\b"
    r"|¿?quien en su sano juicio\b|quem em sa consciencia\b"
    r"|qui,? saine? d['’]esprit\b|akli basinda kim\b|kto przy zdrowych zmyslach\b"
    r"|wer (?:braucht|will) (?:denn )?schon .+, oder\b"
    r"|wer \w+ (?:denn )?schon freiwillig\b"
    r"|誰がわざわざそんな|누가굳이그런"
)
# In unpunctuated remarks, the particle combined with a habitual weekday
# often expresses disbelief. Keep auxiliary and modal questions eligible.
_HABITUAL: Final = re.compile(
    r"wer (?!(?:ist|hat|kann|darf|soll|muss|wird|war|konnte|hatte)\b)\w+ (?:denn )?schon "
    r"(?:(?:mon|diens|donners|frei|sams|sonn)tags|mittwochs)\b"
)
_BOT_QUOTE: Final = re.compile(r">+ *\*{0,2}(?:lyvure|aura)\*{0,2} *:")


def unsolicited_aside(question: str) -> bool:
    """Decline obvious asides and attributed bot quotes in proactive v2.

    Notes
    -----
    Checking the truth of a sentence cannot establish that anybody asked
    for it, or who said it. Leave multi-part requests to the model. The
    explicit ask path still evaluates its question against the evidence.
    """
    text = " ".join(normalize(question[:_MAX_SAMPLE]).split())
    if _BOT_QUOTE.match(text):
        return True
    if "?" in text.rstrip("?!") or "." in text.rstrip("."):
        return False
    return bool(_DISBELIEF.match(join_unsegmented(text))) or (
        "?" not in text and bool(_HABITUAL.match(text))
    )


def incompatible_script(text: str, locale: str) -> bool:
    """Catch clear script changes locally, allowing names, times and codes.

    Notes
    -----
    Only reject sufficiently long prose without any expected script.
    The verifier still checks every remaining sentence, including translations
    between Latin-script languages.
    """
    line = _MASK_NAME.sub(" ", unicodedata.normalize("NFKC", text))
    expected = _EAST_ASIAN.get(locale)
    latin = len(_LATIN_WORD.findall(line))
    if expected:
        other = _JAPANESE if locale == "ko" else _HANGUL
        return not expected.search(line) and (
            latin >= _MIN_PROSE_WORDS or len(other.findall(line)) >= _MIN_DENSE_LETTERS
        )
    return not latin and (
        len(_HANGUL.findall(line)) >= _MIN_DENSE_LETTERS
        or len(_KANA.findall(line)) >= _MIN_DENSE_LETTERS
    )


def switched_script(source: str, candidate: str) -> bool:
    """Reject clear translations in extraction, including when verification is off.

    Notes
    -----
    A channel name alone does not determine the language. Leave genuinely
    mixed and short messages to the independent checker. A Latin script
    here means any Latin language, never a request to translate to English.
    """
    text = _MASK_NAME.sub(" ", comparable(source[:_MAX_SAMPLE]))
    kana = bool(_KANA.search(text))
    hangul = len(_HANGUL.findall(text)) >= _MIN_DENSE_LETTERS
    latin = len(_LATIN_WORD.findall(text)) >= _MIN_PROSE_WORDS
    if sum((kana, hangul, latin)) != 1:
        return False
    expected = "ja" if kana else "ko" if hangul else DEFAULT_LOCALE
    return incompatible_script(candidate, expected)


# Distinct function words offer a second signal when a verifier assigns
# the *same* language to a source and its translation. Ignore short, mixed
# and ambiguous lines. A title, channel or product code is not prose.
_GRAMMAR: Final = {
    code: frozenset(words.split())
    for code, words in {
        "en": "the are with can only should will must is every from your",
        "es": "el los las solo si por hay tienen pueden está se una del",
        "pt": "os do da ao aos dos das uma pelo pela podem são não também só somente com até sem é em",
        "de": "der die das ein eine nur sind ist dürfen müssen mit für im",
        "fr": "le les une sur sont est dans avec au par du uniquement peuvent",
        "tr": "bir ise için kadar ile veya ancak sadece yalnızca her değil ve",
        "pl": "się jest są dla musi można tylko przy nie oraz przez lub na",
    }.items()
}
_RULE_WORDS: Final = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]+")
_WEB_ADDRESS: Final = re.compile(r"(?<!\S)(?:(?:https?://|www\.)\S+|\S+\.com\b)")
# Negative and obligatory Turkish verb endings. Only count morphology in
# combination with a second clue, as with standalone function words.
_TR_PREDICATE: Final = re.compile(
    r"\b[a-zçğıöşü]{3,}(?:mez|maz|m[ıiuü]yor|mal[ıi]d[ıi]r|melidir)\b"
)
# Among Lyvure's nine languages, these characters distinguish the surrounding
# prose. Count the alphabet once, never a repeated name as multiple votes.
_DISTINCT_LETTERS: Final = {
    "pt": frozenset("ãõ"),
    "es": frozenset("ñ"),
    "tr": frozenset("ğış"),
    "pl": frozenset("ąćęłńśźż"),
}
_MIN_MARKERS: Final = 2


def _grammar(text: str) -> str | None:
    prose = _WEB_ADDRESS.sub(" ", _MASK_NAME.sub(" ", comparable(text[:_MAX_SAMPLE])))
    words = frozenset(_RULE_WORDS.findall(prose))
    if len(words) < _MIN_PROSE_WORDS:
        return None
    letters = frozenset(prose)
    signals = []
    for lang, markers in _GRAMMAR.items():
        votes = len(markers & words)
        if lang in _DISTINCT_LETTERS and letters & _DISTINCT_LETTERS[lang]:
            votes += 1
        if lang == "tr" and _TR_PREDICATE.search(prose):
            votes += 1
        if votes >= _MIN_MARKERS:
            signals.append(lang)
    return signals[0] if len(signals) == 1 else None


def translated_prose(source: str, candidate: str) -> bool:
    """Check capture language without interpreting codes or isolated names.

    Notes
    -----
    For two Latin-script sentences require independent, unambiguous
    evidence on both sides. A missing vote never licenses a translation.
    """
    if switched_script(source, candidate):
        return True
    original = _grammar(source)
    proposal = _grammar(candidate) if original else None
    return proposal is not None and original != proposal


def anchored_topic(topic: str, question: str | None, locale: str) -> bool:
    """Allow a short label only when the member supplied it in the target script.

    Notes
    -----
    A gap is outside the statements checked against evidence. A translated,
    invented or mismatched label must become a local catalogue sentence.
    """
    if not question or not _TOPIC.fullmatch(topic):
        return False
    label = comparable(topic)
    request = comparable(question[:_MAX_SAMPLE])
    if locale in _EAST_ASIAN:
        return bool(_EAST_ASIAN[locale].search(label)) and label in request
    return (
        bool(_LATIN_WORD.search(label))
        and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", request) is not None
    )
