"""Describing a failed model reply in a log line without quoting any of its content (P7a).

A pydantic `ValidationError`'s text includes the offending input -- for a model
reply, that is a distilled sentence, an answer, or the model's quotation of a
member's message. Logs must never hold message or fact text (a deletion would
otherwise leave copies behind in them), so every place that logs a parsing
failure goes through `content_free_reason` instead of formatting the exception.

Imports only pydantic.
"""

from __future__ import annotations

import json

from pydantic import ValidationError


def content_free_reason(error: BaseException) -> str:
    """Return why a reply was unusable, without any of the reply's text.

    Parameters
    ----------
    error
        What parsing or validating the reply raised.

    Returns
    -------
    str
        Schema error count, JSON position or exception type.

    Notes
    -----
    A field location can contain a model-generated key. Validators also
    receive model-generated identifiers. Formatting neither keeps log
    size constant in the number and length of fields.
    """
    if isinstance(error, ValidationError):
        return f"{error.error_count()} schema error(s)"
    if isinstance(error, json.JSONDecodeError):
        return f"JSONDecodeError at line {error.lineno} column {error.colno}"
    return type(error).__name__
