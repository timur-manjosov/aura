"""The cross-site checks every setup-changing route runs before it reads a byte.

The session cookie is SameSite=Lax, which already withholds it from a
cross-site POST. Changing a server's settings is the first thing this service
lets a browser do to Lyvure itself, so it does not rest on that one flag. A write
must satisfy every one of these, each of which a third-party page cannot meet
on its own:

* ``Content-Type: application/json`` -- an HTML form cannot send it, and a
  cross-origin ``fetch`` that sets it needs a CORS preflight this service never
  answers;
* the custom header `SETUP_REQUEST_HEADER` with its fixed value -- likewise
  impossible without a preflight, and independent of the content type;
* exactly one ``Origin`` header, equal to this service's frontend origin -- a
  missing one is refused too (every current browser sends it on a POST);
* no ``Sec-Fetch-Site`` other than ``same-origin`` -- a browser that labels a
  request cross-site or same-site (a sibling subdomain) is refused outright.

Imports lyvure_web.errors only.
"""

from __future__ import annotations

import logging
from typing import Final

from starlette.requests import Request
from starlette.responses import Response

from lyvure_web.errors import ErrorCode, error_response

logger = logging.getLogger(__name__)

# Sent by the frontend's API client on every setup write (lib/api.ts).
SETUP_REQUEST_HEADER: Final = "x-lyvure-request"
SETUP_REQUEST_HEADER_VALUE: Final = "setup"

# The only Sec-Fetch-Site values a write may carry; absent is accepted for
# clients that do not send fetch metadata, since Origin is then required.
_ACCEPTED_FETCH_SITES: Final = frozenset({"", "same-origin"})


def refuse_cross_site_write(request: Request, frontend_origin: str) -> Response | None:
    """Return the refusal for a write a third-party page could have sent, or None.

    Parameters
    ----------
    request
        The incoming request; only its headers are read.
    frontend_origin
        This service's one browser origin (`WebSettings.frontend_origin`).

    Returns
    -------
    Response or None
        415 for any other content type, 403 `missing_request_header` without
        the custom header, 403 `forbidden_origin` for a missing, repeated or
        foreign Origin or a cross-site fetch label; None when every check
        passes.
    """
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return error_response(ErrorCode.UNSUPPORTED_MEDIA_TYPE, status_code=415)
    markers = request.headers.getlist(SETUP_REQUEST_HEADER)
    if markers != [SETUP_REQUEST_HEADER_VALUE]:
        logger.warning("Refused a setup write without the frontend's request header")
        return error_response(ErrorCode.MISSING_REQUEST_HEADER, status_code=403)
    origins = request.headers.getlist("origin")
    if len(origins) != 1 or origins[0].strip().lower() != frontend_origin:
        logger.warning("Refused a setup write from a missing or foreign origin")
        return error_response(ErrorCode.FORBIDDEN_ORIGIN, status_code=403)
    fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
    if fetch_site not in _ACCEPTED_FETCH_SITES:
        logger.warning("Refused a setup write the browser did not mark same-origin")
        return error_response(ErrorCode.FORBIDDEN_ORIGIN, status_code=403)
    return None
