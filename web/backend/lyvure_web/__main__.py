"""Run the web backend with uvicorn: ``python -m lyvure_web``.

Mirrors ``python -m lyvure.main`` in the bot container, so both services in this
repository start the same way.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import suppress
from typing import Final

import uvicorn
from fastapi import FastAPI

from lyvure_web.access_log import install_access_log_redaction
from lyvure_web.app import build_app

# uvicorn.run's own exit status for a server that never finished starting (a
# failed lifespan startup, a port already taken), kept so the container's exit
# code means what it meant before this module built the server itself.
STARTUP_FAILURE_EXIT_CODE: Final[int] = 3
_MAX_PORT: Final = 65535


def uvicorn_config(app: FastAPI, *, host: str, port: int) -> uvicorn.Config:
    """Return the server configuration the backend is run with.

    Parameters
    ----------
    app
        The application to serve.
    host, port
        Where to listen.

    Returns
    -------
    uvicorn.Config
        The application's logging configuration with filtered access events.

    Notes
    -----
    Keep a method, a route category, a protocol and a status. Client
    addresses, identifiers and query strings stay out of service logs.
    Only lyvure_web.client_address resolves trusted proxies for rate limits.
    """
    install_access_log_redaction()
    return uvicorn.Config(app, host=host, port=port, log_config=None, proxy_headers=False)


def main() -> None:
    """Serve the application on the configured host and port."""
    app = build_app()
    port = os.environ.get("LYVURE_WEB_PORT", "8080").strip()
    if not (
        port.isascii()
        and port.isdigit()
        and len(port) <= len(str(_MAX_PORT))
        and 0 < int(port) <= _MAX_PORT
    ):
        logging.getLogger(__name__).critical("Startup aborted. Check LYVURE_WEB_PORT.")
        sys.exit(STARTUP_FAILURE_EXIT_CODE)
    config = uvicorn_config(
        app,
        host=os.environ.get("LYVURE_WEB_HOST", "0.0.0.0"),
        port=int(port),
    )
    server = uvicorn.Server(config)
    with suppress(KeyboardInterrupt):
        server.run()
    if not server.started:
        sys.exit(STARTUP_FAILURE_EXIT_CODE)


if __name__ == "__main__":
    main()
