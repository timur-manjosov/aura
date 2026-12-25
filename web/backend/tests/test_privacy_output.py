"""Synthetic diagnostics through the application boundary."""

from __future__ import annotations

import logging

import httpx
import pytest

from lyvure_web.access_log import QueryStringRedactingFilter
from lyvure_web.app import create_app
from lyvure_web.config import WebSettings
from lyvure_web.sessions import DiscordUser

_MARK = "synthetic-user-marker"


def test_access_uses_only_static_route_categories() -> None:
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("192.0.2.31:4000", "GET", f"/api/{_MARK}/info?x=y", "1.1", 200),
        None,
    )
    assert QueryStringRedactingFilter().filter(record)
    text = record.getMessage()
    assert "200" in text and "GET" in text and _MARK not in text and "192.0.2.31" not in text


def test_nested_identity_does_not_render() -> None:
    assert _MARK not in repr(DiscordUser(id=_MARK, username=_MARK, global_name=None, avatar=None))


async def test_error_responses_include_only_a_code(
    web_settings: WebSettings, caplog: pytest.LogCaptureFixture
) -> None:
    application = create_app(web_settings)

    @application.get("/sample")
    async def sample(number: int) -> None:
        raise ValueError(_MARK)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://test.invalid",
    ) as client:
        for value, code in ((_MARK, 422), ("1", 500)):
            result = await client.get("/sample", params={"number": value})
            assert result.status_code == code
            assert _MARK not in result.text
            assert set(result.json()) == {"error"}
            assert result.headers["cache-control"] == "no-store"
    for record in caplog.records:
        if record.name.startswith("lyvure_web"):
            assert _MARK not in record.getMessage() and record.exc_info is None


def test_web_settings_diagnose_only_the_field(web_settings: WebSettings) -> None:
    from pydantic import ValidationError

    marker = "invalid/setting-marker"
    for field in ("discord_client_id", "oauth_redirect_uri", "session_cookie_name"):
        with pytest.raises(ValidationError) as error:
            WebSettings(_env_file=None, **(web_settings.model_dump() | {field: marker}))
        assert marker not in str(error.value)


def test_operational_references_are_local_to_each_output_sink() -> None:
    from lyvure_web.access_log import ServiceEvents

    first, second = ServiceEvents(), ServiceEvents()
    reference = 111_222_333_444_555_666

    def render(events: ServiceEvents, pattern: str, arg: object) -> str:
        record = logging.LogRecord(
            "lyvure_web.routes.billing", logging.INFO, __file__, 1, pattern, (arg,), None
        )
        assert events.filter(record)
        return record.getMessage()

    text = render(first, "Group %s", reference)
    assert str(reference) not in text and "Group" in text
    assert text == render(first, "Group %s", str(reference))
    assert text != render(second, "Group %s", str(reference))
    assert render(first, "Count %d", 500) == "Count 500"
    assert "private" not in render(first, "Count %d", "private")
