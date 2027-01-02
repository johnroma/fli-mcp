"""Exercise the MCP fare lookup with a local public-search-page replay."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

from fli.mcp.server import FlightSearchParams, _search_flights_from_params
from fli.search._wire import parse_first_wrb_payload
from fli.search.client import get_client
from fli.search.exceptions import SearchHTTPError


def _search():
    return _search_flights_from_params(
        FlightSearchParams(
            origin="JFK",
            destination="LAX",
            departure_date=(datetime.now() + timedelta(days=30)).date().isoformat(),
            currency="USD",
        )
    )


def test_public_page_yields_priced_flights(monkeypatch):
    fixture = (
        Path(__file__).parents[1] / "search" / "fixtures" / "flight_search_jfk_lax_oneway_usd.bin"
    )
    payload = parse_first_wrb_payload(fixture.read_text())
    assert payload is not None
    data = json.dumps(payload)
    html = f"<script>AF_initDataCallback({{key: 'ds:1', data:{data}, sideChannel: {{}}}});</script>"
    fetch = Mock(return_value=SimpleNamespace(status_code=200, text=html))
    monkeypatch.setattr(get_client(), "get_search_page", fetch)

    result = _search()

    assert result["success"]
    assert result["count"] > 0
    assert result["flights"][0]["price"] > 0
    fetch.assert_called_once()
    url = urlsplit(fetch.call_args.args[0])
    assert (url.scheme, url.hostname, url.path) == (
        "https",
        "www.google.com",
        "/travel/flights",
    )
    assert parse_qs(url.query)["curr"] == ["USD"]
    assert parse_qs(url.query)["tfs"]


def test_upstream_rate_limit_is_not_an_empty_success(monkeypatch):
    fetch = Mock(side_effect=SearchHTTPError("Google Flights returned HTTP 429", status_code=429))
    monkeypatch.setattr(get_client(), "get_search_page", fetch)

    result = _search()

    assert not result["success"]
    assert "429" in result["error"]
    fetch.assert_called_once()
