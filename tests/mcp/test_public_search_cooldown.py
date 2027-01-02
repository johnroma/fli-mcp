"""Prove public searches stop sending requests during an upstream cooldown."""

from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from fli.search.client import Client
from fli.search.exceptions import SearchHTTPError

SEARCH_URL = "https://www.google.com/travel/flights?tfs=fixture"
NOW = 1_800_000_000


@pytest.mark.parametrize(
    ("hint", "delay"),
    [
        (None, 600),
        ("malformed", 600),
        ("30", 600),
        ("1200", 1200),
        (formatdate(NOW + 1200, usegmt=True), 1200),
    ],
)
def test_rate_limit_blocks_queued_requests_until_cooldown_expires(hint, delay):
    client = Client()
    started = Event()
    release = Event()

    recovered = SimpleNamespace(status_code=200, text="restored")

    def send(url, **kwargs):
        if started.is_set():
            return recovered
        started.set()
        assert release.wait(3)
        raise SearchHTTPError("HTTP 429", status_code=429, retry_after=hint)

    fetch = Mock(side_effect=send)

    with (
        patch.object(client, "_get", fetch),
        patch("fli.search.client.time.monotonic", return_value=NOW) as clock,
        patch("fli.search.client.time.time", return_value=NOW),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        requests = [pool.submit(client.get_search_page, SEARCH_URL) for _ in range(3)]
        try:
            assert started.wait(3)
        finally:
            release.set()
        for request in requests:
            with pytest.raises(SearchHTTPError) as error:
                request.result(timeout=3)
            assert error.value.status_code == 429
        assert fetch.call_count == 1

        clock.return_value = NOW + delay - 1
        with pytest.raises(SearchHTTPError):
            client.get_search_page(SEARCH_URL)
        assert fetch.call_count == 1

        clock.return_value = NOW + delay
        assert client.get_search_page(SEARCH_URL) is recovered
        assert fetch.call_count == 2


def test_verification_redirect_stops_subsequent_searches():
    response = SimpleNamespace(status_code=302, headers={"location": "/sorry/index"})
    client = Client()
    with patch.object(client, "_get", return_value=response) as fetch:
        with pytest.raises(
            SearchHTTPError, match="requires automated-traffic verification"
        ) as first:
            client.get_search_page(SEARCH_URL)
        with pytest.raises(SearchHTTPError, match="cooling down") as second:
            client.get_search_page(SEARCH_URL)
    assert first.value.status_code == second.value.status_code == 302
    fetch.assert_called_once()
