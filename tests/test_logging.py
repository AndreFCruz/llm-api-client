"""Logging: one ERROR per failed request, the retry logs, and lazy formatting of the debug lines."""
import logging
from collections import Counter

import litellm
import pytest

from llm_api_client import api_tracker

from mock_objects import NO_LIMITS, MockResponse, RecordingAPICall, chat_request, client_with, logged, mock_completion

LOGGER = "llm_api_client.api_client"


def failing_client(error, fail=lambda request: True):
    def respond(**request):
        if fail(request):
            raise error
        return mock_completion("ok")

    return client_with(RecordingAPICall(respond=respond), **NO_LIMITS)


@pytest.mark.parametrize("error, expected", [
    (litellm.RateLimitError(message="slow down", llm_provider="openai", model="gpt-4o-mini"),
     ["RateLimitError", "429", "openai", "slow down"]),
    (ValueError("bad value"), ["ValueError", "bad value"]),
], ids=["api_error", "other_error"])
def test_one_error_per_failed_request(caplog, error, expected):
    client = failing_client(error)
    with caplog.at_level(logging.DEBUG, logger="llm_api_client"):
        assert client.make_requests([chat_request()], sanitize=False) == [None]

    (message,) = logged(caplog, logging.ERROR)
    for text in expected:
        assert text in message


def test_one_error_per_request_whose_api_call_returns_none(caplog):
    client = client_with(RecordingAPICall(respond=lambda **request: None), **NO_LIMITS)
    with caplog.at_level(logging.DEBUG, logger="llm_api_client"):
        assert client.make_requests([chat_request(), chat_request()], sanitize=False) == [None, None]

    assert ["returned None" in m for m in logged(caplog, logging.ERROR)] == [True, True]


def test_retry_logs_name_the_original_requests_and_the_rounds(caplog):
    client = failing_client(ValueError("always"), fail=lambda request: request["messages"][0]["content"] == "2")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        results = client.make_requests_with_retries([chat_request(i) for i in range(4)], max_retries=2)

    assert [r is None for r in results] == [False, False, True, False]
    warnings = logged(caplog, logging.WARNING)
    assert len(warnings) == 2  # one per retry round
    assert all("[2]" in message for message in warnings)
    assert "1/2" in warnings[0] and "2/2" in warnings[1]
    gave_up = [m for m in logged(caplog, logging.ERROR) if "retr" in m]
    assert len(gave_up) == 1 and "[2]" in gave_up[0]
    assert gave_up[0].startswith("Exceeded max_retries (2): 1/4 requests failed after 2 retries")


@pytest.mark.parametrize("max_retries, current_retry, retried, gave_up_after", [
    (2, 1, ["retry 2/2"], "after 2 retries"),  # the first round is retry 1
    (2, 2, [], "after 2 retries"),
    (1, 0, ["retry 1/1"], "after 1 retry;"),
    (0, 0, [], "after 0 retries"),
])
def test_the_retry_logs_number_the_retries_alike(caplog, max_retries, current_retry, retried, gave_up_after):
    client = failing_client(ValueError("always"))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert client.make_requests_with_retries(
            [chat_request()], max_retries=max_retries, current_retry=current_retry) == [None]

    warnings = logged(caplog, logging.WARNING)
    assert len(warnings) == len(retried) and all(text in w for text, w in zip(retried, warnings))
    gave_up = [m for m in logged(caplog, logging.ERROR) if "Exceeded max_retries" in m]
    assert len(gave_up) == 1 and gave_up_after in gave_up[0]


def test_the_retry_logs_show_the_first_20_indices(caplog):
    client = failing_client(ValueError("always"))
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        client.make_requests_with_retries([chat_request(i) for i in range(25)], max_retries=0)

    (gave_up,) = [m for m in logged(caplog, logging.ERROR) if "Exceeded max_retries" in m]
    assert gave_up.endswith(f"request indices: {str(list(range(20)))[:-1]}, ...]")


def test_no_retry_log_when_every_request_succeeds(caplog):
    client = failing_client(ValueError("never"), fail=lambda request: False)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client.make_requests_with_retries([chat_request(i) for i in range(3)], max_retries=2)
    assert caplog.records == []


def test_debug_lines_are_not_formatted_when_debug_is_off(caplog, monkeypatch):
    formatted = Counter()

    class Formatted:
        """A response, or a request param, that counts how often it is formatted."""
        choices = []

        def __init__(self, name):
            self.name = name

        def __repr__(self):
            formatted[self.name] += 1
            return self.name

        __str__ = __repr__

    response_to_dict = api_tracker._response_to_dict
    monkeypatch.setattr(api_tracker, "_response_to_dict", lambda r: formatted.update(["dumped"]) or response_to_dict(r))
    client = client_with(RecordingAPICall(respond=lambda **kwargs: Formatted("response")), **NO_LIMITS)
    client._APIClient__save_history = lambda **kwargs: None
    request = chat_request(param=Formatted("request"))

    with caplog.at_level(logging.INFO, logger="llm_api_client"):
        client.make_requests([request], sanitize=False)
    assert formatted == {}

    with caplog.at_level(logging.DEBUG, logger="llm_api_client"):
        client.make_requests([request], sanitize=False)
    assert set(formatted) == {"response", "request", "dumped"}


class _CountsFormats(MockResponse):
    """A response, or a request param, that counts how often it is formatted for a log line."""

    formats = 0

    def __repr__(self):
        type(self).formats += 1
        return "counted"

    __str__ = __repr__


def test_nothing_is_formatted_for_the_debug_lines_when_debug_is_off(caplog):
    _CountsFormats.formats = 0
    client = client_with(RecordingAPICall(respond=lambda **kwargs: _CountsFormats()),
                         max_requests_per_minute=10, max_tokens_per_minute=None)

    with caplog.at_level(logging.INFO):
        (response,) = client.make_requests([chat_request(param=_CountsFormats())], sanitize=False)

    assert isinstance(response, _CountsFormats)
    assert _CountsFormats.formats == 0
