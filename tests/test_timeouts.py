"""Timeouts and interrupts: `make_requests(timeout=)`, the retry rounds, and `count_messages_tokens(timeout=)`."""
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_futures

import litellm
import pytest

import llm_api_client
import llm_api_client.api_client as api_client_module
from llm_api_client import APIClient

from mock_objects import (
    NO_LIMITS, RecordingAPICall, chat_request, client_with, logged, mock_completion, release_later, wait_until)


def test_make_requests_returns_at_the_timeout_and_never_sends_queued_requests():
    gate = threading.Event()
    release_later(gate)
    api_call = RecordingAPICall(gate=gate)
    client = client_with(api_call, **NO_LIMITS)

    start = time.monotonic()
    results = client.make_requests([chat_request(i) for i in range(6)], max_workers=2, sanitize=False, timeout=0.3)
    elapsed = time.monotonic() - start
    gate.set()

    assert elapsed < 1.0
    assert results == [None] * 6
    assert [entry["response"] for entry in client.history] == [None] * 6

    # The 2 calls in flight finish in the background and are booked; the 4 queued requests are never sent
    assert wait_until(lambda: client.tracker.num_api_calls == 2)
    time.sleep(0.1)
    assert api_call.started == 2
    assert client.tracker.total_cost > 0


@pytest.mark.parametrize("max_delay_seconds", [None, 600])
def test_requests_waiting_for_the_rate_limiter_at_the_timeout_are_never_sent_and_logged_once(
        caplog, short_minute, max_delay_seconds):
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=None,
                         max_delay_seconds=max_delay_seconds)

    start = time.monotonic()
    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        results = client.make_requests([chat_request(i) for i in range(3)], max_workers=3, sanitize=False,
                                       timeout=0.3)

    assert time.monotonic() - start < 0.9
    assert sum(r is not None for r in results) == 1
    (message,) = logged(caplog, logging.ERROR)
    assert message.startswith("Timeout reached after 0.3 seconds: 2/3 requests did not complete")

    # In the next 1-second window, the slot goes to the next batch, not to a request that timed out
    time.sleep(max(0.0, start + 1.2 - time.monotonic()))
    (result,) = client.make_requests([chat_request("next")], sanitize=False, timeout=0.5)
    assert result is not None
    time.sleep(0.2)
    assert api_call.started == 2


def test_make_requests_returns_at_the_timeout_however_long_the_requests_take_to_submit(monkeypatch):
    submitted = []

    class SlowSubmitExecutor(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            submitted.append(1)
            time.sleep(0.1)
            return super().submit(*args, **kwargs)

    monkeypatch.setattr(api_client_module, "ThreadPoolExecutor", SlowSubmitExecutor)
    gate = threading.Event()
    release_later(gate)
    api_call = RecordingAPICall(gate=gate)
    client = client_with(api_call, **NO_LIMITS)

    start = time.monotonic()
    results = client.make_requests([chat_request(i) for i in range(8)], sanitize=False, timeout=0.5)
    elapsed = time.monotonic() - start
    gate.set()

    assert results == [None] * 8
    assert elapsed < 0.8  # not the 0.8 seconds of submitting them all
    assert len(submitted) <= 6  # no request is submitted after the timeout
    assert wait_until(lambda: api_call.finished == api_call.started)  # no call left to reach a later test's mocks


def test_timeout_zero_sends_nothing_and_takes_no_rate_limit_slot(caplog, short_minute):
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=None, max_delay_seconds=0)

    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        assert client.make_requests([chat_request(i) for i in range(4)], sanitize=False, timeout=0) == [None] * 4
    time.sleep(0.2)
    assert api_call.started == 0
    # The requests not sent are logged in the one timeout line, not each as a failure
    (message,) = logged(caplog, logging.ERROR)
    assert message.startswith("Timeout reached after 0 seconds: 4/4 requests did not complete")
    assert not any("_NotSentError" in r.getMessage() for r in caplog.records)

    (result,) = client.make_requests([chat_request("next")], sanitize=False)
    assert result is not None


def test_timeout_zero_returns_at_once_for_a_large_batch():
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    client._APIClient__save_history = lambda **kwargs: None

    start = time.monotonic()
    assert client.make_requests([chat_request()] * 20_000, max_workers=1, sanitize=False, timeout=0) == [None] * 20_000
    assert time.monotonic() - start < 0.5
    assert api_call.started == 0


class _SlowFailureLine(logging.Handler):
    """A log handler that takes a while to write each failed request's line."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.addFilter(lambda record: str(record.msg).startswith("Request failed"))

    def emit(self, record):
        time.sleep(0.3)


def test_a_slow_failure_log_does_not_drop_a_response_that_came_in_time():
    def respond(**kwargs):
        if kwargs["messages"][0]["content"] == "fails":
            raise ValueError("fails")
        return mock_completion("ok")

    client = client_with(RecordingAPICall(respond=respond), **NO_LIMITS)
    handler = _SlowFailureLine()
    logger = logging.getLogger("llm_api_client.api_client")
    logger.addHandler(handler)
    try:
        results = client.make_requests([chat_request("fails"), chat_request("ok")], sanitize=False, timeout=0.15)
    finally:
        logger.removeHandler(handler)

    assert results[0] is None and results[1].choices[0].message.content == "ok"
    assert client.history[1]["content"] == "ok"


def test_a_request_picked_up_after_the_timeout_is_not_sanitized(caplog, monkeypatch):
    counts = []
    monkeypatch.setattr(litellm, "token_counter", lambda **kwargs: counts.append(1) or 1)
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    sanitized = []
    sanitize = client.sanitize_completion_request
    client.sanitize_completion_request = lambda request: sanitized.append(1) or sanitize(request)
    rate_limited_request, exited = client._rate_limited_request, threading.Event()

    def start_after_the_deadline(**kwargs):  # a worker that has started, but is held up until the deadline passes
        assert wait_until(lambda: time.monotonic() >= kwargs["deadline"])
        try:
            return rate_limited_request(**kwargs)
        finally:
            exited.set()

    client._rate_limited_request = start_after_the_deadline
    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        request = chat_request(model="openai/o3-mini", top_p=0.9)  # top_p is dropped, with an ERROR
        assert client.make_requests([request], timeout=0.2) == [None]
        assert exited.wait(2)

    assert sanitized == [] and counts == [] and api_call.started == 0
    (message,) = logged(caplog, logging.ERROR)
    assert message.startswith("Timeout reached after 0.2 seconds: 1/1 requests did not complete")


def test_requests_queued_at_the_timeout_take_no_rate_limit_slot(short_minute):
    gate = threading.Event()
    release_later(gate)
    api_call = RecordingAPICall(gate=gate)
    client = client_with(api_call, max_requests_per_minute=3, max_tokens_per_minute=None, max_delay_seconds=0)

    assert client.make_requests([chat_request(i) for i in range(3)], max_workers=1, sanitize=False,
                                timeout=0.2) == [None] * 3
    gate.set()
    time.sleep(0.2)

    # The first call took one slot of the window; the two queued requests took none
    results = client.make_requests([chat_request(i) for i in range(2)], sanitize=False)
    assert all(r is not None for r in results)
    assert api_call.started == 3


def interrupt_when(monkeypatch, predicate):
    """Make `make_requests` raise KeyboardInterrupt, as at a Ctrl-C, once `predicate()` is true."""
    def wait_for_futures(futures, timeout=None):
        assert wait_until(predicate)
        raise KeyboardInterrupt

    monkeypatch.setattr(api_client_module, "wait_for_futures", wait_for_futures)


def worker_threads(excluded=()):
    return [t for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor") and t not in excluded]


def test_after_an_interrupt_requests_waiting_for_the_rate_limiter_stop_waiting_and_are_never_sent(monkeypatch):
    """They wait in slices of at most a second, so they stop within about a second, not when the minute's slot
    frees."""
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=None, max_delay_seconds=None)
    interrupt_when(monkeypatch, lambda: api_call.started == 1)
    other_threads = worker_threads()

    with pytest.raises(KeyboardInterrupt):
        client.make_requests([chat_request(i) for i in range(3)], max_workers=3, sanitize=False)

    assert wait_until(lambda: not worker_threads(other_threads), timeout=3)
    assert [call["messages"][0]["content"] for call in api_call.calls] == ["0"]


def test_a_batch_that_finishes_in_time_leaves_no_worker_thread():
    other_threads = worker_threads()
    client = client_with(RecordingAPICall(), **NO_LIMITS)

    client.make_requests([chat_request(i) for i in range(3)], max_workers=3, sanitize=False, timeout=5)

    assert not worker_threads(other_threads)


class _StallingLine(logging.Handler):
    """A log handler that holds the DEBUG line that starts with `prefix` until released, as a slow handler can."""

    def __init__(self, prefix):
        super().__init__(logging.DEBUG)
        self.addFilter(lambda record: str(record.msg).startswith(prefix))  # other lines do not wait
        self.stalled, self.gate = threading.Event(), threading.Event()
        release_later(self.gate)

    def emit(self, record):
        self.stalled.set()
        self.gate.wait()


@pytest.mark.parametrize("cut_short_by", ["timeout", "interrupt"])
def test_a_request_whose_debug_line_outlasts_the_batch_is_not_sent(monkeypatch, cut_short_by):
    handler = _StallingLine("API Request")
    logger = logging.getLogger("llm_api_client.api_client")
    level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    try:
        if cut_short_by == "timeout":
            assert client.make_requests([chat_request()], sanitize=False, timeout=0.1) == [None]
        else:
            interrupt_when(monkeypatch, handler.stalled.is_set)
            with pytest.raises(KeyboardInterrupt):
                client.make_requests([chat_request()], sanitize=False)
        assert handler.stalled.is_set()
    finally:
        handler.gate.set()
        logger.removeHandler(handler)
        logger.setLevel(level)
    time.sleep(0.2)
    assert api_call.started == 0


def test_a_call_that_returns_in_time_is_booked_and_not_retried_while_its_response_debug_line_stalls():
    handler = _StallingLine("API Response")
    logger = logging.getLogger("llm_api_client.api_client")
    level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    try:
        (result,) = client.make_requests_with_retries([chat_request()], sanitize=False, timeout=0.2, max_retries=1)
        cost = result._hidden_params["response_cost"]
        booked = (client.tracker.num_api_calls, client.tracker.total_cost, client.tracker.total_prompt_tokens)
        result._hidden_params.clear()  # the caller changes the response while its DEBUG line still stalls
        result.usage = None
    finally:
        handler.gate.set()
        logger.removeHandler(handler)
        logger.setLevel(level)

    assert result is not None and client.history[0]["content"] == result.choices[0].message.content
    assert api_call.started == 1
    assert cost > 0 and booked == (1, cost, 10)  # booked before the response was returned
    time.sleep(0.1)
    assert (client.tracker.num_api_calls, client.tracker.total_cost, client.tracker.total_prompt_tokens) == booked


def test_a_call_that_returns_in_time_is_not_retried_while_its_booking_is_slow():
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    book = client.tracker.track_cost_callback
    client.tracker.track_cost_callback = lambda *args: (time.sleep(0.3), book(*args))[1]

    (result,) = client.make_requests_with_retries([chat_request()], sanitize=False, timeout=0.15, max_retries=1)

    assert result is not None and api_call.started == 1
    time.sleep(0.3)
    assert client.tracker.num_api_calls == 1


@pytest.mark.parametrize("fails", [False, True])
def test_a_call_that_ends_after_the_timeout_is_cut_off_even_if_collected_later(caplog, monkeypatch, fails):
    def slow_api_call(**kwargs):
        time.sleep(0.2)
        if fails:
            raise RuntimeError("late failure")
        return mock_completion()

    def wait_then_let_the_late_call_finish(futures, timeout=None):  # as a slow cleanup of a long queue would
        done_and_not_done = wait_for_futures(futures, timeout=timeout)
        wait_for_futures(futures, timeout=2)
        return done_and_not_done

    monkeypatch.setattr(api_client_module, "wait_for_futures", wait_then_let_the_late_call_finish)
    client = client_with(slow_api_call, **NO_LIMITS)

    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        assert client.make_requests([chat_request()], sanitize=False, timeout=0.1) == [None]

    assert client.tracker.num_api_calls == (0 if fails else 1)  # a late success is booked all the same
    (message,) = logged(caplog, logging.ERROR)
    assert message.startswith("Timeout reached after 0.1 seconds: 1/1 requests did not complete")


class _RaisingLine(logging.Handler):
    """A log handler that raises on the DEBUG line that starts with `prefix`, as a failing sink can."""

    def __init__(self, prefix):
        super().__init__(logging.DEBUG)
        self.addFilter(lambda record: str(record.msg).startswith(prefix))

    def emit(self, record):
        raise OSError("log sink failed")


@pytest.mark.parametrize("logger_name, prefix", [
    ("llm_api_client.api_client", "API Response"),
    ("llm_api_client.api_tracker", "API response"),
    ("llm_api_client.api_tracker", "API call cost"),
])
@pytest.mark.parametrize("timeout", [None, 5])
def test_a_raising_debug_line_loses_neither_the_booking_nor_the_response(logger_name, prefix, timeout):
    handler = _RaisingLine(prefix)
    logger = logging.getLogger(logger_name)
    level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    try:
        (result,) = client.make_requests_with_retries([chat_request()], sanitize=False, timeout=timeout, max_retries=1)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)

    assert result is not None and api_call.started == 1
    assert client.tracker.num_api_calls == 1 and client.tracker.total_prompt_tokens == 10
    assert client.tracker.total_cost == result._hidden_params["response_cost"] > 0


def test_a_timeout_cuts_requests_queued_and_waiting_for_the_rate_limiter_with_one_error(caplog, short_minute):
    gate = threading.Event()
    release_later(gate)
    api_call = RecordingAPICall(gate=gate)
    client = client_with(api_call, max_requests_per_minute=2, max_tokens_per_minute=None, max_delay_seconds=600)

    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        results = client.make_requests([chat_request(i) for i in range(6)], max_workers=3, sanitize=False,
                                       timeout=0.3)
    gate.set()

    assert results == [None] * 6  # 2 in flight, 1 waiting for the rate limiter, 3 queued
    (message,) = logged(caplog, logging.ERROR)
    assert message.startswith("Timeout reached after 0.3 seconds: 6/6 requests did not complete")
    assert wait_until(lambda: api_call.finished == api_call.started == 2)


def test_a_rate_limit_wait_past_max_delay_seconds_is_logged_as_such(caplog, short_minute):
    client = client_with(max_requests_per_minute=1, max_tokens_per_minute=None, max_delay_seconds=0.2)

    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        results = client.make_requests([chat_request(i) for i in range(2)], max_workers=2, sanitize=False,
                                       timeout=5)

    assert sum(r is None for r in results) == 1
    (message,) = logged(caplog, logging.ERROR)
    assert "RuntimeError" in message and "max_delay_seconds exceeded" in message


def test_the_make_requests_deadline_ends_a_rate_limit_wait_with_a_timeout_error(short_minute):
    client = APIClient(max_requests_per_minute=1, max_tokens_per_minute=None, max_delay_seconds=600)
    assert client._rpm_limiter.try_acquire("api_calls", 1)  # the window's one slot

    with pytest.raises(TimeoutError):
        client._acquire_rate_limited_resources(request=chat_request(), deadline=time.monotonic() + 0.2)


def test_after_an_interrupt_queued_requests_are_cancelled(monkeypatch):
    gate = threading.Event()
    release_later(gate)
    api_call = RecordingAPICall(gate=gate)
    client = client_with(api_call, **NO_LIMITS)
    started = []
    rate_limited_request = client._rate_limited_request
    client._rate_limited_request = lambda **kwargs: started.append(1) or rate_limited_request(**kwargs)
    interrupt_when(monkeypatch, lambda: api_call.started == 1)

    with pytest.raises(KeyboardInterrupt):
        client.make_requests([chat_request(i) for i in range(4)], max_workers=1, sanitize=False)
    gate.set()

    assert wait_until(lambda: api_call.finished == 1)
    time.sleep(0.2)
    assert len(started) == 1 and api_call.started == 1


def slow_token_counter(monkeypatch, gate):
    """Make LiteLLM's token counter wait for `gate`; returns the list of the counts started."""
    started = []

    def token_counter(**kwargs):
        started.append(1)
        gate.wait()
        return 1

    monkeypatch.setattr(litellm, "token_counter", token_counter)
    return started


def test_a_request_sanitized_past_the_timeout_takes_no_rate_limit_slot(monkeypatch, short_minute):
    gate = threading.Event()
    release_later(gate)
    counts = slow_token_counter(monkeypatch, gate)
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=2, max_tokens_per_minute=None, max_delay_seconds=0)

    assert client.make_requests([chat_request(i) for i in range(2)], timeout=0.2) == [None, None]
    assert wait_until(lambda: len(counts) == 2)
    gate.set()
    time.sleep(0.2)  # the two requests finish sanitizing, past the timeout

    # Both slots of the window are still free
    results = client.make_requests([chat_request(i) for i in range(2)], sanitize=False)
    assert all(r is not None for r in results)
    assert api_call.started == 2


def test_a_request_sanitized_past_the_timeout_is_not_counted_again_for_the_tpm_limit(monkeypatch):
    gate = threading.Event()
    release_later(gate)
    counts = slow_token_counter(monkeypatch, gate)
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=None, max_tokens_per_minute=1000)

    assert client.make_requests([chat_request()], timeout=0.2) == [None]
    assert wait_until(lambda: len(counts) == 1)  # the count of sanitization, held up past the timeout
    gate.set()

    assert not wait_until(lambda: len(counts) > 1, timeout=0.3)
    assert api_call.started == 0


def test_a_request_whose_tokens_are_counted_past_the_timeout_is_not_sent_and_takes_no_slot(
        monkeypatch, short_minute):
    gate = threading.Event()
    release_later(gate)
    counts = slow_token_counter(monkeypatch, gate)  # counts 1 token per request
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=1, max_delay_seconds=0)

    assert client.make_requests([chat_request()], sanitize=False, timeout=0.2) == [None]
    assert wait_until(lambda: len(counts) == 1)
    gate.set()
    time.sleep(0.2)
    assert api_call.started == 0

    # The request slot and the token of the window are still free
    (result,) = client.make_requests([chat_request("next")], sanitize=False)
    assert result is not None


def test_a_request_cancelled_by_the_timeout_is_not_sent():
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(TimeoutError):
        client._rate_limited_request(request=chat_request(), sanitize=False, cancelled=cancelled)
    assert api_call.started == 0


def test_a_request_admitted_by_the_rate_limiter_after_an_interrupt_is_not_sent():
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=10, max_tokens_per_minute=None)
    cancelled = threading.Event()

    class AdmitsAfterAnInterrupt:
        def try_acquire(self, name, weight=1, blocking=True, timeout=-1):
            cancelled.set()  # the interrupt comes while the request waits for its slot
            return True

    client._rpm_limiter = AdmitsAfterAnInterrupt()
    with pytest.raises(TimeoutError):
        client._rate_limited_request(request=chat_request(), sanitize=False, cancelled=cancelled)
    assert api_call.started == 0


def test_timeout_applies_to_each_retry_round():
    """A round that times out is retried at once, without waiting for its calls in flight."""
    gate = threading.Event()
    release_later(gate)
    first_call = threading.Event()

    def api_call(**kwargs):
        if not first_call.is_set():
            first_call.set()
            gate.wait()
        return mock_completion("late" if gate.is_set() else "retried")

    client = client_with(api_call, **NO_LIMITS)
    start = time.monotonic()
    results = client.make_requests_with_retries([chat_request()], max_retries=1, sanitize=False, timeout=0.3)
    elapsed = time.monotonic() - start
    gate.set()

    assert elapsed < 1.2
    assert results[0].choices[0].message.content == "retried"
    assert wait_until(lambda: client.tracker.num_api_calls == 2)  # the abandoned call is still booked


def test_make_requests_without_timeout_waits_for_every_request():
    api_call = RecordingAPICall()
    client = client_with(api_call, **NO_LIMITS)

    results = client.make_requests([chat_request(i) for i in range(20)], max_workers=4, sanitize=False)

    assert [r.choices[0].message.content for r in results] == [f"re: {i}" for i in range(20)]
    assert api_call.started == 20
    assert client.tracker.num_api_calls == 20


def test_count_messages_tokens_returns_the_approximation_at_the_timeout(caplog, monkeypatch):
    gate = threading.Event()
    release_later(gate)
    slow_token_counter(monkeypatch, gate)
    client = APIClient()

    start = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="llm_api_client"):
        count = client.count_messages_tokens(
            [{"role": "user", "content": "abcdef"}], model="gpt-4o-mini", timeout=0.2)
    elapsed = time.monotonic() - start
    gate.set()

    assert count == len("abcdef") // 3
    assert elapsed < 1.0
    assert [m.startswith("Token counting timed out after 0.2 seconds") for m in logged(caplog, logging.ERROR)] == [True]
    assert logged(caplog, logging.WARNING) == []


def test_a_hung_token_counter_does_not_hold_up_the_interpreter_exit():
    script = textwrap.dedent("""
        import threading
        import litellm
        from llm_api_client import APIClient
        litellm.token_counter = lambda **kwargs: threading.Event().wait()
        print(APIClient().count_messages_tokens([{"role": "user", "content": "abcdef"}], model="m", timeout=0.1))
    """)
    package_dir = os.path.dirname(os.path.dirname(llm_api_client.__file__))
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True",
           "PYTHONPATH": os.pathsep.join(filter(None, [package_dir, os.environ.get("PYTHONPATH")]))}

    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"
