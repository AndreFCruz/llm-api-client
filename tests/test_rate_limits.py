"""Rate limits: oversized requests, the acquisition deadline, and the validation of the limits."""
import logging
import os
import sys
import threading
import time

import numpy as np
import pytest

import llm_api_client.api_client as api_client_module
from llm_api_client import APIClient

from mock_objects import RecordingAPICall, chat_request, client_with, logged


class FakeClock:
    """Stands in for `time` in the client module, so that the waits below take no time."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(api_client_module, "time", clock)
    return clock


class FakeLimiter:
    """Stands in for a pyrate-limiter Limiter on the fake clock: admits a request `wait` seconds after its first try,
    if a try's timeout reaches that time, and else fails at the timeout."""

    def __init__(self, clock, wait=0.0):
        self.clock, self.wait, self.admit_at = clock, wait, None
        self.timeouts, self.acquired = [], []

    def try_acquire(self, name, weight=1, blocking=True, timeout=-1):
        assert blocking
        self.timeouts.append(timeout)
        if self.admit_at is None:
            self.admit_at = self.clock.now + self.wait
        if timeout != -1 and self.clock.now + timeout < self.admit_at:
            self.clock.now += timeout
            return False
        self.clock.now = max(self.clock.now, self.admit_at)
        self.acquired.append(weight)
        return True


def test_request_above_the_tpm_limit_fails_fast_with_a_clear_error_without_taking_an_rpm_slot(caplog):
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=100, max_delay_seconds=0.5)
    client.count_messages_tokens = lambda messages, **kwargs: 1000 if messages[0]["content"] == "big" else 10

    start = time.monotonic()
    with caplog.at_level(logging.ERROR, logger="llm_api_client"):
        assert client.make_requests([chat_request("big")], sanitize=False) == [None]
    # The one RPM slot is still free, so the next request is sent at once
    assert client.make_requests([chat_request("small")], sanitize=False)[0] is not None

    assert time.monotonic() - start < 0.4
    assert [call["messages"][0]["content"] for call in api_call.calls] == ["small"]
    (message,) = logged(caplog, logging.ERROR)
    assert "ValueError" in message and "max_tokens_per_minute" in message


def test_max_delay_seconds_is_one_deadline_across_both_limiters(clock):
    client = APIClient(max_requests_per_minute=10, max_tokens_per_minute=1000, max_delay_seconds=1.0)
    client._rpm_limiter = FakeLimiter(clock, wait=0.7)
    client._tpm_limiter = FakeLimiter(clock, wait=1.0)
    client.count_messages_tokens = lambda messages, **kwargs: 10

    with pytest.raises(RuntimeError, match="max_delay_seconds exceeded"):
        client._acquire_rate_limited_resources(request=chat_request())

    assert client._rpm_limiter.timeouts == [1.0] and client._rpm_limiter.acquired == [1]
    assert client._tpm_limiter.timeouts == [pytest.approx(0.3)] and client._tpm_limiter.acquired == []
    assert clock.now == pytest.approx(1.0)  # not 0.7 + 1.0


def test_an_earlier_make_requests_deadline_ends_the_wait_with_a_timeout_error(clock):
    client = APIClient(max_requests_per_minute=10, max_tokens_per_minute=1000, max_delay_seconds=10)
    client._rpm_limiter = FakeLimiter(clock, wait=0.2)
    client._tpm_limiter = FakeLimiter(clock, wait=1.0)
    client.count_messages_tokens = lambda messages, **kwargs: 10

    with pytest.raises(TimeoutError):
        client._acquire_rate_limited_resources(request=chat_request(), deadline=0.5)

    assert client._rpm_limiter.timeouts == [0.5]
    assert client._tpm_limiter.timeouts == [pytest.approx(0.3)] and client._tpm_limiter.acquired == []


def test_max_delay_seconds_none_waits_indefinitely_on_both_limiters(clock):
    client = APIClient(max_requests_per_minute=10, max_tokens_per_minute=1000, max_delay_seconds=None)
    client._rpm_limiter = FakeLimiter(clock, wait=100)
    client._tpm_limiter = FakeLimiter(clock, wait=100)
    client.count_messages_tokens = lambda messages, **kwargs: 10

    client._acquire_rate_limited_resources(request=chat_request())

    # In 1-second slices, each of which checks for a timeout or an interrupt
    assert client._rpm_limiter.timeouts == client._tpm_limiter.timeouts == [1.0] * 100
    assert client._rpm_limiter.acquired == [1] and client._tpm_limiter.acquired == [10]


@pytest.mark.parametrize("tpm_wait", [0, 1])
def test_after_max_delay_seconds_the_second_limiter_is_tried_once_without_waiting(clock, tpm_wait):
    class OverrunningLimiter(FakeLimiter):  # e.g., a slow bucket backend
        def try_acquire(self, *args, **kwargs):
            self.clock.now += 0.2
            return super().try_acquire(*args, **kwargs)

    client = APIClient(max_requests_per_minute=10, max_tokens_per_minute=1000, max_delay_seconds=0.1)
    client._rpm_limiter, client._tpm_limiter = OverrunningLimiter(clock), FakeLimiter(clock, wait=tpm_wait)
    client.count_messages_tokens = lambda messages, **kwargs: 10

    if tpm_wait:
        with pytest.raises(RuntimeError, match="max_delay_seconds exceeded"):
            client._acquire_rate_limited_resources(request=chat_request())
    else:
        client._acquire_rate_limited_resources(request=chat_request())
    assert client._tpm_limiter.timeouts == [0.0]
    assert clock.now == pytest.approx(0.2)


@pytest.mark.parametrize("kind", ["rpm", "tpm"])
@pytest.mark.parametrize("max_delay_seconds, timeout", [(0.1, None), (0, None), (2, 0.05)])
def test_a_request_held_up_by_a_busy_limiter_lock_stops_at_its_deadline_and_takes_no_slot(
        kind, max_delay_seconds, timeout):
    client = APIClient(max_requests_per_minute=1 if kind == "rpm" else None,
                       max_tokens_per_minute=1 if kind == "tpm" else None, max_delay_seconds=max_delay_seconds)
    client.count_messages_tokens = lambda messages, **kwargs: 1
    api_call = client.api_call = RecordingAPICall()
    limiter = client._rpm_limiter or client._tpm_limiter
    acquire, done = client._acquire_rate_limited_resources, threading.Event()

    def acquire_and_signal(**kwargs):
        try:
            return acquire(**kwargs)
        finally:
            done.set()

    client._acquire_rate_limited_resources = acquire_and_signal
    held, release = threading.Event(), threading.Event()

    def hold_the_limiters_lock():  # as another thread inside the limiter does
        with limiter.lock:
            held.set()
            release.wait(5)  # a safety net: the request stops waiting long before

    holder = threading.Thread(target=hold_the_limiters_lock)
    holder.start()
    try:
        assert held.wait(2)
        start = time.monotonic()
        assert client.make_requests([chat_request()], sanitize=False, timeout=timeout) == [None]
        assert done.wait(2) and time.monotonic() - start < 2  # the wait ended while the lock was still held
    finally:
        release.set()
        holder.join()

    assert api_call.started == 0
    assert limiter.try_acquire("api_calls" if kind == "rpm" else "tokens", 1, blocking=False)  # the slot is free


def test_a_zero_max_delay_tries_once_without_waiting():
    client = APIClient(max_requests_per_minute=1, max_tokens_per_minute=None, max_delay_seconds=0)
    api_call = client.api_call = RecordingAPICall()

    start = time.monotonic()
    results = client.make_requests([chat_request(i) for i in range(2)], max_workers=1, sanitize=False)

    assert time.monotonic() - start < 0.5  # the second request does not wait for the minute's one slot
    assert [r is not None for r in results] == [True, False]
    assert api_call.started == 1


def test_contending_threads_are_all_admitted_within_a_positive_max_delay():
    """With threads switching often, a limiter's lock is often busy in another thread: that is not a full limiter."""
    client = APIClient(max_requests_per_minute=10**6, max_tokens_per_minute=10**9, max_delay_seconds=5)
    client.count_messages_tokens = lambda messages, **kwargs: 10
    api_call = client.api_call = RecordingAPICall()

    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        responses = client.make_requests([chat_request() for _ in range(200)], max_workers=32, sanitize=False)
    finally:
        sys.setswitchinterval(switch_interval)

    assert None not in responses and api_call.started == 200


def test_max_delay_seconds_is_shared_by_two_real_limiters(short_minute):
    """The RPM slot frees after 0.45 s and the TPM token after 1 s: within 0.75 s for each, but not for both."""
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=1, max_tokens_per_minute=1, max_delay_seconds=0.75)
    client.count_messages_tokens = lambda messages, **kwargs: 1
    assert client._rpm_limiter.try_acquire("api_calls", 1)
    time.sleep(0.55)
    assert client._tpm_limiter.try_acquire("tokens", 1)

    start = time.monotonic()
    assert client.make_requests([chat_request()], sanitize=False) == [None]

    assert time.monotonic() - start == pytest.approx(0.75, abs=0.15)
    assert api_call.started == 0


@pytest.mark.parametrize("max_tokens_per_minute, num_counts", [(None, 0), (1000, 1)])
def test_tokens_are_counted_once_and_only_with_a_tpm_limit(max_tokens_per_minute, num_counts):
    counts = []
    client = client_with(max_requests_per_minute=100, max_tokens_per_minute=max_tokens_per_minute)
    client.count_messages_tokens = lambda messages, **kwargs: counts.append(messages) or 1

    assert client.make_requests([chat_request()], sanitize=False)[0] is not None
    assert len(counts) == num_counts


@pytest.mark.parametrize("kwargs", [
    dict(max_requests_per_minute=0),
    dict(max_requests_per_minute=-5),
    dict(max_requests_per_minute=1.5),
    dict(max_requests_per_minute="100"),
    dict(max_requests_per_minute=True),
    dict(max_tokens_per_minute=0),
    dict(max_tokens_per_minute=float("inf")),
    dict(max_delay_seconds=-1),
    dict(max_delay_seconds=float("nan")),
    dict(max_delay_seconds=float("inf")),
    dict(max_delay_seconds="5"),
], ids=repr)
def test_invalid_limits_raise_at_construction(kwargs):
    with pytest.raises(ValueError):
        APIClient(**kwargs)


def test_valid_limits_are_accepted():
    client = APIClient(max_requests_per_minute=np.int64(60), max_tokens_per_minute=2e6, max_delay_seconds=0)
    assert client.max_requests_per_minute == 60
    assert client.max_tokens_per_minute == 2_000_000
    assert isinstance(client.max_tokens_per_minute, int)

    client = APIClient(max_requests_per_minute=None, max_tokens_per_minute=None, max_delay_seconds=None)
    assert client.max_requests_per_minute is None and client.max_tokens_per_minute is None


def test_default_max_workers_is_the_rpm_limit():
    assert APIClient(max_requests_per_minute=7).details["max_workers"] == 7
    assert APIClient(max_requests_per_minute=7, max_workers=3).details["max_workers"] == 3


def test_default_max_workers_without_an_rpm_limit_survives_an_unknown_cpu_count(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert APIClient(max_requests_per_minute=None).details["max_workers"] == 20
