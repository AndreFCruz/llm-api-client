"""
Additional tests for APIUsageTracker.

These tests exercise cost tracking, response time statistics, and integration
points with LiteLLM callbacks.
"""
import ast
import copy
import gc
import logging
import pickle
import threading
import time
from collections import UserDict
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import litellm
import pytest

from llm_api_client import APIClient
from llm_api_client.api_tracker import APIUsageTracker

from mock_objects import mock_completion, release_later, wait_until


class _TrackerMockResponse:
    """Minimal response object compatible with APIUsageTracker._log_response.

    Provides a `.usage` dict and supports `dict(response)` by implementing
    iteration over key-value pairs.
    """

    def __init__(self, *, prompt_tokens=10, completion_tokens=20, created=None):
        self.usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        self.created = int((created or datetime.now()).timestamp())
        self.model = "test-model"
        self.choices = []

    def __iter__(self):
        # Yield a few representative fields so dict(self) works
        yield from (
            ("model", self.model),
            ("created", self.created),
            ("usage", self.usage),
        )


def test_initial_details_no_responses():
    """details should be sane with no responses logged."""
    tracker = APIUsageTracker()
    d = tracker.details
    assert d["total_cost"] == 0
    assert d["total_prompt_tokens"] == 0
    assert d["total_completion_tokens"] == 0
    assert d["num_api_calls"] == 0
    assert d["mean_response_time"] is None
    assert d["response_times"] == {}


def test_track_cost_callback_accumulates_and_logs(monkeypatch):
    """track_cost_callback should accumulate costs and response metadata."""
    tracker = APIUsageTracker()

    # Create two mock responses and timestamps one second apart
    resp1 = _TrackerMockResponse(prompt_tokens=5, completion_tokens=7)
    resp2 = _TrackerMockResponse(prompt_tokens=11, completion_tokens=13)

    start1 = datetime.now()
    end1 = start1 + timedelta(seconds=0.4)
    start2 = end1 + timedelta(seconds=0.2)
    end2 = start2 + timedelta(seconds=1.0)

    tracker.track_cost_callback(
        {"response_cost": 0.123}, resp1, start1, end1
    )
    tracker.track_cost_callback(
        {"response_cost": 0.877}, resp2, start2, end2
    )

    # Totals
    assert pytest.approx(tracker.total_cost, rel=1e-6) == 1.0
    assert tracker.total_prompt_tokens == 5 + 11
    assert tracker.total_completion_tokens == 7 + 13
    assert tracker.num_api_calls == 2

    # Response time stats
    assert tracker.mean_response_time is not None
    assert tracker.response_time_at_percentile(50) is not None

    details = tracker.details
    assert "50percentile" in details["response_times"] or "75percentile" in details["response_times"]


def test_get_stats_str_contains_key_metrics():
    tracker = APIUsageTracker()
    now = datetime.now()
    tracker.track_cost_callback({"response_cost": 0.5}, _TrackerMockResponse(), now, now + timedelta(seconds=0.2))
    s = tracker.get_stats_str()
    assert "Total cost of API calls: $" in s
    assert "Total prompt tokens:" in s
    assert "Total completion tokens:" in s
    assert "Number of responses:" in s


def _now_and_later(seconds=0.5):
    start = datetime.now()
    return start, start + timedelta(seconds=seconds)


class _UnconvertibleCost(float):
    def __float__(self):
        raise TypeError("no float")


@pytest.mark.parametrize("cost_kwargs, booked, warns", [
    ({"response_cost": None}, 0.0, False),  # a model without a price is not a problem to warn about
    ({}, 0.0, False),
    ({"response_cost": Decimal("0.035")}, 0.035, False),
    ({"response_cost": Fraction(1, 4)}, 0.25, False),
    ({"response_cost": "0.5"}, 0.0, True),
    ({"response_cost": object()}, 0.0, True),
    ({"response_cost": float("nan")}, 0.0, True),
    ({"response_cost": True}, 0.0, True),
    ({"response_cost": _UnconvertibleCost(0.5)}, 0.0, True),
], ids=["None", "missing", "Decimal", "Fraction", "str", "object", "nan", "bool", "raises"])
def test_a_cost_is_booked_as_a_float_and_one_that_is_not_a_number_as_zero(caplog, cost_kwargs, booked, warns):
    tracker = APIUsageTracker()
    with caplog.at_level(logging.WARNING, logger="llm_api_client"):
        tracker.track_cost_callback(cost_kwargs, _TrackerMockResponse(prompt_tokens=3), *_now_and_later())
    assert type(tracker.total_cost) is float and tracker.total_cost == booked
    assert [r.levelno for r in caplog.records] == [logging.WARNING] * warns
    assert ("counted as 0" in caplog.text) == warns
    assert "Total cost of API calls: $" in tracker.get_stats_str()

    tracker.track_cost_callback({"response_cost": 0.5}, _TrackerMockResponse(prompt_tokens=4), *_now_and_later())
    assert (tracker.num_api_calls, tracker.total_prompt_tokens) == (2, 7)
    assert tracker.total_cost == pytest.approx(booked + 0.5)


def test_usage_is_read_by_attribute_or_by_key():
    from openai.types.chat import ChatCompletion

    response = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    })
    tracker = APIUsageTracker()
    tracker.track_cost_callback({"response_cost": 0.5}, response, *_now_and_later())
    tracker.track_cost_callback({"response_cost": 0.5}, _TrackerMockResponse(), *_now_and_later())
    tracker.track_cost_callback({"response_cost": 0.5}, response.model_dump(), *_now_and_later())

    assert tracker.num_api_calls == 3
    assert tracker.total_prompt_tokens == 3 + 10 + 3
    assert tracker.total_completion_tokens == 4 + 20 + 4
    assert tracker.total_cost == pytest.approx(1.5)


@pytest.mark.parametrize("make_mapping", [UserDict, MappingProxyType], ids=["UserDict", "MappingProxyType"])
def test_usage_is_read_from_any_mapping(make_mapping):
    tracker = APIUsageTracker()
    response = make_mapping({"usage": make_mapping({"prompt_tokens": 5, "completion_tokens": 2})})
    tracker.track_cost_callback({"response_cost": 0.5}, response, *_now_and_later())
    assert (tracker.total_prompt_tokens, tracker.total_completion_tokens) == (5, 2)


class _BrokenCount:
    def __int__(self):
        raise RuntimeError("no count")


@pytest.mark.parametrize("count", ["unavailable", float("nan"), _BrokenCount(), -3, True],
                         ids=["str", "nan", "raises", "negative", "bool"])
def test_an_invalid_token_count_counts_as_zero_and_the_rest_of_the_call_is_kept(count):
    tracker = APIUsageTracker()
    response = {"usage": {"prompt_tokens": count, "completion_tokens": 8, "total_tokens": count}}
    tracker.track_cost_callback({"response_cost": 0.01}, response, *_now_and_later())
    assert (tracker.num_api_calls, tracker.total_cost) == (1, 0.01)
    assert (tracker.total_prompt_tokens, tracker.total_completion_tokens) == (0, 8)
    assert tracker._responses[0]["total_tokens"] == 8


class _DictWithHiddenParams(dict):
    """JSON fields as keys, and LiteLLM's private fields as attributes."""
    _hidden_params = {"response_cost": 0.025}


def test_a_mapping_response_falls_back_to_its_attributes_for_missing_keys_only():
    tracker = APIUsageTracker()
    tracker.track_cost_callback({}, _DictWithHiddenParams(usage={"prompt_tokens": 5}), *_now_and_later())
    tracker.track_cost_callback({}, _DictWithHiddenParams(_hidden_params={"response_cost": None}), *_now_and_later())
    assert (tracker.num_api_calls, tracker.total_cost, tracker.total_prompt_tokens) == (2, 0.025, 5)


def test_a_response_that_cannot_be_recorded_books_no_cost():
    tracker = APIUsageTracker()
    tracker.track_cost_callback({"response_cost": 1.0}, _TrackerMockResponse(), "not a datetime", None)
    assert tracker.num_api_calls == 0
    assert tracker.total_cost == 0


def test_records_keep_numbers_only():
    tracker = APIUsageTracker()
    start, end = _now_and_later()
    tracker.track_cost_callback({"response_cost": 0.1}, _TrackerMockResponse(), start, end)
    (record,) = tracker._responses
    assert record == {
        "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
        "start_time": start.isoformat(), "end_time": end.isoformat(), "elapsed_time": pytest.approx(0.5),
    }


class _YieldingTotal(float):
    """A total cost that lets other threads run while a cost is added to it, which widens any race in the booking."""

    def __add__(self, other):
        time.sleep(0)
        return _YieldingTotal(float(self) + other)


def test_concurrent_bookings_are_all_counted():
    tracker = APIUsageTracker()
    tracker._total_cost = _YieldingTotal(0)
    start, end = _now_and_later()

    def book():
        for _ in range(200):
            tracker.track_cost_callback({"response_cost": 1}, _TrackerMockResponse(), start, end)

    threads = [threading.Thread(target=book) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert tracker.total_cost == 8 * 200
    assert tracker.num_api_calls == 8 * 200


def test_a_reader_never_sees_a_call_without_its_cost():
    tracker = APIUsageTracker()
    recorded, gate = threading.Event(), threading.Event()
    release_later(gate)
    log_response = tracker._log_response

    def slow_log_response(*args, **kwargs):
        log_response(*args, **kwargs)
        recorded.set()
        gate.wait()  # the call is recorded, but its cost is not booked yet

    tracker._log_response = slow_log_response
    booking = threading.Thread(
        target=tracker.track_cost_callback, args=({"response_cost": 1.0}, _TrackerMockResponse(), *_now_and_later()))
    booking.start()
    assert recorded.wait(2)

    seen = []
    reader = threading.Thread(target=lambda: seen.append(tracker.details))
    reader.start()
    time.sleep(0.1)
    gate.set()
    reader.join()
    booking.join()

    (details,) = seen
    assert (details["num_api_calls"], details["total_cost"]) == (1, 1.0)


class _BooksACallMidRead(APIUsageTracker):
    """A tracker that, right after `total_cost` is read, has another thread book a call and waits for it a while."""

    booking = None

    @property
    def total_cost(self):
        cost = super().total_cost
        if self.booking is None:
            self.booking = threading.Thread(target=self.track_cost_callback, args=(
                {"response_cost": 1.0}, _TrackerMockResponse(), *_now_and_later()))
            self.booking.start()
            self.booking.join(timeout=0.3)
        return cost


def _calls_and_cost_of_details(tracker):
    details = tracker.details
    return details["num_api_calls"], details["total_cost"]


def _calls_and_cost_of_stats_str(tracker):
    stats = tracker.get_stats_str()
    calls = int(stats.split("Number of responses: ")[1].split()[0])
    cost = float(stats.split("Total cost of API calls: $")[1].split()[0])
    return calls, cost


@pytest.mark.parametrize("read", [_calls_and_cost_of_details, _calls_and_cost_of_stats_str])
def test_a_read_of_all_the_stats_is_one_snapshot(read):
    tracker = _BooksACallMidRead()

    calls_and_cost = read(tracker)
    tracker.booking.join()

    assert calls_and_cost == (0, 0)  # the booking waited for the read to end
    assert read(tracker) == (1, 1.0)


def test_tracker_logs_on_its_module_logger_at_debug_only(caplog):
    tracker = APIUsageTracker()
    with caplog.at_level(logging.DEBUG):
        tracker.track_cost_callback({"response_cost": 0.1}, _TrackerMockResponse(), *_now_and_later())
    assert caplog.records
    assert {r.name for r in caplog.records} == {"llm_api_client.api_tracker"}
    assert {r.levelno for r in caplog.records} == {logging.DEBUG}


def test_the_debug_log_has_each_response_in_full(caplog):
    tracker = APIUsageTracker()
    response = litellm.ModelResponse(  # not from a call, whose success callbacks would run in a later test
        id="resp-1", model="gpt-4o-mini", usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}])
    with caplog.at_level(logging.DEBUG, logger="llm_api_client.api_tracker"):
        tracker.track_cost_callback({"response_cost": 0.1}, response, *_now_and_later())

    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("API response: ")]
    logged = ast.literal_eval(line[len("API response: "):])  # as a history rebuilt from a log reads it
    assert logged["response"]["id"] == "resp-1"
    assert logged["response"]["choices"][0]["message"]["content"] == "pong"
    assert logged["prompt_tokens"] == 3
    assert "response" not in tracker._responses[0]


class _DeadlockDetectingLock:
    """A reentrant lock whose acquisition fails after 2 seconds (a deadlock), so that a test cannot hang."""

    def __init__(self):
        self._lock = threading.RLock()
        self.timed_out = False

    def __enter__(self):
        if not self._lock.acquire(timeout=2):
            self.timed_out = True
            raise RuntimeError("deadlock")
        return self

    def __exit__(self, *exc_info):
        self._lock.release()


def test_a_booking_does_not_deadlock_with_a_log_record_that_formats_the_tracker():
    tracker = APIUsageTracker()
    tracker._lock = _DeadlockDetectingLock()
    stats_in_handler = threading.Event()

    class Handler(logging.Handler):
        def emit(self, record):  # called with the handler's lock held
            if tracker in (record.args or ()):
                stats_in_handler.set()
                time.sleep(0.2)  # a booking starts meanwhile, and logs at DEBUG
            self.format(record)  # formats the tracker, which takes its lock

    logger = logging.getLogger("llm_api_client.api_tracker")
    handler, level = Handler(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        stats = threading.Thread(target=logger.info, args=("stats: %s", tracker), daemon=True)
        booking_args = ({"response_cost": 1.0}, _TrackerMockResponse(), *_now_and_later())
        booking = threading.Thread(target=tracker.track_cost_callback, args=booking_args, daemon=True)
        stats.start()
        assert stats_in_handler.wait(2)
        booking.start()
        stats.join(5)
        booking.join(5)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert not tracker._lock.timed_out
    assert tracker.num_api_calls == 1


def test_set_up_litellm_cost_tracking_appends_once(monkeypatch):
    def user_callback(kwargs, response, start_time, end_time):
        pass

    monkeypatch.setattr(litellm, "success_callback", [user_callback])
    tracker = APIUsageTracker()
    tracker.set_up_litellm_cost_tracking()
    tracker.set_up_litellm_cost_tracking()

    assert litellm.success_callback == [user_callback, tracker.track_cost_callback]


def _user_callback(kwargs, response, start_time, end_time):
    pass


@pytest.mark.parametrize("callbacks, kept", [(None, []), ((), []), ((_user_callback,), [_user_callback])],
                         ids=["none", "empty_tuple", "tuple"])
def test_set_up_litellm_cost_tracking_makes_the_callbacks_a_list(monkeypatch, callbacks, kept):
    monkeypatch.setattr(litellm, "success_callback", callbacks)
    tracker = APIUsageTracker()
    tracker.set_up_litellm_cost_tracking()
    tracker.set_up_litellm_cost_tracking()

    assert litellm.success_callback == [*kept, tracker.track_cost_callback]


def test_set_up_litellm_cost_tracking_makes_a_missing_callback_list(monkeypatch):
    monkeypatch.delattr(litellm, "success_callback")
    tracker = APIUsageTracker()
    tracker.set_up_litellm_cost_tracking()

    assert litellm.success_callback == [tracker.track_cost_callback]


class _CountsHiddenParamsReads(_TrackerMockResponse):
    reads = 0

    @property
    def _hidden_params(self):
        type(self).reads += 1
        return {"response_cost": 2.0}


@pytest.mark.parametrize("cost_kwargs, cost, reads", [({"response_cost": 0.5}, 0.5, 0), ({}, 2.0, 1)])
def test_the_responses_cost_is_read_only_without_an_explicit_cost(cost_kwargs, cost, reads):
    _CountsHiddenParamsReads.reads = 0
    tracker = APIUsageTracker()
    tracker.track_cost_callback(cost_kwargs, _CountsHiddenParamsReads(), *_now_and_later())
    assert (tracker.total_cost, _CountsHiddenParamsReads.reads) == (cost, reads)


def test_standalone_tracker_counts_litellm_calls(own_success_callbacks):
    tracker = APIUsageTracker()
    booked_ids, log_response = [], tracker._log_response

    def log_and_note_id(*, response, **kwargs):
        booked_ids.append(getattr(response, "id", None))
        return log_response(response=response, **kwargs)

    tracker._log_response = log_and_note_id
    tracker.set_up_litellm_cost_tracking()
    response = mock_completion("counted")

    # LiteLLM runs its callbacks later, so a call of an earlier test may be booked here too: find this one by its id
    assert wait_until(lambda: response.id in booked_ids)
    assert booked_ids.count(response.id) == 1
    assert tracker.total_cost > 0


def test_collecting_a_tracker_computes_no_stats(monkeypatch):
    # Computing them imports lazily (numpy.ma), which can break an import running on the same thread
    calls = []
    monkeypatch.setattr(APIUsageTracker, "get_stats_str", lambda self: calls.append(self))
    APIUsageTracker()
    gc.collect()
    assert calls == []


@pytest.mark.parametrize("copy_function", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy],
                         ids=["pickle", "deepcopy"])
def test_a_tracker_and_a_client_can_be_pickled_and_deep_copied(copy_function):
    client = APIClient(max_requests_per_minute=10, max_tokens_per_minute=1000)
    start = datetime.now()
    client.tracker.track_cost_callback({"response_cost": 0.5}, _TrackerMockResponse(), start, start)

    for original, tracker in [(client.tracker, copy_function(client.tracker)),
                              (client.tracker, copy_function(client).tracker)]:
        assert tracker.details == original.details
        tracker.track_cost_callback({"response_cost": 0.25}, _TrackerMockResponse(), start, start)
        assert (tracker.num_api_calls, tracker.total_cost) == (2, 0.75)
        assert (original.num_api_calls, original.total_cost) == (1, 0.5)


def test_a_shallow_copy_of_a_tracker_books_its_own_calls():
    tracker = APIUsageTracker()
    tracker_copy = copy.copy(tracker)
    start = datetime.now()
    tracker_copy.track_cost_callback({"response_cost": 0.5}, _TrackerMockResponse(), start, start)
    assert (tracker.num_api_calls, tracker_copy.num_api_calls) == (0, 1)


class _UsageThatReadsTheTracker:
    """A response whose usage, when read, reads the tracker that books it (as a custom response's getter can)."""

    def __init__(self, tracker):
        self.tracker, self.seen = tracker, []

    @property
    def usage(self):
        self.seen.append(self.tracker.details["num_api_calls"])
        return {"prompt_tokens": 3}


@pytest.mark.parametrize("make_tracker", [APIUsageTracker, lambda: copy.deepcopy(APIUsageTracker())],
                         ids=["new", "copy"])
def test_a_usage_getter_that_reads_the_tracker_does_not_deadlock_the_booking(make_tracker):
    tracker = make_tracker()
    response = _UsageThatReadsTheTracker(tracker)
    booking = threading.Thread(target=tracker.track_cost_callback, args=({"response_cost": 0.5}, response,
                                                                         *_now_and_later()), daemon=True)
    booking.start()
    booking.join(2)

    assert not booking.is_alive()
    assert (tracker.num_api_calls, tracker.total_cost, tracker.total_prompt_tokens) == (1, 0.5, 3)
    assert response.seen and response.seen[0] == 0
