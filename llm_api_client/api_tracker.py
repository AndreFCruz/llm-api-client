"""API usage tracker.
"""
import decimal
import logging
import math
import numbers
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class APIUsageTracker:
    """Class to track the cost of API calls.

    An APIClient books each successful call on its own tracker, including calls that finish
    after a `make_requests` timeout. It is thread-safe: `details` and `get_stats_str()` each
    read one snapshot (separate property reads may fall between two bookings).
    """

    def __init__(self):
        """Initialize the API usage tracker."""
        self._total_cost = 0
        self._responses = []
        self._lock = threading.RLock()  # reentrant: a booking reads the response, which may read this tracker

    def _log_response(self, response, start_time, end_time):
        """Record the usage and timing of a response (not the response itself).

        Returns the record, which `track_cost_callback` logs at DEBUG.
        """
        prompt_tokens = _usage_field(response, "prompt_tokens")
        completion_tokens = _usage_field(response, "completion_tokens")
        total_tokens = _usage_field(response, "total_tokens") or prompt_tokens + completion_tokens

        response_dict = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,

            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "elapsed_time": float((end_time - start_time).total_seconds()),
        }

        self._responses.append(response_dict)
        return response_dict

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the API usage tracker."""
        with self._lock:
            return {
                "total_cost": self.total_cost,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "num_api_calls": self.num_api_calls,
                "mean_response_time": self.mean_response_time,
                "response_times": {
                    f"{p}percentile": f"{resp_time:.3f}"
                    for p in [50, 75, 90, 95, 99, 99.9]
                    if (resp_time := self.response_time_at_percentile(p)) is not None
                },
            }

    @property
    def total_cost(self) -> float:
        """Total cost of the API calls in USD (0 for calls to models without a price)."""
        return self._total_cost

    @property
    def total_prompt_tokens(self) -> int:
        """Total number of prompt tokens used across all API calls."""
        return sum(int(r.get('prompt_tokens', 0) or 0) for r in self._responses)

    @property
    def total_completion_tokens(self) -> int:
        """Total number of completion tokens used across all API calls."""
        return sum(int(r.get('completion_tokens', 0) or 0) for r in self._responses)

    @property
    def num_api_calls(self) -> int:
        """Number of API calls; or, more specifically, number of API responses."""
        return len(self._responses)

    @property
    def mean_response_time(self) -> float | None:
        """Mean response time of API calls in seconds."""
        return (
            float(np.mean([float(r.get('elapsed_time', 0) or 0) for r in self._responses]))
            if self._responses else None
        )

    def response_time_at_percentile(self, percentile: float) -> float | None:
        """Response time at a given percentile in seconds."""
        if not self._responses:
            return None

        return float(np.percentile(
            [r['elapsed_time'] for r in self._responses],
            percentile,
        ))

    def track_cost_callback(
        self,
        kwargs,
        completion_response,
        start_time,
        end_time,
    ):
        """Book an API call: its cost, tokens and response time. Never raises (logs at ERROR).

        It has the signature of a LiteLLM success callback (see `set_up_litellm_cost_tracking`).

        The cost in USD is `kwargs['response_cost']`, or else the response's
        `_hidden_params['response_cost']`; the token counts are read from its `usage`, by key
        or attribute. A cost or token count that is missing or not a finite number counts as
        0 (a cost with a warning, unless it is None), and so does a negative token count.
        """
        try:
            response_cost = _cost_usd(kwargs["response_cost"] if "response_cost" in kwargs else
                                      _get(_get(completion_response, "_hidden_params"), "response_cost"))

            # One lock for the record and the cost, so that readers see both; a failed record books no cost
            with self._lock:
                record = self._log_response(
                    response=completion_response,
                    start_time=start_time,
                    end_time=end_time,
                )
                self._total_cost += response_cost
                total_cost = self._total_cost
        except Exception as e:
            logger.error("Failed to track cost of API calls: %s", e)
            return

        # Logged without the lock: a handler that formats this tracker would deadlock with a booking under it
        try:
            if logger.isEnabledFor(logging.DEBUG):
                if isinstance(record, dict):  # the response in full, so that a log can stand in for a history
                    logger.debug("API response: %s", {**record, "response": _response_to_dict(completion_response)})
                logger.debug("API call cost: %s; Total cost: %s", response_cost, total_cost)
        except Exception as e:
            logger.error("Failed to log the cost of an API call: %s", e)

    def set_up_litellm_cost_tracking(self):
        """Count every LiteLLM call of the process on this tracker.

        Appends `track_cost_callback` to `litellm.success_callback`, once. LiteLLM runs
        its success callbacks on a background thread, so the tracker can lag behind the
        calls. Do not use it on the tracker of an APIClient, which books its own calls:
        they would be counted twice.
        """
        import litellm
        callbacks = getattr(litellm, "success_callback", None)
        if not isinstance(callbacks, list):  # missing, None or a tuple: a list, with the tuple's callbacks
            callbacks = litellm.success_callback = list(callbacks) if isinstance(callbacks, tuple) else []
        if self.track_cost_callback not in callbacks:
            callbacks.append(self.track_cost_callback)

    def get_stats_str(self) -> str:
        """Get a string representation of the API usage tracker."""
        with self._lock:
            response_times_str = ""
            if self._responses:
                response_times_str = (
                    f"Mean response time: {self.mean_response_time:.2f} seconds\n"
                    f"Response time at 99th percentile: {self.response_time_at_percentile(99):.3f} seconds\n"
                )

            return (
                f"Total cost of API calls: ${self.total_cost:.2f}\n"
                f"Total prompt tokens: {self.total_prompt_tokens}\n"
                f"Total completion tokens: {self.total_completion_tokens}\n"
                f"Number of responses: {len(self._responses)}\n"
                f"{response_times_str}"
            )

    def __getstate__(self):
        """The state to pickle or copy (a copy gets its own records and lock)."""
        with self._lock:
            return {**self.__dict__, "_responses": list(self._responses), "_lock": None}

    def __setstate__(self, state):
        self.__dict__.update(state, _lock=threading.RLock())

    def __str__(self):
        """String representation of the API usage tracker."""
        return self.get_stats_str()


def _response_to_dict(response) -> dict:
    """A response as a dict, for the history and the DEBUG log; never raises.

    A `model_dump()` that gives something other than a dict is kept as `{"value": ...}`, and
    any other response that cannot be read as a dict as `{"repr": repr(response)}`.
    """
    try:
        if isinstance(response, Mapping):
            return dict(response)
        model_dump = getattr(response, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump(warnings=False)
            except TypeError:  # a model_dump() that takes no arguments
                dumped = model_dump()
            return dumped if isinstance(dumped, dict) else {"value": dumped}
        return dict(vars(response))
    except Exception:
        try:
            return {"repr": repr(response)}
        except Exception:
            return {"repr": "<unrepresentable response>"}


def _cost_usd(cost) -> float:
    """A call's cost in USD, as a float; 0 for None (LiteLLM's cost of a model without a price) or a non-number."""
    if cost is None:
        return 0.0
    try:
        if _is_finite_real(cost) or isinstance(cost, decimal.Decimal) and math.isfinite(cost):
            return float(cost)
    except Exception:  # e.g., a signalling-NaN Decimal, a huge Fraction, or a conversion that raises
        pass
    logger.warning("An API call's cost is not a number (%r); counted as 0.", cost)
    return 0.0


def _is_finite_real(value) -> bool:
    """Whether `value` is a finite real number (a bool is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


_MISSING = object()


def _get(obj, key):
    """A key of a mapping, or else an attribute (e.g., of a LiteLLM `Message`, or a mapping's private field); None
    if missing.

    Never raises: a lookup that fails (e.g., a dict subclass whose attributes are its keys) gives None.
    """
    try:
        value = obj.get(key, _MISSING) if isinstance(obj, Mapping) else _MISSING
        return getattr(obj, key, None) if value is _MISSING else value
    except Exception:
        return None


def _usage_field(response, name: str) -> int:
    """A token count from a response's usage, by key or attribute; 0 if missing, negative or not a number."""
    try:
        count = _get(_get(response, "usage"), name)
        return 0 if isinstance(count, bool) else max(0, int(count or 0))
    except Exception:  # e.g., a string, a NaN, or an object whose __int__ or __bool__ raises
        return 0
