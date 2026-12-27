"""A helper class to run rate-limited API requests concurrently using threads."""

import os
import re
import json
import copy
import math
import time
import threading
from typing import Any
from collections.abc import Mapping, Sequence
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_futures
import logging

import litellm
from pyrate_limiter import Limiter, Rate, Duration

from .api_tracker import APIUsageTracker, _get, _is_finite_real, _response_to_dict
from ._params import MODEL_DEPENDENT_PARAMS


# OpenAI API Tier 4 has a rate limit of 10K RPM and 2M-10M TPM
OPENAI_API_REQUESTS_PER_MINUTE = 10_000
OPENAI_API_TOKENS_PER_MINUTE = 2_000_000

# Default max context window tokens fallback
MAX_CONTEXT_TOKENS_FALLBACK_ENV_VAR = "MAX_CONTEXT_TOKENS_FALLBACK"
try:
    DEFAULT_MAX_CONTEXT_TOKENS = int(os.getenv(MAX_CONTEXT_TOKENS_FALLBACK_ENV_VAR, "100000"))
except ValueError:
    logging.getLogger(__name__).warning(
        f"Environment variable {MAX_CONTEXT_TOKENS_FALLBACK_ENV_VAR} must be an integer. "
        "Falling back to 100,000 tokens.")
    DEFAULT_MAX_CONTEXT_TOKENS = 100_000
MAX_INPUT_TOKENS_OVERRIDE_ENV_VAR = "MAX_INPUT_TOKENS_OVERRIDE"

# OpenAI o-series models (o1, o3-mini, azure/o_series/<deployment>, ...), which do not accept `temperature`
O_SERIES_MODEL_PATTERN = re.compile(r"^(?:(?:openai/|azure/)?o\d|azure/o_series/)", re.IGNORECASE)

# Guards each client's `_logged_msgs`
_LOG_ONCE_LOCK = threading.Lock()

# The longest a rate-limit wait goes without checking for a timeout or an interrupt
_WAIT_SLICE_SECONDS = 1.0


class _NotSentError(TimeoutError):
    """A request that `make_requests` timed out (or was interrupted) before it was sent."""


class APIClient:
    """A generic API client to run rate-limited requests concurrently using threads.

    By default, uses the LiteLLM completion API.

    API requests and responses are logged, and kept in the client's history unless
    `keep_history=False`. An APIUsageTracker instance is automatically instantiated to
    track the cost and usage of the API calls made by this client.

    Examples
    --------
    >>> completion_api_client = APIClient(max_requests_per_minute=5)
    >>> requests = [
    >>>     dict(
    >>>         model="gpt-3.5-turbo",
    >>>         messages=[{"role": "user", "content": prompt}],
    >>>     ) for prompt in user_prompts
    >>> ]
    >>> results = completion_api_client.make_requests(requests)
    """

    def __init__(
        self,
        max_requests_per_minute: int = OPENAI_API_REQUESTS_PER_MINUTE,
        max_tokens_per_minute: int = OPENAI_API_TOKENS_PER_MINUTE,
        max_workers: int = None,
        max_delay_seconds: float = 5 * 60,
        keep_history: bool = True,
    ):
        """Initialize the API client.

        Parameters
        ----------
        max_requests_per_minute : int, optional
            Maximum API requests allowed per minute; None for no limit. Default is
            OPENAI_API_REQUESTS_PER_MINUTE (10,000).
        max_tokens_per_minute : int, optional
            Maximum prompt tokens allowed per minute; None for no limit. Default is
            OPENAI_API_TOKENS_PER_MINUTE (2,000,000). A request with more tokens fails
            without being sent.
        max_workers : int, optional
            Maximum number of worker threads. Default is max_requests_per_minute, or
            CPU count * 20 if there is no requests-per-minute limit.
        max_delay_seconds : float, optional
            Maximum time in seconds that a request waits for the rate limiters (RPM and
            TPM together) before it fails without being sent. Default is 5 minutes.
            If None, waits indefinitely.
        keep_history : bool, optional
            Whether to keep each request and its response in `history`. Default is True.

        Raises
        ------
        ValueError
            If a rate limit is not a positive integer or None, or if max_delay_seconds
            is not a finite non-negative number or None.
        """
        self.max_requests_per_minute = _validate_rate_limit("max_requests_per_minute", max_requests_per_minute)
        self.max_tokens_per_minute = _validate_rate_limit("max_tokens_per_minute", max_tokens_per_minute)
        self.api_call = litellm.completion

        self._max_workers = max_workers
        if self._max_workers is None and self.max_requests_per_minute is not None:
            self._max_workers = self.max_requests_per_minute
        if self._max_workers is None:
            self._max_workers = (os.cpu_count() or 1) * 20

        if max_delay_seconds is not None and not (_is_finite_real(max_delay_seconds) and max_delay_seconds >= 0):
            raise ValueError(
                f"max_delay_seconds must be a finite non-negative number or None; got {max_delay_seconds!r}")
        self._max_delay_seconds = max_delay_seconds

        # RPM limiter
        self._rpm_limiter = None
        if self.max_requests_per_minute is not None:
            self._rpm_limiter = Limiter(Rate(self.max_requests_per_minute, Duration.MINUTE))

        # TPM limiter
        self._tpm_limiter = None
        if self.max_tokens_per_minute is not None:
            self._tpm_limiter = Limiter(Rate(self.max_tokens_per_minute, Duration.MINUTE))

        # Logger
        self._logger = logging.getLogger(__name__)
        self._logged_msgs: set[tuple] = set()  # the keys of the messages logged once

        # Remove handlers from litellm logger so messages propagate to root logger
        litellm_logger = logging.getLogger("LiteLLM")
        litellm_logger.handlers.clear()

        # Usage tracker: the client books each of its calls on it
        self._tracker = APIUsageTracker()

        # History of requests and responses
        self._keep_history = keep_history
        self._history: list[dict] = []

    @property
    def details(self) -> dict[str, Any]:
        """Get the details of the API client."""
        return {
            "max_requests_per_minute": self.max_requests_per_minute,
            "max_tokens_per_minute": self.max_tokens_per_minute,
            "max_workers": self._max_workers,
            **self._tracker.details,
        }

    @property
    def tracker(self) -> APIUsageTracker:
        """
        The API usage tracker instance.

        Returns
        -------
        llm_api_client.api_tracker.APIUsageTracker
            The API usage tracker.
        """
        return self._tracker

    @property
    def history(self) -> list[dict]:
        """
        The history of requests and responses.

        Returns
        -------
        list[dict]
            One entry per request passed to `make_requests` (none if `keep_history=False`),
            with keys `request` (as given), `response` (a dict, or None if the request
            failed or was not sent), `content` (the first choice's text) and `created_at`.
        """
        return self._history

    def make_requests(
        self,
        requests: list[dict],
        *,
        max_workers: int = None,
        sanitize: bool = True,
        timeout: float = None,
    ) -> list[object]:
        """Make a series of rate-limited API requests concurrently using threads.

        Parameters
        ----------
        requests : list[dict]
            A list of dictionaries, each containing the parameters to pass to
            the API function call.
        max_workers : int, optional
            The maximum number of threads to use in the ThreadPoolExecutor.
            If not provided, defaults to the client's max_workers.
        sanitize : bool, optional
            Whether to sanitize the requests; i.e., drop the request parameters
            that the model does not support, and truncate the messages to fit its
            context window (see `sanitize_completion_request`). Default is True.
        timeout : float, optional
            Maximum number of seconds to wait for the requests (a wait budget: cancelling
            the rest, collecting the results and writing the history come after it). The
            responses of calls that returned by the timeout are returned. Requests not yet
            sent are never sent, and calls that had not returned finish in the background
            (their cost is tracked); both get None. If None (default), waits indefinitely.
            An interrupt (Ctrl-C) raises KeyboardInterrupt instead of returning a list.

        Returns
        -------
        responses : list[object]
            A list of response objects returned by the API function calls.
            If a request fails, the corresponding response will be None.
        """
        # Short-circuit: no requests
        if not requests:
            return []

        responses: list[Any] = [None] * len(requests)

        # Override max_workers if provided
        max_workers = min(max_workers or self._max_workers, len(requests))

        # Not a `with` block: its exit would wait for every request, and so ignore `timeout`
        executor = ThreadPoolExecutor(max_workers=max_workers)
        cancelled = threading.Event()
        deadline = None if timeout is None else time.monotonic() + timeout
        futures = []
        slots: list[list] = []  # each gets its call's response, and when it returned, as soon as the call returns
        done: set = set()  # the requests finished at the timeout (all of them, without a timeout)
        try:
            for request in requests:
                if deadline is not None and time.monotonic() >= deadline:
                    break  # submitting can take a while
                slots.append([])
                futures.append(executor.submit(
                    self._rate_limited_request, request=request, sanitize=sanitize, cancelled=cancelled,
                    deadline=deadline, slot=slots[-1]))
            done, _ = wait_for_futures(
                futures, timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
        finally:
            # After a timeout (or an interrupt), send nothing more and do not wait for the calls in flight; else
            # join the idle threads, so that a finished batch leaves none behind
            cancelled.set()
            executor.shutdown(wait=len(done) == len(requests), cancel_futures=True)

        # Collect the calls that returned by the timeout (even if still logging), and the other requests finished
        # then, before logging any failure, so that slow logging or cleanup does not change the result
        def finished_in_time(future, slot) -> bool:
            if slot:
                return deadline is None or slot[0][1] <= deadline
            return future in done and not isinstance(future.exception(), _NotSentError)

        finished = [idx for idx, (future, slot) in enumerate(zip(futures, slots)) if finished_in_time(future, slot)]
        for idx in finished:
            responses[idx] = self._response_or_none(futures[idx], slots[idx])

        if len(finished) < len(requests):  # only at a timeout
            self._logger.error(
                "Timeout reached after %s seconds: %d/%d requests did not complete. Requests not yet sent are "
                "cancelled; calls in flight finish in the background, and their responses are dropped.",
                timeout, len(requests) - len(finished), len(requests))

        self.__save_history(requests=requests, responses=responses)
        return responses

    def _response_or_none(self, future, slot: list) -> object:
        """The response of a finished request (in `slot` once its API call returns), or None (logged) if the request
        failed or its API call returned None."""
        try:
            response = slot[0][0] if slot else future.result()
        except Exception as e:
            self._logger.error(
                "Request failed with %s (status_code=%s; llm_provider=%s): %s",
                type(e).__name__, getattr(e, "status_code", None), getattr(e, "llm_provider", None),
                getattr(e, "message", None) or e)
            return None
        if response is None:
            self._logger.error("Request failed: the API call returned None")
        return response

    def make_requests_with_retries(
        self,
        requests: list[dict],
        *,
        max_workers: int = None,
        max_retries: int = 2,
        sanitize: bool = True,
        timeout: float = None,
        current_retry: int = 0,
    ) -> list[object]:
        """Make a series of rate-limited API requests with automatic retries for failed requests.

        Failed requests are sent again at once (no backoff), up to max_retries times.

        Parameters
        ----------
        requests : list[dict]
            A list of dictionaries, each containing the parameters to pass to the API function call.
        max_workers : int, optional
            Maximum number of worker threads to use.
        max_retries : int, optional
            Maximum number of retry attempts for failed requests.
        sanitize : bool, optional
            Whether to sanitize the requests (see `make_requests`).
        timeout : float, optional
            Timeout of each round (the first attempt, then each retry), as in
            `make_requests`. A call still in flight at the timeout is retried, and may
            be paid for twice.
        current_retry : int, optional
            Retry number of the first round of requests (0, the default: not a retry).

        Returns
        -------
        list[object]
            A list of response objects returned by the API function calls.
        """
        if current_retry > max_retries:
            self._logger.error(
                "Exceeded max_retries (%s) for %d requests; returning None responses", max_retries, len(requests))
            return [None] * len(requests)

        responses: list[Any] = [None] * len(requests)
        pending = list(range(len(requests)))
        for retry in range(current_retry, max_retries + 1):
            round_responses = self.make_requests(
                requests=[requests[idx] for idx in pending],
                max_workers=max_workers,
                sanitize=sanitize,
                timeout=timeout,
            )
            for idx, response in zip(pending, round_responses):
                responses[idx] = response
            pending = [idx for idx, response in zip(pending, round_responses) if response is None]
            if not pending:
                break
            if retry < max_retries:
                self._logger.warning(
                    "%d/%d requests failed; retrying them (retry %d/%d); request indices: %s",
                    len(pending), len(requests), retry + 1, max_retries, _format_indices(pending))
            else:
                self._logger.error(
                    "Exceeded max_retries (%d): %d/%d requests failed after %d %s; returning None for them; "
                    "request indices: %s",
                    max_retries, len(pending), len(requests), max_retries, "retry" if max_retries == 1 else "retries",
                    _format_indices(pending))

        return responses

    def sanitize_completion_request(self, request: dict) -> dict:
        """Sanitize a request: `remove_unsupported_params`, then `truncate_to_max_context_tokens`.

        Parameters
        ----------
        request : dict
            The request, with `model` and `messages`; it is not changed.

        Returns
        -------
        sanitized_request : dict
            A dictionary containing parsed and filtered request parameters.

        Raises
        ------
        ValueError
            If the messages cannot be truncated to fit the model's context window.
        """
        sanitized_request = self.remove_unsupported_params(request)
        sanitized_request["messages"] = self.truncate_to_max_context_tokens(
            messages=sanitized_request["messages"],
            model=sanitized_request["model"],
        )
        return sanitized_request

    def remove_unsupported_params(self, request: dict) -> dict:
        """Drop the request params that the model and provider do not support.

        Drops the params in `_params.MODEL_DEPENDENT_PARAMS` that LiteLLM does not list
        for the model and provider (found from the request's `model`, `custom_llm_provider`,
        `api_base` or `base_url`, and `deployment_id` only, without expanding model aliases),
        and `temperature` for OpenAI o-series models, unless the request lists them in
        `allowed_openai_params`. All other params are kept. If LiteLLM does not know the
        model's params, nothing is dropped.

        Parameters
        ----------
        request : dict
            The request, with `model` and `messages`. It is not changed: its dicts, lists
            and tuples are copied, and each message is copied shallowly.

        Returns
        -------
        compatible_request : dict
            A dictionary containing the provided request with all unsupported
            parameters removed.
        """
        request = _copy_request(request)
        model = request.pop("model")
        messages = request.pop("messages")

        if isinstance(request.get("allowed_openai_params"), str):  # one name or a JSON list, as LiteLLM takes it
            request["allowed_openai_params"] = _param_names(request["allowed_openai_params"])
        resolved_model, provider = _resolve_model(model, request)
        litellm_params = litellm.get_supported_openai_params(
            model=resolved_model, custom_llm_provider=provider, request_type="chat_completion")
        if litellm_params is None:
            self._log_once(
                ("no-params", model), logging.WARNING,
                "LiteLLM does not know the parameters supported by model='%s'; its requests are sent with all "
                "their parameters.", model)
            return {"model": model, "messages": messages, **request}

        supported_params = set(litellm_params)
        if O_SERIES_MODEL_PATTERN.match(f"{provider}/{resolved_model}") or (
                provider in (None, "openai", "azure") and O_SERIES_MODEL_PATTERN.match(model)):
            supported_params.discard("temperature")
        supported_params.update(request.get("allowed_openai_params") or [])

        unsupported_params = sorted(k for k in request if k in MODEL_DEPENDENT_PARAMS and k not in supported_params)
        if unsupported_params:
            self._log_once(
                ("unsupported-params", model, *unsupported_params), logging.ERROR,
                "Unsupported parameters for model='%s' in API request, dropped: %s.", model, unsupported_params)

        kept_params = {k: v for k, v in request.items() if k not in unsupported_params}
        return {"model": model, "messages": messages, **kept_params}

    def truncate_to_max_context_tokens(
        self,
        messages: list[dict],
        model: str,
    ) -> list[dict]:
        """Truncate a prompt to the maximum context tokens for a model.

        Text is cut from the end of the newest non-system message with text (for list
        content, its last text part); system messages are cut only when no other message
        has text left. A message whose text runs out is removed, unless it has non-text
        parts, which are kept, or tool calls (`tool_calls` or `function_call`), which are
        kept with content None. Messages without text are never cut or removed, but a tool
        reply can be, which leaves its tool call unanswered. Messages may be dicts or
        LiteLLM `Message` objects. Logs one WARNING if the messages are truncated.

        Parameters
        ----------
        messages : list[dict]
            The request messages to truncate.
        model : str
            The name of the model to use.

        Returns
        -------
        list[dict]
            The request messages, truncated so that the total token count is
            less than or equal to the maximum context tokens for the model.

        Raises
        ------
        ValueError
            If the messages cannot be made to fit (e.g., a context smaller than the
            per-message overhead, or tokens that are not in the message text).
        """
        messages = _copy_messages(messages, {})
        max_tokens = self.get_max_context_tokens(model)

        def total_chars(msgs: list[dict]) -> int:
            return sum(_text_len(m) for m in msgs)

        initial_tok_len = request_tok_len = self.count_messages_tokens(messages, model=model)
        if request_tok_len <= max_tokens:
            return messages
        request_char_len = total_chars(messages)
        had_non_system = any(m.get("role") != "system" for m in messages)

        while request_tok_len > max_tokens and request_char_len > 0:
            chars_per_token = max(1.0, request_char_len / max(request_tok_len, 1))
            tokens_to_drop = max(1, request_tok_len - max_tokens)
            approx_chars_to_drop = int(tokens_to_drop * chars_per_token)

            max_step = max(1, int(request_char_len * 0.15))
            num_chars_to_drop = min(approx_chars_to_drop, max_step)

            self._drop_chars_from_messages(messages, num_chars_to_drop)

            request_tok_len = self.count_messages_tokens(messages, model=model)
            request_char_len = total_chars(messages)

        if request_tok_len > max_tokens or not messages:
            raise ValueError(
                f"Cannot truncate the messages for model='{model}' to fit its {max_tokens}-token context "
                f"(the request has {initial_tok_len} tokens).")
        removed_all = had_non_system and all(m.get("role") == "system" for m in messages)
        self._logger.warning(
            "Truncated the messages for model='%s' from %d to %d tokens to fit its %d-token context%s.",
            model, initial_tok_len, request_tok_len, max_tokens,
            "; every non-system message was removed" if removed_all else "")
        return messages

    def _select_trim_index(self, messages: list[dict]) -> int:
        """Index of the last message with text, preferring non-system messages; -1 if none has text."""
        last_system = -1
        for idx in reversed(range(len(messages))):
            if _text_len(messages[idx]) > 0:
                if _get(messages[idx], "role") != "system":
                    return idx
                last_system = max(last_system, idx)
        return last_system

    def _drop_chars_from_messages(self, messages: list[dict], num_chars_to_drop: int) -> None:
        """Drop characters of text from the tail of messages, skipping system messages when possible."""
        remaining = num_chars_to_drop
        while remaining > 0:
            idx = self._select_trim_index(messages)
            if idx < 0:
                return
            message = messages[idx]
            content = message["content"]
            if isinstance(content, str):
                message["content"] = content[:-remaining] if len(content) > remaining else ""
                remaining = max(0, remaining - len(content))
            else:
                message["content"], remaining = _drop_chars_from_parts(content, remaining)
            if not message["content"]:
                # Out of text: a message with tool calls is kept without content, others are removed
                if _get(message, "tool_calls") or _get(message, "function_call"):
                    message["content"] = None
                else:
                    messages.pop(idx)

    def get_max_context_tokens(self, model: str) -> int:
        """Get the maximum context tokens for a model."""
        # Allow env override to take precedence over LiteLLM-reported value
        override_value_str = os.getenv(MAX_INPUT_TOKENS_OVERRIDE_ENV_VAR)
        if override_value_str:
            try:
                return int(override_value_str)
            except ValueError:
                self._logger.warning(
                    "Environment variable %s must be an integer. Ignoring override.", MAX_INPUT_TOKENS_OVERRIDE_ENV_VAR)
        try:
            model_info = litellm.get_model_info(model)
            max_tokens = model_info.get("max_input_tokens")
            if max_tokens is None:
                raise ValueError("max_input_tokens not provided by litellm")
            return max_tokens
        except Exception as e:
            self._log_once(
                ("fallback-context", model), logging.WARNING,
                "Could not get max context tokens from litellm for model='%s': %s. Using fallback default of %d "
                "tokens.", model, e, DEFAULT_MAX_CONTEXT_TOKENS)
            return DEFAULT_MAX_CONTEXT_TOKENS

    def count_messages_tokens(
        self,
        messages: list[dict],
        *,
        model: str,
        timeout: float = 10,
    ) -> int:
        """Count tokens in text using the model's tokenizer.

        LiteLLM's token counter runs on a daemon thread. If it fails or takes longer than
        `timeout`, the count is approximated as the number of text characters / 3 (a counter
        that timed out goes on running in the background).

        Parameters
        ----------
        messages : list[dict]
            The messages to count tokens for.
        model : str
            The model to count tokens for.
        timeout : float, optional
            The timeout for the token counting operation in seconds.

        Returns
        -------
        int
            The number of tokens in the messages.
        """
        msgs_char_len = sum(_text_len(msg) for msg in messages)

        self._logger.debug("Counting tokens for model=%s and messages of char length=%d", model, msgs_char_len)

        result = {}

        def count():
            try:
                result["tokens"] = litellm.token_counter(model=model, messages=messages)
            except Exception as e:
                result["error"] = e

        # A daemon thread, so that a counter that hangs (e.g., a tokenizer download) does not hold up exit
        counter = threading.Thread(target=count, name="llm-api-client-token-counter", daemon=True)
        counter.start()
        counter.join(timeout)
        if "tokens" in result:
            return result["tokens"]
        if "error" in result:
            self._logger.warning("Could not count tokens using litellm: %s. Using a rough approximation.",
                                 result["error"])
        else:
            self._logger.error("Token counting timed out after %s seconds. Using a rough approximation.", timeout)
        return msgs_char_len // 3

    def _rate_limited_request(
        self,
        request: dict,
        sanitize: bool = True,
        cancelled: threading.Event = None,
        deadline: float = None,
        slot: list = None,
    ) -> object:
        """Submit an API call with the given parameters, honoring rate limits.

        Will block the calling thread until the request can be made without violating
        the rate limits!

        Parameters
        ----------
        request : dict
            The request parameters to pass to the API function call.
        sanitize : bool, optional
            Whether to sanitize the request (see `make_requests`). Default is True.
        cancelled : threading.Event, optional
            Set by `make_requests` at its timeout or interrupt: the request is then not
            sent (raises `_NotSentError`).
        deadline : float, optional
            The `make_requests` timeout, as `time.monotonic()`: a request not sent by then
            is not sent (raises `_NotSentError`).
        slot : list, optional
            Gets the response, with the `time.monotonic()` at which the API call returned, as soon
            as the call returns, before it is booked and logged.

        Returns
        -------
        response : object
            The response object returned by the API function call.
        """
        # Checked before each step that can take a while, so that a timed-out request is never sent
        _check_not_timed_out(cancelled, deadline)
        if sanitize:
            request = self.sanitize_completion_request(request)
            _check_not_timed_out(cancelled, deadline)  # counts no tokens and takes no rate-limit slot
        else:
            request = _copy_request(request)
        self._acquire_rate_limited_resources(request=request, cancelled=cancelled, deadline=deadline)

        # Log the API request at DEBUG level
        thread_id = threading.get_ident()
        self._logger.debug(
            "API Request [Thread %s] - Model: %s; Parameters: %s", thread_id, request.get("model"), request)
        _check_not_timed_out(cancelled, deadline)  # last, as a slow log handler can outlast the batch

        # Failures are logged by make_requests
        start_time = datetime.now()
        response = self.api_call(**request)
        end_time, returned_at = datetime.now(), time.monotonic()

        # Returned through `slot` at once, then booked, then logged: slow booking or logging cannot make an
        # on-time call late, and a slow or failing log handler cannot lose the booking
        if slot is not None:
            slot.append((response, returned_at))
        if response is not None:
            self._tracker.track_cost_callback({}, response, start_time, end_time)
        self._logger.debug("API Response [Thread %s] - %s", thread_id, response)

        return response

    def _acquire_rate_limited_resources(
        self, *, request: dict, cancelled: threading.Event = None, deadline: float = None,
    ) -> None:
        """Wait for the rate limit to be available and acquire necessary resources.

        This function blocks the current thread until rate limits allow the request
        to proceed. It accounts for both request count and token count, and waits at
        most max_delay_seconds for both together.

        Parameters
        ----------
        request : dict
            The API request parameters containing model and messages.
        cancelled, deadline : optional
            As in `_rate_limited_request`.

        Raises
        ------
        ValueError
            If the request has more tokens than max_tokens_per_minute, and so can never
            be sent.
        TimeoutError
            If `cancelled` is set or `deadline` passes before the request is admitted.
        RuntimeError
            If the rate limits do not admit the request within max_delay_seconds (and
            before `deadline`).
        """
        if self._rpm_limiter is None and self._tpm_limiter is None:
            return

        # Tokens are counted only for a TPM limit; a request above it fails before taking an RPM slot
        token_count = 0
        if self._tpm_limiter is not None:
            token_count = self.count_messages_tokens(request.get("messages", []), model=request.get("model"))
            if token_count > self.max_tokens_per_minute:
                raise ValueError(
                    f"The request has {token_count} tokens, more than max_tokens_per_minute="
                    f"{self.max_tokens_per_minute}: it can never be sent.")

        # One deadline for both limiters: the earlier of max_delay_seconds from now and the make_requests deadline
        ends = [t for t in (deadline, None if self._max_delay_seconds is None
                            else time.monotonic() + self._max_delay_seconds) if t is not None]
        end = min(ends) if ends else None
        thread_id = threading.get_ident()
        self._logger.debug("Thread %s waiting for rate limit: request=1, tokens=%d", thread_id, token_count)

        # RPM first, then TPM; with no time left, each limiter is tried once without waiting
        for limiter, name, weight in ((self._rpm_limiter, "api_calls", 1), (self._tpm_limiter, "tokens", token_count)):
            if limiter is None or weight == 0:
                continue
            # In slices of at most a second, so that an interrupt stops the wait
            while True:
                _check_not_timed_out(cancelled, deadline)
                remaining = math.inf if end is None else max(0.0, end - time.monotonic())
                if limiter.try_acquire(name, weight, timeout=min(remaining, _WAIT_SLICE_SECONDS)):
                    break
                if remaining <= _WAIT_SLICE_SECONDS:
                    # Logged at ERROR by make_requests (as a timeout if the make_requests deadline came first)
                    _check_not_timed_out(cancelled, deadline)
                    raise RuntimeError("Rate limit acquisition failed: max_delay_seconds exceeded")
        self._logger.debug("Thread %s acquired rate limit resources: request=1, tokens=%d", thread_id, token_count)

    def _log_once(self, key: tuple, level: int, msg: str, *args) -> None:
        """Log a message the first time this client logs one with this key (its event, model, ...)."""
        with _LOG_ONCE_LOCK:
            if key in self._logged_msgs:
                return
            self._logged_msgs.add(key)
        self._logger.log(level, msg, *args)

    def __save_history(self, *, requests: list[dict], responses: list[object]) -> None:
        """Save API requests and responses to the client's history.

        Never raises: a response of an unexpected shape is kept as far as it can be read.

        Parameters
        ----------
        requests : list[dict]
            The list of API request parameters.
        responses : list[object]
            The list of API responses corresponding to the requests.
        """
        if not self._keep_history:
            return

        self._history.extend([
            {
                "request": request,
                "response": None if response is None else _response_to_dict(response),
                "content": _response_content(response),
                "created_at": _response_created_at(response),
            }
            for request, response in zip(requests, responses)
        ])


def _validate_rate_limit(name: str, value) -> int | None:
    """A rate limit as a positive int, or None; raises ValueError for anything else."""
    if value is None:
        return None
    if not _is_finite_real(value) or value < 1 or value != int(value):
        raise ValueError(f"{name} must be a positive integer or None; got {value!r}")
    return int(value)


def _resolve_model(model: str, request: dict) -> tuple[str, str | None]:
    """The model and provider of a request, as `litellm.get_llm_provider` finds them from its model,
    custom_llm_provider, deployment_id, and base_url or api_base only (e.g., "openai/gpt-4o" is "gpt-4o" on provider
    "openai"); the provider is None if LiteLLM does not know it."""
    provider = request.get("custom_llm_provider")
    if request.get("deployment_id") is not None:  # an Azure deployment, as in `litellm.completion`
        model, provider = request["deployment_id"], "azure"
    base_url = request.get("base_url")
    try:
        model, provider, _, _ = litellm.get_llm_provider(
            model, custom_llm_provider=provider, api_base=request.get("api_base") if base_url is None else base_url)
    except Exception:  # an unknown provider: LiteLLM may still know the params of the name as given
        pass
    return model, provider


def _param_names(names: str) -> list:
    """A string `allowed_openai_params` as a list: its names if it is a JSON list of names, else the string itself."""
    try:
        decoded = json.loads(names)
    except (ValueError, RecursionError):
        decoded = None
    return decoded if isinstance(decoded, list) and all(isinstance(n, str) for n in decoded) else [names]


def _copy_request(request: dict) -> dict:
    """A copy of a request, with copies of the dicts, lists and tuples in it (which LiteLLM may write into) and a
    shallow copy of each message; other values (clients, callables, ...) are shared."""
    memo: dict = {}
    return {k: (_copy_messages if k == "messages" else _copy_payload)(v, memo) for k, v in request.items()}


def _copy_messages(messages, memo: dict):
    """A list copy of `messages` (a list, tuple, deque, ...), with a copy of each message, so that each position
    holds its own message: one given twice, or a LiteLLM `Message` (whose `tool_calls` LiteLLM rewrites in place).

    Raises TypeError for anything else (e.g., a generator, which could not be sent again on a retry)."""
    if isinstance(messages, (str, bytes, bytearray, Mapping)) or not isinstance(messages, Sequence):
        raise TypeError(f"messages must be a sequence of messages; got {type(messages).__name__}")
    messages = list(messages)  # keeps each message alive while `memo` holds its id
    return [copy.copy(_copy_payload(m, memo)) for m in messages]


def _copy_payload(value, memo: dict):
    """A copy of the dicts, lists and tuples in `value`, at every depth; other values are shared. `memo` is as in
    `copy.deepcopy`: a container seen twice, or inside itself, is copied once."""
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, (dict, list)):
        copied: Any = _shallow_copy(value)
        memo[id(value)] = copied
        if isinstance(value, dict):
            for k, v in value.items():  # not `update`, which some subclasses merge (e.g., a Counter adds)
                copied[k] = _copy_payload(v, memo)
        else:
            copied[:] = [_copy_payload(v, memo) for v in value]
        return copied
    if type(value) is tuple:  # a copy made while copying its items (in a cycle through them) is the one kept
        return memo.setdefault(id(value), tuple(_copy_payload(v, memo) for v in value))
    return value


def _shallow_copy(value: dict | list) -> dict | list:
    """A shallow copy of `value` that keeps its type (e.g., an OrderedDict), or an empty plain dict or list if
    `value` is a plain one or its copy fails."""
    if type(value) not in (dict, list):
        try:
            copied = copy.copy(value)
            if copied is not value and type(copied) is type(value):
                return copied
        except Exception:
            pass
    return {} if isinstance(value, dict) else []


def _check_not_timed_out(cancelled: threading.Event | None, deadline: float | None) -> None:
    """Raise TimeoutError if `make_requests` timed out: `cancelled` is set, or `deadline` has passed."""
    if (cancelled is not None and cancelled.is_set()) or (deadline is not None and time.monotonic() >= deadline):
        raise _NotSentError("make_requests timed out before the request was sent")


def _format_indices(indices: list[int], max_shown: int = 20) -> str:
    """The first `max_shown` indices of a list, for a log line."""
    shown = str(indices[:max_shown])
    return shown if len(indices) <= max_shown else f"{shown[:-1]}, ...]"


def _is_text_part(part) -> bool:
    return isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)


def _text_len(message) -> int:
    """Number of text characters in a message: its string content, or the text parts of its list content."""
    content = _get(message, "content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(part["text"]) for part in content if _is_text_part(part))
    return 0


def _drop_chars_from_parts(parts: list, num_chars_to_drop: int) -> tuple[list, int]:
    """Drop characters from the text parts of a list content, last part first.

    Returns a new list, in which text parts that run out are removed and other parts are
    kept, and the number of characters still to drop.
    """
    parts = list(parts)  # a new list: the original may be shared with another message
    for part_idx in reversed([idx for idx, part in enumerate(parts) if _is_text_part(part)]):
        if num_chars_to_drop == 0:
            break
        text = parts[part_idx]["text"]
        if len(text) > num_chars_to_drop:
            parts[part_idx] = {**parts[part_idx], "text": text[:-num_chars_to_drop]}
            return parts, 0
        num_chars_to_drop -= len(text)
        parts.pop(part_idx)
    return parts, num_chars_to_drop


def _response_content(response):
    """The text of a response's first choice, or None; never raises."""
    try:
        choices = _get(response, "choices")
        if not choices:
            return None
        return _get(_get(choices[0], "message"), "content")
    except Exception:
        return None


def _response_created_at(response) -> str | None:
    """A response's `created` Unix time as a date and time string, or None; never raises."""
    try:
        return datetime.fromtimestamp(_get(response, "created")).strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        return None
