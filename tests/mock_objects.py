"""Mock objects for testing.

This module contains mock implementations and other test utilities that can be
shared across multiple test files.
"""
import threading
import time
from typing import NamedTuple
from unittest.mock import MagicMock

import litellm

from llm_api_client import APIClient

NO_LIMITS = dict(max_requests_per_minute=None, max_tokens_per_minute=None)


class MockResponse:
    """Mock response object that mimics LiteLLM API responses.

    Parameters
    ----------
    content : str
        Content to return in the response
    model : str
        Model name used for the response
    """
    def __init__(self, content="Test response", model="gpt-3.5-turbo"):
        self.choices = [
            MagicMock(
                message=MagicMock(
                    content=content,
                    role="assistant"
                )
            )
        ]
        self.model = model
        self.created = int(time.time())
        self.usage = {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30
        }

    def model_dump(self):
        """
        Returns
        -------
        dict
            Dictionary representation of the response
        """
        return {
            "choices": [{"message": {"content": self.choices[0].message.content, "role": "assistant"}}],
            "model": self.model,
            "created": self.created,
            "usage": self.usage
        }

    def __getitem__(self, key):
        """Make the object subscriptable for accessing attributes with brackets.

        Parameters
        ----------
        key : str
            The key to access

        Returns
        -------
        Any
            The value at the specified key
        """
        return getattr(self, key)


def mock_completion(content="pong", model="gpt-4o-mini"):
    """A real LiteLLM ModelResponse, made offline with `mock_response`.

    Parameters
    ----------
    content : str
        Content of the response.
    model : str
        Model name; LiteLLM prices the response if it knows the model.

    Returns
    -------
    litellm.ModelResponse
        The response, with usage and ``_hidden_params['response_cost']``.
    """
    return litellm.completion(model=model, messages=[{"role": "user", "content": "ping"}], mock_response=content)


def chat_request(text="Hello", model="gpt-4o-mini", **params):
    """A chat-completion request with one user message."""
    return {"model": model, "messages": [{"role": "user", "content": str(text)}], **params}


def wait_until(predicate, timeout=2.0):
    """Poll `predicate` until it is true or `timeout` seconds pass; return its last value."""
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def release_later(event, after=1.5):
    """Set `event` after `after` seconds, so that a test of a fixed bug cannot hang on the old code."""
    timer = threading.Timer(after, event.set)
    timer.daemon = True
    timer.start()
    return timer


class RecordingAPICall:
    """A fake `api_call` that records the kwargs of each call.

    Parameters
    ----------
    respond : callable, optional
        Called with the request kwargs to make the response. Default: a real
        ModelResponse (see `mock_completion`) that echoes the last message.
    gate : threading.Event, optional
        If given, each call waits for it before responding.
    """

    def __init__(self, respond=None, gate=None):
        self.calls = []
        self.finished = 0
        self.gate = gate
        self.respond = respond or (lambda **kwargs: mock_completion(f"re: {kwargs['messages'][-1]['content']}"))
        self._lock = threading.Lock()

    def __call__(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
        try:
            if self.gate is not None:
                self.gate.wait()
            return self.respond(**kwargs)
        finally:
            with self._lock:
                self.finished += 1

    @property
    def started(self):
        """Number of calls made so far."""
        return len(self.calls)


def client_with(api_call=None, **kwargs) -> APIClient:
    """An `APIClient(**kwargs)` that sends its calls to `api_call` (default: a new `RecordingAPICall`)."""
    client = APIClient(**kwargs)
    client.api_call = RecordingAPICall() if api_call is None else api_call
    return client


class Outcome(NamedTuple):
    """The response type of a custom `api_call` (as in textprefbench): no model_dump, choices or created."""
    response: object
    thread: int


def logged(caplog, level):
    """The messages logged by the package at `level`."""
    return [r.getMessage() for r in caplog.records if r.name.startswith("llm_api_client") and r.levelno == level]
