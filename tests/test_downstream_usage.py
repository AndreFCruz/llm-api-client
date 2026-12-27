"""The client used the way its known downstream users use it.

- Many threads that each call ``make_requests([one], sanitize=False)`` on one shared client.
- Overrides of the client's hooks: ``api_call`` wrapped by ``functools.partial``, ``count_messages_tokens``,
  ``_logger``, the history writer ``_APIClient__save_history`` and ``tracker._log_response``.
- ``make_requests_with_retries`` with sanitization, a timeout and an SDK client bound to ``api_call``.
"""
import functools
import json
import logging
import threading
import types

import litellm

from llm_api_client import APIClient

from mock_objects import MockResponse, Outcome, chat_request

SILENT = logging.getLogger("tests.silent")
SILENT.disabled = True


def run_in_threads(target, n_threads):
    errors = []

    def run(number):
        try:
            target(number)
        except BaseException as error:  # reported by the test
            errors.append(error)

    threads = [threading.Thread(target=run, args=(number,)) for number in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def overridden_client(calls: list, max_tpm=100_000) -> APIClient:
    """A client with the overrides textprefbench applies to it."""
    client = APIClient(max_requests_per_minute=10_000, max_tokens_per_minute=max_tpm, max_workers=1,
                       max_delay_seconds=5)
    tracker = client._tracker
    for name in ("success_callback", "_async_success_callback"):
        callbacks = getattr(litellm, name, None)
        if isinstance(callbacks, list):
            setattr(litellm, name, [found for found in callbacks if getattr(found, "__self__", None) is not tracker])
    tracker._log_response = lambda *args, **kwargs: None
    if hasattr(client, "_logger"):
        client._logger = SILENT
    client._APIClient__save_history = lambda **unused: None
    client.count_messages_tokens = lambda messages, **unused: sum(len(m["content"]) for m in messages) // 4

    def recording(call):
        def record(**kwargs):
            calls.append(kwargs)
            return Outcome(call(**kwargs), threading.get_ident())
        return record

    client.api_call = recording(functools.partial(client.api_call, api_key="sk-test", logger_fn=lambda details: None))
    return client


def test_overridden_client_shared_by_many_threads(own_success_callbacks):
    calls = []
    client = overridden_client(calls)
    outcomes = {}

    def work(number):
        for attempt in range(5):
            payload = chat_request(f"{number}-{attempt}", mock_response=f"reply {number}-{attempt}")
            (outcome,) = client.make_requests([payload], sanitize=False)
            client.history.clear()
            outcomes[number, attempt] = outcome

    run_in_threads(work, 16)

    assert len(calls) == 16 * 5
    for (number, attempt), outcome in outcomes.items():
        assert isinstance(outcome, Outcome)
        assert outcome.response.choices[0].message.content == f"reply {number}-{attempt}"
    assert set(calls[0]) == {"model", "messages", "mock_response"}  # the client adds nothing to the request
    assert client.history == []
    assert client.tracker.num_api_calls == 0 and client.tracker.total_cost == 0
    assert litellm.success_callback == []


def test_overridden_client_refuses_a_prompt_above_the_tpm_limit(own_success_callbacks):
    calls = []
    client = overridden_client(calls, max_tpm=10)
    assert client.make_requests([chat_request("x" * 100, mock_response="no")], sanitize=False) == [None]
    assert calls == []


def test_overridden_client_reports_a_failed_call_as_none(own_success_callbacks):
    calls = []
    client = overridden_client(calls)
    request = chat_request(mock_response=litellm.RateLimitError(message="slow", llm_provider="openai", model="m"))
    assert client.make_requests([request], sanitize=False) == [None]
    assert len(calls) == 1


def test_default_client_shared_by_many_threads(own_success_callbacks):
    client = APIClient(max_requests_per_minute=10_000, max_tokens_per_minute=2_000_000, max_workers=1)
    replies = {}

    def work(number):
        for attempt in range(8):
            text = f"{number}-{attempt}"
            (response,) = client.make_requests([chat_request(text, mock_response=f"re: {text}")], sanitize=False)
            replies[text] = response.choices[0].message.content

    run_in_threads(work, 16)

    assert replies == {text: f"re: {text}" for text in replies} and len(replies) == 16 * 8
    assert len(client.history) == 16 * 8
    assert sorted(entry["content"] for entry in client.history) == sorted(replies.values())
    assert client.tracker.num_api_calls == 16 * 8


def test_retries_with_sanitize_and_a_bound_sdk_client(monkeypatch, own_success_callbacks):
    received = []

    def fake_completion(**kwargs):
        received.append(kwargs)
        return MockResponse("Answer: [[B]]", model="gpt-6-luna")

    # LiteLLM functions are patched before the client exists: api_call is bound in __init__
    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **_: ["temperature", "seed"])
    monkeypatch.setattr(litellm, "get_model_info", lambda *_, **__: {"max_input_tokens": 100_000})
    monkeypatch.setattr(litellm, "token_counter", lambda **_: 10)
    client = APIClient(max_requests_per_minute=100, max_tokens_per_minute=100_000, max_workers=4,
                       max_delay_seconds=600)
    sdk_client = types.SimpleNamespace(lock=threading.Lock())  # an OpenAI client: cannot be deep-copied
    client.api_call = functools.partial(client.api_call, client=sdk_client)
    requests = [
        dict(model="openai/gpt-6-luna", temperature=1.0, seed=42, reasoning_effort="low",
             allowed_openai_params=["reasoning_effort"],
             messages=[{"role": "system", "content": "Pick A or B."}, {"role": "user", "content": f"Prompt {i}"}])
        for i in range(6)
    ]

    responses = client.make_requests_with_retries(requests=requests, max_retries=3, sanitize=True, timeout=300)

    assert [r.choices[0].message.content for r in responses] == ["Answer: [[B]]"] * 6
    assert len(received) == 6
    for call in received:
        assert call["client"] is sdk_client
        assert {k: call[k] for k in ("temperature", "seed", "reasoning_effort")} == dict(
            temperature=1.0, seed=42, reasoning_effort="low")
    history = json.loads(json.dumps(client.history, default=str))
    assert [entry["request"] for entry in client.history] == requests
    assert [entry["response"]["choices"][0]["message"]["content"] for entry in history] == ["Answer: [[B]]"] * 6
    assert client.tracker.num_api_calls == 6
    assert "Number of responses: 6" in client.tracker.get_stats_str()
    assert client.details["num_api_calls"] == 6 and client.details["max_workers"] == 4
