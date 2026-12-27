"""Sanitization: which parameters are dropped, how requests are copied, and how messages are truncated."""
import copy
import logging
import threading
import types
from collections import Counter, OrderedDict, UserList, defaultdict, deque, namedtuple
from collections.abc import Sequence
from unittest.mock import patch

import pytest
from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message

from llm_api_client import APIClient

from mock_objects import RecordingAPICall, chat_request, client_with, logged, mock_completion

LOGGER = "llm_api_client.api_client"

# Connection, transport, LiteLLM control and stream parameters: never dropped
CONTROL_PARAMS = dict(
    api_key="sk-test",
    api_base="http://127.0.0.1:9",
    base_url="http://127.0.0.1:9",
    api_version="2024-06-01",
    timeout=5,
    num_retries=0,
    max_retries=0,
    mock_response="pong",
    metadata={"run": 1},
    extra_headers={"x-test": "1"},
    stream=False,
    custom_llm_provider="openai",
)

TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}


def tool_chat(assistant_message):
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", **assistant_message, "tool_calls": [TOOL_CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
    ]


def approx_token_counter(messages, **kwargs):
    """A deterministic token counter: 4 characters per token, 3 tokens per message, 85 per image."""
    tokens = 0
    for message in messages:
        content = message.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for part in parts:
            tokens += len(part["text"]) // 4 if part["type"] == "text" else 85
        tokens += 3
    return tokens


def client_with_context(monkeypatch, max_input_tokens, token_counter=approx_token_counter) -> APIClient:
    monkeypatch.setenv("MAX_INPUT_TOKENS_OVERRIDE", str(max_input_tokens))
    client = APIClient()
    if token_counter is not None:
        client.count_messages_tokens = token_counter
    return client


# Parameters

def test_connection_and_litellm_params_are_never_dropped():
    request = chat_request(model="openai/o3-mini", temperature=0.2, top_p=0.9, reasoning_effort="low",
                           **CONTROL_PARAMS)

    sanitized = APIClient().remove_unsupported_params(request)

    assert {k: sanitized[k] for k in CONTROL_PARAMS} == CONTROL_PARAMS
    assert sanitized["reasoning_effort"] == "low"  # not a known parameter: passed through
    assert "temperature" not in sanitized and "top_p" not in sanitized  # not supported by o3-mini


def test_model_params_supported_by_the_model_are_kept():
    request = chat_request(temperature=0.2, top_p=0.9, seed=1, max_tokens=10, n=1, stop=["\n"])
    assert APIClient().remove_unsupported_params(request) == request


@pytest.mark.parametrize("allowed", [["top_p"], "top_p", '["top_p"]'])
def test_allowed_openai_params_are_never_dropped(allowed):
    request = chat_request(model="openai/o3-mini", top_p=0.9, allowed_openai_params=allowed)
    sanitized = APIClient().remove_unsupported_params(request)
    assert sanitized["top_p"] == 0.9
    assert sanitized["allowed_openai_params"] == ["top_p"]  # a string is sent as a list, which every LiteLLM takes


@pytest.mark.parametrize("allowed, as_list", [
    ('["max\\u005fcompletion_tokens"]', ["max_completion_tokens"]),  # JSON with an escaped character
    ('[ "max_completion_tokens" , "top_p" ]', ["max_completion_tokens", "top_p"]),
    ("not-max_completion_tokens", ["not-max_completion_tokens"]),  # one name, kept whole
    ("max_completion_tokens,top_p", ["max_completion_tokens,top_p"]),
    ('[1, "max_completion_tokens"]', ['[1, "max_completion_tokens"]']),  # not a list of names
    ('"max_completion_tokens"', ['"max_completion_tokens"']),
])
def test_a_string_allowed_openai_params_is_a_json_list_of_names_or_else_one_name(allowed, as_list):
    # LiteLLM does not list max_completion_tokens for Replicate
    request = chat_request(model="replicate/meta/llama-3-70b", max_completion_tokens=5, allowed_openai_params=allowed)
    sanitized = APIClient().remove_unsupported_params(request)
    assert sanitized["allowed_openai_params"] == as_list
    assert ("max_completion_tokens" in sanitized) == ("max_completion_tokens" in as_list)


@pytest.mark.parametrize("allowed", ["top_p", '["top\\u005fp"]'])
def test_a_string_allowed_openai_params_is_sent_as_a_list_for_a_model_litellm_does_not_know(monkeypatch, allowed):
    monkeypatch.setattr("litellm.get_supported_openai_params", lambda **kwargs: None)
    request = chat_request(model="some-provider/some-model", top_p=0.9, allowed_openai_params=allowed)
    assert APIClient().remove_unsupported_params(request)["allowed_openai_params"] == ["top_p"]


@pytest.mark.parametrize("make_messages", [
    lambda: ({"role": "user", "content": text} for text in ["Hello", "again"]),
    lambda: {"role": "user", "content": "Hello"},
    lambda: "Hello",
    lambda: b"Hello",
], ids=["generator", "dict", "str", "bytes"])
@pytest.mark.parametrize("sanitize", [True, False])
def test_messages_that_are_not_a_sequence_fail_without_a_call(caplog, sanitize, make_messages):
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=None)

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        responses = client.make_requests([{"model": "gpt-4o-mini", "messages": make_messages()}], sanitize=sanitize)

    assert responses == [None] and api_call.started == 0
    assert "TypeError" in caplog.text and "messages must be a sequence of messages" in caplog.text


class _LazyMessages(Sequence):
    """Builds a fresh message on each access: user turns with a fresh list of parts, the assistant turn a string."""

    def __getitem__(self, idx):
        role, text = [("user", "A"), ("assistant", "B"), ("user", "C")][idx]
        return {"role": role, "content": [{"type": "text", "text": text}] if role == "user" else text}

    def __len__(self):
        return 3


@pytest.mark.parametrize("sanitize", [True, False])
def test_a_sequence_that_builds_its_messages_on_access_is_sent_as_given(sanitize):
    api_call = RecordingAPICall()
    client = client_with(api_call, max_requests_per_minute=None)

    (response,) = client.make_requests([{"model": "gpt-4o-mini", "messages": _LazyMessages()}], sanitize=sanitize)

    assert response is not None
    sent = api_call.calls[0]["messages"]
    assert [m["content"] for m in sent] == [[{"type": "text", "text": "A"}], "B", [{"type": "text", "text": "C"}]]


def test_max_completion_tokens_is_dropped_like_max_tokens(caplog):
    # LiteLLM does not list max_completion_tokens for Replicate, and rejects requests that set it
    request = chat_request(model="replicate/meta/llama-3-70b", max_completion_tokens=5, mock_response="pong")
    client = APIClient()

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        (response,) = client.make_requests([request])

    assert response.choices[0].message.content == "pong"
    assert "dropped: ['max_completion_tokens']" in caplog.text
    allowed = {**request, "allowed_openai_params": ["max_completion_tokens"]}
    assert client.remove_unsupported_params(allowed)["max_completion_tokens"] == 5


@pytest.mark.parametrize("provider", [
    {"custom_llm_provider": "mistral"},
    {"api_base": "https://api.mistral.ai/v1"},
    {"base_url": "https://api.mistral.ai/v1"},
    {"base_url": "https://api.mistral.ai/v1", "api_base": "http://127.0.0.1:9"},  # base_url wins, as in LiteLLM
], ids=["custom_llm_provider", "api_base", "base_url", "both"])
def test_the_provider_is_looked_up_as_litellm_does(provider):
    # LiteLLM does not know "some-model" on its own, and would keep every param
    request = chat_request(model="some-model", logit_bias={"1": 2}, temperature=0.3, **provider)
    sanitized = APIClient().remove_unsupported_params(request)
    assert sanitized["temperature"] == 0.3 and "logit_bias" not in sanitized  # Mistral does not support logit_bias


@pytest.mark.parametrize("model", ["openai/gpt-4o", "gpt-4o"])
def test_the_params_are_looked_up_without_the_provider_prefix(model):
    # As litellm.completion does: it supports `user` for "gpt-4o" on OpenAI, and rejects `response_format` for gpt-4
    assert APIClient().remove_unsupported_params(chat_request(model=model, user="u1"))["user"] == "u1"
    sanitized = APIClient().remove_unsupported_params(
        chat_request(model=model.replace("gpt-4o", "gpt-4"), response_format={"type": "json_object"}))
    assert "response_format" not in sanitized


@patch("litellm.get_supported_openai_params", return_value=None)
def test_unknown_provider_sends_the_params_unchanged_and_warns_once(mock_get_params, caplog):
    client = APIClient()
    request = chat_request(model="unknown-model", temperature=0.3, logit_bias={"1": 2})

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert client.remove_unsupported_params(request) == request
        assert client.remove_unsupported_params(request) == request

    assert len(logged(caplog, logging.WARNING)) == 1


@pytest.mark.parametrize("model, keeps_temperature", [
    ("o3-mini", False),
    ("azure/o3-mini", False),
    ("openai/o1", False),
    ("OpenAI/O4-mini", False),
    ("azure/o_series/my-deployment", False),
    ("Azure/O_Series/my-deployment", False),
    # The model and provider that LiteLLM resolves
    (dict(model="o_series/my-deployment", custom_llm_provider="azure"), False),
    (dict(model="o3-mini", custom_llm_provider="openai"), False),
    (dict(model="azure/gpt-4o", deployment_id="o3-mini"), False),
    (dict(model="openai/o3-mini", custom_llm_provider="azure"), False),  # resolved to "openai/o3-mini" on Azure
    (dict(model="o3-mini", custom_llm_provider="hosted_vllm"), True),
    (dict(model="o3-mini", custom_llm_provider="ollama"), True),
    ("azure/my-o3-deployment", True),  # matched by name only
    ("openai/olmo-7b", True),
    ("openai/openchat-3.5", True),
    ("gpt-4o", True),
])
@patch("litellm.get_supported_openai_params", return_value=["temperature"])
def test_o_series_temperature_rule(mock_get_params, model, keeps_temperature):
    spelling = model if isinstance(model, dict) else {"model": model}
    sanitized = APIClient().remove_unsupported_params(chat_request(temperature=0.5, **spelling))
    assert ("temperature" in sanitized) is keeps_temperature


@patch("litellm.get_supported_openai_params", return_value=["temperature"])
def test_dropped_params_are_logged_by_name_once_per_model_and_set_of_params_in_any_order(mock_get_params, caplog):
    client = APIClient()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        client.remove_unsupported_params(chat_request(seed=1, logit_bias={"secret": 1}, zeta="secret", alpha=2))
        client.remove_unsupported_params(chat_request(logit_bias={"secret": 1}, seed=1, alpha=2, zeta="secret"))
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        "Unsupported parameters for model='gpt-4o-mini' in API request, dropped: ['logit_bias', 'seed'].",
    ]


# Copies

@pytest.mark.parametrize("sanitize", [True, False])
def test_dict_and_list_values_are_copied_and_values_that_cannot_be_deep_copied_are_shared(sanitize):
    sdk_client, lock = types.SimpleNamespace(lock=threading.Lock()), threading.Lock()  # cannot be deep-copied
    request = chat_request(client=sdk_client, metadata={"lock": lock, "run": {"id": 1}})
    original = {**request, "messages": copy.deepcopy(request["messages"]), "metadata": {"lock": lock, "run": {"id": 1}}}

    def respond(**kwargs):
        kwargs["metadata"]["run"]["id"] = 2  # LiteLLM may write into the metadata
        return mock_completion()

    api_call = RecordingAPICall(respond=respond)
    assert client_with(api_call).make_requests([request], sanitize=sanitize)[0] is not None

    sent = api_call.calls[0]
    assert sent["client"] is sdk_client and sent["metadata"]["lock"] is lock
    assert sent["messages"] == request["messages"] and sent["messages"] is not request["messages"]
    assert request == original


@pytest.mark.parametrize("sanitize", [True, False])
def test_a_request_value_that_contains_itself_is_copied(sanitize):
    shared = {"id": 1}
    metadata = {"run": shared, "again": shared}
    metadata["parent"] = metadata  # e.g., a back-reference to a parent context
    api_call = RecordingAPICall()
    assert client_with(api_call).make_requests([chat_request(metadata=metadata)], sanitize=sanitize)[0] is not None

    sent = api_call.calls[0]["metadata"]
    assert sent is not metadata and sent["parent"] is sent
    assert sent["run"] is sent["again"] and sent["run"] is not shared
    assert metadata["parent"] is metadata and metadata["run"] is shared and list(metadata) == ["run", "again", "parent"]


def test_a_tuple_seen_twice_is_copied_once():
    leaf = data = {"id": 1}
    for _ in range(20):  # copied once per level, not 2**20 times
        data = (data, data)
    api_call = RecordingAPICall()
    client = client_with(api_call)

    assert client.make_requests([chat_request(metadata={"data": data})], sanitize=False)[0] is not None

    sent = api_call.calls[0]["metadata"]["data"]
    for _ in range(20):
        assert sent[0] is sent[1]
        sent = sent[0]
    assert sent == leaf and sent is not leaf


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("sanitize", [True, False])
def test_a_previous_responses_message_with_tool_calls_is_not_changed(sanitize, container):
    tool_call = ChatCompletionMessageToolCall(id="call_1", type="function",
                                              function=Function(name="weather", arguments="{}"))
    previous_reply = Message(role="assistant", content=None, tool_calls=[tool_call])
    messages = container([{"role": "user", "content": "Weather?"}, previous_reply,
                          {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}])

    # LiteLLM rewrites a message's tool calls into dicts, in place
    responses = APIClient().make_requests([chat_request(messages=messages, mock_response="pong")], sanitize=sanitize)

    assert responses[0] is not None
    assert previous_reply.tool_calls[0] is tool_call and tool_call.function.name == "weather"


class _Messages(list):
    pass


class _Uncopyable(dict):
    def __copy__(self):
        raise TypeError("cannot be copied")


@pytest.mark.parametrize("sanitize", [True, False])
def test_dict_and_list_subclasses_are_copied_with_their_type(sanitize):
    metadata = OrderedDict(run=defaultdict(int, id=1), extra=_Uncopyable(id=1))
    logit_bias = Counter({"1734": 5})  # a subclass whose `update` adds
    messages = _Messages([OrderedDict(role="user", content="hi")])

    def respond(**kwargs):  # LiteLLM may write into the metadata (e.g., its "hidden_params")
        kwargs["metadata"]["run"]["id"] = kwargs["metadata"]["extra"]["id"] = 2
        kwargs["messages"][0]["content"] = "changed"
        return mock_completion()

    api_call = RecordingAPICall(respond=respond)
    request = chat_request(messages=messages, metadata=metadata, logit_bias=logit_bias)
    assert client_with(api_call).make_requests([request], sanitize=sanitize)[0]

    sent = api_call.calls[0]
    assert type(sent["logit_bias"]) is Counter and sent["logit_bias"] == {"1734": 5}
    assert type(sent["metadata"]) is OrderedDict and type(sent["metadata"]["run"]) is defaultdict
    assert type(sent["metadata"]["extra"]) is dict  # a plain copy if the subclass cannot be copied
    assert type(sent["messages"]) is list and type(sent["messages"][0]) is OrderedDict  # messages go as a list
    assert metadata == {"run": {"id": 1}, "extra": {"id": 1}} and messages == [{"role": "user", "content": "hi"}]


class _Listener:
    def __init__(self):
        self.calls = []

    def on_success(self, *args):
        self.calls.append("success")

    def on_failure(self, *args):
        self.calls.append("failure")


@pytest.mark.parametrize("sanitize", [True, False])
def test_callbacks_in_a_request_are_passed_as_given(sanitize):
    listener = _Listener()

    def respond(**kwargs):
        for callback in kwargs["success_callback"] + kwargs["failure_callback"]:
            callback()
        return mock_completion()

    request = chat_request(success_callback=[listener.on_success], failure_callback=[listener.on_failure])
    assert client_with(RecordingAPICall(respond=respond)).make_requests([request], sanitize=sanitize)[0] is not None
    assert listener.calls == ["success", "failure"]  # the bound methods' own object saw the calls


def test_remove_unsupported_params_copies_nested_values():
    request = chat_request(tools=[{"type": "function", "function": {"name": "f", "strict": True}}])

    sanitized = APIClient().remove_unsupported_params(request)

    assert sanitized == request
    for key in ("messages", "tools"):
        assert sanitized[key] is not request[key] and sanitized[key][0] is not request[key][0]
    assert sanitized["tools"][0]["function"] is not request["tools"][0]["function"]


@pytest.mark.parametrize("sanitize", [True, False])
def test_an_api_call_that_writes_into_the_tools_changes_no_other_request(sanitize):
    """Some LiteLLM versions delete `strict` from the tools of some providers, in place."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}, "strict": True}}]
    original = copy.deepcopy(tools)
    received = []

    def respond(**kwargs):
        function = kwargs["tools"][0]["function"]
        received.append(copy.deepcopy(function))
        function.pop("strict")
        return mock_completion()

    client = client_with(RecordingAPICall(respond=respond))
    results = client.make_requests([chat_request(tools=tools), chat_request(tools=tools)], max_workers=1,
                                   sanitize=sanitize)

    assert all(r is not None for r in results)
    assert received == [original[0]["function"]] * 2
    assert tools == original
    assert [entry["request"]["tools"] for entry in client.history] == [original] * 2


# Message content

@pytest.mark.parametrize("assistant_message", [{"content": None}, {}], ids=["content_none", "no_content"])
def test_messages_without_text_are_sent_unchanged(assistant_message):
    request = chat_request()
    request["messages"] = tool_chat(assistant_message)
    api_call = RecordingAPICall()
    assert client_with(api_call).make_requests([request])[0] is not None
    assert api_call.calls[0]["messages"] == request["messages"]


def test_count_messages_tokens_approximation_counts_text_characters(monkeypatch):
    monkeypatch.setattr("litellm.token_counter", lambda **kwargs: 1 / 0)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "a" * 30}, {"type": "image_url", "image_url": {}}]},
        {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
        {"role": "tool", "tool_call_id": "call_1"},
    ]
    assert APIClient().count_messages_tokens(messages, model="gpt-4o-mini") == 10


def test_list_content_keeps_its_non_text_parts_when_truncated(monkeypatch):
    image = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "word " * 400}, image]}]
    client = client_with_context(monkeypatch, 200)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert len(truncated) == 1
    text, kept_image = truncated[0]["content"]
    assert kept_image == image
    assert 0 < len(text["text"]) < len("word " * 400)
    assert approx_token_counter(truncated) <= 200
    assert messages[0]["content"][0]["text"] == "word " * 400  # the input is not modified


def test_a_list_content_message_whose_text_runs_out_is_removed(monkeypatch):
    messages = [{"role": "user", "content": [{"type": "text", "text": letter * 2000}]} for letter in "yz"]
    client = client_with_context(monkeypatch, 300)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert len(truncated) == 1
    assert set(truncated[0]["content"][0]["text"]) == {"y"}


def test_messages_without_text_are_never_trimmed_or_removed(monkeypatch):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "x" * 2000},
        {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
    ]
    client = client_with_context(monkeypatch, 100)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert [m["role"] for m in truncated] == ["system", "user", "assistant"]
    assert truncated[2] == messages[2]
    assert 0 < len(truncated[1]["content"]) < 2000


def test_a_previous_responses_message_is_truncated_like_a_dict(monkeypatch):
    previous_reply = mock_completion("word " * 400).choices[0].message  # a litellm.Message, not a dict
    messages = [{"role": "user", "content": "Hello"}, previous_reply, {"role": "user", "content": "And then?"}]
    client = client_with_context(monkeypatch, 200)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert [m["role"] for m in truncated] == ["user", "assistant"]
    assert 0 < len(truncated[1]["content"]) < len("word " * 400)
    assert approx_token_counter(truncated) <= 200
    assert previous_reply.content == "word " * 400  # the caller's message is not modified


def _named_tuple(messages):
    return namedtuple("Messages", ["first", "second", "third"])(*messages)


@pytest.mark.parametrize("container", [tuple, _named_tuple, UserList, deque])
@pytest.mark.parametrize("removes_a_message", [False, True])
def test_messages_in_any_sequence_are_truncated_without_changing_the_callers_messages(
        monkeypatch, container, removes_a_message):
    reply_text = "word " * 400 if removes_a_message else "ok"
    previous_reply = mock_completion(reply_text).choices[0].message
    long_message = {"role": "user", "content": "x" * 2000}
    messages = container([{"role": "user", "content": "Hello"}, previous_reply, long_message])
    api_call = RecordingAPICall()
    client = client_with_context(monkeypatch, 200)
    client.api_call = api_call

    assert client.make_requests([chat_request(messages=messages)])[0] is not None

    sent = api_call.calls[0]["messages"]
    assert len(sent) == (2 if removes_a_message else 3) and approx_token_counter(sent) <= 200
    assert client.history[0]["request"]["messages"] is messages
    assert previous_reply.content == reply_text and long_message["content"] == "x" * 2000


def test_a_message_given_twice_is_cut_at_its_last_position_only(monkeypatch):
    shared = {"role": "user", "content": "x" * 400}
    messages = [shared, {"role": "assistant", "content": "ok"}, shared]  # e.g., a turn repeated
    client = client_with_context(monkeypatch, 160)

    first, _, last = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert first == {"role": "user", "content": "x" * 400}
    assert 0 < len(last["content"]) < 400
    assert shared["content"] == "x" * 400


def test_list_content_is_cut_from_its_last_text_part(monkeypatch):
    messages = [{"role": "user", "content": [{"type": "text", "text": "a" * 400}, {"type": "text", "text": "b" * 400}]}]
    client = client_with_context(monkeypatch, 150)

    ((first, second),) = [m["content"] for m in client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")]

    assert first == messages[0]["content"][0]
    assert 0 < len(second["text"]) < 400


def text_chars_counter(messages, **kwargs):
    """A token counter of one token per text character, so that a cut is exactly the excess."""
    return sum(len(m["content"]) if isinstance(m["content"], str) else
               sum(len(p["text"]) for p in m["content"] if p["type"] == "text") for m in messages)


@pytest.mark.parametrize("middle", [[], [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]],
                         ids=["text_only", "image_between"])
def test_a_cut_of_exactly_the_last_text_part_keeps_the_part_before_it(monkeypatch, middle):
    parts = [{"type": "text", "text": "a" * 100}, *middle, {"type": "text", "text": "b" * 10}]
    messages = [{"role": "user", "content": parts}]
    client = client_with_context(monkeypatch, 100, token_counter=text_chars_counter)

    (truncated,) = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert truncated["content"] == [{"type": "text", "text": "a" * 100}, *middle]


def test_a_list_content_message_whose_text_runs_out_is_removed_with_its_empty_text_parts(monkeypatch):
    messages = [{"role": "system", "content": "word " * 110},
                {"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "ok"}]}]
    client = client_with_context(monkeypatch, 10)

    (system,) = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert system["role"] == "system" and system["content"] == "word " * 6  # the system text is kept, cut to fit


def test_a_content_list_shared_by_two_messages_is_cut_in_one_only(monkeypatch):
    shared = [{"type": "text", "text": "x" * 250}]
    messages = [{"role": "system", "content": shared}, {"role": "user", "content": shared}]
    client = client_with_context(monkeypatch, 100)

    system, user = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert system["content"] == [{"type": "text", "text": "x" * 250}]
    assert 0 < len(user["content"][0]["text"]) < 250
    assert shared == [{"type": "text", "text": "x" * 250}]


@pytest.mark.parametrize("call, reply", [
    ({"tool_calls": [TOOL_CALL]}, {"role": "tool", "tool_call_id": "call_1", "content": ""}),
    ({"function_call": TOOL_CALL["function"]}, {"role": "function", "name": "weather", "content": ""}),
], ids=["tool_calls", "function_call"])
def test_an_assistant_message_with_tool_calls_is_kept_when_its_text_runs_out(monkeypatch, call, reply):
    messages = [
        {"role": "user", "content": "x" * 2000},
        {"role": "assistant", "content": "Let me check. " * 20, **call},
        reply,
    ]
    client = client_with_context(monkeypatch, 200)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert [m["role"] for m in truncated] == ["user", "assistant", reply["role"]]
    assert truncated[1] == {"role": "assistant", "content": None, **call}
    assert truncated[2] == messages[2]
    assert 0 < len(truncated[0]["content"]) < 2000


# Truncation

def test_truncation_of_string_messages_is_unchanged(monkeypatch, request, test_messages):
    """String content is truncated exactly as by version 0.1.8 (roles and lengths recorded from it)."""
    expected = {
        "long_end": ("su", [28, 3950]),
        "long_middle": ("su", [28, 3951]),
        "multiple_similar": ("su", [28, 3951]),
        "long_system": ("s", [3991]),
        "many_messages": ("uauau", [900, 900, 900, 900, 342]),
    }[request.node.callspec.id]
    client = client_with_context(monkeypatch, 1000)

    truncated = client.truncate_to_max_context_tokens(test_messages, model="gpt-4o-mini")

    assert ("".join(m["role"][0] for m in truncated), [len(m["content"]) for m in truncated]) == expected
    assert all(m["content"] == original["content"][:len(m["content"])] for m, original in zip(truncated, test_messages))


def test_removing_many_chat_messages_after_one_system_message_takes_linear_time(monkeypatch):
    """Each cut looks for its message from the end, not through the whole history."""
    import llm_api_client.api_client as api_client_module
    calls = []
    text_len = api_client_module._text_len
    monkeypatch.setattr(api_client_module, "_text_len", lambda message: calls.append(1) or text_len(message))
    messages = [{"role": "system", "content": "Be brief."}] + [
        {"role": "user" if i % 2 else "assistant", "content": "x" * 100} for i in range(2000)]
    client = client_with_context(monkeypatch, 1000)

    truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert truncated[0] == messages[0] and approx_token_counter(truncated) <= 1000
    assert len(calls) < 50 * len(messages)


def test_cutting_many_text_parts_takes_linear_time(monkeypatch):
    """Each cut scans the parts of its message once, from the end."""
    import llm_api_client.api_client as api_client_module
    calls = []
    is_text_part = api_client_module._is_text_part
    monkeypatch.setattr(api_client_module, "_is_text_part", lambda part: calls.append(1) or is_text_part(part))
    parts = [{"type": "text", "text": "xxxx"} for _ in range(2000)]
    client = client_with_context(monkeypatch, 250)

    (truncated,) = client.truncate_to_max_context_tokens([{"role": "user", "content": parts}], model="gpt-4o-mini")

    assert 0 < len(truncated["content"]) < len(parts) and approx_token_counter([truncated]) <= 250
    assert len(calls) < 50 * len(parts)


def test_a_request_that_cannot_fit_raises(monkeypatch):
    client = client_with_context(monkeypatch, 5, token_counter=None)  # less than LiteLLM's per-message overhead
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello there"}]

    with pytest.raises(ValueError, match="Cannot truncate"):
        client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")


def test_a_request_without_text_above_the_context_raises(monkeypatch):
    client = client_with_context(monkeypatch, 5)
    image = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    messages = [{"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]}, {"role": "user", "content": [image]}]
    errors = []

    def truncate():
        try:
            client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")
        except Exception as e:
            errors.append(e)

    worker = threading.Thread(target=truncate, daemon=True)  # a daemon, so that a regression fails instead of hangs
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive(), "truncation does not end"
    (error,) = errors
    assert isinstance(error, ValueError) and "Cannot truncate" in str(error)


def test_a_request_whose_tokens_are_not_in_its_text_raises(monkeypatch):
    client = client_with_context(monkeypatch, 100, token_counter=lambda messages, **kwargs: 10_000)
    with pytest.raises(ValueError, match="Cannot truncate"):
        client.truncate_to_max_context_tokens([{"role": "user", "content": "x" * 1000}], model="gpt-4o-mini")


def test_a_request_that_cannot_fit_is_not_sent(monkeypatch):
    client = client_with_context(monkeypatch, 5, token_counter=None)
    api_call = client.api_call = RecordingAPICall()

    assert client.make_requests_with_retries([chat_request()], max_retries=1) == [None]
    assert api_call.started == 0


def test_truncation_logs_one_warning_and_no_truncation_none(monkeypatch, caplog):
    client = client_with_context(monkeypatch, 100)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client.truncate_to_max_context_tokens([{"role": "user", "content": "short"}], model="gpt-4o-mini")
        assert logged(caplog, logging.WARNING) == []
        client.truncate_to_max_context_tokens([{"role": "user", "content": "x" * 2000}], model="gpt-4o-mini")
    (warning,) = logged(caplog, logging.WARNING)
    assert "100" in warning


def test_a_trailing_system_message_is_kept_and_the_message_before_it_is_cut(monkeypatch):
    messages = [{"role": "user", "content": "u" * 2000}, {"role": "system", "content": "s" * 400}]
    client = client_with_context(monkeypatch, 300)

    user, system = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert system == messages[1]
    assert user["role"] == "user" and 0 < len(user["content"]) < 2000
    assert approx_token_counter([user, system]) <= 300


def test_a_system_prompt_above_the_context_is_cut_after_every_other_message_with_a_warning(monkeypatch, caplog):
    messages = [{"role": "system", "content": "s" * 2000}, {"role": "user", "content": "QUESTION?"}]
    client = client_with_context(monkeypatch, 100)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        truncated = client.truncate_to_max_context_tokens(messages, model="gpt-4o-mini")

    assert [m["role"] for m in truncated] == ["system"]
    assert len(logged(caplog, logging.WARNING)) == 1
    assert "non-system" in logged(caplog, logging.WARNING)[0]


@patch("litellm.get_model_info", side_effect=[Exception(f"error {i}") for i in range(4)])
def test_the_fallback_context_warning_is_logged_once_per_model(mock_get_model_info, caplog):
    client = APIClient()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for model in ("model-a", "model-a", "model-b", "model-a"):
            client.get_max_context_tokens(model)
    assert ["model='model-a'" in m for m in logged(caplog, logging.WARNING)] == [True, False]
