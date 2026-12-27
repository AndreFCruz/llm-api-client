"""History: what is kept for each request, for responses of any shape, and `keep_history`."""
import json
import types
from datetime import datetime

import pytest

from mock_objects import NO_LIMITS, Outcome, RecordingAPICall, chat_request, client_with, mock_completion


def client_returning(response, **kwargs):
    return client_with(RecordingAPICall(respond=lambda **request: response), **kwargs)


def test_history_entry_of_a_litellm_response():
    response = mock_completion("Paris")
    request = chat_request("Capital of France?")
    client = client_returning(response)

    assert client.make_requests([request]) == [response]

    (entry,) = client.history
    assert entry["request"] == request
    assert entry["response"] == response.model_dump()
    assert entry["content"] == "Paris"
    assert entry["created_at"] == datetime.fromtimestamp(response.created).strftime("%Y-%m-%d %H:%M:%S")
    json.dumps(client.history)


def test_history_entry_of_a_failed_request():
    client = client_with(RecordingAPICall(respond=lambda **request: 1 / 0))
    request = chat_request()

    assert client.make_requests([request]) == [None]
    assert client.history == [{"request": request, "response": None, "content": None, "created_at": None}]


NAMESPACE_RESPONSE = types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="hi"))])


class UnreadableChoice:
    """A choice whose message cannot be read."""

    @property
    def message(self):
        raise RuntimeError("unreadable")


class BrokenModelDump:
    choices = None

    def model_dump(self, **kwargs):
        raise RuntimeError("cannot serialize")

    def __repr__(self):
        return "BrokenModelDump()"


@pytest.mark.parametrize("response, kept, content, created_at", [
    ({"choices": [{"message": {"content": "hi"}}], "created": 0}, None, "hi", datetime.fromtimestamp(0)),
    ({"choices": [], "created": None}, None, None, None),
    (NAMESPACE_RESPONSE, vars(NAMESPACE_RESPONSE), "hi", None),
    (Outcome(response="hi", thread=1), {"repr": "Outcome(response='hi', thread=1)"}, None, None),
    ("a plain string", {"repr": "'a plain string'"}, None, None),
    ({"choices": {"message": {"content": "hi"}}, "created": 0}, None, None, datetime.fromtimestamp(0)),
    ({"choices": [UnreadableChoice()]}, None, None, None),
    (BrokenModelDump(), {"repr": "BrokenModelDump()"}, None, None),
], ids=["dict", "dict_without_choices", "object_without_model_dump", "namedtuple", "string", "choices_not_a_list",
        "unreadable_choice", "model_dump_raises"])
def test_history_never_raises_and_keeps_the_responses(response, kept, content, created_at):
    client = client_returning(response)

    assert client.make_requests([chat_request(), chat_request()], sanitize=False) == [response, response]

    assert len(client.history) == 2
    entry = client.history[0]
    assert entry["response"] == (response if kept is None else kept)
    assert entry["content"] == content
    assert entry["created_at"] == (created_at and created_at.strftime("%Y-%m-%d %H:%M:%S"))


@pytest.mark.parametrize("created", [None, "not a timestamp", 1767000000000, 10**20],
                         ids=["none", "string", "milliseconds", "out_of_range"])
def test_history_of_a_response_with_a_bad_created_field(created):
    response = mock_completion("hi")
    response.created = created
    client = client_returning(response)

    assert client.make_requests([chat_request()], sanitize=False) == [response]
    assert client.history[0]["content"] == "hi"
    assert client.history[0]["created_at"] is None


class _BadRepr:
    """A response without model_dump or attributes, whose repr raises."""
    __slots__ = ()

    def __repr__(self):
        raise ValueError("bad repr")


class _DumpsNotADict:
    """A response whose model_dump gives something other than a dict, as a Pydantic root model can."""

    def __init__(self, value):
        self.value = value

    def model_dump(self, **kwargs):
        return self.value


def test_history_of_a_mixed_batch_keeps_every_entry():
    good = mock_completion("hi")
    responses = {"good": good, "bad_repr": _BadRepr(), "list": _DumpsNotADict([1, 2]), "none": _DumpsNotADict(None)}
    client = client_with(RecordingAPICall(respond=lambda **request: responses[request["messages"][0]["content"]]))
    names = ["good", "bad_repr", "good", "list", "none", "good"]

    assert client.make_requests([chat_request(name) for name in names], max_workers=1, sanitize=False) == [
        responses[name] for name in names]

    assert [entry["response"] for entry in client.history] == [
        good.model_dump(), {"repr": "<unrepresentable response>"}, good.model_dump(), {"value": [1, 2]},
        {"value": None}, good.model_dump()]
    assert [entry["content"] for entry in client.history] == ["hi", None, "hi", None, None, "hi"]


def test_keep_history_false_keeps_nothing():
    client = client_returning(mock_completion("hi"), keep_history=False)

    assert client.make_requests([chat_request()])[0] is not None
    assert client.make_requests_with_retries([chat_request()])[0] is not None
    assert client.history == []


def test_history_is_kept_by_default_in_one_list_object():
    client = client_returning(mock_completion("hi"))
    history = client.history
    client.make_requests([chat_request(), chat_request()])
    assert client.history is history and len(history) == 2


@pytest.mark.parametrize("sanitize", [True, False])
def test_litellm_writes_into_neither_the_callers_metadata_nor_the_history(sanitize):
    def respond(**kwargs):
        kwargs["metadata"].setdefault("hidden_params", {})  # as litellm.completion does, on some calls
        return mock_completion()

    metadata = {"run": "exp-1"}
    request = chat_request(metadata=metadata)
    client = client_with(RecordingAPICall(respond=respond), **NO_LIMITS)

    results = client.make_requests([request, dict(request)], sanitize=sanitize)

    assert all(r is not None for r in results)
    assert metadata == {"run": "exp-1"}
    assert [entry["request"]["metadata"] for entry in client.history] == [{"run": "exp-1"}] * 2
