"""Cost tracking by the client: each client books its own calls, synchronously."""
import logging
import time

import litellm
import pytest

from llm_api_client import APIClient

from mock_objects import MockResponse, RecordingAPICall, chat_request, client_with

pytestmark = pytest.mark.usefixtures("own_success_callbacks")


def mock_request(text="Hello", model="gpt-4o-mini"):
    """A request that LiteLLM answers offline."""
    return chat_request(text, model=model, mock_response=f"re: {text}")


def test_each_client_books_only_its_own_calls_at_the_response_cost_from_litellm():
    first, second = APIClient(), APIClient()

    (response,) = first.make_requests([mock_request()], sanitize=False)
    second.make_requests([mock_request(), mock_request()], sanitize=False)

    assert first.tracker.num_api_calls == 1
    assert second.tracker.num_api_calls == 2
    assert first.tracker.total_cost == pytest.approx(response._hidden_params["response_cost"])
    assert first.tracker.total_cost > 0
    assert first.tracker.total_completion_tokens == response.usage.completion_tokens
    assert second.tracker.total_cost == pytest.approx(2 * first.tracker.total_cost)


def test_the_tracker_is_up_to_date_when_make_requests_returns():
    client = APIClient()
    for n in range(1, 31):
        client.make_requests([mock_request(n)], sanitize=False)
        assert client.tracker.num_api_calls == n
        assert client.tracker.total_prompt_tokens == 10 * n


def test_the_client_leaves_litellm_callbacks_alone():
    def user_callback(kwargs, response, start_time, end_time):
        pass

    litellm.success_callback.append(user_callback)
    client = APIClient()
    client.make_requests([mock_request()], sanitize=False)

    assert litellm.success_callback == [user_callback]
    assert client.tracker.num_api_calls == 1


def test_a_model_without_a_price_is_counted_at_no_cost(caplog):
    client = APIClient()
    with caplog.at_level(logging.WARNING):
        client.make_requests([mock_request(model="openai/unpriced-model-x")], sanitize=False)

    assert client.tracker.num_api_calls == 1
    assert client.tracker.total_prompt_tokens == 10
    assert client.tracker.total_cost == 0
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_custom_api_call_response_is_counted():
    client = client_with(RecordingAPICall(respond=lambda **kwargs: MockResponse("hi")))
    client.make_requests([chat_request()], sanitize=False)

    assert client.tracker.num_api_calls == 1
    assert client.tracker.total_cost == 0
    assert client.tracker.total_completion_tokens == 20


def test_failed_and_unsent_requests_are_not_booked():
    client = APIClient()
    client.api_call = RecordingAPICall(respond=lambda **kwargs: None)
    assert client.make_requests([chat_request()], sanitize=False) == [None]

    client.api_call = RecordingAPICall(respond=lambda **kwargs: 1 / 0)
    assert client.make_requests([chat_request()], sanitize=False) == [None]

    assert client.tracker.num_api_calls == 0


def test_no_reply_text_is_logged_at_info(caplog):
    client = APIClient()
    with caplog.at_level(logging.INFO):
        client.make_requests([chat_request(mock_response="REPLY-TEXT-MARKER")], sanitize=False)
        time.sleep(0.2)  # LiteLLM's own success logging runs on a background thread
    assert client.tracker.num_api_calls == 1
    assert "REPLY-TEXT-MARKER" not in caplog.text
    assert not [r for r in caplog.records if r.name == "root"]


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_booking_goes_through_the_trackers_log_response(caplog, level):
    """Stubbing `tracker._log_response` (as textprefbench does) keeps every record out of the tracker."""
    client = APIClient()
    booked = []
    client.tracker._log_response = lambda response, start_time, end_time: booked.append(response)

    with caplog.at_level(level, logger="llm_api_client"):
        (response,) = client.make_requests([mock_request()], sanitize=False)

    assert booked == [response]
    assert client.tracker.num_api_calls == 0
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert ("API call cost" in caplog.text) == (level == logging.DEBUG)


class _AttributeDict(dict):
    """A dict response whose attributes are its keys: a missing one raises KeyError, not AttributeError."""

    __getattr__ = dict.__getitem__

    def model_dump(self):
        return dict(self)


def test_a_response_whose_attributes_raise_key_errors_is_returned_and_counted_once():
    response = _AttributeDict(choices=[{"message": {"content": "hi"}}], created=0,
                              usage={"prompt_tokens": 5, "completion_tokens": 2})
    api_call = RecordingAPICall(respond=lambda **kwargs: response)
    client = client_with(api_call)

    assert client.make_requests_with_retries([chat_request()], max_retries=2, sanitize=False) == [response]
    assert api_call.started == 1
    assert (client.tracker.num_api_calls, client.tracker.total_prompt_tokens) == (1, 5)


def test_the_cost_of_a_dict_response_is_read_from_its_hidden_params_key():
    response = {"choices": [], "usage": {"prompt_tokens": 123}, "_hidden_params": {"response_cost": 0.03}}
    client = client_with(RecordingAPICall(respond=lambda **kwargs: response))
    assert client.make_requests([chat_request()], sanitize=False) == [response]
    assert (client.tracker.total_prompt_tokens, client.tracker.total_cost) == (123, 0.03)
