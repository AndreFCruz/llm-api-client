"""
Additional edge-case tests for APIClient not covered in the main test file.
"""
import logging
from unittest.mock import patch

from llm_api_client import APIClient


@patch("litellm.get_model_info")
def test_get_max_context_tokens_fallback_on_error(mock_get_model_info):
    mock_get_model_info.side_effect = RuntimeError("boom")
    client = APIClient()

    # When litellm raises, the client should fall back to default env value (100_000)
    max_tokens = client.get_max_context_tokens("any-model")
    assert isinstance(max_tokens, int)
    assert max_tokens >= 100_000


def test_a_failing_token_counter_logs_one_warning_and_returns_the_approximation(caplog):
    client = APIClient()
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]

    with patch("litellm.token_counter", side_effect=RuntimeError("no tokenizer")), \
            caplog.at_level(logging.WARNING, logger="llm_api_client"):
        approx_tokens = client.count_messages_tokens(messages, model="gpt-3.5-turbo")

    assert approx_tokens == len("helloworld") // 3  # the rough approximation
    (record,) = [r for r in caplog.records if r.name == "llm_api_client.api_client"]
    assert record.levelno == logging.WARNING
    assert "no tokenizer" in record.getMessage()
    assert "timed out" not in record.getMessage()


@patch("litellm.get_supported_openai_params")
def test_remove_unsupported_params_preserves_provider_specific(mock_get_params):
    mock_get_params.return_value = ["max_tokens", "temperature", "top_p"]

    client = APIClient()
    req = {
        "model": "some/provider-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 0.5,
        "provider_x": 123,  # not a model-dependent param => should be preserved
        # Use a param that is OpenAI-known but not in supported list returned
        # by mock_get_params above, so it should be dropped.
        "tools": [],
    }

    cleaned = client.remove_unsupported_params(req)
    assert cleaned["model"] == req["model"]
    assert cleaned["messages"] == req["messages"]
    assert "max_tokens" in cleaned
    assert "provider_x" in cleaned  # preserved as provider-specific
    assert "tools" not in cleaned


@patch("litellm.get_supported_openai_params")
def test_remove_unsupported_params_filters_o_series_temperature(mock_get_params):
    mock_get_params.return_value = ["max_tokens", "temperature"]
    client = APIClient()
    req = {
        "model": "openai/o3-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 0.7,  # should be removed for openai/o*
    }

    cleaned = client.remove_unsupported_params(req)
    assert "temperature" not in cleaned
    assert "max_tokens" in cleaned


def test_get_max_context_tokens_env_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("MAX_INPUT_TOKENS_OVERRIDE", "8192")
    client = APIClient()
    # With override set, litellm.get_model_info should not be called
    with patch("litellm.get_model_info") as mock_get_model_info:
        value = client.get_max_context_tokens("any-model")
        assert value == 8192
        mock_get_model_info.assert_not_called()


def test_get_max_context_tokens_env_override_invalid_ignored(monkeypatch):
    monkeypatch.setenv("MAX_INPUT_TOKENS_OVERRIDE", "not-an-int")
    client = APIClient()
    with patch("litellm.get_model_info") as mock_get_model_info:
        mock_get_model_info.return_value = {"max_input_tokens": 7777}
        value = client.get_max_context_tokens("any-model")
        assert value == 7777
        mock_get_model_info.assert_called_once()
