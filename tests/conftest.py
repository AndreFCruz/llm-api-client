"""Fixtures for pytest tests in the project.
"""
import types

import litellm
import pytest


@pytest.fixture(autouse=True)
def no_context_size_env_vars(monkeypatch):
    """Run each test without the environment variables that set the context size (the fallback is read at import)."""
    import llm_api_client.api_client as api_client_module
    monkeypatch.delenv("MAX_INPUT_TOKENS_OVERRIDE", raising=False)
    monkeypatch.delenv("MAX_CONTEXT_TOKENS_FALLBACK", raising=False)
    monkeypatch.setattr(api_client_module, "DEFAULT_MAX_CONTEXT_TOKENS", 100_000)


@pytest.fixture(params=[
    # Test case 1: Long message at the end
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "a tree " * 10_000}  # Very long message
    ],
    # Test case 2: Long message in the middle
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "a tree " * 10_000},  # Very long message
        {"role": "assistant", "content": "I'll help you with trees."}
    ],
    # Test case 3: Multiple messages of similar length
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "A " * 5000},
        {"role": "assistant", "content": "B " * 5000},
        {"role": "user", "content": "C " * 5000}
    ],
    # Test case 4: Mixed message lengths with long system prompt
    [
        {"role": "system", "content": "You are a helpful assistant. " * 5000},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "Tell me about trees. " * 500}
    ],
    # Test case 5: Short content but many messages
    [{"role": ("user" if i % 2 == 0 else "assistant"), "content": f"Message {i}" * 100}
     for i in range(20)]
], ids=["long_end", "long_middle", "multiple_similar", "long_system", "many_messages"])
def test_messages(request):
    """Fixture providing various message configurations for testing.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The pytest request object

    Returns
    -------
    list
        A list of message dictionaries with different configurations
    """
    return request.param


@pytest.fixture
def short_minute(monkeypatch):
    """Make the rate limiters of clients created in the test use a 1-second "minute"."""
    import llm_api_client.api_client as api_client_module
    monkeypatch.setattr(api_client_module, "Duration", types.SimpleNamespace(MINUTE=1000))


@pytest.fixture
def own_success_callbacks(monkeypatch):
    """Give the test its own litellm.success_callback list."""
    monkeypatch.setattr(litellm, "success_callback", [])
