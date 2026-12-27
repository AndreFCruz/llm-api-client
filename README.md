# `llm-api-client` :robot::zap:

[![Docs status](https://github.com/AndreFCruz/llm-api-client/actions/workflows/docs.yml/badge.svg)](https://andrefcruz.github.io/llm-api-client/)
![Tests status](https://github.com/AndreFCruz/llm-api-client/actions/workflows/tests.yml/badge.svg)
![PyPI status](https://github.com/AndreFCruz/llm-api-client/actions/workflows/pypi-publish.yml/badge.svg)
![PyPI version](https://badgen.net/pypi/v/llm-api-client)
![PyPI - License](https://img.shields.io/pypi/l/llm-api-client)
![Python compatibility](https://badgen.net/pypi/python/llm-api-client)

A Python helper library for efficiently managing concurrent, rate-limited API requests to LLM providers via [LiteLLM](https://github.com/BerriAI/litellm).

It provides an `APIClient` that handles:
*   **Concurrency:** Making multiple API calls simultaneously using threads.
*   **Rate Limiting:** Respecting API limits for requests per minute (RPM) and tokens per minute (TPM).
*   **Retries:** Re-sending failed requests (at once, without backoff).
*   **Request Sanitization:** Dropping the model parameters that a model or provider does not support.
*   **LLM Context Management:** Truncating message history to fit within model context windows.
*   **Usage Tracking:** Monitoring API costs, token counts, and response times via an integrated `APIUsageTracker`.

## Installation

```bash
pip install llm-api-client
```

## Quick start

```python
from llm_api_client import APIClient

client = APIClient(max_requests_per_minute=1000, max_tokens_per_minute=100_000)

responses = client.make_requests_with_retries([
    {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}]}
    for prompt in ["Say hello in one sentence.", "What is the capital of France?"]
], max_retries=2)

for response in responses:  # in request order; None for a request that failed
    if response is not None:
        print(response.choices[0].message.content)

print(client.tracker)  # cost, tokens and response times
```

## Documentation

Full documentation: [https://andrefcruz.github.io/llm-api-client/](https://andrefcruz.github.io/llm-api-client/)

- [Usage guide](https://andrefcruz.github.io/llm-api-client/usage.html): timeouts, retries, what sanitization drops and how it truncates, streaming, history and usage tracking.
- [Configuration](https://andrefcruz.github.io/llm-api-client/configuration.html): client limits, rate limiting, background threads, environment variables, credentials and logging.
- [API reference](https://andrefcruz.github.io/llm-api-client/api.html).
