Getting Started
===============

Installation
------------

.. code-block:: bash

   pip install llm-api-client

Set the credentials your LiteLLM provider expects, such as ``OPENAI_API_KEY`` (see
:doc:`configuration`).

Quick start
-----------

.. code-block:: python

   from llm_api_client import APIClient

   client = APIClient(max_requests_per_minute=1000, max_tokens_per_minute=100_000)

   prompts = [
       "Explain the theory of relativity in simple terms.",
       "Write a short poem about a cat.",
       "What is the capital of France?",
   ]

   requests = [
       {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}], "temperature": 0.4}
       for prompt in prompts
   ]

   responses = client.make_requests(requests)

   for response in responses:
       if response is not None:
           print(response.choices[0].message.content)

Each request is a dict of ``litellm.completion`` arguments (the OpenAI format). The requests run
concurrently, within the client's rate limits (OpenAI Tier 4 limits by default; see
:doc:`configuration`), and the responses come back in request order. A request that fails gets
``None``, and its error is logged at ERROR: ``make_requests`` does not raise.
