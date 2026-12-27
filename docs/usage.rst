Usage Guide
===========

``client`` and ``requests`` are as in the quick start (:doc:`getting_started`).

Timeouts
--------

``make_requests(requests, timeout=60)`` waits at most 60 seconds for the requests:

- requests not yet sent by then (queued, or waiting for the rate limiters; see "Rate limiting" in
  :doc:`configuration`) are never sent, and get ``None``;
- the responses of calls that returned by the timeout are returned, even if their booking or
  logging is still running (so the tracker's totals can lag briefly; do not change a response's
  ``usage`` or cost fields);
- calls that had not returned by then finish in the background: their cost is tracked, but their
  responses are dropped (``None``), even if they return before ``make_requests`` does.

One ERROR (``Timeout reached after ...``) gives the number of requests that got ``None`` this way.

The timeout is a wait budget: cancelling the unsent requests, collecting the results and writing
the history come after it, before ``make_requests`` returns. Failed requests are logged after
this collection, not as they fail. The timeout bounds the batch, not each call, and the
interpreter waits at exit for the calls still in flight. To bound each call, pass LiteLLM's own
``timeout`` in the requests. Ctrl-C raises ``KeyboardInterrupt`` instead of returning a list; the
requests not yet sent are never sent.

Retries
-------

.. code-block:: python

   responses = client.make_requests_with_retries(requests, max_retries=2, timeout=60)

Failed requests are sent again at once, with no backoff (the rate limits still apply), up to
``max_retries`` times. Every failure is retried, including requests that can never succeed, such
as a request above ``max_tokens_per_minute``. ``timeout`` applies to each round: a call still in
flight at the timeout is sent again, and may be paid for twice.

Sanitization and large contexts
-------------------------------

The client sends a copy of each request, with copies of its nested dicts, lists and tuples (and
``messages``, a list or another sequence, as a list), so the caller's request is never changed.
``messages`` of another type, such as a generator, fail with ``TypeError`` and are not sent. With
``sanitize=True`` (the default), the copy is also changed in two ways;
``make_requests(..., sanitize=False)`` sends it as given.

**Unsupported parameters are dropped.** These are the OpenAI model parameters in
``llm_api_client._params.MODEL_DEPENDENT_PARAMS`` (``temperature``, ``top_p``, ``n``, ``stop``,
``max_tokens``, ``seed``, ``tools``, ``response_format``, ...) that
``litellm.get_supported_openai_params`` does not list for the model and provider. The provider is
found from the request's ``model``, ``custom_llm_provider``, ``api_base`` or ``base_url``, and
``deployment_id`` only: model aliases are not expanded, and ``azure=True`` and ``base_model`` are
not used. ``temperature`` is also dropped for
OpenAI o-series models on OpenAI or Azure (``o1``, ``o3-mini``, ``azure/o3-mini``,
``azure/o_series/<deployment>``, ...); an Azure deployment named otherwise, such as
``azure/my-o3``, keeps it. Restrictions on a parameter's value are left to LiteLLM (see its
``drop_params``). A parameter listed in the request's ``allowed_openai_params`` (a list, or a
string with one name or a JSON list, sent as a list) is never dropped, and every other parameter
is kept: connection settings (``api_key``, ``api_base``, ``timeout``, ...), LiteLLM's own
(``mock_response``, ``metadata``, ``num_retries``, ...), ``stream``, and parameters this package
does not list (e.g. ``reasoning_effort``). If LiteLLM does not know the provider's parameters,
nothing is dropped.

**The messages are truncated** to the model's maximum input tokens: the
``MAX_INPUT_TOKENS_OVERRIDE`` environment variable if set, else ``max_input_tokens`` from
``litellm.get_model_info``, else a fallback (see :doc:`configuration`). Tokens are estimated from
the messages, as for ``max_tokens_per_minute``: tool definitions are not counted. The newest
non-system text is cut first, with one WARNING per truncated request; a request that cannot fit
fails with a ``ValueError`` (``None`` in the results) and is not sent. The full rule is in
:py:meth:`~llm_api_client.api_client.APIClient.truncate_to_max_context_tokens`.

Streaming
---------

Streaming is not supported. With ``stream=True``, the client returns LiteLLM's stream unread, and
the tracker counts it as one call with no tokens. Its history entry can keep the reply chunks and
LiteLLM's logging object, which holds the call's arguments, including those bound to
``client.api_call``: use ``keep_history=False`` with streams. Binding credentials keeps them out
of the history only for calls that do not stream.

History
-------

``client.history`` gets one entry per request passed to ``make_requests``, in request order, so
``make_requests_with_retries`` adds one per attempt. Each entry is a dict:

- ``request``: the caller's own request dict (not a copy), before sanitization;
- ``response``: the response as a dict, or ``None`` if the request failed or was not sent. The dict
  is its ``model_dump()`` (as ``{"value": ...}`` if that is not a dict); for a custom response, a
  mapping's items, or else its attributes, or else ``{"repr": repr(response)}``;
- ``content``: the text of the first choice, or ``None``;
- ``created_at``: the response's ``created`` time as ``"YYYY-MM-DD HH:MM:SS"`` (local time), or
  ``None``.

The history grows with every request. Use ``APIClient(keep_history=False)`` to keep nothing, or
``client.history.clear()``.

Usage tracking
--------------

.. code-block:: python

   print(client.tracker)          # summary, with the cost rounded to cents
   client.tracker.details         # dict: total_cost, total_prompt_tokens, num_api_calls, ...
   client.tracker.total_cost      # in USD, not rounded

The client books each successful call on its own tracker as the call returns: the cost LiteLLM
reports for it (0 for models without a price), its token usage and its response time. Failed calls
are not counted; calls that finish after a ``make_requests`` timeout are. While calls are being
booked, read ``details`` or ``str(tracker)`` for one consistent snapshot: separate property reads
may fall between two bookings.

A standalone :py:class:`~llm_api_client.api_tracker.APIUsageTracker` can count every LiteLLM call
of the process instead, through ``tracker.set_up_litellm_cost_tracking()``. The client itself does
not register a global LiteLLM callback, so on LiteLLM before about 1.115 a request's own
``success_callback`` may not be called while ``litellm.success_callback`` is empty.

Custom API call
---------------

``client.api_call`` (``litellm.completion`` by default) is called once per attempt that is sent
(not for a request that fails before it is sent), with the sanitized request as keyword arguments,
and returns the response. It can be replaced, for example
to bind credentials (see "Provider credentials" in :doc:`configuration`):

.. code-block:: python

   import functools

   client.api_call = functools.partial(client.api_call, api_key=my_key)

Keep ``api_base`` and ``custom_llm_provider`` in the request, since sanitization uses them to find
the provider. The tracker reads the cost from ``response._hidden_params["response_cost"]`` and the
tokens from ``response.usage`` (keys or attributes). A cost or token count that is missing counts
as 0, and so does a negative token count.
