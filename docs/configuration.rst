Configuration
=============

Client limits
-------------

The :py:class:`~llm_api_client.api_client.APIClient` constructor takes:

- **max_requests_per_minute**: requests per minute (default 10,000); ``None`` for no limit.
- **max_tokens_per_minute**: prompt tokens per minute (default 2,000,000); ``None`` for no limit.
  Tokens are estimated by LiteLLM's token counter from the messages: tool definitions and
  completion tokens are not counted, and if the counter fails or times out, the estimate is the
  number of text characters / 3. A request with more tokens than the limit fails at once, without
  being sent.
- **max_delay_seconds**: the most a request waits for the rate limiters (default 300; see
  "Rate limiting"); then it fails without being sent. ``None`` waits indefinitely.
- **max_workers**: the thread pool size. Defaults to ``max_requests_per_minute``, or
  ``CPU count * 20`` if there is no requests-per-minute limit, and is capped at the number of
  requests in each call (``make_requests`` can also override it). With the defaults, a batch of
  5,000 requests can start up to 5,000 worker threads.
- **keep_history**: whether to keep requests and responses in ``client.history`` (default
  ``True``).

The rate limits must be positive integers or ``None``, and ``max_delay_seconds`` a finite
non-negative number or ``None``; other values raise ``ValueError``.

Rate limiting
-------------

Each client has its own limiters (``pyrate-limiter``), with a sliding one-minute window. They do
not spread requests evenly: requests go out at once until the minute's limit is reached, and later
requests wait until the oldest ones leave the window. A provider that also checks shorter windows
may still reject such a burst.

A request has one deadline for both limiters: the earlier of ``max_delay_seconds`` after it starts
waiting and the ``make_requests`` timeout. With ``max_delay_seconds=0``, each limiter is tried once
without waiting, so a request may fail while another thread holds the limiter's lock. After an
interrupt (``KeyboardInterrupt``), requests not yet sent are never sent, and threads waiting on a
limiter stop within about a second.

A request takes its requests-per-minute slot before it waits for tokens. A request that then fails
without being sent (``max_delay_seconds``, a timeout or an interrupt) still uses its slot for the
rest of the minute, and one that waits long for tokens can be sent after its slot has left the
window, so more than ``max_requests_per_minute`` requests may be sent within a minute.

Background threads
------------------

- ``make_requests`` runs the requests on a pool of up to ``max_workers`` threads. A batch that
  finishes in time joins them; after a timeout or an interrupt, the requests still being
  sanitized, counted, sent, booked or logged go on running on them (see "Timeouts" in
  :doc:`usage`).
- Each token count (for truncation and for the tokens-per-minute limit) runs on a short-lived
  daemon thread, so that its ``timeout`` holds. A request cut off while it is sanitized, or while
  its tokens are counted for the tokens-per-minute limit, is not sent and takes no rate-limit
  slot, but that step may finish in the background.
- Each limiter runs a ``pyrate-limiter`` daemon thread, which stops within about 10 seconds after
  the client is garbage-collected.

Environment variables
---------------------

- **MAX_CONTEXT_TOKENS_FALLBACK**: the maximum input tokens used for truncation when LiteLLM has
  no information on the model (default: 100000). It is read once, when ``llm_api_client`` is
  imported.
- **MAX_INPUT_TOKENS_OVERRIDE**: if set to an integer, the maximum input tokens used for
  truncation for every model, instead of the value reported by LiteLLM. It is read each time a
  request is sanitized.

Provider credentials
--------------------

Credentials passed in a request (such as ``api_key``) are kept in the history and in the DEBUG
logs; bind them to ``client.api_call`` instead (see "Custom API call", and for streams
"Streaming", in :doc:`usage`). LiteLLM still receives them, and logs its arguments at DEBUG, so
enable DEBUG only for the ``llm_api_client`` loggers.

Logging
-------

The library uses the standard ``logging`` module, with the loggers ``llm_api_client.api_client``
and ``llm_api_client.api_tracker``. Configure it at application startup:

.. code-block:: python

   import logging
   logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

The levels used ("once" means once per client):

- **ERROR**: each failed request (exception type, status code, provider and message; a provider's
  message may quote the request), each API call that returned ``None``, a ``make_requests``
  timeout, the requests still failing after the last retry, the parameters dropped by sanitization
  (once per model and set of parameters), a token count that timed out, and a call the tracker
  could not book or log.
- **WARNING**: each truncated request, each retry round, a token count that failed, a call cost
  that is not a number (counted as 0), an environment variable that is not an integer, and, once
  per model, a model whose parameters or context size LiteLLM does not know.
- **DEBUG**: every request and response in full, rate-limiter waits, and each tracked call
  (``API response: {...}`` on ``llm_api_client.api_tracker``, with its tokens, times and the
  response as a dict). Before 0.2.0, this line was logged at INFO on the root logger.

Creating a client removes the handlers of LiteLLM's ``LiteLLM`` logger, so that its messages go
to the root logger's handlers. For a model name LiteLLM does not recognise, LiteLLM prints a
provider-list banner to stdout, outside ``logging``; set ``litellm.suppress_debug_info = True`` to
silence it.
