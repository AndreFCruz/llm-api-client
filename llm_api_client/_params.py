"""The OpenAI request params whose support depends on the model and provider.

Sanitization drops only these, when LiteLLM does not list them for the model; every other parameter is passed
through to the API call.
"""

MODEL_DEPENDENT_PARAMS = frozenset({
    "functions",
    "function_call",
    "temperature",
    "top_p",
    "n",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "user",
    "response_format",
    "seed",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "logprobs",
    "top_logprobs",
})
