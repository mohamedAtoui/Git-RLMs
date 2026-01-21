"""LLM client implementations."""

from git_rlm.clients.base import BaseLLMClient, LLMResponse, LLMUsageStats
from git_rlm.clients.openai import OpenAIClient
from git_rlm.clients.anthropic import AnthropicClient


def create_client(model: str, **kwargs) -> BaseLLMClient:
    """Create an LLM client for the specified model.

    Args:
        model: Model identifier. Supported formats:
            - OpenAI: "gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1", "o1-mini"
            - Anthropic: "claude-3-5-sonnet-latest", "claude-sonnet", "claude-haiku"
        **kwargs: Additional arguments passed to the client constructor.

    Returns:
        Configured LLM client.

    Raises:
        ValueError: If model is not recognized.
    """
    model_lower = model.lower()

    # OpenAI models
    if any(
        prefix in model_lower
        for prefix in ["gpt-", "o1", "o3", "text-", "davinci", "curie", "babbage", "ada"]
    ):
        return OpenAIClient(model=model, **kwargs)

    # Anthropic models
    if "claude" in model_lower:
        return AnthropicClient(model=model, **kwargs)

    raise ValueError(
        f"Unknown model: {model}. "
        "Supported prefixes: gpt-, o1, o3, claude-"
    )


__all__ = [
    "BaseLLMClient",
    "LLMResponse",
    "LLMUsageStats",
    "OpenAIClient",
    "AnthropicClient",
    "create_client",
]
