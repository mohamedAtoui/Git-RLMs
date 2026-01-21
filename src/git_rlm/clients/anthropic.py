"""Anthropic LLM client implementation."""

import os
import time

import anthropic
from anthropic import APIError, RateLimitError

from git_rlm.clients.base import BaseLLMClient, LLMResponse


# Pricing per 1000 tokens (as of 2024)
ANTHROPIC_PRICING = {
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-5-sonnet-latest": {"input": 0.003, "output": 0.015},
    "claude-3-5-haiku-20241022": {"input": 0.0008, "output": 0.004},
    "claude-3-5-haiku-latest": {"input": 0.0008, "output": 0.004},
    "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
    "claude-3-opus-latest": {"input": 0.015, "output": 0.075},
    "claude-3-sonnet-20240229": {"input": 0.003, "output": 0.015},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
    "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
    "claude-opus-4-5-20251101": {"input": 0.015, "output": 0.075},
}

# Model aliases
MODEL_ALIASES = {
    "claude-sonnet": "claude-3-5-sonnet-latest",
    "claude-haiku": "claude-3-5-haiku-latest",
    "claude-opus": "claude-3-opus-latest",
}


class AnthropicClient(BaseLLMClient):
    """Anthropic API client with retry logic and cost tracking."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        max_tokens: int = 4096,
    ):
        """Initialize Anthropic client.

        Args:
            model: Model to use (e.g., "claude-3-5-sonnet-latest").
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var).
            max_retries: Maximum number of retries on failure.
            retry_delay: Base delay between retries (exponential backoff).
            max_tokens: Maximum tokens to generate.
        """
        # Resolve model alias
        resolved_model = MODEL_ALIASES.get(model, model)
        super().__init__(resolved_model)

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY or pass api_key.")

        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Generate a completion using Anthropic API.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
                     First message with role='system' becomes the system prompt.

        Returns:
            LLMResponse with generated content and usage info.

        Raises:
            APIError: If all retries fail.
        """
        # Extract system message if present
        system_prompt = ""
        api_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                api_messages.append(msg)

        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt if system_prompt else anthropic.NOT_GIVEN,
                    messages=api_messages,  # type: ignore
                )

                content = ""
                for block in response.content:
                    if block.type == "text":
                        content += block.text

                input_tokens = response.usage.input_tokens
                output_tokens = response.usage.output_tokens
                cost = self.calculate_cost(input_tokens, output_tokens)

                llm_response = LLMResponse(
                    content=content,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost,
                    model=self.model,
                    raw_response=response,
                )

                self._update_stats(llm_response)
                return llm_response

            except RateLimitError as e:
                last_error = e
                delay = self.retry_delay * (2**attempt)
                time.sleep(delay)

            except APIError as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2**attempt)
                    time.sleep(delay)

        raise last_error or APIError("Unknown error occurred")

    def count_tokens(self, text: str) -> int:
        """Estimate token count for text.

        Note: This is an approximation. For exact counts, use the API.

        Args:
            text: Text to count tokens for.

        Returns:
            Estimated number of tokens.
        """
        # Rough approximation: ~4 characters per token for English
        # Claude's tokenizer is similar to GPT-4's but not identical
        return len(text) // 4

    @property
    def cost_per_1k_input(self) -> float:
        """Cost per 1000 input tokens in USD."""
        pricing = ANTHROPIC_PRICING.get(self.model, {"input": 0.003, "output": 0.015})
        return pricing["input"]

    @property
    def cost_per_1k_output(self) -> float:
        """Cost per 1000 output tokens in USD."""
        pricing = ANTHROPIC_PRICING.get(self.model, {"input": 0.003, "output": 0.015})
        return pricing["output"]
