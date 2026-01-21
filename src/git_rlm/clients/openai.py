"""OpenAI LLM client implementation."""

import os
import time
from typing import Any

import tiktoken
from openai import OpenAI, APIError, RateLimitError

from git_rlm.clients.base import BaseLLMClient, LLMResponse


# Pricing per 1000 tokens (as of 2024)
OPENAI_PRICING = {
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    "o1": {"input": 0.015, "output": 0.06},
    "o1-mini": {"input": 0.003, "output": 0.012},
    "o3-mini": {"input": 0.0011, "output": 0.0044},
}


class OpenAIClient(BaseLLMClient):
    """OpenAI API client with retry logic and cost tracking."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """Initialize OpenAI client.

        Args:
            model: Model to use (e.g., "gpt-4o", "gpt-4o-mini").
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
            max_retries: Maximum number of retries on failure.
            retry_delay: Base delay between retries (exponential backoff).
        """
        super().__init__(model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key.")

        self.client = OpenAI(api_key=self.api_key)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Get the appropriate tokenizer
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fall back to cl100k_base for newer models
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Generate a completion using OpenAI API.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            LLMResponse with generated content and usage info.

        Raises:
            APIError: If all retries fail.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore
                )

                content = response.choices[0].message.content or ""
                input_tokens = response.usage.prompt_tokens if response.usage else 0
                output_tokens = response.usage.completion_tokens if response.usage else 0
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
        """Count tokens in text using tiktoken.

        Args:
            text: Text to count tokens for.

        Returns:
            Number of tokens.
        """
        return len(self.encoding.encode(text))

    @property
    def cost_per_1k_input(self) -> float:
        """Cost per 1000 input tokens in USD."""
        pricing = OPENAI_PRICING.get(self.model, {"input": 0.01, "output": 0.03})
        return pricing["input"]

    @property
    def cost_per_1k_output(self) -> float:
        """Cost per 1000 output tokens in USD."""
        pricing = OPENAI_PRICING.get(self.model, {"input": 0.01, "output": 0.03})
        return pricing["output"]
