"""Base LLM client interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """Response from an LLM call.

    Attributes:
        content: The generated text content.
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        cost_usd: Cost of this call in USD.
        model: Model that generated the response.
        raw_response: Raw response object from the API.
    """

    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    raw_response: Any = None


@dataclass
class LLMUsageStats:
    """Cumulative usage statistics for an LLM client.

    Attributes:
        total_input_tokens: Total input tokens across all calls.
        total_output_tokens: Total output tokens across all calls.
        total_cost_usd: Total cost in USD.
        call_count: Number of API calls made.
    """

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    call_count: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens (input + output)."""
        return self.total_input_tokens + self.total_output_tokens


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, model: str):
        """Initialize the client.

        Args:
            model: Model identifier to use.
        """
        self.model = model
        self.stats = LLMUsageStats()

    @abstractmethod
    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Generate a completion from the model.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            LLMResponse with generated content and usage info.
        """
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: Text to count tokens for.

        Returns:
            Number of tokens.
        """
        ...

    @property
    @abstractmethod
    def cost_per_1k_input(self) -> float:
        """Cost per 1000 input tokens in USD."""
        ...

    @property
    @abstractmethod
    def cost_per_1k_output(self) -> float:
        """Cost per 1000 output tokens in USD."""
        ...

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for given token counts.

        Args:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.

        Returns:
            Cost in USD.
        """
        input_cost = (input_tokens / 1000) * self.cost_per_1k_input
        output_cost = (output_tokens / 1000) * self.cost_per_1k_output
        return input_cost + output_cost

    def _update_stats(self, response: LLMResponse) -> None:
        """Update cumulative statistics from a response.

        Args:
            response: The LLM response to record.
        """
        self.stats.total_input_tokens += response.input_tokens
        self.stats.total_output_tokens += response.output_tokens
        self.stats.total_cost_usd += response.cost_usd
        self.stats.call_count += 1

    def reset_stats(self) -> None:
        """Reset cumulative statistics."""
        self.stats = LLMUsageStats()
