"""Result types for Git-RLM."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionResult:
    """Result of a single REPL execution.

    Attributes:
        stdout: Captured standard output.
        stderr: Captured standard error.
        error: Exception message if execution failed.
        variables: Dictionary of variables in REPL scope after execution.
    """

    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    variables: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """Whether execution completed without error."""
        return self.error is None


@dataclass
class RLMResult:
    """Result of an RLM query.

    Attributes:
        answer: The final answer, if one was produced.
        error: Error message if query failed.
        total_cost_usd: Total cost in USD (root + sub-LLM calls).
        root_cost_usd: Cost of root LLM calls.
        sub_cost_usd: Cost of sub-LLM calls.
        total_tokens: Total tokens used (input + output).
        total_turns: Number of REPL interaction turns.
        total_sub_calls: Number of sub-LLM calls made.
        duration_seconds: Total execution time.
        trajectory: List of turn records for debugging/analysis.
    """

    answer: str | None
    error: str | None = None
    total_cost_usd: float = 0.0
    root_cost_usd: float = 0.0
    sub_cost_usd: float = 0.0
    total_tokens: int = 0
    total_turns: int = 0
    total_sub_calls: int = 0
    duration_seconds: float = 0.0
    trajectory: list[dict[str, Any]] | None = None

    @property
    def success(self) -> bool:
        """Whether the query completed successfully with an answer."""
        return self.answer is not None and self.error is None
