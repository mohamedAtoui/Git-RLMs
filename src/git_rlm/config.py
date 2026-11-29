"""Configuration for Git-RLM."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GitRLMConfig:
    """Configuration for the GitRLM instance.

    Attributes:
        repo_path: Path to the git repository to analyze.
        root_model: Model to use for the main RLM loop.
        sub_model: Model to use for sub-LLM calls (llm_query).
        max_turns: Maximum number of REPL interaction turns.
        max_sub_calls: Maximum number of sub-LLM calls allowed.
        max_cost_usd: Maximum total cost in USD before stopping.
        timeout_seconds: Overall timeout for query execution.
        max_tool_output_chars: Maximum characters per tool output.
        log_trajectories: Whether to log execution trajectories.
        log_dir: Directory for trajectory logs.
    """

    repo_path: Path
    root_model: str = "gpt-4o"
    sub_model: str = "gpt-4o-mini"
    max_turns: int = 20
    max_sub_calls: int = 100
    max_cost_usd: float = 5.0
    timeout_seconds: int = 300
    execution_timeout_seconds: float = 30
    execution_memory_mb: int = 512
    max_tool_output_chars: int = 50000
    log_trajectories: bool = True
    log_dir: Path = field(default_factory=lambda: Path("./logs"))

    def __post_init__(self) -> None:
        """Validate and normalize configuration."""
        if isinstance(self.repo_path, str):
            self.repo_path = Path(self.repo_path)
        if isinstance(self.log_dir, str):
            self.log_dir = Path(self.log_dir)

        self.repo_path = self.repo_path.resolve()
        self.log_dir = self.log_dir.resolve()

        if not self.repo_path.exists():
            raise ValueError(f"Repository path does not exist: {self.repo_path}")
        if not (self.repo_path / ".git").exists():
            raise ValueError(f"Not a git repository: {self.repo_path}")
