"""Trajectory logging for Git-RLM."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class RLMLogger:
    """Logger for recording RLM execution trajectories.

    Logs are stored in JSONL format, with one JSON object per line.
    Each query session produces a single log entry with all turns.
    """

    def __init__(self, log_dir: Path):
        """Initialize the logger.

        Args:
            log_dir: Directory to store log files.
        """
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Current session state
        self.session_id: str | None = None
        self.session_start: datetime | None = None
        self.turns: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}

    def start_session(
        self,
        query: str,
        repo_path: str,
        config: dict[str, Any],
    ) -> str:
        """Start a new logging session.

        Args:
            query: The user's query.
            repo_path: Path to the repository.
            config: Configuration used for this query.

        Returns:
            Session ID.
        """
        self.session_start = datetime.now()
        self.session_id = self.session_start.strftime("%Y%m%d_%H%M%S_%f")
        self.turns = []
        self.metadata = {
            "session_id": self.session_id,
            "query": query,
            "repo_path": repo_path,
            "config": config,
            "start_time": self.session_start.isoformat(),
        }
        return self.session_id

    def log_turn(
        self,
        turn_number: int,
        llm_response: str,
        code_blocks: list[str],
        execution_results: list[dict[str, Any]],
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Log a single turn of the RLM loop.

        Args:
            turn_number: Turn number (0-indexed).
            llm_response: The LLM's raw response.
            code_blocks: Code blocks extracted from response.
            execution_results: Results of executing each code block.
            input_tokens: Tokens used for input this turn.
            output_tokens: Tokens generated this turn.
            cost_usd: Cost of this turn.
        """
        turn_data = {
            "turn": turn_number,
            "timestamp": datetime.now().isoformat(),
            "llm_response": llm_response,
            "code_blocks": code_blocks,
            "execution_results": execution_results,
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
            },
            "cost_usd": cost_usd,
        }
        self.turns.append(turn_data)

    def log_sub_call(
        self,
        turn_number: int,
        prompt: str,
        response: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Log a sub-LLM call.

        Args:
            turn_number: Turn number when sub-call was made.
            prompt: Prompt sent to sub-LLM.
            response: Response from sub-LLM.
            input_tokens: Input tokens for sub-call.
            output_tokens: Output tokens for sub-call.
            cost_usd: Cost of sub-call.
        """
        sub_call_data = {
            "type": "sub_call",
            "turn": turn_number,
            "timestamp": datetime.now().isoformat(),
            "prompt": prompt[:5000] if len(prompt) > 5000 else prompt,  # Truncate long prompts
            "response": response[:5000] if len(response) > 5000 else response,
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
            },
            "cost_usd": cost_usd,
        }
        self.turns.append(sub_call_data)

    def end_session(
        self,
        answer: str | None,
        error: str | None,
        total_cost_usd: float,
        total_tokens: int,
        total_turns: int,
        total_sub_calls: int,
    ) -> Path:
        """End the session and write log to file.

        Args:
            answer: Final answer, if any.
            error: Error message, if any.
            total_cost_usd: Total cost in USD.
            total_tokens: Total tokens used.
            total_turns: Number of turns.
            total_sub_calls: Number of sub-LLM calls.

        Returns:
            Path to the log file.
        """
        end_time = datetime.now()
        duration = (end_time - self.session_start).total_seconds() if self.session_start else 0

        log_entry = {
            **self.metadata,
            "end_time": end_time.isoformat(),
            "duration_seconds": duration,
            "result": {
                "answer": answer,
                "error": error,
            },
            "totals": {
                "cost_usd": total_cost_usd,
                "tokens": total_tokens,
                "turns": total_turns,
                "sub_calls": total_sub_calls,
            },
            "turns": self.turns,
        }

        # Write to log file
        log_file = self.log_dir / f"trajectory_{self.session_id}.jsonl"
        with open(log_file, "w") as f:
            f.write(json.dumps(log_entry, indent=2))

        return log_file

    def get_trajectory(self) -> list[dict[str, Any]]:
        """Get the current trajectory.

        Returns:
            List of turn records.
        """
        return self.turns.copy()


def load_trajectory(log_file: Path) -> dict[str, Any]:
    """Load a trajectory from a log file.

    Args:
        log_file: Path to the log file.

    Returns:
        Trajectory data.
    """
    with open(log_file) as f:
        return json.loads(f.read())


def list_trajectories(log_dir: Path) -> list[Path]:
    """List all trajectory files in a directory.

    Args:
        log_dir: Directory containing log files.

    Returns:
        List of log file paths, sorted by modification time.
    """
    files = list(log_dir.glob("trajectory_*.jsonl"))
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
