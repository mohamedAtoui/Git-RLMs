"""Benchmark comparing RLM vs standard (non-RLM) LLM approaches.

This module provides tools to compare:
1. RLM approach: Interactive REPL-based exploration with sub-LLM calls
2. Standard approach: Single-shot prompting with pre-fetched context

The comparison helps understand when RLM provides benefits over traditional prompting.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from git_rlm.clients import create_client
from git_rlm.config import GitRLMConfig
from git_rlm.prompts import build_baseline_prompt
from git_rlm.rlm import GitRLM
from git_rlm.tools import GitTools


@dataclass(frozen=True)
class BenchmarkCase:
    """A frozen question with an exact, externally verifiable answer."""

    id: str
    question: str
    expected: str


def grade_answer(answer: str | None, expected: str) -> bool:
    """Exact text after whitespace/case normalization; no model-based grading."""
    return (
        answer is not None
        and " ".join(answer.split()).casefold() == " ".join(expected.split()).casefold()
    )


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run.

    Attributes:
        query: The question asked.
        method: "rlm" or "baseline".
        answer: The generated answer.
        success: Whether an answer was produced.
        cost_usd: Total cost in USD.
        tokens: Total tokens used.
        duration_seconds: Execution time.
        turns: Number of turns (RLM only).
        sub_calls: Number of sub-LLM calls (RLM only).
        error: Error message if failed.
    """

    query: str
    method: str
    answer: str | None
    success: bool
    cost_usd: float
    tokens: int
    duration_seconds: float
    turns: int = 0
    sub_calls: int = 0
    error: str | None = None
    correct: bool | None = None
    case_id: str | None = None
    expected: str | None = None


@dataclass
class ComparisonResult:
    """Result comparing RLM vs baseline on a single query.

    Attributes:
        query: The question asked.
        rlm_result: Result from RLM approach.
        baseline_result: Result from baseline approach.
        cost_ratio: RLM cost / baseline cost.
        token_ratio: RLM tokens / baseline tokens.
        time_ratio: RLM time / baseline time.
    """

    query: str
    rlm_result: BenchmarkResult
    baseline_result: BenchmarkResult

    @property
    def cost_ratio(self) -> float:
        """RLM cost / baseline cost."""
        if self.baseline_result.cost_usd == 0:
            return float("inf")
        return self.rlm_result.cost_usd / self.baseline_result.cost_usd

    @property
    def token_ratio(self) -> float:
        """RLM tokens / baseline tokens."""
        if self.baseline_result.tokens == 0:
            return float("inf")
        return self.rlm_result.tokens / self.baseline_result.tokens

    @property
    def time_ratio(self) -> float:
        """RLM time / baseline time."""
        if self.baseline_result.duration_seconds == 0:
            return float("inf")
        return self.rlm_result.duration_seconds / self.baseline_result.duration_seconds


class BaselineLLM:
    """Standard (non-RLM) LLM approach for git repository analysis.

    This approach pre-fetches repository context and sends it all in a single
    prompt, rather than allowing interactive exploration.
    """

    def __init__(
        self,
        repo_path: Path,
        model: str = "gpt-4o",
        max_context_chars: int = 100000,
    ):
        """Initialize baseline LLM.

        Args:
            repo_path: Path to the git repository.
            model: Model to use for completion.
            max_context_chars: Maximum characters of context to include.
        """
        self.repo_path = repo_path
        self.tools = GitTools(repo_path)
        self.client = create_client(model)
        self.max_context_chars = max_context_chars

    def query(self, user_query: str) -> BenchmarkResult:
        """Answer a question using standard single-shot prompting.

        Args:
            user_query: The question to answer.

        Returns:
            BenchmarkResult with answer and statistics.
        """
        start_time = time.time()
        self.client.reset_stats()

        try:
            # Gather context
            repo_stats = self._get_repo_stats()
            recent_commits = self._get_recent_commits()
            file_structure = self._get_file_structure()
            additional_context = self._get_relevant_context(user_query)

            # Build prompt
            prompt = build_baseline_prompt(
                repo_path=str(self.repo_path),
                repo_stats=repo_stats,
                recent_commits=recent_commits,
                file_structure=file_structure,
                additional_context=additional_context,
                user_query=user_query,
            )

            # Send to LLM
            messages = [{"role": "user", "content": prompt}]
            response = self.client.complete(messages)

            duration = time.time() - start_time

            return BenchmarkResult(
                query=user_query,
                method="baseline",
                answer=response.content,
                success=True,
                cost_usd=self.client.stats.total_cost_usd,
                tokens=self.client.stats.total_tokens,
                duration_seconds=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            return BenchmarkResult(
                query=user_query,
                method="baseline",
                answer=None,
                success=False,
                cost_usd=self.client.stats.total_cost_usd,
                tokens=self.client.stats.total_tokens,
                duration_seconds=duration,
                error=str(e),
            )

    def _get_repo_stats(self) -> dict[str, str]:
        """Get repository statistics."""
        try:
            stats_output = self.tools.get_repo_stats()
            stats = {}
            for line in stats_output.split("\n"):
                if ":" in line and not line.startswith(" "):
                    key, value = line.split(":", 1)
                    key = key.strip().lower().replace(" ", "_")
                    stats[key] = value.strip()
            return stats
        except Exception:
            return {}

    def _get_recent_commits(self, n: int = 50) -> str:
        """Get recent commit log."""
        try:
            return self.tools.git_log(n=n)
        except Exception:
            return "Unable to retrieve commit log"

    def _get_file_structure(self) -> str:
        """Get file listing."""
        try:
            files = self.tools.list_files()
            # Truncate if too long
            if len(files) > 10000:
                lines = files.split("\n")
                files = "\n".join(lines[:200]) + f"\n... and {len(lines) - 200} more files"
            return files
        except Exception:
            return "Unable to retrieve file structure"

    def _get_relevant_context(self, query: str) -> str:
        """Try to get context relevant to the query.

        This is a simple heuristic approach - just search for keywords.
        """
        context_parts = []

        # Extract potential search terms from query
        words = query.lower().split()
        search_terms = [
            w
            for w in words
            if len(w) > 4
            and w
            not in {
                "about",
                "would",
                "could",
                "should",
                "which",
                "where",
                "there",
                "their",
                "these",
                "those",
                "what's",
                "when's",
            }
        ]

        # Search for each term
        for term in search_terms[:3]:  # Limit to 3 searches
            try:
                results = self.tools.search_code(term, max_results=10)
                if results and "No matches" not in results:
                    context_parts.append(f"Search results for '{term}':\n{results}")
            except Exception:
                pass

        # Join and truncate
        context = "\n\n".join(context_parts)
        if len(context) > 20000:
            context = context[:20000] + "\n[Context truncated]"

        return context if context else "No additional context available"


class Benchmark:
    """Benchmark harness for comparing RLM vs baseline approaches."""

    def __init__(
        self,
        repo_path: Path,
        model: str = "gpt-4o",
        sub_model: str = "gpt-4o-mini",
        output_dir: Path | None = None,
    ):
        """Initialize benchmark.

        Args:
            repo_path: Path to the git repository.
            model: Model to use for both RLM and baseline.
            sub_model: Sub-model for RLM llm_query() calls.
            output_dir: Directory to save benchmark results.
        """
        self.repo_path = Path(repo_path).resolve()
        self.model = model
        self.sub_model = sub_model
        self.output_dir = output_dir or Path("./benchmark_results")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize approaches
        self.rlm_config = GitRLMConfig(
            repo_path=self.repo_path,
            root_model=model,
            sub_model=sub_model,
            log_trajectories=False,
        )
        self.baseline = BaselineLLM(self.repo_path, model=model)

    def run_single(self, query: str, case: BenchmarkCase | None = None) -> ComparisonResult:
        """Run a single comparison between RLM and baseline.

        Args:
            query: The question to ask.

        Returns:
            ComparisonResult with both results.
        """
        # Run RLM
        rlm = GitRLM(self.rlm_config)
        rlm_raw = rlm.query(query)
        rlm_result = BenchmarkResult(
            query=query,
            method="rlm",
            answer=rlm_raw.answer,
            success=rlm_raw.success,
            cost_usd=rlm_raw.total_cost_usd,
            tokens=rlm_raw.total_tokens,
            duration_seconds=rlm_raw.duration_seconds,
            turns=rlm_raw.total_turns,
            sub_calls=rlm_raw.total_sub_calls,
            error=rlm_raw.error,
        )

        # Run baseline
        baseline_result = self.baseline.query(query)
        if case is not None:
            for result in (rlm_result, baseline_result):
                result.case_id = case.id
                result.expected = case.expected
                result.correct = result.success and grade_answer(result.answer, case.expected)

        return ComparisonResult(
            query=query,
            rlm_result=rlm_result,
            baseline_result=baseline_result,
        )

    def run_cases(self, cases: list[BenchmarkCase]) -> list[ComparisonResult]:
        """Run a fixed answer-key benchmark and save correctness separately."""
        if len({case.id for case in cases}) != len(cases):
            raise ValueError("Benchmark case IDs must be unique")
        results = [self.run_single(case.question, case=case) for case in cases]
        self._save_results(results)
        return results

    def run_batch(
        self,
        queries: list[str],
        save_results: bool = True,
    ) -> list[ComparisonResult]:
        """Run benchmark on multiple queries.

        Args:
            queries: List of questions to ask.
            save_results: Whether to save results to file.

        Returns:
            List of ComparisonResults.
        """
        results = []
        for i, query in enumerate(queries, 1):
            print(f"Running query {i}/{len(queries)}: {query[:50]}...")
            result = self.run_single(query)
            results.append(result)
            print(f"  RLM: ${result.rlm_result.cost_usd:.4f}, {result.rlm_result.tokens} tokens")
            print(
                f"  Baseline: ${result.baseline_result.cost_usd:.4f}, "
                f"{result.baseline_result.tokens} tokens"
            )

        if save_results:
            self._save_results(results)

        return results

    def _save_results(self, results: list[ComparisonResult]) -> Path:
        """Save benchmark results to file.

        Args:
            results: List of comparison results.

        Returns:
            Path to the saved file.
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"benchmark_{timestamp}.json"

        data = {
            "metadata": {
                "repo_path": str(self.repo_path),
                "model": self.model,
                "sub_model": self.sub_model,
                "timestamp": timestamp,
                "num_queries": len(results),
            },
            "summary": self._calculate_summary(results),
            "results": [
                {
                    "query": r.query,
                    "rlm": {
                        "answer": r.rlm_result.answer,
                        "success": r.rlm_result.success,
                        "execution_success": r.rlm_result.success,
                        "correct": r.rlm_result.correct,
                        "case_id": r.rlm_result.case_id,
                        "expected": r.rlm_result.expected,
                        "cost_usd": r.rlm_result.cost_usd,
                        "tokens": r.rlm_result.tokens,
                        "duration_seconds": r.rlm_result.duration_seconds,
                        "turns": r.rlm_result.turns,
                        "sub_calls": r.rlm_result.sub_calls,
                        "error": r.rlm_result.error,
                    },
                    "baseline": {
                        "answer": r.baseline_result.answer,
                        "success": r.baseline_result.success,
                        "execution_success": r.baseline_result.success,
                        "correct": r.baseline_result.correct,
                        "case_id": r.baseline_result.case_id,
                        "expected": r.baseline_result.expected,
                        "cost_usd": r.baseline_result.cost_usd,
                        "tokens": r.baseline_result.tokens,
                        "duration_seconds": r.baseline_result.duration_seconds,
                        "error": r.baseline_result.error,
                    },
                    "ratios": {
                        "cost": r.cost_ratio,
                        "tokens": r.token_ratio,
                        "time": r.time_ratio,
                    },
                }
                for r in results
            ],
        }

        with open(output_file, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Results saved to: {output_file}")
        return output_file

    def _calculate_summary(self, results: list[ComparisonResult]) -> dict[str, Any]:
        """Calculate summary statistics."""
        if not results:
            return {}

        rlm_costs = [r.rlm_result.cost_usd for r in results]
        baseline_costs = [r.baseline_result.cost_usd for r in results]
        rlm_tokens = [r.rlm_result.tokens for r in results]
        baseline_tokens = [r.baseline_result.tokens for r in results]
        rlm_times = [r.rlm_result.duration_seconds for r in results]
        baseline_times = [r.baseline_result.duration_seconds for r in results]

        def correctness(method):
            graded = [
                getattr(result, method + "_result")
                for result in results
                if getattr(result, method + "_result").correct is not None
            ]
            hits = sum(result.correct for result in graded)
            return {
                "n_graded": len(graded),
                "n_correct": hits,
                "accuracy": hits / len(graded) if graded else None,
            }

        return {
            "rlm": {
                **correctness("rlm"),
                "total_cost": sum(rlm_costs),
                "avg_cost": sum(rlm_costs) / len(rlm_costs),
                "total_tokens": sum(rlm_tokens),
                "avg_tokens": sum(rlm_tokens) / len(rlm_tokens),
                "avg_duration": sum(rlm_times) / len(rlm_times),
                "success_rate": sum(1 for r in results if r.rlm_result.success) / len(results),
                "avg_turns": sum(r.rlm_result.turns for r in results) / len(results),
                "avg_sub_calls": sum(r.rlm_result.sub_calls for r in results) / len(results),
            },
            "baseline": {
                **correctness("baseline"),
                "total_cost": sum(baseline_costs),
                "avg_cost": sum(baseline_costs) / len(baseline_costs),
                "total_tokens": sum(baseline_tokens),
                "avg_tokens": sum(baseline_tokens) / len(baseline_tokens),
                "avg_duration": sum(baseline_times) / len(baseline_times),
                "success_rate": sum(1 for r in results if r.baseline_result.success) / len(results),
            },
            "ratios": {
                "avg_cost_ratio": sum(r.cost_ratio for r in results) / len(results),
                "avg_token_ratio": sum(r.token_ratio for r in results) / len(results),
                "avg_time_ratio": sum(r.time_ratio for r in results) / len(results),
            },
        }

    @staticmethod
    def format_comparison(result: ComparisonResult) -> str:
        """Format a comparison result for display.

        Args:
            result: The comparison result to format.

        Returns:
            Formatted string.
        """
        lines = [
            f"Query: {result.query}",
            "",
            "RLM Result:",
            f"  Success: {result.rlm_result.success}",
            f"  Cost: ${result.rlm_result.cost_usd:.4f}",
            f"  Tokens: {result.rlm_result.tokens:,}",
            f"  Duration: {result.rlm_result.duration_seconds:.1f}s",
            f"  Turns: {result.rlm_result.turns}",
            f"  Sub-calls: {result.rlm_result.sub_calls}",
            "",
            "Baseline Result:",
            f"  Success: {result.baseline_result.success}",
            f"  Cost: ${result.baseline_result.cost_usd:.4f}",
            f"  Tokens: {result.baseline_result.tokens:,}",
            f"  Duration: {result.baseline_result.duration_seconds:.1f}s",
            "",
            "Comparison (RLM / Baseline):",
            f"  Cost ratio: {result.cost_ratio:.2f}x",
            f"  Token ratio: {result.token_ratio:.2f}x",
            f"  Time ratio: {result.time_ratio:.2f}x",
        ]
        return "\n".join(lines)


# Sample queries for benchmarking
SAMPLE_QUERIES = [
    "How many contributors does this repository have?",
    "What was the most recent commit about?",
    "What programming languages are used in this project?",
    "Who has made the most commits to this repository?",
    "What are the main directories in this project?",
    "Has there been any activity in the last week?",
    "What is the purpose of this repository based on its contents?",
    "Are there any test files in this repository?",
    "What dependencies does this project have?",
    "When was this repository first created?",
]


def run_quick_benchmark(repo_path: str | Path, model: str = "gpt-4o") -> None:
    """Run a quick benchmark with sample queries.

    Args:
        repo_path: Path to the repository.
        model: Model to use.
    """
    benchmark = Benchmark(Path(repo_path), model=model)
    results = benchmark.run_batch(SAMPLE_QUERIES[:3])

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for result in results:
        print("\n" + "-" * 40)
        print(Benchmark.format_comparison(result))
