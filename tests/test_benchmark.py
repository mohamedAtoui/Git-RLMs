"""Answer-key grading must not confuse a completed request with a correct answer."""

import importlib.util
import json
import subprocess
from pathlib import Path

from git_rlm.benchmark import Benchmark, BenchmarkResult, ComparisonResult, grade_answer


def test_exact_grading():
    assert grade_answer("  Bo   Example\n", "Bo Example")
    assert not grade_answer("Not Bo Example", "Bo Example")
    assert not grade_answer(None, "3")
    assert not grade_answer("13", "3")


def test_summary_counts_failed_and_wrong_answers():
    def result(success, correct):
        return BenchmarkResult("question", "rlm", "wrong", success, 1, 1, 1, correct=correct)

    cases = [
        ComparisonResult("q", result(True, False), result(True, True)),
        ComparisonResult("q", result(False, False), result(True, False)),
    ]
    summary = Benchmark.__new__(Benchmark)._calculate_summary(cases)
    assert summary["rlm"]["success_rate"] == 0.5
    assert summary["rlm"]["accuracy"] == 0
    assert summary["baseline"]["accuracy"] == 0.5
    assert summary["rlm"]["n_graded"] == 2


def test_fixture_matches_git_history(tmp_path):
    path = Path(__file__).parents[1] / "examples/benchmark_fixture.py"
    spec = importlib.util.spec_from_file_location("fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / "fixture"
    module.create_fixture(destination)
    count = subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"], cwd=destination, text=True
    ).strip()
    cases = json.loads(destination.with_suffix(".cases.json").read_text())
    assert cases[0]["expected"] == count == "3"
