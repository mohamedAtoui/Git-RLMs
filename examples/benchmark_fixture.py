"""Create a small, deterministic repository and answer key without model calls."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def create_fixture(destination: Path) -> None:
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    destination.mkdir(parents=True)

    def git(*args, author="Ada Example", date="2024-01-01T12:00:00+00:00"):
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": author,
            "GIT_COMMITTER_NAME": author,
            "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
            "GIT_AUTHOR_DATE": date,
            "GIT_COMMITTER_DATE": date,
        }
        subprocess.run(["git", *args], cwd=destination, env=env, check=True, capture_output=True)

    git("init", "-b", "main")
    (destination / "README.md").write_text("# Fixture calculator\nA two-function calculator.\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "Document calculator")
    (destination / "calculator.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n"
    )
    git("add", ".")
    git(
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "Add calculator operations",
        author="Bo Example",
        date="2024-01-02T12:00:00+00:00",
    )
    (destination / "test_calculator.py").write_text(
        "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    git("add", ".")
    git(
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "Test addition",
        date="2024-01-03T12:00:00+00:00",
    )
    cases = [
        {
            "id": "commits",
            "question": "How many commits are in HEAD history? Reply with only the integer.",
            "expected": "3",
        },
        {
            "id": "contributors",
            "question": "How many unique commit authors are there? Reply with only the integer.",
            "expected": "2",
        },
        {
            "id": "latest",
            "question": "What is the latest commit subject? Reply with only the exact subject.",
            "expected": "Test addition",
        },
        {
            "id": "author",
            "question": "Who introduced subtract? Reply with only the author's full name.",
            "expected": "Bo Example",
        },
    ]
    destination.with_suffix(".cases.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create_fixture(parser.parse_args().destination)
