"""Git tools for repository exploration."""

import fnmatch
import os
import re
import subprocess
from pathlib import Path
from typing import Any


class GitTools:
    """Safe wrappers around git commands with output truncation and timeout handling."""

    DEFAULT_TIMEOUT = 30  # seconds
    DEFAULT_MAX_OUTPUT = 50000  # characters

    def __init__(
        self,
        repo_path: Path,
        max_output_chars: int = DEFAULT_MAX_OUTPUT,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        """Initialize GitTools.

        Args:
            repo_path: Path to the git repository.
            max_output_chars: Maximum characters per tool output.
            timeout: Timeout in seconds for each command.
        """
        self.repo_path = repo_path.resolve()
        self.max_output_chars = max_output_chars
        self.timeout = timeout

        if not (self.repo_path / ".git").exists():
            raise ValueError(f"Not a git repository: {self.repo_path}")

    def _run_command(
        self,
        cmd: list[str],
        timeout: int | None = None,
        max_output: int | None = None,
    ) -> str:
        """Run a command and return truncated output.

        Args:
            cmd: Command and arguments to run.
            timeout: Timeout in seconds (uses default if None).
            max_output: Maximum output characters (uses default if None).

        Returns:
            Command output, possibly truncated.

        Raises:
            RuntimeError: If command fails or times out.
        """
        timeout = timeout or self.timeout
        max_output = max_output or self.max_output_chars

        try:
            result = subprocess.run(
                cmd,
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={
                    "PATH": os.defpath,
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_OPTIONAL_LOCKS": "0",
                },
            )

            output = result.stdout
            if result.returncode != 0 and result.stderr:
                output = f"Error: {result.stderr.strip()}\n{output}"

            if len(output) > max_output:
                output = output[:max_output] + f"\n\n[Output truncated at {max_output} chars]"

            return output

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
        except Exception as e:
            raise RuntimeError(f"Command failed: {e}")

    def _sanitize_path(self, path: str | None) -> str | None:
        """Sanitize a path to prevent directory traversal.

        Args:
            path: Path to sanitize.

        Returns:
            Sanitized path or None.

        Raises:
            ValueError: If path attempts directory traversal.
        """
        if path is None:
            return None

        candidate = Path(path)
        resolved = (self.repo_path / candidate).resolve()
        try:
            relative = resolved.relative_to(self.repo_path)
        except ValueError as exc:
            raise ValueError(f"Invalid path outside repository: {path}") from exc
        return relative.as_posix()

    # ==================== Priority 1: Core Tools ====================

    def git_log(
        self,
        n: int = 20,
        path: str | None = None,
        author: str | None = None,
        since: str | None = None,
        until: str | None = None,
        grep: str | None = None,
    ) -> str:
        """Get commit history.

        Args:
            n: Number of commits to return (default 20).
            path: Filter commits affecting this path.
            author: Filter by author name/email.
            since: Show commits after this date (e.g., "2024-01-01").
            until: Show commits before this date.
            grep: Filter commits with message matching pattern.

        Returns:
            Formatted commit log.
        """
        path = self._sanitize_path(path)

        cmd = [
            "git",
            "log",
            f"-{n}",
            "--format=%H|%an|%ae|%ad|%s",
            "--date=short",
        ]

        if author:
            cmd.extend(["--author", author])
        if since:
            cmd.extend(["--since", since])
        if until:
            cmd.extend(["--until", until])
        if grep:
            cmd.extend(["--grep", grep])
        if path:
            cmd.extend(["--", path])

        output = self._run_command(cmd)

        # Format output nicely
        lines = output.strip().split("\n")
        formatted = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split("|", 4)
            if len(parts) == 5:
                hash_short = parts[0][:8]
                author_name = parts[1]
                date = parts[3]
                subject = parts[4]
                formatted.append(f"{hash_short} {date} {author_name}: {subject}")
            else:
                formatted.append(line)

        return "\n".join(formatted)

    def git_show(self, commit_hash: str) -> str:
        """Show commit details and diff.

        Args:
            commit_hash: The commit hash (full or short).

        Returns:
            Commit details and diff.
        """
        # Validate commit hash format
        if not re.match(r"^[a-fA-F0-9]{4,40}$", commit_hash):
            raise ValueError(f"Invalid commit hash: {commit_hash}")

        cmd = ["git", "show", "--no-ext-diff", "--no-textconv", commit_hash, "--stat", "--patch"]
        return self._run_command(cmd)

    def git_diff(
        self,
        ref1: str,
        ref2: str | None = None,
        path: str | None = None,
    ) -> str:
        """Compare changes between refs.

        Args:
            ref1: First reference (commit, branch, tag).
            ref2: Second reference (default: working tree).
            path: Limit diff to this path.

        Returns:
            Diff output.
        """
        path = self._sanitize_path(path)

        for ref in (ref1, ref2):
            if ref is not None and (ref.startswith("-") or not re.fullmatch(r"[\w./@~^{}-]+", ref)):
                raise ValueError(f"Invalid git reference: {ref}")
        cmd = ["git", "diff", "--no-ext-diff", "--no-textconv", ref1]
        if ref2:
            cmd.append(ref2)
        if path:
            cmd.extend(["--", path])

        return self._run_command(cmd)

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read current file contents.

        Args:
            path: Path to file relative to repo root.
            start_line: Start line number (1-indexed).
            end_line: End line number (1-indexed, inclusive).

        Returns:
            File contents, possibly with line range.
        """
        path = self._sanitize_path(path)
        if path is None:
            raise ValueError("Path is required")

        file_path = self.repo_path / path
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not file_path.is_file():
            raise ValueError(f"Not a file: {path}")

        # Security check
        if not file_path.resolve().is_relative_to(self.repo_path):
            raise ValueError(f"Path outside repository: {path}")

        content = file_path.read_text(errors="replace")
        lines = content.split("\n")

        if start_line is not None or end_line is not None:
            start_idx = (start_line - 1) if start_line else 0
            end_idx = end_line if end_line else len(lines)
            lines = lines[start_idx:end_idx]

            # Add line numbers
            numbered_lines = []
            for i, line in enumerate(lines, start=start_idx + 1):
                numbered_lines.append(f"{i:4d}: {line}")
            content = "\n".join(numbered_lines)
        else:
            content = "\n".join(lines)

        if len(content) > self.max_output_chars:
            content = (
                content[: self.max_output_chars]
                + f"\n\n[Truncated at {self.max_output_chars} chars]"
            )

        return content

    def search_code(
        self,
        pattern: str,
        path: str | None = None,
        file_type: str | None = None,
        max_results: int = 50,
    ) -> str:
        """Search codebase with grep-style matching.

        Args:
            pattern: Regex pattern to search for.
            path: Limit search to this path.
            file_type: Filter by file extension (e.g., "py", "js").
            max_results: Maximum number of results to return.

        Returns:
            Search results with file:line:content format.
        """
        path = self._sanitize_path(path)

        cmd = ["git", "grep", "-n", "-I", "--no-color", "-e", pattern]

        if path:
            cmd.extend(["--", path])
        elif file_type:
            cmd.extend(["--", f"*.{file_type}"])

        try:
            output = self._run_command(cmd)
        except RuntimeError as e:
            if "Error:" in str(e):
                return "No matches found."
            raise

        # Limit results
        lines = output.strip().split("\n")
        if len(lines) > max_results:
            lines = lines[:max_results]
            lines.append(f"\n[Showing {max_results} of many matches]")

        return "\n".join(lines)

    # ==================== Priority 2: Secondary Tools ====================

    def git_blame(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Show line-by-line authorship.

        Args:
            path: Path to file relative to repo root.
            start_line: Start line number.
            end_line: End line number.

        Returns:
            Blame output with commit, author, and line content.
        """
        path = self._sanitize_path(path)
        if path is None:
            raise ValueError("Path is required")

        cmd = ["git", "blame", "--line-porcelain"]
        if start_line and end_line:
            cmd.extend(["-L", f"{start_line},{end_line}"])

        cmd.extend(["--", path])
        output = self._run_command(cmd)

        # Parse porcelain format into readable format
        lines = []
        current_commit = ""
        current_author = ""
        current_line_num = 0

        for line in output.split("\n"):
            if re.match(r"^[a-f0-9]{40}", line):
                parts = line.split()
                current_commit = parts[0][:8]
                current_line_num = int(parts[2]) if len(parts) > 2 else 0
            elif line.startswith("author "):
                current_author = line[7:]
            elif line.startswith("\t"):
                content = line[1:]
                lines.append(
                    f"{current_line_num:4d} {current_commit} ({current_author}): {content}"
                )

        return "\n".join(lines)

    def get_file_at(self, path: str, commit_hash: str) -> str:
        """Get file contents at specific commit.

        Args:
            path: Path to file relative to repo root.
            commit_hash: The commit hash.

        Returns:
            File contents at that commit.
        """
        path = self._sanitize_path(path)
        if path is None:
            raise ValueError("Path is required")

        if not re.match(r"^[a-fA-F0-9]{4,40}$", commit_hash):
            raise ValueError(f"Invalid commit hash: {commit_hash}")

        cmd = ["git", "show", f"{commit_hash}:{path}"]
        return self._run_command(cmd)

    def list_files(
        self,
        path: str = ".",
        pattern: str | None = None,
    ) -> str:
        """List files in directory.

        Args:
            path: Directory path relative to repo root.
            pattern: Glob pattern to filter files (e.g., "*.py").

        Returns:
            List of files, one per line.
        """
        path = self._sanitize_path(path) or "."

        cmd = ["git", "ls-files", "--", path]
        output = self._run_command(cmd)

        files = output.strip().split("\n")

        if pattern:
            files = [f for f in files if fnmatch.fnmatch(os.path.basename(f), pattern)]

        return "\n".join(sorted(files))

    def get_branches(self) -> str:
        """List all branches.

        Returns:
            List of branches with current branch marked.
        """
        cmd = ["git", "branch", "-a", "--no-color"]
        return self._run_command(cmd)

    def get_tags(self) -> str:
        """List all tags.

        Returns:
            List of tags with commit info.
        """
        cmd = ["git", "tag", "-l", "--sort=-creatordate", "-n1"]
        return self._run_command(cmd)

    def get_repo_stats(self) -> str:
        """Get repository statistics.

        Returns:
            Repository statistics including commit count, contributors, etc.
        """
        stats = {}

        # Commit count
        result = self._run_command(["git", "rev-list", "--count", "HEAD"])
        stats["total_commits"] = result.strip()

        # Contributors
        result = self._run_command(["git", "shortlog", "-sn", "--no-merges", "HEAD"])
        contributors = [line.strip() for line in result.strip().split("\n") if line.strip()]
        stats["contributor_count"] = str(len(contributors))
        stats["top_contributors"] = contributors[:10]

        # File count
        result = self._run_command(["git", "ls-files"])
        files = result.strip().split("\n")
        stats["file_count"] = str(len(files))

        # First and last commit dates
        result = self._run_command(
            ["git", "log", "--reverse", "--format=%ad", "--date=short", "-1"]
        )
        stats["first_commit_date"] = result.strip()

        result = self._run_command(["git", "log", "--format=%ad", "--date=short", "-1"])
        stats["last_commit_date"] = result.strip()

        # Current branch
        result = self._run_command(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        stats["current_branch"] = result.strip()

        # Format output
        output_lines = [
            f"Total commits: {stats['total_commits']}",
            f"Contributors: {stats['contributor_count']}",
            f"Files tracked: {stats['file_count']}",
            f"First commit: {stats['first_commit_date']}",
            f"Last commit: {stats['last_commit_date']}",
            f"Current branch: {stats['current_branch']}",
            "",
            "Top contributors:",
        ]
        for c in stats["top_contributors"]:
            output_lines.append(f"  {c}")

        return "\n".join(output_lines)

    def get_tool_descriptions(self) -> dict[str, dict[str, Any]]:
        """Get descriptions of all available tools for the system prompt.

        Returns:
            Dictionary mapping tool names to their descriptions and signatures.
        """
        return {
            "git_log": {
                "signature": "(n=20, path=None, author=None, since=None, until=None, grep=None)",
                "description": "Get history filtered by path, author, date or message.",
            },
            "git_show": {
                "signature": "(commit_hash)",
                "description": "Show commit details including message, stats, and full diff.",
            },
            "git_diff": {
                "signature": "(ref1, ref2=None, path=None)",
                "description": "Compare refs, or a ref with the working tree when ref2 is omitted.",
            },
            "read_file": {
                "signature": "(path, start_line=None, end_line=None)",
                "description": "Read current file contents. Optionally specify line range.",
            },
            "search_code": {
                "signature": "(pattern, path=None, file_type=None, max_results=50)",
                "description": "Search codebase with regex pattern. Filter by path or file type.",
            },
            "git_blame": {
                "signature": "(path, start_line=None, end_line=None)",
                "description": "Show line-by-line authorship with commit info.",
            },
            "get_file_at": {
                "signature": "(path, commit_hash)",
                "description": "Get file contents at a specific commit.",
            },
            "list_files": {
                "signature": "(path='.', pattern=None)",
                "description": "List files in directory. Optionally filter with glob pattern.",
            },
            "get_branches": {
                "signature": "()",
                "description": "List all local and remote branches.",
            },
            "get_tags": {
                "signature": "()",
                "description": "List all tags with their annotations.",
            },
            "get_repo_stats": {
                "signature": "()",
                "description": "Get commit, contributor, file and date statistics.",
            },
            "llm_query": {
                "signature": "(prompt)",
                "description": "Ask the sub-model to analyse an excerpt.",
            },
        }
