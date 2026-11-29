"""Tests for GitTools."""

import subprocess
import tempfile
from pathlib import Path

import pytest

from git_rlm.tools import GitTools


@pytest.fixture
def temp_git_repo():
    """Create a temporary git repository for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_path = Path(tmpdir)

        # Initialize git repo
        subprocess.run(["git", "init"], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=repo_path,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test User"],
            cwd=repo_path,
            capture_output=True,
        )

        # Create some files and commits
        (repo_path / "README.md").write_text("# Test Project\n\nThis is a test.")
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial commit"],
            cwd=repo_path,
            capture_output=True,
        )

        (repo_path / "main.py").write_text("def hello():\n    print('Hello, World!')\n")
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Add main.py with hello function"],
            cwd=repo_path,
            capture_output=True,
        )

        # Create a subdirectory
        (repo_path / "src").mkdir()
        (repo_path / "src" / "utils.py").write_text("def add(a, b):\n    return a + b\n")
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Add utils module"],
            cwd=repo_path,
            capture_output=True,
        )

        yield repo_path


class TestGitTools:
    """Test cases for GitTools."""

    def test_init_with_valid_repo(self, temp_git_repo):
        """Test initialization with a valid git repository."""
        tools = GitTools(temp_git_repo)
        assert tools.repo_path == temp_git_repo.resolve()

    def test_init_with_invalid_repo(self):
        """Test initialization fails with non-git directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Not a git repository"):
                GitTools(Path(tmpdir))

    def test_git_log(self, temp_git_repo):
        """Test git_log returns commit history."""
        tools = GitTools(temp_git_repo)
        log = tools.git_log(n=10)

        assert "Initial commit" in log
        assert "Add main.py" in log
        assert "Add utils module" in log

    def test_git_log_with_grep(self, temp_git_repo):
        """Test git_log with grep filter."""
        tools = GitTools(temp_git_repo)
        log = tools.git_log(grep="utils")

        assert "utils" in log.lower()
        assert "Initial commit" not in log

    def test_git_show(self, temp_git_repo):
        """Test git_show returns commit details."""
        tools = GitTools(temp_git_repo)

        # Get the latest commit hash
        log = tools.git_log(n=1)
        commit_hash = log.split()[0]

        show_output = tools.git_show(commit_hash)
        assert "utils" in show_output.lower()

    def test_git_show_invalid_hash(self, temp_git_repo):
        """Test git_show with invalid hash raises error."""
        tools = GitTools(temp_git_repo)

        with pytest.raises(ValueError, match="Invalid commit hash"):
            tools.git_show("not-a-hash!")

    def test_read_file(self, temp_git_repo):
        """Test read_file returns file contents."""
        tools = GitTools(temp_git_repo)
        content = tools.read_file("main.py")

        assert "def hello" in content
        assert "Hello, World" in content

    def test_read_file_with_line_range(self, temp_git_repo):
        """Test read_file with line range."""
        tools = GitTools(temp_git_repo)
        content = tools.read_file("main.py", start_line=1, end_line=1)

        assert "def hello" in content
        assert "print" not in content

    def test_read_file_not_found(self, temp_git_repo):
        """Test read_file raises error for missing file."""
        tools = GitTools(temp_git_repo)

        with pytest.raises(FileNotFoundError):
            tools.read_file("nonexistent.py")

    def test_search_code(self, temp_git_repo):
        """Test search_code finds matches."""
        tools = GitTools(temp_git_repo)
        results = tools.search_code("def")

        assert "main.py" in results
        assert "utils.py" in results

    def test_search_code_with_path(self, temp_git_repo):
        """Test search_code with path filter."""
        tools = GitTools(temp_git_repo)
        results = tools.search_code("def", path="src/")

        assert "utils.py" in results
        assert "main.py" not in results

    def test_list_files(self, temp_git_repo):
        """Test list_files returns tracked files."""
        tools = GitTools(temp_git_repo)
        files = tools.list_files()

        assert "README.md" in files
        assert "main.py" in files
        assert "src/utils.py" in files

    def test_list_files_with_pattern(self, temp_git_repo):
        """Test list_files with pattern filter."""
        tools = GitTools(temp_git_repo)
        files = tools.list_files(pattern="*.py")

        assert "main.py" in files
        assert "utils.py" in files
        assert "README.md" not in files

    def test_get_repo_stats(self, temp_git_repo):
        """Test get_repo_stats returns statistics."""
        tools = GitTools(temp_git_repo)
        stats = tools.get_repo_stats()

        assert "Total commits: 3" in stats
        assert "Contributors: 1" in stats
        assert "Files tracked:" in stats

    def test_get_branches(self, temp_git_repo):
        """Test get_branches returns branch list."""
        tools = GitTools(temp_git_repo)
        branches = tools.get_branches()

        # Should have at least master or main
        assert "master" in branches or "main" in branches

    def test_path_sanitization_traversal(self, temp_git_repo):
        """Test that path traversal is blocked."""
        tools = GitTools(temp_git_repo)

        with pytest.raises(ValueError, match="Invalid path"):
            tools.read_file("../../../etc/passwd")

    def test_git_diff(self, temp_git_repo):
        """Test git_diff returns changes."""
        tools = GitTools(temp_git_repo)

        # Get first two commit hashes
        log = tools.git_log(n=3)
        lines = [line for line in log.strip().split("\n") if line]
        hash1 = lines[-1].split()[0]  # First commit
        hash2 = lines[0].split()[0]  # Latest commit

        diff = tools.git_diff(hash1, hash2)
        assert "main.py" in diff or "utils.py" in diff

    def test_output_truncation(self, temp_git_repo):
        """Test that output is truncated when too long."""
        tools = GitTools(temp_git_repo, max_output_chars=50)

        # Create a file with lots of content
        (temp_git_repo / "large.txt").write_text("x" * 1000)
        subprocess.run(["git", "add", "."], cwd=temp_git_repo, capture_output=True)

        content = tools.read_file("large.txt")
        assert len(content) < 200  # Should be truncated
        assert "Truncated" in content

    def test_get_tool_descriptions(self, temp_git_repo):
        """Test get_tool_descriptions returns documentation."""
        tools = GitTools(temp_git_repo)
        descriptions = tools.get_tool_descriptions()

        assert "git_log" in descriptions
        assert "git_show" in descriptions
        assert "llm_query" in descriptions

        assert "signature" in descriptions["git_log"]
        assert "description" in descriptions["git_log"]


def test_sibling_and_symlink_paths_are_rejected(temp_git_repo):
    tools = GitTools(temp_git_repo)
    sibling = temp_git_repo.with_name(temp_git_repo.name + "-private")
    sibling.mkdir(exist_ok=True)
    secret = sibling / "secret.txt"
    secret.write_text("private")
    (temp_git_repo / "escape").symlink_to(sibling, target_is_directory=True)
    for path in (str(secret), "escape/secret.txt", "../" + sibling.name + "/secret.txt"):
        with pytest.raises(ValueError, match="outside repository"):
            tools.read_file(path)
    secret.unlink()
    sibling.rmdir()


def test_git_options_cannot_be_injected(temp_git_repo):
    tools = GitTools(temp_git_repo)
    with pytest.raises(ValueError, match="Invalid git reference"):
        tools.git_diff("--output=/tmp/git-rlm-unwanted")
    assert isinstance(tools.search_code("--help"), str)
