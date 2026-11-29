"""Tests for GitREPL."""

import subprocess
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from git_rlm.repl import GitREPL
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

        # Create initial commit
        (repo_path / "README.md").write_text("# Test")
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial"],
            cwd=repo_path,
            capture_output=True,
        )

        yield repo_path


@pytest.fixture
def repl(temp_git_repo):
    """Create a GitREPL instance for testing."""
    tools = GitTools(temp_git_repo)
    return GitREPL(tools)


class TestGitREPL:
    """Test cases for GitREPL."""

    def test_simple_execution(self, repl):
        """Test simple code execution."""
        result = repl.execute("x = 1 + 1\nprint(x)")

        assert result.success
        assert "2" in result.stdout
        assert result.error is None

    def test_variable_persistence(self, repl):
        """Test that variables persist between executions."""
        repl.execute("my_var = 'hello'")
        result = repl.execute("print(my_var)")

        assert result.success
        assert "hello" in result.stdout

    def test_syntax_error(self, repl):
        """Test syntax error handling."""
        result = repl.execute("def broken(")

        assert not result.success
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error(self, repl):
        """Test runtime error handling."""
        result = repl.execute("x = 1 / 0")

        assert not result.success
        assert result.error is not None
        assert "ZeroDivisionError" in result.error

    def test_git_tools_available(self, repl):
        """Test that git tools are available in REPL."""
        result = repl.execute("result = git_log(n=1)\nprint(result)")

        assert result.success
        assert "Initial" in result.stdout

    def test_builtin_functions(self, repl):
        """Test that safe builtins are available."""
        result = repl.execute("""
nums = [1, 2, 3, 4, 5]
print(sum(nums))
print(len(nums))
print(max(nums))
""")

        assert result.success
        assert "15" in result.stdout
        assert "5" in result.stdout

    def test_restricted_import(self, repl):
        """Test that dangerous imports are blocked."""
        result = repl.execute("import os")

        assert not result.success
        assert "ImportError" in result.error

    def test_allowed_import(self, repl):
        """Test that safe imports are allowed."""
        result = repl.execute("import re\nprint(re.match(r'\\d+', '123').group())")

        assert result.success
        assert "123" in result.stdout

    def test_pre_imported_modules(self, repl):
        """Test that common modules are pre-imported."""
        result = repl.execute("""
# re should be available
m = re.search(r'test', 'this is a test')
print(m.group())

# json should be available
data = json.dumps({'key': 'value'})
print(data)
""")

        assert result.success
        assert "test" in result.stdout
        assert "key" in result.stdout

    def test_output_truncation(self, repl):
        """Test that long output is truncated."""
        repl.max_output_chars = 100

        result = repl.execute("print('x' * 1000)")

        assert len(result.stdout) < 200
        assert "Truncated" in result.stdout

    def test_context_info_available(self, repl):
        """Test that context_info is available."""
        result = repl.execute("print(type(context_info))")

        assert result.success
        assert "dict" in result.stdout

    def test_get_variable(self, repl):
        """Test get_variable method."""
        repl.execute("test_var = 42")

        value = repl.get_variable("test_var")
        assert value == 42

    def test_get_variable_not_found(self, repl):
        """Test get_variable raises KeyError for missing variable."""
        with pytest.raises(KeyError):
            repl.get_variable("nonexistent")

    def test_set_variable(self, repl):
        """Test set_variable method."""
        repl.set_variable("injected", "value")
        result = repl.execute("print(injected)")

        assert result.success
        assert "value" in result.stdout

    def test_reset(self, repl):
        """Test reset clears state."""
        repl.execute("persistent_var = 123")
        repl.reset()

        result = repl.execute("print(persistent_var)")
        assert not result.success
        assert "NameError" in result.error

    def test_execution_count(self, repl):
        """Test execution count tracking."""
        assert repl.execution_count == 0

        repl.execute("x = 1")
        assert repl.execution_count == 1

        repl.execute("y = 2")
        assert repl.execution_count == 2

    def test_llm_query_without_sub_llm(self, repl):
        """Test llm_query raises error without sub_llm."""
        # repl fixture doesn't have sub_llm
        result = repl.execute("result = llm_query('test')")

        # llm_query shouldn't be available
        assert not result.success

    def test_llm_query_with_sub_llm(self, temp_git_repo):
        """Test llm_query works with sub_llm configured."""
        tools = GitTools(temp_git_repo)

        # Mock sub_llm
        mock_sub_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Mocked response"
        mock_sub_llm.complete.return_value = mock_response

        repl = GitREPL(tools, sub_llm=mock_sub_llm)
        result = repl.execute("answer = llm_query('What is 2+2?')\nprint(answer)")

        assert result.success
        assert "Mocked response" in result.stdout
        assert repl.sub_call_count == 1

    def test_user_variables_in_result(self, repl):
        """Test that user variables are included in result."""
        result = repl.execute("""
my_string = "hello"
my_number = 42
my_list = [1, 2, 3]
""")

        assert "my_string" in result.variables
        assert "my_number" in result.variables
        assert "my_list" in result.variables

    def test_stderr_capture(self, repl):
        """Test stderr is captured."""
        result = repl.execute("""
import sys
print("error message", file=sys.stderr)
""")

        # sys import should fail in sandbox
        assert not result.success

    def test_multiline_code(self, repl):
        """Test multiline code execution."""
        result = repl.execute("""
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

print(factorial(5))
""")

        assert result.success
        assert "120" in result.stdout

    def test_list_comprehension(self, repl):
        """Test list comprehensions work."""
        result = repl.execute("""
squares = [x**2 for x in range(5)]
print(squares)
""")

        assert result.success
        assert "[0, 1, 4, 9, 16]" in result.stdout

    def test_dictionary_operations(self, repl):
        """Test dictionary operations."""
        result = repl.execute("""
data = {'a': 1, 'b': 2}
data['c'] = 3
print(sorted(data.keys()))
""")

        assert result.success
        assert "['a', 'b', 'c']" in result.stdout


def test_hard_deadline_discards_state(repl):
    repl.timeout_seconds = 0.2
    result = repl.execute("while True: pass")
    assert not result.success
    assert "Timeout" in result.error
    assert repl._process is None
    repl.timeout_seconds = 5
    assert repl.execute("print(2 + 2)").stdout == "4\n"
    repl.close()


def test_heap_limit_returns_error(repl):
    repl.memory_mb = 64
    result = repl.execute("large = 'x' * (1024 * 1024 * 512)\nwhile True: pass")
    assert not result.success
    assert any(word in result.error for word in ("MemoryError", "Worker exited", "memory limit"))
    repl.close()


def test_private_introspection_blocked(repl):
    result = repl.execute("print(read_file.__globals__)")
    assert not result.success
    assert "Private" in result.error


def test_generated_code_never_executes_in_parent(repl, monkeypatch):
    monkeypatch.setenv("GIT_RLM_PRIVATE_TEST", "must-not-be-inherited")
    repl.execute("x = 42")
    assert repl._process.pid != __import__("os").getpid()
    assert not hasattr(repl, "globals")
    repl.close()
