"""Tests for GitRLM."""

import subprocess
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest

from git_rlm.config import GitRLMConfig
from git_rlm.rlm import GitRLM
from git_rlm.result import RLMResult
from git_rlm.clients.base import LLMResponse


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
        (repo_path / "README.md").write_text("# Test Project")
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial commit"],
            cwd=repo_path,
            capture_output=True,
        )

        yield repo_path


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response."""
    def _create_response(content, input_tokens=100, output_tokens=50):
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.001,
            model="gpt-4o",
        )
    return _create_response


class TestGitRLMConfig:
    """Test cases for GitRLMConfig."""

    def test_valid_config(self, temp_git_repo):
        """Test creating valid config."""
        config = GitRLMConfig(repo_path=temp_git_repo)

        assert config.repo_path == temp_git_repo.resolve()
        assert config.root_model == "gpt-4o"
        assert config.sub_model == "gpt-4o-mini"

    def test_string_path_conversion(self, temp_git_repo):
        """Test that string paths are converted to Path."""
        config = GitRLMConfig(repo_path=str(temp_git_repo))

        assert isinstance(config.repo_path, Path)

    def test_invalid_path(self):
        """Test config fails with non-existent path."""
        with pytest.raises(ValueError, match="does not exist"):
            GitRLMConfig(repo_path=Path("/nonexistent/path"))

    def test_non_git_repo(self):
        """Test config fails with non-git directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Not a git repository"):
                GitRLMConfig(repo_path=Path(tmpdir))


class TestGitRLM:
    """Test cases for GitRLM."""

    def test_init(self, temp_git_repo):
        """Test GitRLM initialization."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(
                repo_path=temp_git_repo,
                log_trajectories=False,
            )
            rlm = GitRLM(config)

            assert rlm.config == config
            assert rlm.tools is not None
            assert rlm.repl is not None

    def test_extract_final_direct(self, temp_git_repo):
        """Test extracting FINAL() answer."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            response = "After analysis, FINAL(The answer is 42.)"
            result = rlm._extract_final(response)

            assert result == "The answer is 42."

    def test_extract_final_var(self, temp_git_repo):
        """Test extracting FINAL_VAR() answer."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            # Set up variable in REPL
            rlm.repl.set_variable("my_answer", "The computed answer")

            response = "FINAL_VAR(my_answer)"
            result = rlm._extract_final(response)

            assert result == "The computed answer"

    def test_extract_final_var_missing(self, temp_git_repo):
        """Test FINAL_VAR() with missing variable."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            response = "FINAL_VAR(nonexistent)"
            result = rlm._extract_final(response)

            assert "not found" in result

    def test_extract_final_none(self, temp_git_repo):
        """Test no final answer extracted."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            response = "Let me explore more..."
            result = rlm._extract_final(response)

            assert result is None

    def test_extract_code_blocks(self, temp_git_repo):
        """Test extracting code blocks from response."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            response = """
Let me check the commits:

```repl
commits = git_log(n=5)
print(commits)
```

And the files:

```python
files = list_files()
print(files)
```
"""
            blocks = rlm._extract_code_blocks(response)

            assert len(blocks) == 2
            assert "git_log" in blocks[0]
            assert "list_files" in blocks[1]

    def test_extract_code_blocks_none(self, temp_git_repo):
        """Test no code blocks extracted."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            response = "I'll provide my answer: FINAL(42)"
            blocks = rlm._extract_code_blocks(response)

            assert len(blocks) == 0

    def test_query_immediate_final(self, temp_git_repo, mock_llm_response):
        """Test query that returns final answer immediately."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(
                repo_path=temp_git_repo,
                log_trajectories=False,
                max_turns=5,
            )

            with patch("git_rlm.clients.openai.OpenAI"):
                rlm = GitRLM(config)

                # Mock the root LLM to return immediate answer
                rlm.root_llm.complete = Mock(
                    return_value=mock_llm_response("FINAL(This is a test repository.)")
                )
                rlm.root_llm.reset_stats = Mock()
                rlm.root_llm.stats = Mock(total_cost_usd=0.001, total_tokens=150)

                rlm.sub_llm.reset_stats = Mock()
                rlm.sub_llm.stats = Mock(total_cost_usd=0.0, total_tokens=0)

                result = rlm.query("What is this repository?")

                assert result.success
                assert result.answer == "This is a test repository."
                assert result.total_turns == 1

    def test_query_with_exploration(self, temp_git_repo, mock_llm_response):
        """Test query that explores before answering."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(
                repo_path=temp_git_repo,
                log_trajectories=False,
                max_turns=5,
            )

            with patch("git_rlm.clients.openai.OpenAI"):
                rlm = GitRLM(config)

                # Set up mock responses
                responses = [
                    mock_llm_response("```repl\ncommits = git_log(n=1)\nprint(commits)\n```"),
                    mock_llm_response("FINAL(Found 1 commit by Test User)"),
                ]
                call_count = [0]

                def mock_complete(messages):
                    resp = responses[min(call_count[0], len(responses) - 1)]
                    call_count[0] += 1
                    return resp

                rlm.root_llm.complete = mock_complete
                rlm.root_llm.reset_stats = Mock()
                rlm.root_llm.stats = Mock(total_cost_usd=0.002, total_tokens=300)

                rlm.sub_llm.reset_stats = Mock()
                rlm.sub_llm.stats = Mock(total_cost_usd=0.0, total_tokens=0)

                result = rlm.query("Who made commits?")

                assert result.success
                assert "Test User" in result.answer or "1 commit" in result.answer
                assert result.total_turns >= 1

    def test_query_max_turns_exceeded(self, temp_git_repo, mock_llm_response):
        """Test query that exceeds max turns."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(
                repo_path=temp_git_repo,
                log_trajectories=False,
                max_turns=2,
            )

            with patch("git_rlm.clients.openai.OpenAI"):
                rlm = GitRLM(config)

                # Always return exploration, never final
                rlm.root_llm.complete = Mock(
                    return_value=mock_llm_response("```repl\nprint('exploring')\n```")
                )
                rlm.root_llm.reset_stats = Mock()
                rlm.root_llm.stats = Mock(total_cost_usd=0.01, total_tokens=500)

                rlm.sub_llm.reset_stats = Mock()
                rlm.sub_llm.stats = Mock(total_cost_usd=0.0, total_tokens=0)

                result = rlm.query("Keep exploring forever")

                assert not result.success
                assert result.error is not None
                assert "Max turns" in result.error

    def test_get_repo_stats(self, temp_git_repo):
        """Test getting repository stats."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            config = GitRLMConfig(repo_path=temp_git_repo, log_trajectories=False)
            rlm = GitRLM(config)

            stats = rlm._get_repo_stats()

            assert "total_commits" in stats
            assert "current_branch" in stats


class TestRLMResult:
    """Test cases for RLMResult."""

    def test_success_property_true(self):
        """Test success property when answer exists."""
        result = RLMResult(answer="The answer", error=None)
        assert result.success is True

    def test_success_property_false_no_answer(self):
        """Test success property when no answer."""
        result = RLMResult(answer=None, error=None)
        assert result.success is False

    def test_success_property_false_with_error(self):
        """Test success property when error exists."""
        result = RLMResult(answer="The answer", error="Something went wrong")
        assert result.success is False

    def test_result_attributes(self):
        """Test all result attributes."""
        result = RLMResult(
            answer="Test answer",
            error=None,
            total_cost_usd=0.05,
            root_cost_usd=0.04,
            sub_cost_usd=0.01,
            total_tokens=1000,
            total_turns=5,
            total_sub_calls=3,
            duration_seconds=10.5,
            trajectory=[{"turn": 0}],
        )

        assert result.answer == "Test answer"
        assert result.total_cost_usd == 0.05
        assert result.root_cost_usd == 0.04
        assert result.sub_cost_usd == 0.01
        assert result.total_tokens == 1000
        assert result.total_turns == 5
        assert result.total_sub_calls == 3
        assert result.duration_seconds == 10.5
        assert len(result.trajectory) == 1
