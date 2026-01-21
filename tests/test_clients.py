"""Tests for LLM clients."""

import os
from unittest.mock import Mock, patch, MagicMock

import pytest

from git_rlm.clients import (
    BaseLLMClient,
    LLMResponse,
    LLMUsageStats,
    create_client,
)
from git_rlm.clients.openai import OpenAIClient, OPENAI_PRICING
from git_rlm.clients.anthropic import AnthropicClient, ANTHROPIC_PRICING


class TestLLMResponse:
    """Test cases for LLMResponse."""

    def test_response_creation(self):
        """Test creating an LLM response."""
        response = LLMResponse(
            content="Hello, world!",
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001,
            model="gpt-4o",
        )

        assert response.content == "Hello, world!"
        assert response.input_tokens == 10
        assert response.output_tokens == 5
        assert response.cost_usd == 0.001
        assert response.model == "gpt-4o"


class TestLLMUsageStats:
    """Test cases for LLMUsageStats."""

    def test_total_tokens(self):
        """Test total_tokens property."""
        stats = LLMUsageStats(
            total_input_tokens=100,
            total_output_tokens=50,
        )

        assert stats.total_tokens == 150

    def test_default_values(self):
        """Test default values."""
        stats = LLMUsageStats()

        assert stats.total_input_tokens == 0
        assert stats.total_output_tokens == 0
        assert stats.total_cost_usd == 0.0
        assert stats.call_count == 0


class TestCreateClient:
    """Test cases for create_client factory."""

    def test_create_openai_client(self):
        """Test creating OpenAI client."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = create_client("gpt-4o")
            assert isinstance(client, OpenAIClient)

    def test_create_anthropic_client(self):
        """Test creating Anthropic client."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            client = create_client("claude-3-5-sonnet-latest")
            assert isinstance(client, AnthropicClient)

    def test_create_client_unknown_model(self):
        """Test creating client with unknown model raises error."""
        with pytest.raises(ValueError, match="Unknown model"):
            create_client("unknown-model-xyz")

    def test_gpt_prefix_models(self):
        """Test various GPT model prefixes."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            for model in ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]:
                client = create_client(model)
                assert isinstance(client, OpenAIClient)

    def test_o1_prefix_models(self):
        """Test O1 model prefixes."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            for model in ["o1", "o1-mini"]:
                client = create_client(model)
                assert isinstance(client, OpenAIClient)

    def test_claude_prefix_models(self):
        """Test Claude model prefixes."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            for model in ["claude-sonnet", "claude-haiku", "claude-opus"]:
                client = create_client(model)
                assert isinstance(client, AnthropicClient)


class TestOpenAIClient:
    """Test cases for OpenAIClient."""

    def test_init_without_api_key(self):
        """Test initialization fails without API key."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove OPENAI_API_KEY if present
            os.environ.pop("OPENAI_API_KEY", None)
            with pytest.raises(ValueError, match="API key required"):
                OpenAIClient()

    def test_init_with_api_key(self):
        """Test initialization with API key."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient()
            assert client.model == "gpt-4o"

    def test_cost_calculation(self):
        """Test cost calculation."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient(model="gpt-4o")

            # gpt-4o pricing: $0.0025/1K input, $0.01/1K output
            cost = client.calculate_cost(1000, 1000)
            expected = 0.0025 + 0.01
            assert abs(cost - expected) < 0.0001

    def test_cost_per_1k_input(self):
        """Test cost_per_1k_input property."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient(model="gpt-4o")
            assert client.cost_per_1k_input == OPENAI_PRICING["gpt-4o"]["input"]

    def test_cost_per_1k_output(self):
        """Test cost_per_1k_output property."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient(model="gpt-4o")
            assert client.cost_per_1k_output == OPENAI_PRICING["gpt-4o"]["output"]

    def test_count_tokens(self):
        """Test token counting."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient()
            count = client.count_tokens("Hello, world!")
            assert count > 0
            assert isinstance(count, int)

    def test_stats_tracking(self):
        """Test that stats are tracked correctly."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient()

            # Simulate updating stats
            response = LLMResponse(
                content="test",
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.01,
            )
            client._update_stats(response)

            assert client.stats.total_input_tokens == 100
            assert client.stats.total_output_tokens == 50
            assert client.stats.total_cost_usd == 0.01
            assert client.stats.call_count == 1

    def test_reset_stats(self):
        """Test resetting stats."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = OpenAIClient()

            # Add some stats
            response = LLMResponse(content="test", input_tokens=100, output_tokens=50)
            client._update_stats(response)

            # Reset
            client.reset_stats()

            assert client.stats.total_input_tokens == 0
            assert client.stats.call_count == 0


class TestAnthropicClient:
    """Test cases for AnthropicClient."""

    def test_init_without_api_key(self):
        """Test initialization fails without API key."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            with pytest.raises(ValueError, match="API key required"):
                AnthropicClient()

    def test_init_with_api_key(self):
        """Test initialization with API key."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            client = AnthropicClient()
            assert "claude" in client.model.lower()

    def test_model_alias_resolution(self):
        """Test model aliases are resolved."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            client = AnthropicClient(model="claude-sonnet")
            assert client.model == "claude-3-5-sonnet-latest"

    def test_cost_calculation(self):
        """Test cost calculation."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            client = AnthropicClient(model="claude-3-5-sonnet-latest")

            # claude-3-5-sonnet pricing: $0.003/1K input, $0.015/1K output
            cost = client.calculate_cost(1000, 1000)
            expected = 0.003 + 0.015
            assert abs(cost - expected) < 0.0001

    def test_count_tokens(self):
        """Test token counting (approximate)."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            client = AnthropicClient()
            count = client.count_tokens("Hello, world!")
            assert count > 0
            assert isinstance(count, int)


class TestBaseLLMClient:
    """Test cases for BaseLLMClient abstract class."""

    def test_cannot_instantiate_directly(self):
        """Test that BaseLLMClient cannot be instantiated."""
        with pytest.raises(TypeError):
            BaseLLMClient("test-model")

    def test_subclass_must_implement_methods(self):
        """Test that subclass must implement abstract methods."""

        class IncompleteClient(BaseLLMClient):
            pass

        with pytest.raises(TypeError):
            IncompleteClient("test-model")
