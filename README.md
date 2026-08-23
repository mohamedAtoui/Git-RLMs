# Git-RLM

A Recursive Language Model (RLM) for git repository understanding, based on the paper ["Recursive Language Models"](https://arxiv.org/abs/2512.24601) (Zhang, Kraska, Khattab, 2025).

## Overview

Git-RLM is a domain-specific implementation of the RLM paradigm for analyzing git repositories. Instead of feeding large prompts directly into an LLM, RLM stores long contexts as environment variables that the LLM can programmatically interact with via a REPL (Read-Eval-Print Loop).

### Key Insight from the Paper

> Long prompts should be stored as environment variables that the LLM can programmatically interact with via a REPL, rather than fed directly into the neural network.

This approach allows the model to:
- **Explore incrementally**: Only fetch data when needed
- **Filter with code**: Use regex/grep to narrow down before reading
- **Delegate to sub-models**: Offload analysis of large outputs to specialized sub-LLM calls
- **Build answers iteratively**: Store intermediate findings in variables

## Installation

```bash
# Clone the repository
git clone https://github.com/mohamedAtoui/Git-RLMs.git
cd Git-RLMs

# Install with pip
pip install -e .

# Or install with dev dependencies
pip install -e ".[dev]"
```

### Requirements

- Python 3.10+
- An OpenAI API key and/or Anthropic API key

Set your API keys:
```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
```

## Quick Start

### CLI Usage

```bash
# Basic query
git-rlm query "Who introduced the login bug?" --repo ./my-project

# With custom model
git-rlm query "How has the API changed?" --repo ./my-project --model gpt-4o

# Verbose output with trajectory
git-rlm query "What files handle authentication?" -v

# View repository info
git-rlm info --repo ./my-project
```

### Python API

```python
from pathlib import Path
from git_rlm import GitRLM, GitRLMConfig

# Configure
config = GitRLMConfig(
    repo_path=Path("./my-project"),
    root_model="gpt-4o",
    sub_model="gpt-4o-mini",
    max_turns=20,
    max_cost_usd=5.0,
)

# Query
rlm = GitRLM(config)
result = rlm.query("What are the main components of this project?")

if result.success:
    print(result.answer)
    print(f"Cost: ${result.total_cost_usd:.4f}")
    print(f"Turns: {result.total_turns}")
```

## How It Works

### The RLM Loop

1. **System Prompt**: The model receives repository metadata and tool documentation
2. **Code Generation**: The model writes Python code in `repl` blocks
3. **Execution**: Code runs in a sandboxed environment with git tools
4. **Feedback**: Output is returned to the model
5. **Iteration**: Steps 2-4 repeat until `FINAL()` is returned

### Available Tools

| Tool | Description |
|------|-------------|
| `git_log()` | Get commit history with filters |
| `git_show()` | Show commit details and diff |
| `git_diff()` | Compare changes between refs |
| `read_file()` | Read current file contents |
| `search_code()` | Search codebase with regex |
| `git_blame()` | Show line-by-line authorship |
| `get_file_at()` | Get file at specific commit |
| `list_files()` | List files in directory |
| `get_branches()` | List all branches |
| `get_tags()` | List all tags |
| `get_repo_stats()` | Get repository statistics |
| `llm_query()` | Query sub-LLM for analysis |

### Example Exploration

```python
# The model might generate code like this:

# Step 1: Find commits related to authentication
commits = git_log(grep="auth", n=20)
print(commits)

# Step 2: Examine a suspicious commit
diff = git_show("abc123")
analysis = llm_query(f"What security changes were made?\n{diff}")
print(analysis)

# Step 3: Build final answer
answer = f"Authentication was modified in commit abc123: {analysis}"
```

Then return the answer:
```
FINAL_VAR(answer)
```

## RLM vs Standard LLM: When to Use Each

### Theoretical Comparison

| Aspect | Standard LLM | RLM |
|--------|--------------|-----|
| **Context Handling** | All context upfront | On-demand exploration |
| **Token Usage** | Fixed, potentially wasteful | Variable, targeted |
| **Latency** | Single round-trip | Multiple round-trips |
| **Answer Quality** | Limited by context window | Can explore deeply |
| **Cost Model** | Predictable | Variable based on complexity |
| **Best For** | Simple queries | Complex investigations |

### When to Use RLM

**Use RLM when:**
- The question requires exploring multiple files or commits
- You don't know upfront which data is relevant
- The repository is large (context window limitations)
- Deep investigation is needed (blame, history analysis)
- Questions involve finding patterns across the codebase

**Use Standard LLM when:**
- The question is straightforward
- You can pre-determine exactly what context is needed
- Low latency is critical
- Cost predictability is important
- Simple factual queries about recent activity

### Running Benchmarks

Compare RLM vs standard approaches on your repository:

```python
from pathlib import Path
from git_rlm.benchmark import Benchmark, SAMPLE_QUERIES

# Initialize benchmark
benchmark = Benchmark(
    repo_path=Path("./my-project"),
    model="gpt-4o",
    sub_model="gpt-4o-mini",
)

# Run comparison
results = benchmark.run_batch(SAMPLE_QUERIES)

# View results
for result in results:
    print(Benchmark.format_comparison(result))
```

Or use the quick benchmark:

```python
from git_rlm.benchmark import run_quick_benchmark
run_quick_benchmark("./my-project")
```

### Expected Tradeoffs

Based on the RLM paper and typical git analysis tasks:

| Query Type | RLM Cost | RLM Quality |
|------------|----------|-------------|
| "How many commits?" | Higher (overkill) | Same |
| "Who fixed bug X?" | Similar | Better |
| "How has module Y evolved?" | Higher | Much Better |
| "Find security issues" | Higher | Much Better |
| "Summarize recent changes" | Similar | Better |

**Key insight**: RLM shines when the question requires exploration and synthesis, not when a simple pre-fetch would suffice.

## Configuration

### GitRLMConfig Options

| Option | Default | Description |
|--------|---------|-------------|
| `repo_path` | (required) | Path to git repository |
| `root_model` | "gpt-4o" | Main model for exploration |
| `sub_model` | "gpt-4o-mini" | Model for llm_query() calls |
| `max_turns` | 20 | Maximum REPL interaction turns |
| `max_sub_calls` | 100 | Maximum sub-LLM calls |
| `max_cost_usd` | 5.0 | Cost limit in USD |
| `timeout_seconds` | 300 | Overall timeout |
| `max_tool_output_chars` | 50000 | Max chars per tool output |
| `log_trajectories` | True | Enable trajectory logging |
| `log_dir` | "./logs" | Directory for logs |

### Supported Models

**OpenAI:**
- gpt-4o, gpt-4o-mini
- gpt-4-turbo, gpt-4
- o1, o1-mini, o3-mini

**Anthropic:**
- claude-opus-4-5-20251101, claude-sonnet-4-20250514
- claude-3-5-sonnet-latest, claude-3-5-haiku-latest
- claude-3-opus-latest, claude-3-sonnet-20240229, claude-3-haiku-20240307

Short aliases `claude-sonnet`, `claude-haiku` and `claude-opus` resolve to the
matching `-latest` id. The full priced list lives in
`src/git_rlm/clients/anthropic.py`.

## Trajectory Logging

All queries are logged for debugging and analysis:

```bash
# List recent logs
git-rlm list-logs

# View specific log
git-rlm show-log logs/trajectory_20240115_143022_123456.jsonl
```

Log files contain:
- Query and configuration
- Each turn's code and output
- Sub-LLM calls
- Final answer and statistics

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Type checking
mypy src/git_rlm

# Linting
ruff check src/git_rlm
```

## Architecture

```
git_rlm/
├── config.py       # Configuration dataclass
├── tools.py        # Git command wrappers
├── repl.py         # Sandboxed Python REPL
├── clients/        # LLM client abstractions
│   ├── base.py     # Abstract base class
│   ├── openai.py   # OpenAI implementation
│   └── anthropic.py # Anthropic implementation
├── prompts.py      # System prompt templates
├── logger.py       # Trajectory logging
├── rlm.py          # Main GitRLM class
├── benchmark.py    # RLM vs baseline comparison
└── cli.py          # CLI interface
```

## Safety Features

- **Sandboxed REPL**: Restricted Python execution environment
- **Path Sanitization**: Prevents directory traversal attacks
- **Output Truncation**: Prevents context overflow
- **Cost Limits**: Automatic stopping when budget exceeded
- **Timeout Handling**: Commands and overall query timeouts

## References

- [RLM Paper (arXiv)](https://arxiv.org/abs/2512.24601) - Zhang, Kraska, Khattab, 2025
- [Official RLM Repository](https://github.com/alexzhang13/rlm)
- [RLM Minimal Implementation](https://github.com/alexzhang13/rlm-minimal)
- [Author's Blog Post](https://alexzhang13.github.io/blog/2025/rlm/)

## License

MIT License - see LICENSE file for details.
