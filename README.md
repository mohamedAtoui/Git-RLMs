# Git-RLM

Ask questions about a Git repository through a model-driven Python exploration loop.
The model can inspect files, history and blame, keep intermediate variables, and ask
a smaller model to analyse excerpts. This is an experimental implementation of
[Recursive Language Models](https://arxiv.org/abs/2512.24601).

## Start

Python 3.10+ on Linux or macOS, Git, and an OpenAI or Anthropic API key are required.

```bash
pip install -e .
export OPENAI_API_KEY=your-key
git-rlm info --repo /path/to/repository
git-rlm query "Who introduced the current parser?" --repo /path/to/repository
```

Queries make paid model calls. Model pricing is an estimate from the client tables;
the budget check happens between turns and is not a provider-side spending cap.

## Python

```python
from pathlib import Path
from git_rlm import GitRLM, GitRLMConfig

agent = GitRLM(GitRLMConfig(
    repo_path=Path("/path/to/repository"),
    execution_timeout_seconds=30,
    execution_memory_mb=512,
))
result = agent.query("Which files implement authentication?")
print(result.answer if result.success else result.error)
```

Generated Python runs in a separate process with a minimal environment. Tools and
API clients remain in the parent. Variables persist between successful steps;
timeouts or worker termination discard them. Output is bounded while it is written.

**Process isolation is not a security sandbox for hostile code.** Linux applies a
hard address-space limit. macOS uses a sampled resident-memory watchdog, which can
overshoot before termination. Run the application inside a disposable container
when analysing untrusted inputs. See [execution limits](docs/execution.md).

## Evaluate

Create a four-question repository fixture and exact answer key without API calls:

```bash
python examples/benchmark_fixture.py /tmp/git-rlm-fixture
```

Use `Benchmark.run_cases()` with the generated `.cases.json` file to compare the
agent with the single-shot baseline. Reports separate **execution success** from
**answer correctness**; ungraded questions have `correct: null`.
See [benchmark usage](docs/benchmark.md). No comparative performance is claimed yet.

## Develop

```bash
pip install -e '.[dev]'
pytest -q
```

`src/git_rlm/` contains the agent, worker, tools and provider clients. `tests/`
contains offline regression tests; `examples/` contains the deterministic fixture.
GitHub Actions runs the suite on Python 3.10 and 3.12. MIT licensed.
