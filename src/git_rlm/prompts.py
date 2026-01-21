"""System prompt templates for Git-RLM."""

from typing import Any


SYSTEM_PROMPT_TEMPLATE = '''You are a git repository analyst. Answer questions by exploring the repository interactively using a Python REPL with git tools.

## Repository Information
- Path: {repo_path}
- Total commits: {total_commits}
- Contributors: {contributor_count}
- Files: {file_count}
- Active since: {first_commit_date} to {last_commit_date}
- Current branch: {current_branch}

## Available Tools

{tools_documentation}

## How to Explore

Write Python code in ```repl blocks to explore the repository:

```repl
# Example: Find recent commits about authentication
commits = git_log(grep="auth", n=10)
print(commits)
```

Store results in variables for later use:

```repl
# Get all Python files
py_files = list_files(pattern="*.py")
print(py_files)
```

Use `llm_query(prompt)` for analyzing large outputs or complex reasoning:

```repl
diff = git_show("abc123")
analysis = llm_query(f"Summarize the security implications of this change:\\n{{diff}}")
print(analysis)
```

## Strategy Tips (from RLM paper)

1. **Peek first**: Sample initial content to understand structure before diving deep
2. **Filter with code**: Use regex/string operations to filter before reading everything
3. **Chunk + recurse**: Break large outputs into pieces, use llm_query() per chunk
4. **Build incrementally**: Store findings in variables, combine at end
5. **Verify with sub-calls**: Double-check important findings with llm_query()

## Important Notes

- All tool outputs are automatically truncated to prevent overflow
- Variables persist between code blocks - reuse them
- Use print() to see results - only printed output is captured
- The llm_query() function calls a sub-model for analysis tasks

## Providing Your Answer

When you have enough information to answer, use one of these formats:

- `FINAL(your answer here)` - for direct text answers
- `FINAL_VAR(variable_name)` - to return a variable's contents

Example:
```repl
summary = "The bug was introduced in commit abc123 by John on 2024-01-15..."
print("Ready to provide final answer")
```
FINAL_VAR(summary)

Or for shorter answers:
FINAL(The repository has 150 commits from 5 contributors over 2 years.)

Now answer the following question by exploring the repository:

{user_query}'''


def build_tools_documentation(tools_dict: dict[str, dict[str, Any]]) -> str:
    """Build formatted documentation for available tools.

    Args:
        tools_dict: Dictionary from GitTools.get_tool_descriptions().

    Returns:
        Formatted documentation string.
    """
    lines = []
    for name, info in tools_dict.items():
        sig = info["signature"]
        desc = info["description"]
        lines.append(f"### `{name}{sig}`")
        lines.append(f"{desc}")
        lines.append("")

    return "\n".join(lines)


def build_system_prompt(
    repo_path: str,
    tools_dict: dict[str, dict[str, Any]],
    repo_stats: dict[str, str],
    user_query: str,
) -> str:
    """Build the complete system prompt.

    Args:
        repo_path: Path to the repository.
        tools_dict: Available tools documentation.
        repo_stats: Repository statistics.
        user_query: The user's question.

    Returns:
        Complete system prompt.
    """
    tools_doc = build_tools_documentation(tools_dict)

    return SYSTEM_PROMPT_TEMPLATE.format(
        repo_path=repo_path,
        total_commits=repo_stats.get("total_commits", "unknown"),
        contributor_count=repo_stats.get("contributors", "unknown"),
        file_count=repo_stats.get("files_tracked", "unknown"),
        first_commit_date=repo_stats.get("first_commit", "unknown"),
        last_commit_date=repo_stats.get("last_commit", "unknown"),
        current_branch=repo_stats.get("current_branch", "unknown"),
        tools_documentation=tools_doc,
        user_query=user_query,
    )


# Simpler prompt for non-RLM baseline comparison
BASELINE_PROMPT_TEMPLATE = '''You are a git repository analyst. Answer the following question about a git repository.

## Repository Information
- Path: {repo_path}
- Total commits: {total_commits}
- Contributors: {contributor_count}
- Files: {file_count}

## Repository Data

Here is information about the repository to help answer the question:

### Recent Commits
{recent_commits}

### File Structure
{file_structure}

### Additional Context
{additional_context}

## Question
{user_query}

Provide a comprehensive answer based on the information above. If the information is insufficient, explain what additional data would be needed.'''


def build_baseline_prompt(
    repo_path: str,
    repo_stats: dict[str, str],
    recent_commits: str,
    file_structure: str,
    additional_context: str,
    user_query: str,
) -> str:
    """Build prompt for non-RLM baseline comparison.

    Args:
        repo_path: Path to the repository.
        repo_stats: Repository statistics.
        recent_commits: Recent commit log.
        file_structure: File listing.
        additional_context: Any additional context.
        user_query: The user's question.

    Returns:
        Complete baseline prompt.
    """
    return BASELINE_PROMPT_TEMPLATE.format(
        repo_path=repo_path,
        total_commits=repo_stats.get("total_commits", "unknown"),
        contributor_count=repo_stats.get("contributors", "unknown"),
        file_count=repo_stats.get("files_tracked", "unknown"),
        recent_commits=recent_commits,
        file_structure=file_structure,
        additional_context=additional_context,
        user_query=user_query,
    )
