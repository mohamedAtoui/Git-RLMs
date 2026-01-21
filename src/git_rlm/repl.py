"""Sandboxed Python REPL environment for Git-RLM."""

import io
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from typing import Any, Callable

from git_rlm.clients.base import BaseLLMClient
from git_rlm.result import ExecutionResult
from git_rlm.tools import GitTools


class GitREPL:
    """Sandboxed Python execution environment with variable persistence.

    The REPL provides a controlled environment where the LLM can execute
    Python code with access to git tools and sub-LLM queries.
    """

    # Builtins allowed in the sandbox
    ALLOWED_BUILTINS = {
        "abs", "all", "any", "bool", "chr", "dict", "dir", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "getattr",
        "hasattr", "hash", "hex", "int", "isinstance", "issubclass",
        "iter", "len", "list", "map", "max", "min", "next", "oct",
        "ord", "pow", "print", "range", "repr", "reversed", "round",
        "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
    }

    def __init__(
        self,
        tools: GitTools,
        sub_llm: BaseLLMClient | None = None,
        max_output_chars: int = 50000,
    ):
        """Initialize the REPL environment.

        Args:
            tools: GitTools instance for repository operations.
            sub_llm: LLM client for sub-queries (optional).
            max_output_chars: Maximum characters for captured output.
        """
        self.tools = tools
        self.sub_llm = sub_llm
        self.max_output_chars = max_output_chars

        # Persistent variables across executions
        self.globals: dict[str, Any] = {}

        # Statistics
        self.sub_call_count = 0
        self.execution_count = 0

        # Initialize the execution environment
        self._setup_environment()

    def _setup_environment(self) -> None:
        """Set up the sandboxed execution environment."""
        # Create restricted builtins
        import builtins
        safe_builtins = {
            name: getattr(builtins, name)
            for name in self.ALLOWED_BUILTINS
            if hasattr(builtins, name)
        }

        # Add essential imports that are safe
        safe_builtins["__import__"] = self._restricted_import

        # Base globals with restricted builtins
        self.globals = {
            "__builtins__": safe_builtins,
            "__name__": "__repl__",
        }

        # Add git tools
        self.globals.update({
            "git_log": self.tools.git_log,
            "git_show": self.tools.git_show,
            "git_diff": self.tools.git_diff,
            "git_blame": self.tools.git_blame,
            "read_file": self.tools.read_file,
            "search_code": self.tools.search_code,
            "get_file_at": self.tools.get_file_at,
            "list_files": self.tools.list_files,
            "get_branches": self.tools.get_branches,
            "get_tags": self.tools.get_tags,
            "get_repo_stats": self.tools.get_repo_stats,
        })

        # Add llm_query if sub_llm is available
        if self.sub_llm:
            self.globals["llm_query"] = self._make_llm_query

        # Add repository context info
        self.globals["context_info"] = self._get_context_info()

        # Pre-import safe modules
        import re
        import json
        from collections import Counter, defaultdict
        from datetime import datetime, timedelta

        self.globals.update({
            "re": re,
            "json": json,
            "Counter": Counter,
            "defaultdict": defaultdict,
            "datetime": datetime,
            "timedelta": timedelta,
        })

    def _restricted_import(
        self,
        name: str,
        globals: dict | None = None,
        locals: dict | None = None,
        fromlist: tuple = (),
        level: int = 0,
    ) -> Any:
        """Restricted import that only allows safe modules.

        Args:
            name: Module name to import.
            globals: Global namespace.
            locals: Local namespace.
            fromlist: Names to import from module.
            level: Relative import level.

        Returns:
            Imported module.

        Raises:
            ImportError: If module is not in allowed list.
        """
        allowed_modules = {
            "re", "json", "math", "string", "collections",
            "datetime", "itertools", "functools", "operator",
            "textwrap", "difflib",
        }

        if name.split(".")[0] not in allowed_modules:
            raise ImportError(f"Import of '{name}' is not allowed in the sandbox")

        return __import__(name, globals, locals, fromlist, level)

    def _get_context_info(self) -> dict[str, Any]:
        """Get repository context information.

        Returns:
            Dictionary with repository metadata.
        """
        try:
            stats_output = self.tools.get_repo_stats()
            lines = stats_output.split("\n")
            info = {}
            for line in lines:
                if ":" in line and not line.startswith(" "):
                    key, value = line.split(":", 1)
                    key = key.strip().lower().replace(" ", "_")
                    info[key] = value.strip()
            return info
        except Exception:
            return {"repo_path": str(self.tools.repo_path)}

    def _make_llm_query(self, prompt: str) -> str:
        """Make a sub-LLM query.

        Args:
            prompt: The prompt to send to the sub-LLM.

        Returns:
            The LLM's response text.

        Raises:
            RuntimeError: If sub_llm is not configured.
        """
        if not self.sub_llm:
            raise RuntimeError("Sub-LLM not configured")

        self.sub_call_count += 1

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant analyzing git repository data. "
                    "Provide concise, accurate responses. Focus on extracting "
                    "the specific information requested."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        response = self.sub_llm.complete(messages)
        return response.content

    def execute(self, code: str) -> ExecutionResult:
        """Execute Python code in the sandboxed environment.

        Args:
            code: Python code to execute.

        Returns:
            ExecutionResult with stdout, stderr, error, and variables.
        """
        self.execution_count += 1

        # Capture stdout and stderr
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()

        error: str | None = None

        try:
            with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                # Compile and execute
                compiled = compile(code, "<repl>", "exec")
                exec(compiled, self.globals)

        except SyntaxError as e:
            error = f"SyntaxError: {e.msg} (line {e.lineno})"
        except Exception as e:
            error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

        # Get captured output
        stdout = stdout_buffer.getvalue()
        stderr = stderr_buffer.getvalue()

        # Truncate if necessary
        if len(stdout) > self.max_output_chars:
            stdout = stdout[: self.max_output_chars] + f"\n[Truncated at {self.max_output_chars} chars]"
        if len(stderr) > self.max_output_chars:
            stderr = stderr[: self.max_output_chars] + f"\n[Truncated at {self.max_output_chars} chars]"

        # Get user-defined variables (exclude builtins and tools)
        excluded_keys = {
            "__builtins__", "__name__", "git_log", "git_show", "git_diff",
            "git_blame", "read_file", "search_code", "get_file_at",
            "list_files", "get_branches", "get_tags", "get_repo_stats",
            "llm_query", "context_info", "re", "json", "Counter",
            "defaultdict", "datetime", "timedelta",
        }
        user_vars = {
            k: self._safe_repr(v)
            for k, v in self.globals.items()
            if k not in excluded_keys and not k.startswith("_")
        }

        return ExecutionResult(
            stdout=stdout,
            stderr=stderr,
            error=error,
            variables=user_vars,
        )

    def _safe_repr(self, value: Any, max_len: int = 1000) -> str:
        """Get a safe string representation of a value.

        Args:
            value: Value to represent.
            max_len: Maximum length of representation.

        Returns:
            String representation, truncated if necessary.
        """
        try:
            r = repr(value)
            if len(r) > max_len:
                r = r[: max_len] + "..."
            return r
        except Exception:
            return f"<{type(value).__name__}>"

    def reset(self) -> None:
        """Reset the REPL environment to initial state."""
        self.sub_call_count = 0
        self.execution_count = 0
        self._setup_environment()

    def get_variable(self, name: str) -> Any:
        """Get a variable from the REPL namespace.

        Args:
            name: Variable name.

        Returns:
            Variable value.

        Raises:
            KeyError: If variable doesn't exist.
        """
        if name not in self.globals:
            raise KeyError(f"Variable '{name}' not found")
        return self.globals[name]

    def set_variable(self, name: str, value: Any) -> None:
        """Set a variable in the REPL namespace.

        Args:
            name: Variable name.
            value: Variable value.
        """
        self.globals[name] = value
