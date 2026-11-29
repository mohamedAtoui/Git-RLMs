"""Resource-bounded Python worker with parent-side repository tools.

Process separation and an AST guard reduce accidental damage. They are not an
OS security boundary: run the application in a container for hostile input.
"""

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from git_rlm.clients.base import BaseLLMClient
from git_rlm.result import ExecutionResult
from git_rlm.tools import GitTools


class GitREPL:
    """Keep variables in a credential-free worker, never in the host interpreter."""

    def __init__(
        self,
        tools: GitTools,
        sub_llm: BaseLLMClient | None = None,
        max_output_chars: int = 50000,
        timeout_seconds: float = 30,
        memory_mb: int = 512,
        max_sub_calls: int = 100,
    ):
        if timeout_seconds <= 0 or memory_mb < 64 or max_output_chars <= 0:
            raise ValueError("Use a positive deadline/output limit and at least 64 MiB")
        self.tools = tools
        self.sub_llm = sub_llm
        self.max_output_chars = max_output_chars
        self.timeout_seconds = timeout_seconds
        self.memory_mb = memory_mb
        self.max_sub_calls = max_sub_calls
        self.sub_call_count = 0
        self.execution_count = 0
        self._process = None
        self._directory = None
        self._messages = queue.Queue()
        self._tool_names = set(tools.get_tool_descriptions()) - {"llm_query"}
        if sub_llm is not None:
            self._tool_names.add("llm_query")

    def _start(self):
        if os.name != "posix":
            raise RuntimeError("Resource-bounded execution requires Linux or macOS")
        self._directory = tempfile.TemporaryDirectory(prefix="git-rlm-worker-")
        self._messages = queue.Queue()
        self._process = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).with_name("worker.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=self._directory.name,
            env={"PATH": os.defpath, "LANG": "C.UTF-8"},
            start_new_session=True,
        )
        process, messages = self._process, self._messages

        def read():
            try:
                for line in process.stdout:
                    if len(line) > 2_000_000:
                        break
                    messages.put(json.loads(line))
            except (ValueError, OSError):
                pass
            messages.put({"type": "exit"})

        memory_limit = self.memory_mb * 1024 * 1024

        def monitor_memory():
            child = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    if child.memory_info().rss > memory_limit:
                        messages.put({"type": "memory"})
                        os.killpg(process.pid, signal.SIGKILL)
                        break
                except (psutil.Error, OSError):
                    break
                time.sleep(0.02)

        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=monitor_memory, daemon=True).start()
        self._send(
            {
                "memory_mb": self.memory_mb,
                "tools": sorted(self._tool_names),
                "context_info": {"repo_path": str(self.tools.repo_path)},
            }
        )
        if self._messages.get(timeout=5).get("type") != "ready":
            self.close()
            raise RuntimeError("Worker failed to initialize its resource limits")

    def _send(self, value):
        self._process.stdin.write(json.dumps(value) + "\n")
        self._process.stdin.flush()

    def _dispatch(self, message, destination):
        """Service only the explicit read-only tool allowlist; never accept objects."""
        try:
            name = message["name"]
            if name not in self._tool_names:
                raise ValueError("Unknown worker tool")
            if name == "llm_query":
                if self.sub_call_count >= self.max_sub_calls:
                    raise RuntimeError("Sub-call limit reached")
                self.sub_call_count += 1
                response = self.sub_llm.complete(
                    [
                        {"role": "system", "content": "Analyse repository data concisely."},
                        {"role": "user", "content": message["args"][0]},
                    ]
                )
                value = response.content
            else:
                value = getattr(self.tools, name)(*message["args"], **message["kwargs"])
            destination.put({"value": value})
        except Exception as exc:
            destination.put({"error": f"{type(exc).__name__}: {exc}"})

    def _request(self, command):
        if self._process is None:
            self._start()
        deadline = time.monotonic() + self.timeout_seconds
        self._send(command)
        while True:
            message = self._messages.get(timeout=max(0, deadline - time.monotonic()))
            if message["type"] == "memory":
                raise RuntimeError("Worker memory limit exceeded; state was discarded")
            if message["type"] == "exit":
                raise RuntimeError("Worker exited (possibly a memory limit); state was discarded")
            if message["type"] == "result":
                return message
            if message["type"] != "call":
                raise RuntimeError("Invalid worker response")
            response = queue.Queue()
            # A hung provider/tool cannot prevent termination of generated code.
            threading.Thread(target=self._dispatch, args=(message, response), daemon=True).start()
            self._send(response.get(timeout=max(0, deadline - time.monotonic())))

    def execute(self, code: str) -> ExecutionResult:
        self.execution_count += 1
        try:
            if len(code) > 100_000:
                raise ValueError("Code exceeds 100,000 characters")
            result = self._request(
                {"operation": "execute", "code": code, "max_output_chars": self.max_output_chars}
            )
            result.pop("type")
            return ExecutionResult(**result)
        except queue.Empty:
            self.close()
            return ExecutionResult(
                error=f"Timeout after {self.timeout_seconds}s; worker state discarded"
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self.close()
            return ExecutionResult(error=str(exc))

    def get_variable(self, name: str) -> Any:
        try:
            result = self._request({"operation": "get", "name": name})
        except (queue.Empty, OSError, RuntimeError) as exc:
            self.close()
            raise RuntimeError("Unable to read worker variable") from exc
        if result.get("missing"):
            raise KeyError(name)
        return result["value"]

    def set_variable(self, name: str, value: Any) -> None:
        if name.startswith("_") or name in self._tool_names:
            raise ValueError("Cannot replace private names or tools")
        self._request({"operation": "set", "name": name, "value": value})

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    if process.poll() is None:
                        try:
                            process.kill()
                        except OSError:
                            pass
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None

    def reset(self) -> None:
        self.close()
        self.execution_count = 0
        self.sub_call_count = 0

    def __del__(self):
        self.close()
