"""Private JSON worker. Deliberately imports only Python's standard library."""

import ast
import builtins
import contextlib
import io
import json
import resource
import sys

ALLOWED_MODULES = {
    "re",
    "json",
    "math",
    "string",
    "collections",
    "datetime",
    "itertools",
    "functools",
    "operator",
    "textwrap",
    "difflib",
}
BUILTINS = (
    "abs all any bool chr dict divmod enumerate filter float format frozenset hash hex "
    "int isinstance issubclass iter len list map max min next oct ord pow print range repr "
    "reversed round set slice sorted str sum tuple type zip"
).split()


class BoundedOutput(io.StringIO):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.truncated = False

    def write(self, value):
        remaining = self.limit - self.tell()
        self.truncated |= len(value) > remaining
        super().write(value[:remaining])
        return len(value)

    def value(self):
        return self.getvalue() + ("\n[Truncated output]" if self.truncated else "")


def validate(source):
    tree = ast.parse(source, "<repl>", "exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attribute access is disabled")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names are disabled")
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef)):
            raise ValueError("Class and async definitions are disabled")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            raise ValueError("Private function names are disabled")
    return compile(tree, "<repl>", "exec")


def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in ALLOWED_MODULES:
        raise ImportError(f"Import of '{name}' is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def send(message):
    sys.__stdout__.write(json.dumps(message) + "\n")
    sys.__stdout__.flush()


def rpc(name):
    def call(*args, **kwargs):
        send({"type": "call", "name": name, "args": args, "kwargs": kwargs})
        result = json.loads(sys.__stdin__.readline())
        if result.get("error"):
            raise RuntimeError(result["error"])
        return result["value"]

    return call


def safe_repr(value):
    try:
        return repr(value)[:1000]
    except Exception:
        return "<unrepresentable>"


def main():
    initial = json.loads(sys.stdin.readline())
    memory = initial["memory_mb"] * 1024 * 1024
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    safe = {name: getattr(builtins, name) for name in BUILTINS}
    safe["__import__"] = restricted_import
    namespace = {"__builtins__": safe, "__name__": "__repl__"}
    for name in initial["tools"]:
        namespace[name] = rpc(name)
    namespace["context_info"] = initial["context_info"]
    for module in ("re", "json"):
        namespace[module] = __import__(module)
    from collections import Counter, defaultdict
    from datetime import datetime, timedelta

    namespace.update(
        Counter=Counter, defaultdict=defaultdict, datetime=datetime, timedelta=timedelta
    )
    excluded = set(namespace)
    send({"type": "ready"})
    for line in sys.stdin:
        command = json.loads(line)
        operation = command["operation"]
        if operation == "set":
            namespace[command["name"]] = command["value"]
            send({"type": "result", "value": None})
            continue
        if operation == "get":
            name = command["name"]
            if name not in namespace or name in excluded:
                send({"type": "result", "missing": True})
                continue
            value = namespace[name]
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError):
                value = safe_repr(value)
            send({"type": "result", "value": value})
            continue
        stdout = BoundedOutput(command["max_output_chars"])
        stderr = BoundedOutput(command["max_output_chars"])
        error = None
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(validate(command["code"]), namespace)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
        variables = {
            key: safe_repr(value)
            for key, value in namespace.items()
            if key not in excluded and not key.startswith("_")
        }
        send(
            {
                "type": "result",
                "stdout": stdout.value(),
                "stderr": stderr.value(),
                "error": error,
                "variables": variables,
            }
        )


if __name__ == "__main__":
    main()
