# Execution limits

Generated Python executes in a persistent `python -I` child, using a temporary
working directory and an environment containing only PATH and LANG. No API keys,
provider clients or repository objects are serialized into the worker. The wire
format is JSON, not pickle. Read-only repository operations are serviced through
an explicit parent-side allowlist; paths resolve inside the repository root.

Each execution has a 30-second wall deadline after worker initialization. The
parent kills the process group on timeout or excessive resident memory. Worker
initialization has its own five-second deadline. A timed-out tool/provider thread
may finish its existing request afterward; termination does not cancel a request
already accepted by a provider. The sub-call quota prevents additional dispatches.

On Linux, RLIMIT_AS enforces a 512 MiB virtual address-space cap by default. An RSS
watchdog also samples every 20 ms. macOS does not enforce RLIMIT_AS consistently,
so only the RSS watchdog is used there. It terminates an over-limit worker but is
not an instantaneous allocation limit. Limits are configurable through GitRLMConfig.

The restricted imports, builtins and private-attribute checks reduce accidental
access. They are not proof of Python sandbox security. Hostile generated code
requires OS-level containment: run the whole application in a disposable container,
mount only the target repository read-only, and restrict network and host resources.
Do not expose this REPL as a public multi-tenant service.

A killed worker loses its namespace. Ordinary Python exceptions preserve it.
Call `reset()` to discard state explicitly, or `close()` when using GitREPL directly.
The agent closes its worker after each query. Windows execution fails explicitly
because the required process-group and resource controls are POSIX-specific.
