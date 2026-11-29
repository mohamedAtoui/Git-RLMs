"""Main GitRLM class - the core recursive language model implementation."""

import re
import time
from typing import Any

from git_rlm.clients import create_client
from git_rlm.config import GitRLMConfig
from git_rlm.logger import RLMLogger
from git_rlm.prompts import build_system_prompt
from git_rlm.repl import GitREPL
from git_rlm.result import RLMResult
from git_rlm.tools import GitTools


class GitRLM:
    """Recursive Language Model for git repository understanding.

    The GitRLM class implements the core RLM loop:
    1. Send query to LLM with system prompt
    2. Extract code blocks from response
    3. Execute code in sandboxed REPL
    4. Feed results back to LLM
    5. Repeat until FINAL() answer or limits reached
    """

    def __init__(self, config: GitRLMConfig):
        """Initialize GitRLM.

        Args:
            config: Configuration for the RLM instance.
        """
        self.config = config
        self.tools = GitTools(
            repo_path=config.repo_path,
            max_output_chars=config.max_tool_output_chars,
        )

        # Create LLM clients
        self.root_llm = create_client(config.root_model)
        self.sub_llm = create_client(config.sub_model)

        # Create REPL with sub-LLM for llm_query()
        self.repl = GitREPL(
            tools=self.tools,
            sub_llm=self.sub_llm,
            max_output_chars=config.max_tool_output_chars,
            timeout_seconds=config.execution_timeout_seconds,
            memory_mb=config.execution_memory_mb,
            max_sub_calls=config.max_sub_calls,
        )

        # Logger (optional)
        self.logger: RLMLogger | None = None
        if config.log_trajectories:
            self.logger = RLMLogger(config.log_dir)

    def query(self, user_query: str) -> RLMResult:
        """Execute an RLM query against the repository.

        Args:
            user_query: The user's question about the repository.

        Returns:
            RLMResult with answer, costs, and trajectory.
        """
        start_time = time.time()

        # Reset REPL state for new query
        self.repl.reset()
        self.root_llm.reset_stats()
        self.sub_llm.reset_stats()

        # Start logging if enabled
        if self.logger:
            self.logger.start_session(
                query=user_query,
                repo_path=str(self.config.repo_path),
                config={
                    "root_model": self.config.root_model,
                    "sub_model": self.config.sub_model,
                    "max_turns": self.config.max_turns,
                    "max_sub_calls": self.config.max_sub_calls,
                },
            )

        # Build system prompt with repository context
        repo_stats = self._get_repo_stats()
        system_prompt = build_system_prompt(
            repo_path=str(self.config.repo_path),
            tools_dict=self.tools.get_tool_descriptions(),
            repo_stats=repo_stats,
            user_query=user_query,
        )

        # Initialize conversation
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Please answer this question about the repository: {user_query}",
            },
        ]

        answer: str | None = None
        error: str | None = None
        trajectory: list[dict[str, Any]] = []

        for turn in range(self.config.max_turns):
            # Check cost limits
            total_cost = self.root_llm.stats.total_cost_usd + self.sub_llm.stats.total_cost_usd
            if total_cost > self.config.max_cost_usd:
                error = f"Cost limit exceeded: ${total_cost:.4f} > ${self.config.max_cost_usd}"
                break

            # Check sub-call limits
            if self.repl.sub_call_count > self.config.max_sub_calls:
                error = (
                    f"Sub-call limit exceeded: {self.repl.sub_call_count} "
                    f"> {self.config.max_sub_calls}"
                )
                break

            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.config.timeout_seconds:
                error = f"Timeout exceeded: {elapsed:.1f}s > {self.config.timeout_seconds}s"
                break

            # Get LLM response
            try:
                response = self.root_llm.complete(messages)
            except Exception as e:
                error = f"LLM error: {e}"
                break

            llm_content = response.content

            # Check for final answer
            final_answer = self._extract_final(llm_content)
            if final_answer is not None:
                answer = final_answer
                # Log final turn
                if self.logger:
                    self.logger.log_turn(
                        turn_number=turn,
                        llm_response=llm_content,
                        code_blocks=[],
                        execution_results=[],
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        cost_usd=response.cost_usd,
                    )
                trajectory.append(
                    {
                        "turn": turn,
                        "response": llm_content,
                        "final": True,
                    }
                )
                break

            # Extract and execute code blocks
            code_blocks = self._extract_code_blocks(llm_content)

            if not code_blocks:
                # No code and no final answer - prompt for action
                messages.append({"role": "assistant", "content": llm_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Write Python in a ```repl block to explore, "
                            "or answer with FINAL(text) or FINAL_VAR(name)."
                        ),
                    }
                )
                continue

            # Execute each code block
            execution_outputs: list[str] = []
            execution_results: list[dict[str, Any]] = []

            for code in code_blocks:
                result = self.repl.execute(code)
                execution_results.append(
                    {
                        "code": code,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "error": result.error,
                    }
                )

                if result.error:
                    execution_outputs.append(f"Error:\n{result.error}")
                elif result.stdout:
                    execution_outputs.append(result.stdout)
                elif result.stderr:
                    execution_outputs.append(f"Stderr:\n{result.stderr}")
                else:
                    execution_outputs.append("(Code executed successfully, no output)")

            # Log turn
            if self.logger:
                self.logger.log_turn(
                    turn_number=turn,
                    llm_response=llm_content,
                    code_blocks=code_blocks,
                    execution_results=execution_results,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cost_usd=response.cost_usd,
                )

            trajectory.append(
                {
                    "turn": turn,
                    "response": llm_content,
                    "code_blocks": code_blocks,
                    "outputs": execution_outputs,
                }
            )

            # Add to conversation
            messages.append({"role": "assistant", "content": llm_content})

            # Format output for next turn
            output_text = "\n\n---\n\n".join(execution_outputs)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Output:\n```\n{output_text}\n```\n\n"
                        "Continue exploring or provide your final answer."
                    ),
                }
            )

        else:
            # Loop completed without finding answer
            if answer is None and error is None:
                error = f"Max turns ({self.config.max_turns}) exceeded without finding answer"

        # Calculate final stats
        duration = time.time() - start_time
        root_cost = self.root_llm.stats.total_cost_usd
        sub_cost = self.sub_llm.stats.total_cost_usd
        total_cost = root_cost + sub_cost
        total_tokens = self.root_llm.stats.total_tokens + self.sub_llm.stats.total_tokens

        # End logging session
        if self.logger:
            self.logger.end_session(
                answer=answer,
                error=error,
                total_cost_usd=total_cost,
                total_tokens=total_tokens,
                total_turns=len(trajectory),
                total_sub_calls=self.repl.sub_call_count,
            )

        self.repl.close()
        return RLMResult(
            answer=answer,
            error=error,
            total_cost_usd=total_cost,
            root_cost_usd=root_cost,
            sub_cost_usd=sub_cost,
            total_tokens=total_tokens,
            total_turns=len(trajectory),
            total_sub_calls=self.repl.sub_call_count,
            duration_seconds=duration,
            trajectory=trajectory if self.config.log_trajectories else None,
        )

    def _get_repo_stats(self) -> dict[str, str]:
        """Get repository statistics for the system prompt.

        Returns:
            Dictionary with repository metadata.
        """
        try:
            stats_output = self.tools.get_repo_stats()
            stats = {}
            for line in stats_output.split("\n"):
                if ":" in line and not line.startswith(" "):
                    key, value = line.split(":", 1)
                    key = key.strip().lower().replace(" ", "_")
                    stats[key] = value.strip()
            return stats
        except Exception:
            return {
                "total_commits": "unknown",
                "contributors": "unknown",
                "files_tracked": "unknown",
                "first_commit": "unknown",
                "last_commit": "unknown",
                "current_branch": "unknown",
            }

    def _extract_final(self, response: str) -> str | None:
        """Extract final answer from LLM response.

        Detects two patterns:
        - FINAL(answer text here) - Direct text answer
        - FINAL_VAR(variable_name) - Return variable contents

        Args:
            response: The LLM's response text.

        Returns:
            Final answer string, or None if no final answer found.
        """
        # Check for FINAL_VAR() first (more specific)
        match = re.search(r"FINAL_VAR\((\w+)\)", response)
        if match:
            var_name = match.group(1)
            try:
                value = self.repl.get_variable(var_name)
                return str(value)
            except KeyError:
                return f"Variable '{var_name}' not found in REPL namespace"

        # Check for FINAL() - handle multiline content
        match = re.search(r"FINAL\((.*?)\)", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Fallback: check for FINAL at end of response with content after
        # This handles cases where the model forgets the closing paren
        match = re.search(r"FINAL\(([^)]+)$", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        return None

    def _extract_code_blocks(self, response: str) -> list[str]:
        """Extract Python code blocks from LLM response.

        Looks for ```repl or ```python code blocks.

        Args:
            response: The LLM's response text.

        Returns:
            List of code strings.
        """
        # Match ```repl or ```python blocks
        pattern = r"```(?:repl|python)\s*\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        return [m.strip() for m in matches if m.strip()]
