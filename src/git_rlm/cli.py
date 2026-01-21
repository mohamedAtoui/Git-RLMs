"""Command-line interface for Git-RLM."""

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from git_rlm.config import GitRLMConfig
from git_rlm.rlm import GitRLM


console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="git-rlm")
def main():
    """Git-RLM: A Recursive Language Model for git repository understanding."""
    pass


@main.command()
@click.argument("question")
@click.option(
    "--repo", "-r",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=".",
    help="Path to the git repository (default: current directory)",
)
@click.option(
    "--model", "-m",
    default="gpt-4o",
    help="Root model to use (default: gpt-4o)",
)
@click.option(
    "--sub-model", "-s",
    default="gpt-4o-mini",
    help="Sub-model for llm_query() calls (default: gpt-4o-mini)",
)
@click.option(
    "--max-turns", "-t",
    default=20,
    type=int,
    help="Maximum REPL interaction turns (default: 20)",
)
@click.option(
    "--max-cost",
    default=5.0,
    type=float,
    help="Maximum cost in USD (default: 5.0)",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Show detailed output including trajectory",
)
@click.option(
    "--no-log",
    is_flag=True,
    help="Disable trajectory logging",
)
@click.option(
    "--log-dir",
    type=click.Path(path_type=Path),
    default="./logs",
    help="Directory for trajectory logs (default: ./logs)",
)
def query(
    question: str,
    repo: Path,
    model: str,
    sub_model: str,
    max_turns: int,
    max_cost: float,
    verbose: bool,
    no_log: bool,
    log_dir: Path,
):
    """Ask a question about a git repository.

    QUESTION is the question to ask about the repository.

    Examples:

        git-rlm query "Who introduced the login bug?"

        git-rlm query "How has the API changed in the last month?" --repo ./my-project

        git-rlm query "What files handle authentication?" -m claude-sonnet -v
    """
    try:
        config = GitRLMConfig(
            repo_path=repo,
            root_model=model,
            sub_model=sub_model,
            max_turns=max_turns,
            max_cost_usd=max_cost,
            log_trajectories=not no_log,
            log_dir=log_dir,
        )
    except ValueError as e:
        console.print(f"[red]Configuration error:[/red] {e}")
        sys.exit(1)

    console.print(Panel(
        f"[bold]Repository:[/bold] {config.repo_path}\n"
        f"[bold]Model:[/bold] {model} (sub: {sub_model})\n"
        f"[bold]Question:[/bold] {question}",
        title="Git-RLM Query",
        border_style="blue",
    ))

    with console.status("[bold green]Analyzing repository...", spinner="dots"):
        try:
            rlm = GitRLM(config)
            result = rlm.query(question)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            sys.exit(1)

    # Display result
    if result.success:
        console.print("\n")
        console.print(Panel(
            Markdown(result.answer or ""),
            title="Answer",
            border_style="green",
        ))
    else:
        console.print("\n")
        console.print(Panel(
            f"[red]{result.error}[/red]",
            title="Error",
            border_style="red",
        ))

    # Display stats
    stats_table = Table(title="Execution Statistics", show_header=False)
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="white")

    stats_table.add_row("Total Cost", f"${result.total_cost_usd:.4f}")
    stats_table.add_row("  Root LLM", f"${result.root_cost_usd:.4f}")
    stats_table.add_row("  Sub LLM", f"${result.sub_cost_usd:.4f}")
    stats_table.add_row("Total Tokens", f"{result.total_tokens:,}")
    stats_table.add_row("Turns", str(result.total_turns))
    stats_table.add_row("Sub-calls", str(result.total_sub_calls))
    stats_table.add_row("Duration", f"{result.duration_seconds:.1f}s")

    console.print("\n")
    console.print(stats_table)

    # Show trajectory if verbose
    if verbose and result.trajectory:
        console.print("\n[bold]Trajectory:[/bold]")
        for turn in result.trajectory:
            turn_num = turn.get("turn", "?")
            console.print(f"\n[cyan]Turn {turn_num}:[/cyan]")

            if turn.get("code_blocks"):
                for i, code in enumerate(turn["code_blocks"]):
                    console.print(f"  [dim]Code block {i+1}:[/dim]")
                    console.print(f"  ```python\n  {code[:500]}{'...' if len(code) > 500 else ''}\n  ```")

            if turn.get("outputs"):
                for i, output in enumerate(turn["outputs"]):
                    console.print(f"  [dim]Output {i+1}:[/dim]")
                    output_preview = output[:300] + "..." if len(output) > 300 else output
                    console.print(f"  {output_preview}")

            if turn.get("final"):
                console.print("  [green]Final answer provided[/green]")

    if not result.success:
        sys.exit(1)


@main.command()
@click.option(
    "--repo", "-r",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=".",
    help="Path to the git repository (default: current directory)",
)
def info(repo: Path):
    """Show information about a git repository."""
    from git_rlm.tools import GitTools

    try:
        tools = GitTools(repo)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    console.print(Panel(
        tools.get_repo_stats(),
        title=f"Repository: {repo.resolve()}",
        border_style="blue",
    ))


@main.command()
@click.argument("log_file", type=click.Path(exists=True, path_type=Path))
def show_log(log_file: Path):
    """Display a trajectory log file."""
    from git_rlm.logger import load_trajectory

    try:
        trajectory = load_trajectory(log_file)
    except Exception as e:
        console.print(f"[red]Error loading log:[/red] {e}")
        sys.exit(1)

    # Display metadata
    console.print(Panel(
        f"[bold]Query:[/bold] {trajectory.get('query', 'N/A')}\n"
        f"[bold]Repository:[/bold] {trajectory.get('repo_path', 'N/A')}\n"
        f"[bold]Start:[/bold] {trajectory.get('start_time', 'N/A')}\n"
        f"[bold]Duration:[/bold] {trajectory.get('duration_seconds', 0):.1f}s",
        title="Session Info",
        border_style="blue",
    ))

    # Display result
    result = trajectory.get("result", {})
    if result.get("answer"):
        console.print(Panel(
            Markdown(result["answer"]),
            title="Answer",
            border_style="green",
        ))
    elif result.get("error"):
        console.print(Panel(
            f"[red]{result['error']}[/red]",
            title="Error",
            border_style="red",
        ))

    # Display totals
    totals = trajectory.get("totals", {})
    stats_table = Table(title="Statistics", show_header=False)
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="white")
    stats_table.add_row("Cost", f"${totals.get('cost_usd', 0):.4f}")
    stats_table.add_row("Tokens", f"{totals.get('tokens', 0):,}")
    stats_table.add_row("Turns", str(totals.get("turns", 0)))
    stats_table.add_row("Sub-calls", str(totals.get("sub_calls", 0)))
    console.print(stats_table)

    # Display turns
    turns = trajectory.get("turns", [])
    console.print(f"\n[bold]Turns ({len(turns)}):[/bold]")
    for turn in turns:
        if turn.get("type") == "sub_call":
            console.print(f"  [yellow]Sub-call in turn {turn.get('turn')}[/yellow]")
        else:
            turn_num = turn.get("turn", "?")
            code_count = len(turn.get("code_blocks", []))
            console.print(f"  [cyan]Turn {turn_num}:[/cyan] {code_count} code blocks")


@main.command()
@click.option(
    "--log-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default="./logs",
    help="Directory containing trajectory logs",
)
@click.option(
    "--limit", "-n",
    default=10,
    type=int,
    help="Number of recent logs to show",
)
def list_logs(log_dir: Path, limit: int):
    """List recent trajectory logs."""
    from git_rlm.logger import list_trajectories, load_trajectory

    logs = list_trajectories(log_dir)[:limit]

    if not logs:
        console.print("[yellow]No trajectory logs found.[/yellow]")
        return

    table = Table(title=f"Recent Trajectories (showing {len(logs)})")
    table.add_column("File", style="cyan")
    table.add_column("Query", style="white", max_width=40)
    table.add_column("Result", style="green")
    table.add_column("Cost", style="yellow")

    for log_path in logs:
        try:
            data = load_trajectory(log_path)
            query = data.get("query", "N/A")[:40]
            result = "✓" if data.get("result", {}).get("answer") else "✗"
            cost = f"${data.get('totals', {}).get('cost_usd', 0):.4f}"
            table.add_row(log_path.name, query, result, cost)
        except Exception:
            table.add_row(log_path.name, "[error]", "-", "-")

    console.print(table)


if __name__ == "__main__":
    main()
