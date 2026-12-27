"""Rich Typer CLI for chatting with Mnemo and inspecting/controlling persistent memory."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from mnemo.agent.engine import MnemoAgent
from mnemo.config import Settings
from mnemo.domain.enums import MemoryStatus, MemoryType

app = typer.Typer(
    name="mnemo",
    help="Mnemo — Personal AI Agent with versioned, decaying, dual-hybrid persistent memory.",
    no_args_is_help=True,
)
memories_app = typer.Typer(help="Inspect, search, edit, delete, and expire memories.")
security_app = typer.Typer(help="Test prompt-injection and memory-poisoning security guardrails.")
app.add_typer(memories_app, name="memories")
app.add_typer(security_app, name="security")

console = Console()


def _make_agent(db_url: str | None = None) -> MnemoAgent:
    settings = Settings(database_url=db_url) if db_url else Settings()
    return MnemoAgent(settings=settings)


def _render_turn(result) -> None:
    console.print(Panel(result.reply, title=f"Mnemo ({result.model_used})", border_style="cyan"))

    if result.citations:
        ct = Table(title="Memory Citations", show_header=True, header_style="bold magenta")
        ct.add_column("ID", style="dim")
        ct.add_column("Status")
        ct.add_column("Type")
        ct.add_column("Channels / Queries")
        ct.add_column("Score", justify="right")
        ct.add_column("Content")
        for c in result.citations:
            ct.add_row(
                c.memory_id,
                c.status.value,
                c.memory_type.value,
                f"{'+'.join(c.matched_channels)} | {'+'.join(c.matched_queries)}",
                f"{c.score:.4f}",
                c.content,
            )
        console.print(ct)

    if result.memory_actions:
        at = Table(title="Memory Actions", show_header=True, header_style="bold green")
        at.add_column("Action")
        at.add_column("Memory ID")
        at.add_column("Target")
        at.add_column("Reason")
        for a in result.memory_actions:
            at.add_row(a.action, a.memory_id or "-", a.target_memory_id or "-", a.reason)
        console.print(at)


@app.command()
def chat(
    message: str | None = typer.Argument(None, help="Single message (omit for interactive REPL)."),
    conversation_id: str = typer.Option(
        "cli-session", "--conversation", "-c", help="Conversation ID."
    ),
    user_id: str | None = typer.Option(None, "--user", "-u", help="User ID scope."),
    db_url: str | None = typer.Option(None, "--db", help="Override DATABASE_URL."),
) -> None:
    """Chat with Mnemo (single-shot or interactive session)."""
    agent = _make_agent(db_url)
    try:
        if message:
            result = agent.chat(message, conversation_id=conversation_id, user_id=user_id)
            _render_turn(result)
            return

        console.print(
            Panel(
                "Interactive Mnemo session started. Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
                title="Mnemo REPL",
                border_style="blue",
            )
        )
        while True:
            try:
                user_in = console.input("[bold yellow]you>[/bold yellow] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\nBye!")
                break
            if user_in.lower() in {"exit", "quit", ":q"}:
                break
            if not user_in:
                continue
            result = agent.chat(user_in, conversation_id=conversation_id, user_id=user_id)
            _render_turn(result)
    finally:
        agent.close()


@memories_app.command("list")
def list_memories_cmd(
    archived: bool = typer.Option(False, "--archived", help="Include superseded/expired memories."),
    status: str | None = typer.Option(None, "--status", help="Comma-separated status filter."),
    memory_type: MemoryType | None = typer.Option(None, "--type", help="Filter by memory tier."),
    category: str | None = typer.Option(None, "--category", help="Filter by category."),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    limit: int = typer.Option(50, "--limit", "-n"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """List persisted memories."""
    agent = _make_agent(db_url)
    try:
        statuses: list[MemoryStatus] | None = None
        if status:
            statuses = [MemoryStatus(s.strip().lower()) for s in status.split(",") if s.strip()]
        elif archived:
            statuses = [MemoryStatus.SUPERSEDED, MemoryStatus.EXPIRED]
        else:
            statuses = [MemoryStatus.ACTIVE]

        items = agent.list_memories(
            user_id=user_id,
            statuses=statuses,
            memory_type=memory_type,
            category=category,
            limit=limit,
        )
        table = Table(title=f"Memories ({len(items)})", show_header=True, header_style="bold cyan")
        table.add_column("ID", style="dim")
        table.add_column("Status")
        table.add_column("Type")
        table.add_column("Imp", justify="right")
        table.add_column("Slot / Pref")
        table.add_column("Superseded By")
        table.add_column("Expires")
        table.add_column("Content")
        for m in items:
            slot = m.preference_key or m.slot_key or "-"
            exp = m.expires_at.strftime("%Y-%m-%d") if m.expires_at else "-"
            table.add_row(
                m.id,
                m.status.value,
                m.memory_type.value,
                f"{m.importance_score:.2f}",
                slot,
                m.superseded_by or "-",
                exp,
                m.content,
            )
        console.print(table)
    finally:
        agent.close()


@memories_app.command("archived")
def archived_memories_cmd(
    user_id: str | None = typer.Option(None, "--user", "-u"),
    limit: int = typer.Option(50, "--limit", "-n"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Inspect archived (superseded and expired) memories."""
    list_memories_cmd(
        archived=True,
        status=None,
        memory_type=None,
        category=None,
        user_id=user_id,
        limit=limit,
        db_url=db_url,
    )


@memories_app.command("search")
def search_memories_cmd(
    query: str = typer.Argument(..., help="Search query."),
    prev: str | None = typer.Option(None, "--prev", help="Preceding message for dual query."),
    historical: bool = typer.Option(
        False, "--historical", help="Include superseded/expired records."
    ),
    top_k: int = typer.Option(6, "--top-k", "-k"),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Run Dual + Hybrid search and inspect RRF scoring breakdown."""
    agent = _make_agent(db_url)
    try:
        uid = user_id or agent.settings.mnemo_default_user_id
        hits, hist_mode = agent.retriever.retrieve(
            uid,
            query,
            previous_context=prev,
            top_k=top_k,
            include_superseded=True if historical else None,
            include_expired=True if historical else None,
            touch=False,
        )
        table = Table(
            title=f"Hybrid Search (historical_mode={hist_mode})",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("ID")
        table.add_column("Status")
        table.add_column("Vec", justify="right")
        table.add_column("FTS", justify="right")
        table.add_column("Decay", justify="right")
        table.add_column("Final", justify="right")
        table.add_column("Queries")
        table.add_column("Content")
        for h in hits:
            table.add_row(
                h.memory.id,
                h.memory.status.value,
                f"{h.vector_score:.3f}",
                f"{h.fts_score:.3f}",
                f"{h.decay_factor:.2f}",
                f"{h.final_score:.4f}",
                ",".join(h.matched_queries),
                h.memory.content,
            )
        console.print(table)
    finally:
        agent.close()


@memories_app.command("timeline")
def timeline_cmd(
    memory_id: str = typer.Argument(..., help="Any memory ID in the version chain."),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Inspect the full supersedes/superseded_by timeline for a memory."""
    agent = _make_agent(db_url)
    try:
        nodes = agent.get_timeline(memory_id, user_id=user_id)
        if not nodes:
            console.print(f"[red]Memory '{memory_id}' not found.[/red]")
            raise typer.Exit(code=1)
        table = Table(title=f"Version Timeline ({memory_id})", header_style="bold blue")
        table.add_column("Ver", justify="right")
        table.add_column("ID")
        table.add_column("Status")
        table.add_column("Created")
        table.add_column("Archived")
        table.add_column("Superseded By")
        table.add_column("Content")
        for i, n in enumerate(nodes, start=1):
            table.add_row(
                f"v{i}",
                n.id,
                n.status.value,
                n.created_at.strftime("%Y-%m-%d %H:%M"),
                n.archived_at.strftime("%Y-%m-%d %H:%M") if n.archived_at else "-",
                n.superseded_by or "-",
                n.content,
            )
        console.print(table)
    finally:
        agent.close()


@memories_app.command("edit")
def edit_cmd(
    memory_id: str = typer.Argument(..., help="Memory ID to edit."),
    content: str | None = typer.Option(None, "--content"),
    importance: float | None = typer.Option(None, "--importance"),
    memory_type: MemoryType | None = typer.Option(None, "--type"),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Edit a memory item (runs SecurityGuard and updates its embedding)."""
    agent = _make_agent(db_url)
    try:
        try:
            updated = agent.edit_memory(
                memory_id,
                content=content,
                importance_score=importance,
                memory_type=memory_type,
                user_id=user_id,
            )
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        if not updated:
            console.print(f"[red]Memory '{memory_id}' not found.[/red]")
            raise typer.Exit(code=1)
        console.print(f"[green]Updated {updated.id}:[/green] {updated.content}")
    finally:
        agent.close()


@memories_app.command("delete")
def delete_cmd(
    memory_id: str = typer.Argument(..., help="Memory ID to delete."),
    hard: bool = typer.Option(
        False, "--hard", help="Permanently delete instead of soft-archiving."
    ),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Soft-delete or permanently remove a memory item."""
    agent = _make_agent(db_url)
    try:
        ok = agent.delete_memory(memory_id, hard=hard, user_id=user_id)
        if not ok:
            console.print(f"[red]Memory '{memory_id}' not found.[/red]")
            raise typer.Exit(code=1)
        mode = "permanently deleted" if hard else "soft-deleted"
        console.print(f"[green]Memory {memory_id} {mode}.[/green]")
    finally:
        agent.close()


@memories_app.command("expire")
def expire_cmd(
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Sweep and archive all temporary memories past their TTL."""
    agent = _make_agent(db_url)
    try:
        expired = agent.sweep_expired(user_id=user_id)
        console.print(f"[cyan]Expired {len(expired)} memory item(s).[/cyan]")
        for m in expired:
            console.print(f"  - {m.id}: {m.content}")
    finally:
        agent.close()


@app.command("audit")
def audit_cmd(
    limit: int = typer.Option(25, "--limit", "-n"),
    user_id: str | None = typer.Option(None, "--user", "-u"),
    db_url: str | None = typer.Option(None, "--db"),
) -> None:
    """Inspect immutable audit trail (security blocks, conflict updates, expirations)."""
    agent = _make_agent(db_url)
    try:
        events = agent.list_audit(user_id=user_id, limit=limit)
        table = Table(title=f"Audit Log ({len(events)})", header_style="bold yellow")
        table.add_column("Timestamp")
        table.add_column("Action")
        table.add_column("Actor")
        table.add_column("Memory ID")
        table.add_column("Reason")
        for ev in events:
            table.add_row(
                ev.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                ev.action,
                ev.actor,
                ev.memory_id or "-",
                ev.reason,
            )
        console.print(table)
    finally:
        agent.close()


@security_app.command("scan")
def security_scan_cmd(
    text: str = typer.Argument(..., help="Text to scan for prompt injection."),
) -> None:
    """Scan text with SecurityGuard without persisting anything."""
    settings = Settings()
    agent = MnemoAgent(settings=settings)
    try:
        result = agent.guard.inspect(text)
        color = {"allow": "green", "flag": "yellow", "block": "red"}[result.verdict.value]
        console.print(
            Panel(
                f"Verdict: [{color}]{result.verdict.value.upper()}[/{color}]\n"
                f"Risk Score: {result.risk_score:.2f}\n"
                f"Matched Rules: {', '.join(result.matched_rules) or 'none'}\n"
                f"Reasons: {'; '.join(result.reasons) or 'No injection patterns detected.'}",
                title="SecurityGuard Report",
                border_style=color,
            )
        )
    finally:
        agent.close()


@app.command("eval")
def eval_cmd(
    mode: str = typer.Option(
        "mock", "--mode", help="'mock' (offline deterministic) or 'live' (configured API)."
    ),
    dataset: Path = typer.Option(
        Path("eval/scenarios.json"), "--dataset", help="Path to evaluation scenarios."
    ),
    min_score: float = typer.Option(
        0.0, "--min-score", help="Fail with exit code 1 if accuracy < min-score."
    ),
    json_out: Path | None = typer.Option(
        None, "--json-out", help="Optional path to write JSON metrics."
    ),
) -> None:
    """Run the automated evaluation suite and print accuracy metrics."""
    from mnemo.eval.runner import print_report, run_evaluation

    summary = run_evaluation(dataset_path=dataset, mode=mode)
    print_report(summary, console=console)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        console.print(f"[dim]Saved JSON report to {json_out}[/dim]")
    if summary["overall_accuracy"] < min_score:
        console.print(
            f"[red]Overall accuracy {summary['overall_accuracy']:.2%} below threshold {min_score:.2%}[/red]"
        )
        raise typer.Exit(code=1)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the FastAPI server via Uvicorn."""
    uvicorn.run("mnemo.api.app:create_app", factory=True, host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
