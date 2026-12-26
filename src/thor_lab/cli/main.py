"""`thor-lab` Typer + Rich command-line interface for Thor Research Lab."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from thor_lab.agents.graph import RouterLLMClient
from thor_lab.agents.loop_daemon import AutonomousLoopDaemon, MissionSpec
from thor_lab.agents.prompts import ROLE_PRINCIPAL, get_domain_guidelines
from thor_lab.config import Settings, get_settings
from thor_lab.db.repository import LabRepository
from thor_lab.router.server import create_router_app
from thor_lab.web.api import collect_thor_telemetry, create_web_app

console = Console()

app = typer.Typer(
    name="thor-lab",
    help="Autonomous AI Scientific Research Lab CLI for NVIDIA Jetson AGX Thor (128 GB).",
    no_args_is_help=True,
)
mission_app = typer.Typer(help="Create, inspect, watch, and approve research missions.")
models_app = typer.Typer(help="Inspect and swap local Thor Model Router backends.")
app.add_typer(mission_app, name="mission")
app.add_typer(models_app, name="models")


def _router_base(settings: Settings) -> str:
    base = settings.router_url.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _get_repo(settings: Settings | None = None) -> LabRepository:
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    return LabRepository(settings=cfg)


# ======================================================================
# `thor-lab mission ...`
# ======================================================================
@mission_app.command("start")
def mission_start(
    yaml_or_objective: str = typer.Argument(
        ..., help="Path to a mission YAML file or an inline research objective string."
    ),
    title: str | None = typer.Option(None, "--title", "-t", help="Optional mission title."),
    domain: str = typer.Option(
        "ml_cs_math", "--domain", "-d", help="Domain: ml_cs_math or robotics_control."
    ),
    max_iter: int = typer.Option(5, "--max-iter", "-n", min=1, max=50, help="Max research loops."),
    run_now: bool = typer.Option(
        False, "--run-now", help="Execute the mission immediately in the foreground."
    ),
    use_gpu: bool = typer.Option(False, "--gpu", help="Request GPU execution inside sandbox."),
    require_approval_each_iter: bool = typer.Option(
        False, "--require-approval", help="Require human approval before every iteration."
    ),
) -> None:
    """Create a research mission from a YAML manifest or objective text."""
    settings = get_settings()
    repo = _get_repo(settings)
    daemon = AutonomousLoopDaemon(settings=settings, repo=repo)

    candidate_path = Path(yaml_or_objective)
    if candidate_path.exists() and candidate_path.is_file():
        spec = MissionSpec.from_yaml(candidate_path)
        if title:
            spec.title = title
        if max_iter != 5:
            spec.max_iterations = max_iter
        if use_gpu:
            spec.use_gpu = True
        if require_approval_each_iter:
            spec.require_approval_each_iter = True
    else:
        derived_title = title or (
            yaml_or_objective[:72].strip() + ("..." if len(yaml_or_objective) > 72 else "")
        )
        spec = MissionSpec(
            title=derived_title,
            objective=yaml_or_objective,
            domain=domain,
            max_iterations=max_iter,
            use_gpu=use_gpu,
            require_approval_each_iter=require_approval_each_iter,
        )

    mission = daemon.enqueue_mission(spec)
    console.print(
        Panel.fit(
            f"[bold cyan]Mission Created[/bold cyan]\n"
            f"ID: [bold]{mission['id']}[/bold]\n"
            f"Title: {mission['title']}\n"
            f"Domain: {mission['domain']} | Max Iterations: {mission['max_iterations']} | "
            f"Status: {mission['status']}",
            border_style="cyan",
        )
    )

    if run_now:
        console.print("[yellow]Running autonomous research loop now...[/yellow]")
        result = asyncio.run(daemon.run_single_mission(mission["id"]))
        refreshed = repo.get_mission(mission["id"]) or mission
        console.print(
            f"[bold green]Mission finished with status:[/bold green] {refreshed['status']} "
            f"(iteration {refreshed.get('current_iteration', 0)}/{refreshed.get('max_iterations')})"
        )
        if result.get("pending_approval") and not result.get("approved"):
            ap = result["pending_approval"]
            console.print(
                f"[bold yellow]Awaiting approval:[/bold yellow] {ap.get('id')} "
                f"({ap.get('action_type')}) — run `thor-lab mission approve {ap.get('id')}`"
            )


@mission_app.command("list")
def mission_list(
    status: str | None = typer.Option(None, "--status", "-s", help="Filter by mission status."),
    limit: int = typer.Option(50, "--limit", "-l", min=1, max=200),
) -> None:
    """List autonomous research missions."""
    repo = _get_repo()
    missions = repo.list_missions(status=status, limit=limit)

    table = Table(title="Thor Research Lab Missions", show_lines=False)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Domain", style="magenta")
    table.add_column("Iter", justify="right")
    table.add_column("Title")

    for m in missions:
        table.add_row(
            str(m["id"])[:12],
            str(m["status"]),
            str(m["domain"]),
            f"{m.get('current_iteration', 0)}/{m.get('max_iterations', 0)}",
            str(m["title"])[:70],
        )
    console.print(table)


@mission_app.command("show")
def mission_show(
    mission_id: str = typer.Argument(..., help="Full or prefix mission ID."),
    show_report: bool = typer.Option(False, "--report", help="Render the full Markdown report."),
) -> None:
    """Show detailed mission state, experiments, claims, and pending approvals."""
    repo = _get_repo()
    mission = repo.get_mission(mission_id)
    if mission is None:
        # Support short ID prefix lookup
        matches = [m for m in repo.list_missions(limit=200) if str(m["id"]).startswith(mission_id)]
        if len(matches) == 1:
            mission = matches[0]
            mission_id = mission["id"]
        else:
            console.print(f"[red]Mission {mission_id!r} not found.[/red]")
            raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]{mission['title']}[/bold]\n"
            f"ID: {mission['id']} | Domain: {mission['domain']} | "
            f"Status: [bold]{mission['status']}[/bold]\n"
            f"Iteration: {mission['current_iteration']}/{mission['max_iterations']}\n\n"
            f"{mission['objective']}",
            title="Mission Details",
            border_style="blue",
        )
    )

    exps = repo.list_experiments(mission_id=mission_id, limit=50)
    if exps:
        exp_table = Table(title="Experiments")
        exp_table.add_column("Run ID", style="cyan")
        exp_table.add_column("Iter", justify="right")
        exp_table.add_column("OK")
        exp_table.add_column("Duration", justify="right")
        exp_table.add_column("Metrics")
        for e in exps:
            ok_str = "[green]PASS[/green]" if e.get("success") else "[red]FAIL[/red]"
            exp_table.add_row(
                str(e["id"])[:16],
                str(e.get("iteration", 0)),
                ok_str,
                f"{float(e.get('duration_sec', 0.0)):.2f}s",
                json.dumps(e.get("metrics_json") or {})[:70],
            )
        console.print(exp_table)

    claims = repo.list_claims(mission_id=mission_id, limit=100)
    if claims:
        claim_table = Table(title="Epistemic Claim Ledger")
        claim_table.add_column("Status", style="bold")
        claim_table.add_column("Conf", justify="right")
        claim_table.add_column("Verified")
        claim_table.add_column("Statement")
        for c in claims:
            claim_table.add_row(
                str(c["status"]),
                f"{float(c.get('confidence', 0.0)):.2f}",
                "yes" if c.get("verified") else "no",
                str(c["statement"])[:85],
            )
        console.print(claim_table)

    approvals = repo.list_approvals(mission_id=mission_id)
    if approvals:
        ap_table = Table(title="Approvals")
        ap_table.add_column("ID", style="yellow")
        ap_table.add_column("Decision")
        ap_table.add_column("Action")
        ap_table.add_column("Description")
        for a in approvals:
            ap_table.add_row(
                str(a["id"]),
                str(a["decision"]),
                str(a["action_type"]),
                str(a["description"])[:70],
            )
        console.print(ap_table)

    if show_report and mission.get("final_report_md"):
        console.print(Markdown(str(mission["final_report_md"])))


@mission_app.command("watch")
def mission_watch(
    mission_id: str = typer.Argument(..., help="Mission ID to watch."),
    web_url: str | None = typer.Option(None, "--web-url", help="Research Console base URL."),
) -> None:
    """Stream live LangGraph node events for a mission via SSE."""
    settings = get_settings()
    base = (web_url or f"http://127.0.0.1:{settings.web_port}").rstrip("/")
    sse_url = f"{base}/api/missions/{mission_id}/events"
    console.print(f"[cyan]Connecting to {sse_url} ... (Ctrl+C to stop)[/cyan]")
    try:
        sse_timeout = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
        with httpx.Client(timeout=sse_timeout) as client:
            with client.stream("GET", sse_url) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        raw = line.removeprefix("data:").strip()
                        try:
                            ev = json.loads(raw)
                            console.print(
                                f"[dim]{ev.get('timestamp', '')}[/dim] "
                                f"[bold cyan]iter {ev.get('iteration', '?')}[/bold cyan] "
                                f"[magenta]{ev.get('node', '?')}[/magenta]: {ev.get('summary', '')}"
                            )
                        except json.JSONDecodeError:
                            console.print(raw)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped watching mission.[/yellow]")
    except Exception as exc:
        console.print(f"[red]Stream error: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@mission_app.command("approve")
def mission_approve(
    approval_id: str = typer.Argument(..., help="Approval request ID."),
    reject: bool = typer.Option(False, "--reject", help="Reject instead of approve."),
    note: str = typer.Option("", "--note", "-m", help="Optional reviewer note."),
) -> None:
    """Approve or reject a pending human-in-the-loop approval gate."""
    settings = get_settings()
    repo = _get_repo(settings)
    daemon = AutonomousLoopDaemon(settings=settings, repo=repo)
    decision = "rejected" if reject else "approved"
    updated = daemon.decide_approval(approval_id, decision=decision, reviewer_note=note)
    if updated is None:
        console.print(f"[red]Approval {approval_id!r} not found.[/red]")
        raise typer.Exit(code=1)
    color = "red" if reject else "green"
    console.print(
        f"[bold {color}]Approval {updated['id']} marked {decision.upper()}[/bold {color}] "
        f"(mission={updated['mission_id']})."
    )


# ======================================================================
# `thor-lab ingest` & `thor-lab ask`
# ======================================================================
@app.command("ingest")
def ingest_command(
    path_or_arxiv_id: str = typer.Argument(
        ..., help="Local PDF/Markdown/BibTeX path, directory, or arXiv ID."
    ),
    domain: str = typer.Option("ml_cs_math", "--domain", "-d", help="Domain tag."),
) -> None:
    """Ingest local papers, notes, BibTeX libraries, or an arXiv paper into the knowledge stores."""
    settings = get_settings()
    repo = _get_repo(settings)
    from thor_lab.knowledge.ingestion import DocumentIngestionPipeline

    pipeline = DocumentIngestionPipeline(settings=settings, repo=repo)
    target = Path(path_or_arxiv_id)

    if target.exists():
        if target.is_dir():
            pdfs = list(target.glob("**/*.pdf"))
            mds = list(target.glob("**/*.md"))
            for pdf in pdfs:
                res = pipeline.ingest_pdf(pdf, domain=domain)
                console.print(f"[green]Ingested PDF:[/green] {pdf.name} -> {res}")
            for md in mds:
                count = pipeline.ingest_research_note(
                    mission_id="local-notes",
                    title=md.stem,
                    markdown_text=md.read_text(encoding="utf-8", errors="ignore"),
                    domain=domain,
                )
                console.print(f"[green]Ingested Note:[/green] {md.name} ({count} chunks)")
            return

        suffix = target.suffix.lower()
        if suffix == ".pdf":
            res = pipeline.ingest_pdf(target, domain=domain)
            console.print(f"[green]Ingested PDF:[/green] {res}")
        elif suffix == ".bib":
            res = pipeline.ingest_zotero_bibtex(target, domain=domain)
            console.print(f"[green]Ingested BibTeX:[/green] {res}")
        else:
            text = target.read_text(encoding="utf-8", errors="ignore")
            count = pipeline.ingest_research_note(
                mission_id="local-notes",
                title=target.stem,
                markdown_text=text,
                domain=domain,
            )
            console.print(f"[green]Ingested text note ({count} chunks):[/green] {target}")
        return

    # Treat as arXiv ID or literature search query
    from thor_lab.knowledge.connectors import LiteratureConnectors

    connectors = LiteratureConnectors(settings=settings)
    papers = asyncio.run(connectors.search_arxiv(path_or_arxiv_id, limit=5))
    if not papers:
        console.print(f"[yellow]No arXiv records found for {path_or_arxiv_id!r}.[/yellow]")
        raise typer.Exit(code=1)

    for paper in papers[:3]:
        paper_dict = paper.model_dump(mode="json") if hasattr(paper, "model_dump") else dict(paper)
        paper_id = str(
            paper_dict.get("arxiv_id")
            or paper_dict.get("canonical_id")
            or paper_dict.get("id")
            or path_or_arxiv_id
        )
        repo.upsert_paper(
            {
                "id": paper_id,
                "title": paper_dict.get("title", paper_id),
                "authors": paper_dict.get("authors", []),
                "year": paper_dict.get("year"),
                "venue": paper_dict.get("venue") or "arXiv",
                "abstract": paper_dict.get("abstract", ""),
                "source": "arxiv",
            }
        )
        abstract = str(paper_dict.get("abstract") or "")
        if abstract:
            pipeline.ingest_research_note(
                mission_id=f"arxiv-{paper_id}",
                title=str(paper_dict.get("title") or paper_id),
                markdown_text=f"# {paper_dict.get('title', paper_id)}\n\n{abstract}",
                domain=domain,
                metadata={"arxiv_id": paper_id, "source": "arxiv"},
            )
        console.print(f"[green]Indexed arXiv paper:[/green] {paper_id} — {paper_dict.get('title')}")


@app.command("ask")
def ask_command(
    question: str = typer.Argument(..., help="Scientific question to answer using hybrid RAG."),
    domain: str | None = typer.Option(None, "--domain", "-d", help="Optional domain filter."),
    top_k: int = typer.Option(6, "--top-k", "-k", min=1, max=20),
) -> None:
    """Run hybrid retrieval (Qdrant + Neo4j + SQL) and synthesize a grounded answer."""
    settings = get_settings()
    repo = _get_repo(settings)
    from thor_lab.knowledge.retrieval import HybridRetriever

    retriever = HybridRetriever(settings=settings, repo=repo)
    bundle = asyncio.run(retriever.retrieve(question, domain=domain, top_k=top_k))

    context_sections: list[str] = []
    if bundle.passages:
        context_sections.append(
            "PASSAGES:\n"
            + "\n".join(
                f"- [{p.get('paper_id') or p.get('id')}] {str(p.get('text', ''))[:400]}"
                for p in bundle.passages[:top_k]
            )
        )
    if bundle.prior_claims:
        context_sections.append(
            "PRIOR CLAIMS:\n"
            + "\n".join(
                f"- [{c.get('status')}] (conf={c.get('confidence')}) {c.get('statement')}"
                for c in bundle.prior_claims[:5]
            )
        )
    if bundle.failed_experiments:
        context_sections.append(
            "FAILED EXPERIMENTS:\n"
            + "\n".join(
                f"- [{e.get('id')}] {e.get('title')}: {str(e.get('stderr_tail', ''))[-160:]}"
                for e in bundle.failed_experiments[:3]
            )
        )

    context_text = "\n\n".join(context_sections) or "No local passages found yet."
    llm = RouterLLMClient(settings.router_url)
    sys_prompt = (
        "You are Thor Research Lab's scientific synthesis assistant. Answer strictly grounded in "
        "the supplied evidence, distinguish verified findings from hypotheses, and cite IDs.\n\n"
        + get_domain_guidelines(domain or "ml_cs_math")
    )
    try:
        answer = asyncio.run(
            llm.complete(
                ROLE_PRINCIPAL,
                sys_prompt,
                f"Question: {question}\n\nRetrieved Evidence:\n{context_text}",
            )
        )
        console.print(Markdown(answer))
    except Exception as exc:
        console.print(f"[yellow]Model Router offline ({exc}). Showing retrieved evidence:[/yellow]")
        console.print(Panel(context_text, title="Hybrid Retrieval Bundle"))


# ======================================================================
# `thor-lab models ...`
# ======================================================================
@models_app.command("status")
def models_status() -> None:
    """Print local Model Router status, active backends, and memory headroom."""
    settings = get_settings()
    url = f"{_router_base(settings)}/router/status"
    try:
        resp = httpx.get(url, timeout=5.0)
        resp.raise_for_status()
        console.print_json(data=resp.json())
    except Exception as exc:
        console.print(f"[red]Model Router unreachable at {url}: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@models_app.command("swap")
def models_swap(
    backend: str = typer.Argument(..., help="Backend name to load (e.g., specialist, trt_fast)."),
) -> None:
    """Hot-swap or load a specialist model backend via the Model Router."""
    settings = get_settings()
    url = f"{_router_base(settings)}/router/swap"
    try:
        resp = httpx.post(url, json={"action": "load", "backend": backend}, timeout=60.0)
        resp.raise_for_status()
        console.print_json(data=resp.json())
    except Exception as exc:
        console.print(f"[red]Failed to swap backend {backend!r}: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@models_app.command("release")
def models_release() -> None:
    """Unload the active specialist backend to reclaim Jetson Thor unified RAM."""
    settings = get_settings()
    url = f"{_router_base(settings)}/router/release-specialist"
    try:
        resp = httpx.post(url, timeout=30.0)
        resp.raise_for_status()
        console.print_json(data=resp.json())
    except Exception as exc:
        console.print(f"[red]Failed to release specialist: {exc}[/red]")
        raise typer.Exit(code=1) from exc


# ======================================================================
# `thor-lab daemon`, `thor-lab web`, `thor-lab status`
# ======================================================================
@app.command("daemon")
def daemon_command(
    poll_interval: float = typer.Option(
        3.0, "--poll-interval", help="Seconds between queue polls."
    ),
) -> None:
    """Start the continuous Autonomous Exploration Loop Daemon."""
    settings = get_settings()
    repo = _get_repo(settings)
    daemon = AutonomousLoopDaemon(settings=settings, repo=repo, poll_interval_sec=poll_interval)
    console.print("[bold green]Starting Thor AutonomousLoopDaemon... (Ctrl+C to stop)[/bold green]")
    try:
        asyncio.run(daemon.serve_forever())
    except KeyboardInterrupt:
        daemon.stop()
        console.print("[yellow]Daemon stopped.[/yellow]")


@app.command("router")
def router_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int | None = typer.Option(
        None, "--port", "-p", help="HTTP port (default from config)."
    ),
) -> None:
    """Start the memory-aware OpenAI-compatible Model Router server."""
    settings = get_settings()
    bind_port = port or settings.router_port
    console.print(
        f"[bold cyan]Starting Thor Model Router at http://{host}:{bind_port}[/bold cyan]"
    )
    uvicorn.run(create_router_app(settings=settings), host=host, port=bind_port)


@app.command("web")
def web_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int | None = typer.Option(None, "--port", "-p", help="HTTP port (default from config)."),
) -> None:
    """Start the FastAPI Research Console web server."""
    settings = get_settings()
    bind_port = port or settings.web_port
    console.print(
        f"[bold cyan]Starting Thor Research Console at http://{host}:{bind_port}[/bold cyan]"
    )
    uvicorn.run(create_web_app(settings=settings), host=host, port=bind_port)


@app.command("status")
def status_command() -> None:
    """Display Jetson AGX Thor unified RAM, GPU/power mode, and lab services health."""
    settings = get_settings()
    repo = _get_repo(settings)
    telemetry = asyncio.run(collect_thor_telemetry(settings))

    mem = telemetry["memory"]
    gpu = telemetry["gpu"]
    nvp = telemetry["nvpmodel"]
    router = telemetry["router"]

    hw_table = Table(title="NVIDIA Jetson AGX Thor Hardware & Memory")
    hw_table.add_column("Subsystem", style="cyan")
    hw_table.add_column("Metric")
    hw_table.add_row(
        "Unified Memory",
        f"{mem['used_gib']:.1f} / {mem['total_gib']:.1f} GiB "
        f"(ceiling {mem['ceiling_gib']:.0f} GiB, "
        f"{'[green]OK[/green]' if mem['within_ceiling'] else '[red]OVER CEILING[/red]'})",
    )
    hw_table.add_row(
        "GPU",
        f"{gpu.get('name')} | util={gpu.get('util_pct')}% | "
        f"temp={gpu.get('temp_c')}C | power={gpu.get('power_w')}W",
    )
    hw_table.add_row("Power Mode (nvpmodel)", str(nvp.get("mode")))
    console.print(hw_table)

    svc_table = Table(title="Thor Research Lab Services")
    svc_table.add_column("Service", style="magenta")
    svc_table.add_column("Endpoint / Backend")
    svc_table.add_column("Status")

    db_st = repo.status()
    svc_table.add_row(
        "Database",
        str(db_st["backend"]),
        "[yellow]sqlite fallback[/yellow]" if db_st["degraded"] else "[green]online[/green]",
    )
    svc_table.add_row(
        "Model Router",
        str(router.get("url")),
        "[green]online[/green]" if router.get("online") else "[red]offline[/red]",
    )

    for name, url in [
        ("Qdrant", f"{settings.qdrant_url.rstrip('/')}/collections"),
        ("GROBID", f"{settings.grobid_url.rstrip('/')}/api/isalive"),
        ("OpenHands", f"{settings.openhands_url.rstrip('/')}/api/health"),
    ]:
        ok = False
        try:
            r = httpx.get(url, timeout=1.5)
            ok = r.status_code < 500
        except Exception:
            ok = False
        svc_table.add_row(name, url, "[green]online[/green]" if ok else "[dim]offline[/dim]")

    console.print(svc_table)


if __name__ == "__main__":
    app()
    sys.exit(0)
