# thor-research-lab

Autonomous AI scientific research lab stack engineered for **NVIDIA Jetson AGX Thor (128 GB unified LPDDR5X memory, JetPack 7.1 / CUDA 13.0, ARM64)**.

`thor-research-lab` orchestrates local multi-role LLMs, hybrid scientific knowledge stores, an isolated Docker compute sandbox, an autonomous LangGraph exploration daemon, and a live React/FastAPI Research Console—while keeping **100% of inference, code, and research artifacts strictly local on loopback (`127.0.0.1`)**.

---

## System Architecture

```mermaid
flowchart TB
    subgraph UI["User & Automation Interfaces (127.0.0.1)"]
        CLI["thor-lab CLI (Typer + Rich)"]
        WEB["Research Console :8090\nFastAPI + React/Vite + SSE"]
    end

    subgraph ORCH["Autonomous Research Orchestrator"]
        DAEMON["AutonomousLoopDaemon\n& Approval Gates"]
        GRAPH["LangGraph Research Graph\n(Plan -> Retrieve -> Code -> Verify -> Claim)"]
        EPI["Epistemic Ledger\n(Provenance + SHA-256 + Git Vault)"]
    end

    subgraph ROUTER["Memory-Aware Model Router (127.0.0.1:8080)"]
        GUARD["MemoryGuard (/proc/meminfo)\nCeiling: 98 GiB | Headroom >= 24 GiB"]
        SWAP["SpecialistManager (Idle TTL Swap)"]
    end

    subgraph INF["Local CUDA 13.0 Inference Stack (127.0.0.1)"]
        VLLM1["vLLM Primary :8000\nQwen3.6-35B-A3B-NVFP4 (FP8 KV)"]
        VLLM2["On-Demand Specialist :8001\nOpenReasoning-Nemotron-32B\n(vLLM or llama.cpp)"]
        EMB["Embed & Rerank :8002\nBAAI/bge-m3 + bge-reranker-v2-m3"]
    end

    subgraph EXEC["Isolated Execution Sandboxes"]
        SBX["SandboxRunner (thor-lab-sandbox:cu130)\n--network none --read-only --cap-drop=ALL\nno-new-privileges | non-root scientist"]
        OH["OpenHands :3000\nWorkspace-confined coding agent"]
    end

    subgraph KNOW["Knowledge Stores & Observability (127.0.0.1)"]
        PG["PostgreSQL + pgvector :5432"]
        QD["Qdrant :6333/:6334"]
        NEO["Neo4j :7474/:7687"]
        GROB["GROBID :8070"]
        MON["Prometheus :9090 + Grafana :3001\n+ thor-exporter :9105"]
    end

    CLI --> DAEMON
    WEB --> DAEMON
    DAEMON --> GRAPH
    GRAPH --> EPI
    GRAPH --> ROUTER
    GRAPH --> SBX
    GRAPH --> OH
    GRAPH --> KNOW
    ROUTER --> GUARD
    ROUTER --> SWAP
    ROUTER --> VLLM1
    ROUTER --> VLLM2
    ROUTER --> EMB
    OH --> ROUTER
    MON -. scrapes .-> ROUTER
    MON -. scrapes .-> VLLM1
```

---

## Security & Supply-Chain Posture

Security is treated as a first-class invariant across dependencies, containers, credentials, and agentic execution. See [`SECURITY.md`](SECURITY.md) for the full policy and threat model.

- **Verifiable Dependencies & SBOM**: Exact lockfiles (`uv.lock`, `src/thor_lab/web/frontend/package-lock.json`), frozen installs (`uv sync --frozen`, `npm ci`), automated `pip-audit --strict`, `bandit`, `npm audit --audit-level=moderate`, GitHub Actions security CI (`.github/workflows/ci-security.yml`), weekly Dependabot PRs (`.github/dependabot.yml`), and a CycloneDX SBOM (`sbom/python-sbom.cdx.json`).
- **Loopback-Only Bindings**: Every published host port and host-networked service binds strictly to `127.0.0.1` (zero `0.0.0.0` exposure).
- **Hardened Containers & Compute Sandbox**: Version-pinned ARM64 images, `no-new-privileges:true`, `cap_drop: ["ALL"]` (minimal caps only where required by DB entrypoints), non-root custom images (`scientist`, `embedder`, `exporter`), and ephemeral `--network none --read-only` sandbox runs.
- **Zero Hardcoded Secrets**: `./scripts/init_secrets.sh` generates 32-char CSPRNG credentials into `chmod 600 .env`; Compose refuses to start without initialized credentials.
- **Agentic Safety**: 100% local inference on Thor, strict workspace symlink/traversal confinement for OpenHands, and human-in-the-loop approval gates for GPU/code actions.

---

## Unified Memory Budget (128 GB Jetson AGX Thor)

| Subsystem | Budget | Notes |
| --- | ---: | --- |
| Primary vLLM (`Qwen3.6-35B-A3B-NVFP4`, FP8 KV, 64k ctx) | ~48–52 GiB | Always resident (`gpu-memory-utilization=0.40`) |
| On-Demand Specialist (`OpenReasoning-Nemotron-32B`, 32k ctx) | ~22–28 GiB | Hot-swapped via `MemoryGuard`, auto-unloaded after idle TTL |
| Embed + Rerank (`bge-m3` + `bge-reranker-v2-m3`) | <= 8 GiB | Dedicated CUDA container (`127.0.0.1:8002`) |
| Knowledge + Observability (`pgvector`, `qdrant`, `neo4j`, `grobid`, `prometheus`, `grafana`) | ~10 GiB | Memory-capped per Compose service |
| Scientific Sandbox / OS / CUDA Workspace Headroom | >= 24 GiB | Enforced by `MEMORY_CEILING_GIB=98.0` & `MEMORY_MIN_HEADROOM_GIB=24.0` |

---

## Quickstart

### 1. Initialize Host, Secrets & Dependencies

```bash
# Optional one-time Jetson Thor host setup (Docker, NVIDIA Container Toolkit, data dirs)
make setup-host

# Generate cryptographically random secrets into chmod 600 .env
make init-secrets

# Initialize ${THOR_DATA_DIR} directory tree & experiments Git vault
make init-dirs

# Sync locked Python environment (dev, science, security extras)
make sync

# Verify every security, supply-chain, secret, and Compose check passes
make security-audit
```

### 2. Build Sandbox & Launch Local Stack

```bash
# Build ARM64 CUDA 13.0 scientific execution sandbox image
make build-sandbox

# Bring up Knowledge + Observability + Inference stacks (all bound to 127.0.0.1)
make stack-up

# Optional: start workspace-confined OpenHands coding agent on 127.0.0.1:3000
make openhands-up
```

### 3. Run Router, Autonomous Daemon & Research Console

```bash
# Terminal 1: OpenAI-compatible memory-aware Model Router (127.0.0.1:8080)
make router

# Terminal 2: Autonomous Research Loop Daemon
make daemon

# Terminal 3: Web Research Console (http://127.0.0.1:8090)
make web
```

---

## CLI Reference (`thor-lab`)

| Command | Description |
| --- | --- |
| `thor-lab status` | Show Thor unified RAM, GPU/power telemetry, and local service health |
| `thor-lab mission start <yaml-or-objective> [--run-now]` | Enqueue (or immediately run) a research mission (see `missions/*.yaml`) |
| `thor-lab mission list` | List queued, running, awaiting-approval, and completed missions |
| `thor-lab mission show <id> [--report]` | Inspect experiments, epistemic claim ledger, approvals, and report |
| `thor-lab mission watch <id>` | Stream live LangGraph node updates over SSE |
| `thor-lab mission approve <approval-id> [--reject]` | Approve or reject a pending human-in-the-loop gate |
| `thor-lab ingest <path-or-arxiv-id>` | Ingest PDFs (via GROBID), Markdown notes, BibTeX, or arXiv metadata |
| `thor-lab ask "<question>"` | Hybrid RAG synthesis over Qdrant + Neo4j + SQL + failed-run memory |
| `thor-lab models status \| swap <backend> \| release` | Inspect or hot-swap local Model Router backends |
| `thor-lab web [--host 127.0.0.1 --port 8090]` | Start the FastAPI + React Research Console |
| `thor-lab daemon` | Start the continuous autonomous research loop daemon |

---

## Testing, Auditing & Benchmarks

```bash
# Full security & supply-chain audit (lockfiles, pip-audit, bandit, npm audit, Compose, SBOM)
make security-audit

# Lint & unit tests
uv run ruff check src tests benchmarks
uv run pytest -v

# Inference latency, tool-calling, symbolic math & code benchmarks against local router
make bench
```
