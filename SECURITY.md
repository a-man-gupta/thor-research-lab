# Security & Supply-Chain Policy

`thor-research-lab` is designed to run autonomous scientific research, symbolic verification, code execution, and literature synthesis **100% locally** on an NVIDIA Jetson AGX Thor (128 GB unified memory, JetPack 7.1 / CUDA 13.0). Every layer—dependencies, containers, secrets, and agentic execution—follows defense-in-depth and verifiable supply-chain controls.

---

## 1. Dependency Integrity & Supply-Chain Controls

- **Exact Lockfile Pinning**:
  - Python dependencies are cryptographically resolved and locked in `uv.lock` (committed to version control).
  - Frontend dependencies are locked in `src/thor_lab/web/frontend/package-lock.json` (committed to version control).
- **Reproducible Frozen Installs**:
  - Python environments install strictly via `uv sync --frozen --extra dev --extra science --extra security` (verified with `uv lock --check`).
  - Frontend builds install strictly via `npm ci`.
- **Automated Vulnerability Auditing**:
  - **Python**: `pip-audit --strict` checks every locked dependency against PyPI/OSV advisory databases (both core+dev+security with zero ignores, and the full stack including `science`).
  - **JavaScript / Frontend**: `npm audit --audit-level=moderate` enforces zero moderate, high, or critical advisories on `src/thor_lab/web/frontend`.
  - **Static Security Analysis**: `bandit -r src benchmarks -ll` scans all application and benchmark Python code for security anti-patterns (e.g., unsafe `eval()`, untrusted XML parsing, `0.0.0.0` binds). Untrusted XML feeds (arXiv Atom, GROBID TEI-XML) are parsed via `defusedxml` and entity-disabled `lxml` (`resolve_entities=False, no_network=True`).
- **Software Bill of Materials (SBOM)**:
  - A CycloneDX JSON SBOM is generated and maintained at `sbom/python-sbom.cdx.json` via `cyclonedx-py environment`.
- **Continuous Automated Monitoring**:
  - `.github/workflows/ci-security.yml` runs on every push, pull request, and weekly cron schedule with strict `permissions: { contents: read }`.
  - `.github/dependabot.yml` opens grouped weekly update PRs across `uv`, `npm`, `docker`, and `github-actions`.

### Documented Temporary Upstream Exceptions
- `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) in `pillow==13.0.0` (pulled transitively by `matplotlib` in the optional `science` extra): affects all published Pillow releases through `13.0.0` with no upstream fix released yet. The issue is an integer overflow DoS limited to `PIL.ImageMath` divide/modulo with `-1` on crafted mode-`I` TIFFs; `thor-research-lab` never invokes `PIL.ImageMath` or decodes untrusted TIFFs. This ignore will be removed immediately once Pillow releases a patched version (`>13.0.0`). Core, `dev`, and `security` dependencies carry **zero** advisories and **zero** ignores.

---

## 2. Container & Runtime Isolation

- **Loopback-Only Network Exposure (`127.0.0.1`)**:
  - All published Docker Compose ports are bound strictly to `127.0.0.1:` (PostgreSQL `:5432`, Qdrant `:6333/:6334`, Neo4j `:7474/:7687`, GROBID `:8070`, Embed/Rerank `:8002`).
  - Host-networked inference and observability services explicitly bind to loopback: vLLM primary/specialist (`--host 127.0.0.1`), llama.cpp (`--host 127.0.0.1`), Prometheus (`--web.listen-address=127.0.0.1:9090`), Grafana (`GF_SERVER_HTTP_ADDR=127.0.0.1`), Thor exporter (`EXPORTER_HOST=127.0.0.1`), OpenHands (`HOST=127.0.0.1`, `UVICORN_HOST=127.0.0.1`), Model Router (`127.0.0.1:8080`), and Web Console (`127.0.0.1:8090`).
  - Remote access (if ever needed) should be tunneled explicitly over SSH port forwarding or a mutually authenticated VPN—never by opening `0.0.0.0` on LAN/WAN interfaces.
- **Version-Pinned Container Images**:
  - Core infrastructure uses concrete versioned ARM64-verified tags: `pgvector/pgvector:pg16`, `qdrant/qdrant:v1.13.4`, `neo4j:5.26.4-community`, `grobid/grobid:0.8.2-crf`, `prom/prometheus:v3.2.1`, `grafana/grafana:11.5.2`, `nvcr.io/nvidia/vllm:26.04-py3`, `ghcr.io/all-hands-ai/openhands:0.32`.
  - Custom Dockerfiles pin base images (`nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04`, `python:3.12.9-slim`) and run as dedicated non-root users (`scientist` UID 10001, `exporter` UID 10002, `embedder` UID 10003).
  - For maximum immutability on production Thor deployments, pin pulled images by `@sha256:<digest>` in `.env`.
- **Privilege Reduction**:
  - Every Docker Compose service enforces `security_opt: ["no-new-privileges:true"]`.
  - Services drop all Linux capabilities (`cap_drop: ["ALL"]`) and only re-add the minimum required capabilities for database entrypoint user switching (`postgres` and `neo4j`).
- **Isolated Scientific Compute Sandbox (`SandboxRunner`)**:
  - Generated experiment scripts run inside ephemeral Docker containers (`thor-lab-sandbox:cu130`) with:
    - `--rm` (ephemeral lifecycle)
    - `--network none` (zero egress/ingress network access)
    - `--read-only` root filesystem + bounded `--tmpfs /tmp:size=2g`
    - `--cap-drop=ALL` and `--security-opt=no-new-privileges:true`
    - `--pids-limit 256`, `--cpus 8`, and strict `--memory` cap
    - Non-root `scientist` user (UID 10001) and strict single-run `/work` bind mount with path-traversal validation on `mission_id` and `extra_files`.

---

## 3. Secrets & Credential Hygiene

- **Zero Hardcoded Credentials**:
  - Compose files use required environment variable expansion (`${POSTGRES_PASSWORD:?...}`, `${NEO4J_PASSWORD:?...}`, `${GRAFANA_ADMIN_PASSWORD:?...}`) with no weak literal fallbacks.
  - `.env.example` contains obvious non-functional placeholders (`CHANGE_ME_RUN_INIT_SECRETS`).
  - `src/thor_lab/config.py` ships with no hardcoded passwords.
- **Cryptographic Secret Initialization**:
  - Run `./scripts/init_secrets.sh` (or `make init-secrets`) before first launch. It idempotently generates 32-character URL-safe CSPRNG secrets (`secrets.token_urlsafe(24)`), keeps `POSTGRES_PASSWORD` and `POSTGRES_URL` synchronized, enforces `chmod 600 .env`, and never prints secret values to stdout.
- **Repository Ignore Rules**:
  - `.gitignore` strictly excludes `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.crt`, `*.db`, `*.sqlite*`, `node_modules/`, `dist/`, `.venv/`, and `thor-lab-data/`.
  - CI and `scripts/security_audit.sh` scan tracked source files for accidental API/OAuth tokens (`gho_`, `ghp_`, `hf_`, `sk-`) and private key headers.

---

## 4. Agentic Safety & Data Sovereignty

- **100% Local Inference & Data Sovereignty**:
  - All LLM reasoning, code generation, embeddings, and reranking execute strictly on local Jetson AGX Thor hardware (`127.0.0.1`). Proprietary math, control designs, codebases, and experimental data never leave the workstation.
  - Optional external literature queries (arXiv / Semantic Scholar / OpenAlex / Crossref) can be disabled completely by setting `ALLOW_INTERNET_LITERATURE=false` in `.env`.
- **Workspace Confinement**:
  - `OpenHandsAdapter.resolve_workspace()` enforces strict regex validation on `mission_id`, rejects absolute paths and `..` traversal, resolves symlinks, and verifies the target remains strictly inside `${THOR_DATA_DIR}/workspaces/<mission_id>`.
  - OpenHands containers mount only `${THOR_DATA_DIR}/workspaces`—never host `/` or `$HOME`.
- **Human-in-the-Loop Approval Gates**:
  - Consequential actions (GPU experiment execution, OpenHands code mutations, or per-iteration continuation when enabled) pause the autonomous LangGraph mission until explicitly approved via `thor-lab mission approve <id>` or the Research Console API.
- **Epistemic Provenance**:
  - Every claim recorded in the epistemic ledger must distinguish verified experimental outputs (linked to immutable experiment run IDs, SHA-256 code hashes, and Git vault commits) from unverified hypotheses.

---

## 5. Verification & Reporting

Run the full local verification suite at any time:

```bash
make security-audit
# or directly:
./scripts/security_audit.sh
```

This verifies lockfile integrity, `pip-audit --strict`, `bandit`, `npm audit`, secret/permission hygiene, Docker Compose hardening, and regenerates `sbom/python-sbom.cdx.json`.

### Reporting a Vulnerability

If you discover a security vulnerability in `thor-research-lab`, please do **not** open a public GitHub issue with exploit details. Report it privately via GitHub Security Advisories (Private Vulnerability Reporting) on this repository with reproduction steps, affected component/version, and impact assessment.
