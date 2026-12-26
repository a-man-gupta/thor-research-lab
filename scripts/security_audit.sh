#!/usr/bin/env bash
# =============================================================================
# End-to-end security, supply-chain, secret-hygiene, and SBOM audit script
# for thor-research-lab (NVIDIA Jetson AGX Thor 128 GB).
#
# Checks:
#   1. Lockfile presence & integrity (`uv.lock`, `package-lock.json`, `uv lock --check`)
#   2. Python vulnerability audit (`pip-audit --strict`)
#   3. Python static security analysis (`bandit -r src benchmarks -ll -ii`)
#   4. Frontend npm vulnerability audit (`npm audit --audit-level=moderate`)
#   5. Secret hygiene, `.env` permissions (600), `.gitignore`, and Compose hardening
#   6. CycloneDX SBOM generation (`sbom/python-sbom.cdx.json`)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

FRONTEND_DIR="${REPO_ROOT}/src/thor_lab/web/frontend"
SBOM_OUT="${REPO_ROOT}/sbom/python-sbom.cdx.json"

log() {
    printf "\n[security-audit] === %s ===\n" "$1"
}

fail() {
    printf "[security-audit] FAIL: %s\n" "$1" >&2
    exit 1
}

docker_cmd() {
    if docker info >/dev/null 2>&1; then
        docker "$@"
    elif sudo -n docker info >/dev/null 2>&1 || sudo docker info >/dev/null 2>&1; then
        sudo docker "$@"
    else
        fail "Docker daemon is not accessible."
    fi
}

# -----------------------------------------------------------------------------
# 1. Lockfile presence & uv lock verification
# -----------------------------------------------------------------------------
log "1/6 Verifying lockfiles (uv.lock & package-lock.json)"
[[ -f "${REPO_ROOT}/uv.lock" ]] || fail "uv.lock is missing."
[[ -f "${FRONTEND_DIR}/package-lock.json" ]] || fail "src/thor_lab/web/frontend/package-lock.json is missing."

uv lock --check
uv sync --frozen --check --extra dev --extra science --extra security
echo "[security-audit] OK: uv.lock and package-lock.json verified."

# -----------------------------------------------------------------------------
# 2. Python dependency vulnerability audit (pip-audit --strict)
# -----------------------------------------------------------------------------
log "2/6 Running pip-audit --strict on locked Python dependencies"
CORE_REQS="$(mktemp /tmp/thor-core-reqs.XXXXXX.txt)"
FULL_REQS="$(mktemp /tmp/thor-full-reqs.XXXXXX.txt)"
trap 'rm -f "${CORE_REQS}" "${FULL_REQS}"' EXIT

# Core + dev + security dependencies MUST pass with zero vulnerabilities and zero ignores.
uv export --frozen --no-emit-project --no-hashes --extra dev --extra security -o "${CORE_REQS}" >/dev/null
uv run pip-audit --strict --no-deps -r "${CORE_REQS}"

# Full stack including optional `science` extra (matplotlib -> pillow==13.0.0).
# Temporary documented exception: CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) affects
# pillow<=13.0.0 (latest PyPI release; no upstream fix version exists yet) and
# only impacts PIL.ImageMath on crafted TIFFs, which thor-research-lab never calls.
# Remove --ignore-vuln CVE-2026-137940 as soon as pillow > 13.0.0 is released.
uv export --frozen --no-emit-project --no-hashes --extra dev --extra science --extra security -o "${FULL_REQS}" >/dev/null
uv run pip-audit --strict --no-deps --ignore-vuln CVE-2026-137940 -r "${FULL_REQS}"
echo "[security-audit] OK: pip-audit passed."

# -----------------------------------------------------------------------------
# 3. Static security analysis (bandit)
# -----------------------------------------------------------------------------
log "3/6 Running Bandit static security analysis"
uv run bandit -r src benchmarks -ll -ii
uv run bandit -r src benchmarks -ll
echo "[security-audit] OK: Bandit reported 0 medium/high issues."

# -----------------------------------------------------------------------------
# 4. Frontend npm vulnerability audit
# -----------------------------------------------------------------------------
log "4/6 Running npm audit (--audit-level=moderate) on frontend"
if command -v npm >/dev/null 2>&1; then
    (cd "${FRONTEND_DIR}" && npm audit --audit-level=moderate)
else
    docker_cmd run --rm \
        -v "${FRONTEND_DIR}:/app:ro" \
        -w /app \
        node:22-slim \
        npm audit --audit-level=moderate
fi
echo "[security-audit] OK: npm audit passed with 0 moderate+ advisories."

# -----------------------------------------------------------------------------
# 5. Secret hygiene, .env permissions, .gitignore & Compose hardening checks
# -----------------------------------------------------------------------------
log "5/6 Checking secret hygiene, .env permissions, and Compose hardening"

# 5a. Ensure .gitignore ignores .env and sensitive file patterns
for pattern in '^\.env$' '^\*\.pem$' '^\*\.key$' '^\*\.db$' '^\*\.sqlite\*$' '^node_modules/$' '^dist/$' '^\.venv/$' '^thor-lab-data/$'; do
    grep -Eq "${pattern}" "${REPO_ROOT}/.gitignore" || fail ".gitignore missing pattern: ${pattern}"
done

if [[ -d "${REPO_ROOT}/.git" ]]; then
    git check-ignore -q .env || fail ".env is NOT ignored by git!"
fi

# 5b. Check .env permissions and placeholder hygiene when .env exists
if [[ -f "${REPO_ROOT}/.env" ]]; then
    PERM="$(stat -c '%a' "${REPO_ROOT}/.env")"
    [[ "${PERM}" == "600" ]] || fail ".env permissions are ${PERM}; expected 600 (run chmod 600 .env)."
    if grep -q "CHANGE_ME" "${REPO_ROOT}/.env"; then
        fail ".env still contains CHANGE_ME placeholders; run ./scripts/init_secrets.sh."
    fi
fi

# 5c. Scan repository source files for leaked secret/token patterns
python3 - "${REPO_ROOT}" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv-edgellm",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "sbom",
}
SKIP_FILES = {
    ".env",
    "uv.lock",
    "package-lock.json",
    "security_audit.sh",
    "SECURITY.md",
}

PATTERNS = [
    ("GitHub OAuth token", re.compile(r"gho_[A-Za-z0-9]{20,}")),
    ("GitHub PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("OpenAI/API key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("Private key header", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
]

hits: list[str] = []
for path in root.rglob("*"):
    if not path.is_file():
        continue
    rel = path.relative_to(root)
    if any(part in SKIP_DIRS for part in rel.parts):
        continue
    if path.name in SKIP_FILES:
        continue
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    for label, rx in PATTERNS:
        for m in rx.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            hits.append(f"{rel}:{line_no} ({label})")

if hits:
    print("[security-audit] FAIL: Potential secrets detected in repository files:", file=sys.stderr)
    for h in hits:
        print(f"  - {h}", file=sys.stderr)
    sys.exit(1)

print("[security-audit] OK: Zero secret/token patterns found in repository sources.")
PY

# 5d. Verify all Compose files have zero 0.0.0.0 bindings, loopback-only published ports,
#     no-new-privileges:true on every service, and zero hardcoded weak defaults.
python3 - "${REPO_ROOT}" <<'PY'
import sys
from pathlib import Path
import yaml

root = Path(sys.argv[1])
compose_files = [
    root / "infra" / "docker-compose.knowledge.yml",
    root / "infra" / "docker-compose.inference.yml",
    root / "infra" / "docker-compose.openhands.yml",
]

errors: list[str] = []
for cf in compose_files:
    raw = cf.read_text(encoding="utf-8")
    if "0.0.0.0" in raw:
        errors.append(f"{cf.name}: contains forbidden 0.0.0.0 bind address")
    for weak_rx in (
        r"PASSWORD:-[^}]*\}",
        r"NEO4J_AUTH:[^/\n]*/\$\{[^}]*:-[^}]*\}",
    ):
        import re as _re
        if _re.search(weak_rx, raw):
            errors.append(f"{cf.name}: contains hardcoded password default matching {weak_rx}")
    doc = yaml.safe_load(raw)
    services = doc.get("services") or {}
    for svc_name, svc in services.items():
        sec_opts = svc.get("security_opt") or []
        if "no-new-privileges:true" not in sec_opts:
            errors.append(f"{cf.name}:{svc_name}: missing security_opt no-new-privileges:true")
        for port in svc.get("ports") or []:
            port_str = str(port)
            if not port_str.startswith("127.0.0.1:"):
                errors.append(f"{cf.name}:{svc_name}: port '{port_str}' is not bound to 127.0.0.1:")

if errors:
    print("[security-audit] FAIL: Compose hardening violations:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print("[security-audit] OK: All 3 Compose files passed loopback, privilege, and secret checks.")
PY

# 5e. Validate rendered Compose configs when Docker CLI is available
ENV_FOR_COMPOSE="${REPO_ROOT}/.env"
if [[ ! -f "${ENV_FOR_COMPOSE}" ]]; then
    ENV_FOR_COMPOSE="${REPO_ROOT}/.env.example"
fi
for cf in infra/docker-compose.knowledge.yml infra/docker-compose.inference.yml infra/docker-compose.openhands.yml; do
    docker_cmd compose --env-file "${ENV_FOR_COMPOSE}" -f "${cf}" config -q
done
echo "[security-audit] OK: docker compose config -q passed for all 3 Compose stacks."

# -----------------------------------------------------------------------------
# 6. CycloneDX SBOM generation
# -----------------------------------------------------------------------------
log "6/6 Generating CycloneDX Python SBOM (${SBOM_OUT})"
mkdir -p "${REPO_ROOT}/sbom"
uv run cyclonedx-py environment \
    --pyproject "${REPO_ROOT}/pyproject.toml" \
    --output-format JSON \
    -o "${SBOM_OUT}"
[[ -s "${SBOM_OUT}" ]] || fail "SBOM output file was not generated or is empty."
echo "[security-audit] OK: Generated ${SBOM_OUT}."

printf "\n[security-audit] ALL SECURITY & SUPPLY-CHAIN CHECKS PASSED.\n"
