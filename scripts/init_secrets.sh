#!/usr/bin/env bash
# =============================================================================
# Idempotent secret initializer for thor-research-lab.
#
# - Copies .env.example -> .env if .env does not exist.
# - Replaces CHANGE_ME placeholders or legacy weak defaults (thorlab,
#   thorlab_neo4j, admin, empty) with 32-char URL-safe CSPRNG secrets.
# - Keeps POSTGRES_PASSWORD and POSTGRES_URL synchronized.
# - Enforces `chmod 600 .env` and NEVER prints secret values to stdout.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${REPO_ROOT}/.env"
EXAMPLE_FILE="${REPO_ROOT}/.env.example"

if [[ ! -f "${EXAMPLE_FILE}" ]]; then
    echo "[init_secrets] ERROR: ${EXAMPLE_FILE} not found." >&2
    exit 1
fi

if [[ ! -f "${ENV_FILE}" ]]; then
    cp "${EXAMPLE_FILE}" "${ENV_FILE}"
    echo "[init_secrets] Created .env from .env.example."
fi

chmod 600 "${ENV_FILE}"

python3 - "${ENV_FILE}" <<'PY'
import re
import secrets
import sys
from pathlib import Path

env_path = Path(sys.argv[1])
lines = env_path.read_text(encoding="utf-8").splitlines()

WEAK_DEFAULTS = {"", "thorlab", "thorlab_neo4j", "admin", "password", "changeme"}


def is_weak_or_placeholder(val: str) -> bool:
    v = val.strip().strip('"').strip("'")
    if not v or "CHANGE_ME" in v.upper():
        return True
    if v.lower() in WEAK_DEFAULTS:
        return True
    return False


def gen_secret() -> str:
    # 24 random bytes -> 32 URL-safe base64 characters ([A-Za-z0-9_-])
    return secrets.token_urlsafe(24)


kv: dict[str, str] = {}
for line in lines:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    kv[k.strip()] = v.strip()

updated_keys: list[str] = []

pg_user = kv.get("POSTGRES_USER", "thorlab") or "thorlab"
pg_db = kv.get("POSTGRES_DB", "thorlab") or "thorlab"

# 1. POSTGRES_PASSWORD
pg_pass = kv.get("POSTGRES_PASSWORD", "")
if is_weak_or_placeholder(pg_pass):
    pg_pass = gen_secret()
    kv["POSTGRES_PASSWORD"] = pg_pass
    updated_keys.append("POSTGRES_PASSWORD")

# 2. POSTGRES_URL (keep password synchronized with POSTGRES_PASSWORD)
expected_pg_url = f"postgresql+psycopg://{pg_user}:{pg_pass}@127.0.0.1:5432/{pg_db}"
current_pg_url = kv.get("POSTGRES_URL", "")
if (
    not current_pg_url
    or "CHANGE_ME" in current_pg_url.upper()
    or f":{pg_pass}@" not in current_pg_url
    or ":thorlab@" in current_pg_url
):
    kv["POSTGRES_URL"] = expected_pg_url
    updated_keys.append("POSTGRES_URL")

# 3. NEO4J_PASSWORD
neo4j_pass = kv.get("NEO4J_PASSWORD", "")
if is_weak_or_placeholder(neo4j_pass):
    neo4j_pass = gen_secret()
    kv["NEO4J_PASSWORD"] = neo4j_pass
    updated_keys.append("NEO4J_PASSWORD")

# 4. GRAFANA_ADMIN_USER / GRAFANA_ADMIN_PASSWORD
if "GRAFANA_ADMIN_USER" not in kv or not kv["GRAFANA_ADMIN_USER"].strip():
    kv["GRAFANA_ADMIN_USER"] = "thoradmin"
    updated_keys.append("GRAFANA_ADMIN_USER")

grafana_pass = kv.get("GRAFANA_ADMIN_PASSWORD", "")
if is_weak_or_placeholder(grafana_pass):
    grafana_pass = gen_secret()
    kv["GRAFANA_ADMIN_PASSWORD"] = grafana_pass
    updated_keys.append("GRAFANA_ADMIN_PASSWORD")

managed_keys = {
    "POSTGRES_PASSWORD",
    "POSTGRES_URL",
    "NEO4J_PASSWORD",
    "GRAFANA_ADMIN_USER",
    "GRAFANA_ADMIN_PASSWORD",
}

seen: set[str] = set()
new_lines: list[str] = []
for line in lines:
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
    if m and m.group(1) in managed_keys:
        key = m.group(1)
        seen.add(key)
        new_lines.append(f"{key}={kv[key]}")
    else:
        new_lines.append(line)

missing = [k for k in ("POSTGRES_PASSWORD", "POSTGRES_URL", "NEO4J_PASSWORD", "GRAFANA_ADMIN_USER", "GRAFANA_ADMIN_PASSWORD") if k not in seen]
if missing:
    new_lines.append("")
    new_lines.append("# Managed secrets initialized by scripts/init_secrets.sh")
    for k in missing:
        new_lines.append(f"{k}={kv[k]}")

env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

if updated_keys:
    print(f"[init_secrets] Rotated/initialized keys: {', '.join(updated_keys)}")
else:
    print("[init_secrets] All managed secrets already initialized; no changes needed.")
PY

chmod 600 "${ENV_FILE}"
echo "[init_secrets] Permissions verified: $(stat -c '%a' "${ENV_FILE}") (.env)"
