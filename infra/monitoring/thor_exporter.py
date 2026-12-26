#!/usr/bin/env python3
"""Prometheus exporter for NVIDIA Jetson AGX Thor telemetry and thor-research-lab status.

Scrapes:
  - /proc/meminfo (unified LPDDR5X memory pool)
  - nvidia-smi (GPU utilization, temperature, power draw, clock)
  - /sys/class/thermal/thermal_zone* (SoC / CPU / GPU / board temperatures)
  - nvpmodel -q (current power profile)
  - Model Router /router/status (active backends, headroom, specialist state, active lab loops)
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
from prometheus_client import Gauge, Info, start_http_server

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s thor_exporter: %(message)s")
logger = logging.getLogger("thor_exporter")

EXPORTER_HOST = os.getenv("EXPORTER_HOST", "127.0.0.1")
EXPORTER_PORT = int(os.getenv("EXPORTER_PORT", "9105"))
SCRAPE_INTERVAL_SEC = float(os.getenv("SCRAPE_INTERVAL_SEC", "5.0"))
ROUTER_STATUS_URL = os.getenv("ROUTER_STATUS_URL", "http://127.0.0.1:8080/router/status")
HOST_PROC = Path(os.getenv("HOST_PROC", "/proc"))
HOST_SYS = Path(os.getenv("HOST_SYS", "/sys"))

# Unified memory metrics
MEM_TOTAL_BYTES = Gauge("thor_memory_total_bytes", "Total unified memory in bytes")
MEM_AVAILABLE_BYTES = Gauge("thor_memory_available_bytes", "Available unified memory in bytes")
MEM_USED_BYTES = Gauge("thor_memory_used_bytes", "Used unified memory in bytes")
MEM_USED_GIB = Gauge("thor_memory_used_gib", "Used unified memory in GiB")
MEM_AVAILABLE_GIB = Gauge("thor_memory_available_gib", "Available unified memory in GiB")
MEM_USED_RATIO = Gauge("thor_memory_used_ratio", "Fraction of unified memory currently used (0-1)")

# GPU metrics
GPU_UTIL = Gauge("thor_gpu_utilization_percent", "Thor GPU compute utilization percent")
GPU_MEM_UTIL = Gauge("thor_gpu_memory_utilization_percent", "Thor GPU memory bandwidth utilization percent")
GPU_TEMP = Gauge("thor_gpu_temperature_celsius", "Thor GPU temperature in Celsius")
GPU_POWER = Gauge("thor_gpu_power_watts", "Thor GPU power draw in Watts")
GPU_CLOCK = Gauge("thor_gpu_clock_mhz", "Thor GPU graphics clock in MHz")

# Thermal zones
THERMAL_ZONE_C = Gauge(
    "thor_thermal_zone_celsius",
    "Linux thermal zone temperature in Celsius",
    ["zone"],
)

# Power mode
NVPMODEL_MODE_ID = Gauge("thor_nvpmodel_mode_id", "Current Jetson nvpmodel power mode ID")
NVPMODEL_INFO = Info("thor_nvpmodel", "Jetson nvpmodel power profile metadata")

# Model Router & active lab metrics
ROUTER_UP = Gauge("thor_router_up", "1 if Model Router /router/status responded with 200 OK")
ROUTER_SPECIALIST_LOADED = Gauge(
    "thor_router_specialist_loaded",
    "1 if a specialist model backend is currently loaded",
)
ROUTER_PRIMARY_UP = Gauge("thor_router_primary_up", "1 if primary vLLM backend is healthy")
ROUTER_ACTIVE_REQUESTS = Gauge("thor_router_active_requests", "In-flight requests reported by Model Router")
ROUTER_ACTIVE_LOOPS = Gauge("thor_lab_active_loops", "Active autonomous research loops reported by router/lab")
ROUTER_MEM_HEADROOM_GIB = Gauge(
    "thor_router_memory_headroom_gib",
    "Memory headroom in GiB reported by Model Router",
)

_GIB = float(1024**3)


def _parse_float(value: str) -> float | None:
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"n/a", "[n/a]", "[not supported]", "unknown"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def scrape_meminfo() -> None:
    meminfo_path = HOST_PROC / "meminfo"
    if not meminfo_path.exists():
        return
    values_kb: dict[str, int] = {}
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                try:
                    values_kb[key] = int(parts[1])
                except ValueError:
                    continue
    except OSError as exc:
        logger.debug("Failed reading %s: %s", meminfo_path, exc)
        return

    total_kb = values_kb.get("MemTotal")
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree"))
    if total_kb is None or avail_kb is None or total_kb <= 0:
        return

    total_b = total_kb * 1024.0
    avail_b = avail_kb * 1024.0
    used_b = max(0.0, total_b - avail_b)

    MEM_TOTAL_BYTES.set(total_b)
    MEM_AVAILABLE_BYTES.set(avail_b)
    MEM_USED_BYTES.set(used_b)
    MEM_USED_GIB.set(used_b / _GIB)
    MEM_AVAILABLE_GIB.set(avail_b / _GIB)
    MEM_USED_RATIO.set(used_b / total_b)


def scrape_nvidia_smi() -> None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.gr",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return

    if proc.returncode != 0 or not proc.stdout.strip():
        return

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return

    gpu_u = _parse_float(parts[0])
    mem_u = _parse_float(parts[1])
    temp = _parse_float(parts[2])
    power = _parse_float(parts[3])
    clock = _parse_float(parts[4])

    if gpu_u is not None:
        GPU_UTIL.set(gpu_u)
    if mem_u is not None:
        GPU_MEM_UTIL.set(mem_u)
    if temp is not None:
        GPU_TEMP.set(temp)
    if power is not None:
        GPU_POWER.set(power)
    if clock is not None:
        GPU_CLOCK.set(clock)


def scrape_thermals() -> None:
    thermal_root = HOST_SYS / "class" / "thermal"
    if not thermal_root.exists():
        return
    for zone_dir in sorted(thermal_root.glob("thermal_zone*")):
        type_file = zone_dir / "type"
        temp_file = zone_dir / "temp"
        if not (type_file.exists() and temp_file.exists()):
            continue
        try:
            zone_name = type_file.read_text(encoding="utf-8").strip() or zone_dir.name
            raw_temp = float(temp_file.read_text(encoding="utf-8").strip())
            celsius = raw_temp / 1000.0 if abs(raw_temp) > 200.0 else raw_temp
            THERMAL_ZONE_C.labels(zone=zone_name).set(celsius)
        except (OSError, ValueError):
            continue


def scrape_nvpmodel() -> None:
    try:
        proc = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=2.0, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return
    if proc.returncode != 0:
        return

    output = proc.stdout.strip()
    mode_name = "unknown"
    mode_id: int | None = None

    name_match = re.search(r"NV Power Mode:\s*(.+)", output)
    if name_match:
        mode_name = name_match.group(1).strip()

    for line in output.splitlines():
        stripped = line.strip()
        if stripped.isdigit():
            mode_id = int(stripped)
            break

    if mode_id is not None:
        NVPMODEL_MODE_ID.set(mode_id)
    NVPMODEL_INFO.info({"mode_name": mode_name})


def _extract_numeric(payload: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = payload.get(key)
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float)):
            return float(val)
    return None


def scrape_router(client: httpx.Client) -> None:
    try:
        resp = client.get(ROUTER_STATUS_URL, timeout=2.5)
        if resp.status_code != 200:
            ROUTER_UP.set(0)
            return
        data = resp.json()
    except Exception:
        ROUTER_UP.set(0)
        return

    ROUTER_UP.set(1)
    if not isinstance(data, dict):
        return

    # Support flat or nested router status payloads gracefully
    memory = data.get("memory") if isinstance(data.get("memory"), dict) else data
    backends = data.get("backends") if isinstance(data.get("backends"), dict) else {}

    headroom = _extract_numeric(memory, "headroom_gib", "available_gib", "free_gib")
    if headroom is not None:
        ROUTER_MEM_HEADROOM_GIB.set(headroom)

    specialist_loaded = _extract_numeric(data, "specialist_loaded", "specialist_active")
    if specialist_loaded is None and isinstance(backends.get("specialist"), dict):
        specialist_loaded = _extract_numeric(backends["specialist"], "healthy", "loaded", "up")
    if specialist_loaded is not None:
        ROUTER_SPECIALIST_LOADED.set(specialist_loaded)

    primary_up = _extract_numeric(data, "primary_healthy", "primary_up")
    if primary_up is None and isinstance(backends.get("primary"), dict):
        primary_up = _extract_numeric(backends["primary"], "healthy", "up")
    if primary_up is not None:
        ROUTER_PRIMARY_UP.set(primary_up)

    active_reqs = _extract_numeric(data, "active_requests", "in_flight_requests")
    if active_reqs is not None:
        ROUTER_ACTIVE_REQUESTS.set(active_reqs)

    active_loops = _extract_numeric(data, "active_loops", "active_missions", "running_missions")
    if active_loops is not None:
        ROUTER_ACTIVE_LOOPS.set(active_loops)


def main() -> None:
    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Received signal %s; shutting down thor_exporter.", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    start_http_server(EXPORTER_PORT, addr=EXPORTER_HOST)
    logger.info(
        "thor_exporter listening on %s:%d (router=%s)",
        EXPORTER_HOST,
        EXPORTER_PORT,
        ROUTER_STATUS_URL,
    )

    with httpx.Client() as client:
        while not stop_requested:
            scrape_meminfo()
            scrape_nvidia_smi()
            scrape_thermals()
            scrape_nvpmodel()
            scrape_router(client)
            time.sleep(SCRAPE_INTERVAL_SEC)


if __name__ == "__main__":
    main()
