"""Memory-aware admission control for NVIDIA Jetson AGX Thor unified memory."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from thor_lab.config import Settings

KIB_PER_GIB = 1024.0 * 1024.0
DEFAULT_SPECIALIST_ESTIMATE_GIB = 22.0


class MemorySnapshot(BaseModel):
    """Point-in-time snapshot of system unified memory and admission readiness."""

    total_gib: float = Field(..., ge=0.0)
    available_gib: float = Field(..., ge=0.0)
    used_gib: float = Field(..., ge=0.0)
    ceiling_gib: float = Field(..., gt=0.0)
    min_headroom_gib: float = Field(..., ge=0.0)
    can_load_specialist: bool
    pressure_level: Literal["ok", "elevated", "critical"]


def _parse_meminfo_kb(content: str) -> dict[str, int]:
    """Parse key-value entries (in kB) from /proc/meminfo text."""
    values: dict[str, int] = {}
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        parts = raw_val.strip().split()
        if not parts:
            continue
        try:
            values[key.strip()] = int(parts[0])
        except ValueError:
            continue
    return values


def _compute_pressure_level(
    *,
    used_gib: float,
    available_gib: float,
    ceiling_gib: float,
    min_headroom_gib: float,
    can_load_specialist: bool,
) -> Literal["ok", "elevated", "critical"]:
    """Classify memory pressure into ok, elevated, or critical."""
    if used_gib >= ceiling_gib or available_gib <= min_headroom_gib:
        return "critical"
    elevated_used_threshold = max(0.0, ceiling_gib - 12.0)
    elevated_headroom_threshold = min_headroom_gib + 12.0
    if (
        not can_load_specialist
        or used_gib >= elevated_used_threshold
        or available_gib <= elevated_headroom_threshold
    ):
        return "elevated"
    return "ok"


def read_meminfo(
    path: Path = Path("/proc/meminfo"),
    *,
    ceiling_gib: float = 98.0,
    min_headroom_gib: float = 24.0,
    specialist_estimate_gib: float = DEFAULT_SPECIALIST_ESTIMATE_GIB,
) -> MemorySnapshot:
    """Read /proc/meminfo and return a structured MemorySnapshot in GiB."""
    raw = Path(path).read_text(encoding="utf-8")
    values = _parse_meminfo_kb(raw)

    if "MemTotal" not in values:
        raise ValueError(f"Missing MemTotal in meminfo file: {path}")

    total_kb = values["MemTotal"]
    if "MemAvailable" in values:
        available_kb = values["MemAvailable"]
    elif "MemFree" in values:
        available_kb = values["MemFree"] + values.get("Buffers", 0) + values.get("Cached", 0)
    else:
        raise ValueError(f"Missing MemAvailable in meminfo file: {path}")

    total_gib = round(total_kb / KIB_PER_GIB, 4)
    available_gib = round(min(available_kb, total_kb) / KIB_PER_GIB, 4)
    used_gib = round(max(0.0, total_gib - available_gib), 4)

    can_load_specialist = (
        used_gib + specialist_estimate_gib <= ceiling_gib
        and available_gib - specialist_estimate_gib >= min_headroom_gib
    )
    pressure_level = _compute_pressure_level(
        used_gib=used_gib,
        available_gib=available_gib,
        ceiling_gib=ceiling_gib,
        min_headroom_gib=min_headroom_gib,
        can_load_specialist=can_load_specialist,
    )

    return MemorySnapshot(
        total_gib=total_gib,
        available_gib=available_gib,
        used_gib=used_gib,
        ceiling_gib=ceiling_gib,
        min_headroom_gib=min_headroom_gib,
        can_load_specialist=can_load_specialist,
        pressure_level=pressure_level,
    )


class MemoryGuard:
    """Enforces unified-memory ceiling and minimum headroom on Jetson AGX Thor."""

    def __init__(
        self,
        ceiling_gib: float = 98.0,
        min_headroom_gib: float = 24.0,
        meminfo_path: Path = Path("/proc/meminfo"),
        default_specialist_gib: float = DEFAULT_SPECIALIST_ESTIMATE_GIB,
    ) -> None:
        self.ceiling_gib = float(ceiling_gib)
        self.min_headroom_gib = float(min_headroom_gib)
        self.meminfo_path = Path(meminfo_path)
        self.default_specialist_gib = float(default_specialist_gib)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        meminfo_path: Path = Path("/proc/meminfo"),
        default_specialist_gib: float = DEFAULT_SPECIALIST_ESTIMATE_GIB,
    ) -> MemoryGuard:
        """Construct a MemoryGuard using thresholds from shared Settings."""
        return cls(
            ceiling_gib=settings.memory_ceiling_gib,
            min_headroom_gib=settings.memory_min_headroom_gib,
            meminfo_path=meminfo_path,
            default_specialist_gib=default_specialist_gib,
        )

    def snapshot(self, specialist_estimate_gib: float | None = None) -> MemorySnapshot:
        """Capture a live MemorySnapshot."""
        estimate = (
            self.default_specialist_gib
            if specialist_estimate_gib is None
            else float(specialist_estimate_gib)
        )
        return read_meminfo(
            path=self.meminfo_path,
            ceiling_gib=self.ceiling_gib,
            min_headroom_gib=self.min_headroom_gib,
            specialist_estimate_gib=estimate,
        )

    def can_admit(self, required_gib: float) -> tuple[bool, str]:
        """Check whether an allocation of `required_gib` can be safely admitted.

        Ensures:
          1. used_gib + required_gib <= ceiling_gib
          2. available_gib - required_gib >= min_headroom_gib
        """
        if required_gib < 0:
            return False, f"Invalid negative required_gib={required_gib:.2f}"

        snap = self.snapshot(specialist_estimate_gib=required_gib)
        projected_used = snap.used_gib + required_gib
        projected_available = snap.available_gib - required_gib

        violations: list[str] = []
        if projected_used > self.ceiling_gib:
            violations.append(
                f"projected used memory {projected_used:.2f} GiB exceeds ceiling "
                f"{self.ceiling_gib:.2f} GiB (current used={snap.used_gib:.2f} GiB, "
                f"required={required_gib:.2f} GiB)"
            )
        if projected_available < self.min_headroom_gib:
            violations.append(
                f"projected available headroom {projected_available:.2f} GiB is below "
                f"minimum {self.min_headroom_gib:.2f} GiB "
                f"(current available={snap.available_gib:.2f} GiB, "
                f"required={required_gib:.2f} GiB)"
            )

        if violations:
            return False, "; ".join(violations)

        return (
            True,
            f"Admitted {required_gib:.2f} GiB: projected used={projected_used:.2f} GiB "
            f"<= {self.ceiling_gib:.2f} GiB, projected headroom="
            f"{projected_available:.2f} GiB >= {self.min_headroom_gib:.2f} GiB",
        )
