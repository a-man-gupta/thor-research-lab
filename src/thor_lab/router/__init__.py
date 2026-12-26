"""Memory-aware model router package for thor-research-lab."""

from thor_lab.router.docker_swap import BackendSpec, SpecialistManager, SwapResult
from thor_lab.router.memory_guard import MemoryGuard, MemorySnapshot, read_meminfo
from thor_lab.router.server import (
    ROLE_ROUTES,
    ROUTER_LATENCY_SECONDS,
    ROUTER_REQUESTS_TOTAL,
    RoleRoute,
    SwapRequest,
    create_router_app,
)

__all__ = [
    "BackendSpec",
    "MemoryGuard",
    "MemorySnapshot",
    "ROLE_ROUTES",
    "ROUTER_LATENCY_SECONDS",
    "ROUTER_REQUESTS_TOTAL",
    "RoleRoute",
    "SpecialistManager",
    "SwapRequest",
    "SwapResult",
    "create_router_app",
    "read_meminfo",
]
