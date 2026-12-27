"""Memory-aware OpenAI-compatible model router FastAPI service for thor-research-lab."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import REGISTRY, Counter, Histogram, generate_latest
from pydantic import BaseModel

from thor_lab.config import Settings, get_settings
from thor_lab.router.docker_swap import BackendSpec, SpecialistManager, SwapResult
from thor_lab.router.memory_guard import MemoryGuard

logger = logging.getLogger(__name__)


def _get_or_create_counter(name: str, documentation: str, labelnames: tuple[str, ...]) -> Counter:
    existing = REGISTRY._names_to_collectors.get(name)
    if isinstance(existing, Counter):
        return existing
    return Counter(name, documentation, labelnames=labelnames)


def _get_or_create_histogram(
    name: str, documentation: str, labelnames: tuple[str, ...]
) -> Histogram:
    existing = REGISTRY._names_to_collectors.get(name)
    if isinstance(existing, Histogram):
        return existing
    return Histogram(name, documentation, labelnames=labelnames)


# Prometheus metrics registered idempotently (safe under `python -m thor_lab.router.server`).
ROUTER_REQUESTS_TOTAL = _get_or_create_counter(
    "thor_router_requests_total",
    "Total inference requests routed by thor-lab router",
    labelnames=("role", "backend", "status", "fallback"),
)
ROUTER_LATENCY_SECONDS = _get_or_create_histogram(
    "thor_router_latency_seconds",
    "End-to-end latency in seconds for thor-lab router requests",
    labelnames=("role", "backend"),
)


class RoleRoute(BaseModel):
    """Mapping from a logical lab/* alias to a backend tier."""

    alias: str
    target: Literal["primary", "specialist", "trt_fast"]
    fallback_to_primary: bool = True
    description: str = ""


ROLE_ROUTES: dict[str, RoleRoute] = {
    "lab/principal": RoleRoute(
        alias="lab/principal",
        target="primary",
        fallback_to_primary=False,
        description="Always-resident primary reasoning and orchestration model",
    ),
    "lab/vision": RoleRoute(
        alias="lab/vision",
        target="primary",
        fallback_to_primary=False,
        description="Multimodal vision-language endpoint served by primary model",
    ),
    "lab/math-science": RoleRoute(
        alias="lab/math-science",
        target="specialist",
        fallback_to_primary=True,
        description="High-rigor mathematical and scientific reasoning specialist",
    ),
    "lab/coder": RoleRoute(
        alias="lab/coder",
        target="specialist",
        fallback_to_primary=True,
        description="Code synthesis and refactoring specialist",
    ),
    "lab/reviewer": RoleRoute(
        alias="lab/reviewer",
        target="primary",
        fallback_to_primary=False,
        description="Peer-review and critique model served by primary backend",
    ),
    "lab/verifier": RoleRoute(
        alias="lab/verifier",
        target="specialist",
        fallback_to_primary=True,
        description="Formal & numerical verification specialist",
    ),
    "lab/trt-fast": RoleRoute(
        alias="lab/trt-fast",
        target="trt_fast",
        fallback_to_primary=True,
        description="Optional low-latency TensorRT Edge-LLM endpoint",
    ),
}


class SwapRequest(BaseModel):
    """Request payload for POST /router/swap."""

    action: Literal["load", "unload"] = "load"
    backend: str | None = None
    spec: BackendSpec | None = None


def _format_upstream_error(
    spec: BackendSpec,
    exc: httpx.HTTPError,
    *,
    fallback: bool = False,
) -> str:
    """Return a clear, operator-friendly error message for upstream failures."""
    if spec.name == "primary" and isinstance(exc, httpx.ConnectError):
        prefix = "Primary fallback failed: " if fallback else ""
        return (
            f"{prefix}Primary inference server at {spec.base_url} is not ready yet "
            f"(still downloading weights or starting up) — check `docker logs thor-vllm-primary` "
            f"({exc})"
        )
    if fallback:
        return f"Primary fallback failed for {spec.base_url}: {exc}"
    return f"Upstream backend '{spec.name}' at {spec.base_url} failed: {exc}"


def _default_backend_specs(settings: Settings) -> dict[str, BackendSpec]:
    """Build default backend specs derived from shared Settings."""
    return {
        "primary": BackendSpec(
            name="primary",
            backend_type="vllm",
            base_url=settings.vllm_primary_url.rstrip("/"),
            model_id=settings.primary_model,
            estimated_gib=26.0,
            compose_service="vllm-primary",
            compose_profile=None,
        ),
        "specialist": BackendSpec(
            name="specialist",
            backend_type="vllm",
            base_url=settings.specialist_url.rstrip("/"),
            model_id=settings.specialist_model,
            estimated_gib=22.0,
            compose_service="vllm-specialist",
            compose_profile="specialist-vllm",
        ),
        "llamacpp": BackendSpec(
            name="llamacpp",
            backend_type="llamacpp",
            base_url=settings.specialist_url.rstrip("/"),
            model_id=settings.specialist_model,
            estimated_gib=20.0,
            compose_service="llama-cpp",
            compose_profile="specialist-llamacpp",
        ),
        "trt_fast": BackendSpec(
            name="trt_fast",
            backend_type="trt_edgellm",
            base_url="http://127.0.0.1:8004",
            model_id="trt-edge-llm",
            estimated_gib=8.0,
            compose_service="trt-edgellm",
            compose_profile="trt-fast",
        ),
    }


def create_router_app(
    settings: Settings | None = None,
    *,
    memory_guard: MemoryGuard | None = None,
    specialist_manager: SpecialistManager | None = None,
    http_client: httpx.AsyncClient | None = None,
    reaper_interval_sec: float | None = None,
) -> FastAPI:
    """Create and configure the memory-aware model router FastAPI application."""
    cfg = settings or get_settings()
    guard = memory_guard or MemoryGuard.from_settings(cfg)
    specs = _default_backend_specs(cfg)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)
    )
    manager = specialist_manager or SpecialistManager(
        settings=cfg,
        memory_guard=guard,
        http_client=client,
    )

    poll_interval = (
        reaper_interval_sec
        if reaper_interval_sec is not None
        else float(min(30, max(1, cfg.specialist_idle_ttl_sec // 4)))
    )

    async def _idle_reaper_loop() -> None:
        while True:
            await asyncio.sleep(poll_interval)
            try:
                if manager.is_idle_expired(cfg.specialist_idle_ttl_sec):
                    result = await manager.unload_specialist(reason="idle_ttl_expired")
                    logger.info("Idle reaper action: %s", result.reason)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error inside specialist idle reaper loop")

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        reaper_task = asyncio.create_task(_idle_reaper_loop())
        try:
            yield
        finally:
            reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reaper_task
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="Thor Research Lab Model Router",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Expose key components on app.state for programmatic inspection & testing.
    app.state.settings = cfg
    app.state.memory_guard = guard
    app.state.specialist_manager = manager
    app.state.backend_specs = specs
    app.state.http_client = client

    async def _resolve_backend_for_model(
        requested_model: str,
    ) -> tuple[BackendSpec, bool, str]:
        """Resolve a requested model or `lab/*` alias to (target_spec, used_fallback, role)."""
        route = ROLE_ROUTES.get(requested_model)
        if route is None:
            if requested_model == specs["specialist"].model_id:
                route = RoleRoute(
                    alias=requested_model,
                    target="specialist",
                    fallback_to_primary=True,
                )
            else:
                primary_copy = specs["primary"].model_copy(update={"model_id": requested_model})
                return primary_copy, False, requested_model

        if route.target == "primary":
            return specs["primary"], False, route.alias

        target_spec = specs[route.target]
        swap_result = await manager.ensure_loaded(target_spec)
        if swap_result.loaded:
            manager.touch()
            return target_spec, False, route.alias

        if route.fallback_to_primary:
            logger.info(
                "Falling back from %s (%s) to primary: %s",
                route.alias,
                target_spec.name,
                swap_result.reason,
            )
            return specs["primary"], True, route.alias

        raise HTTPException(
            status_code=503,
            detail=f"Backend '{target_spec.name}' unavailable: {swap_result.reason}",
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        snap = guard.snapshot()
        return {
            "status": "ok",
            "service": "thor-lab-router",
            "primary_url": specs["primary"].base_url,
            "active_specialist": (
                manager.active_specialist.name if manager.active_specialist else None
            ),
            "fallback_to_primary": manager.fallback_to_primary,
            "pressure_level": snap.pressure_level,
        }

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=generate_latest().decode("utf-8"),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/router/status")
    async def router_status() -> dict[str, Any]:
        snap = guard.snapshot()
        health_checks = await asyncio.gather(
            manager.check_backend_health(specs["primary"].base_url, timeout_sec=1.5),
            manager.check_backend_health(specs["specialist"].base_url, timeout_sec=1.5),
            manager.check_backend_health(cfg.embed_url, timeout_sec=1.5),
            manager.check_backend_health(specs["trt_fast"].base_url, timeout_sec=1.5),
        )
        return {
            "memory": snap.model_dump(),
            "role_routes": {k: v.model_dump() for k, v in ROLE_ROUTES.items()},
            "active_specialist": (
                manager.active_specialist.model_dump() if manager.active_specialist else None
            ),
            "specialist_idle_sec": manager.idle_seconds(),
            "specialist_idle_ttl_sec": cfg.specialist_idle_ttl_sec,
            "fallback_to_primary": manager.fallback_to_primary,
            "backends": {
                "primary": {
                    "url": specs["primary"].base_url,
                    "model_id": specs["primary"].model_id,
                    "healthy": health_checks[0],
                },
                "specialist": {
                    "url": specs["specialist"].base_url,
                    "model_id": specs["specialist"].model_id,
                    "healthy": health_checks[1],
                },
                "embed": {
                    "url": cfg.embed_url.rstrip("/"),
                    "embed_model": cfg.embed_model,
                    "rerank_model": cfg.rerank_model,
                    "healthy": health_checks[2],
                },
                "trt_fast": {
                    "url": specs["trt_fast"].base_url,
                    "model_id": specs["trt_fast"].model_id,
                    "healthy": health_checks[3],
                },
            },
        }

    @app.post("/router/swap")
    async def router_swap(req: SwapRequest) -> dict[str, Any]:
        if req.action == "unload":
            result = await manager.unload_specialist(reason="api_swap_unload")
        else:
            target_spec = req.spec
            if target_spec is None:
                key = req.backend or "specialist"
                if key not in specs or key == "primary":
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown or non-swappable specialist backend: '{key}'",
                    )
                target_spec = specs[key]
            result = await manager.ensure_loaded(target_spec)
        return {
            "result": result.model_dump(),
            "memory": guard.snapshot().model_dump(),
        }

    @app.post("/router/release-specialist")
    async def release_specialist() -> dict[str, Any]:
        result: SwapResult = await manager.unload_specialist(reason="release_for_experiment")
        return {
            "released": True,
            "result": result.model_dump(),
            "memory": guard.snapshot().model_dump(),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        models: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for alias, route in ROLE_ROUTES.items():
            target_spec = specs[route.target]
            models.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": now,
                    "owned_by": "thor-lab",
                    "target_backend": target_spec.name,
                    "upstream_model": target_spec.model_id,
                    "fallback_to_primary": route.fallback_to_primary,
                }
            )
            seen_ids.add(alias)

        # Best-effort discovery of upstream models from primary & active specialist.
        upstream_urls = [specs["primary"].base_url]
        if manager.active_specialist is not None:
            upstream_urls.append(manager.active_specialist.base_url)

        for base_url in upstream_urls:
            try:
                resp = await client.get(f"{base_url}/v1/models", timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    for item in data:
                        model_id = item.get("id")
                        if model_id and model_id not in seen_ids:
                            models.append(item)
                            seen_ids.add(model_id)
            except (httpx.HTTPError, ValueError):
                continue

        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        start = time.monotonic()
        try:
            payload: dict[str, Any] = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        requested_model = str(payload.get("model") or "lab/principal")
        stream = bool(payload.get("stream", False))

        target_spec, used_fallback, role_label = await _resolve_backend_for_model(requested_model)
        route = ROLE_ROUTES.get(requested_model)
        can_retry_primary = target_spec.name != "primary" and (
            route is None or route.fallback_to_primary
        )

        forward_headers = {}
        if auth := request.headers.get("authorization"):
            forward_headers["Authorization"] = auth

        def _make_response_headers(spec: BackendSpec, fallback_flag: bool) -> dict[str, str]:
            return {
                "X-Thor-Role": role_label,
                "X-Thor-Backend": spec.name,
                "X-Thor-Upstream-Model": spec.model_id,
                "X-Thor-Fallback": "primary" if fallback_flag else "none",
            }

        if stream:
            upstream_payload = {**payload, "model": target_spec.model_id}

            async def _open_stream(spec: BackendSpec, body: dict[str, Any]) -> httpx.Response:
                req = client.build_request(
                    "POST",
                    f"{spec.base_url}/v1/chat/completions",
                    json=body,
                    headers=forward_headers,
                )
                return await client.send(req, stream=True)

            upstream_resp: httpx.Response | None = None
            active_spec = target_spec
            fallback_flag = used_fallback
            try:
                upstream_resp = await _open_stream(active_spec, upstream_payload)
                if upstream_resp.status_code >= 500 and can_retry_primary:
                    await upstream_resp.aclose()
                    active_spec = specs["primary"]
                    fallback_flag = True
                    upstream_payload = {**payload, "model": active_spec.model_id}
                    upstream_resp = await _open_stream(active_spec, upstream_payload)
            except httpx.HTTPError as exc:
                if upstream_resp is not None:
                    await upstream_resp.aclose()
                if can_retry_primary:
                    active_spec = specs["primary"]
                    fallback_flag = True
                    upstream_payload = {**payload, "model": active_spec.model_id}
                    try:
                        upstream_resp = await _open_stream(active_spec, upstream_payload)
                    except httpx.HTTPError as fallback_exc:
                        ROUTER_REQUESTS_TOTAL.labels(
                            role=role_label,
                            backend=active_spec.name,
                            status="502",
                            fallback="true",
                        ).inc()
                        ROUTER_LATENCY_SECONDS.labels(
                            role=role_label, backend=active_spec.name
                        ).observe(time.monotonic() - start)
                        raise HTTPException(
                            status_code=502,
                            detail=_format_upstream_error(
                                active_spec, fallback_exc, fallback=True
                            ),
                        ) from fallback_exc
                else:
                    ROUTER_REQUESTS_TOTAL.labels(
                        role=role_label,
                        backend=active_spec.name,
                        status="502",
                        fallback=str(fallback_flag).lower(),
                    ).inc()
                    ROUTER_LATENCY_SECONDS.labels(
                        role=role_label, backend=active_spec.name
                    ).observe(time.monotonic() - start)
                    raise HTTPException(
                        status_code=502,
                        detail=_format_upstream_error(active_spec, exc),
                    ) from exc

            assert upstream_resp is not None
            status_code = upstream_resp.status_code

            async def _sse_generator() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    ROUTER_REQUESTS_TOTAL.labels(
                        role=role_label,
                        backend=active_spec.name,
                        status=str(status_code),
                        fallback=str(fallback_flag).lower(),
                    ).inc()
                    ROUTER_LATENCY_SECONDS.labels(
                        role=role_label, backend=active_spec.name
                    ).observe(time.monotonic() - start)

            return StreamingResponse(
                _sse_generator(),
                status_code=status_code,
                media_type="text/event-stream",
                headers=_make_response_headers(active_spec, fallback_flag),
            )

        # Standard non-streaming JSON proxy with primary fallback on error.
        active_spec = target_spec
        fallback_flag = used_fallback
        upstream_payload = {**payload, "model": active_spec.model_id}

        try:
            resp = await client.post(
                f"{active_spec.base_url}/v1/chat/completions",
                json=upstream_payload,
                headers=forward_headers,
            )
            if resp.status_code >= 500 and can_retry_primary:
                active_spec = specs["primary"]
                fallback_flag = True
                upstream_payload = {**payload, "model": active_spec.model_id}
                resp = await client.post(
                    f"{active_spec.base_url}/v1/chat/completions",
                    json=upstream_payload,
                    headers=forward_headers,
                )
        except httpx.HTTPError as exc:
            if can_retry_primary:
                active_spec = specs["primary"]
                fallback_flag = True
                upstream_payload = {**payload, "model": active_spec.model_id}
                try:
                    resp = await client.post(
                        f"{active_spec.base_url}/v1/chat/completions",
                        json=upstream_payload,
                        headers=forward_headers,
                    )
                except httpx.HTTPError as fallback_exc:
                    ROUTER_REQUESTS_TOTAL.labels(
                        role=role_label,
                        backend=active_spec.name,
                        status="502",
                        fallback="true",
                    ).inc()
                    ROUTER_LATENCY_SECONDS.labels(
                        role=role_label, backend=active_spec.name
                    ).observe(time.monotonic() - start)
                    raise HTTPException(
                        status_code=502,
                        detail=_format_upstream_error(active_spec, fallback_exc, fallback=True),
                    ) from fallback_exc
            else:
                ROUTER_REQUESTS_TOTAL.labels(
                    role=role_label,
                    backend=active_spec.name,
                    status="502",
                    fallback=str(fallback_flag).lower(),
                ).inc()
                ROUTER_LATENCY_SECONDS.labels(role=role_label, backend=active_spec.name).observe(
                    time.monotonic() - start
                )
                raise HTTPException(
                    status_code=502,
                    detail=_format_upstream_error(active_spec, exc),
                ) from exc

        elapsed = time.monotonic() - start
        ROUTER_REQUESTS_TOTAL.labels(
            role=role_label,
            backend=active_spec.name,
            status=str(resp.status_code),
            fallback=str(fallback_flag).lower(),
        ).inc()
        ROUTER_LATENCY_SECONDS.labels(role=role_label, backend=active_spec.name).observe(elapsed)

        try:
            body_data = resp.json()
        except ValueError:
            return PlainTextResponse(
                content=resp.text,
                status_code=resp.status_code,
                headers=_make_response_headers(active_spec, fallback_flag),
            )

        return JSONResponse(
            content=body_data,
            status_code=resp.status_code,
            headers=_make_response_headers(active_spec, fallback_flag),
        )

    async def _proxy_embed_endpoint(
        request: Request, endpoint_path: str, default_model: str
    ) -> Any:
        start = time.monotonic()
        try:
            payload: dict[str, Any] = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not payload.get("model"):
            payload["model"] = default_model

        url = f"{cfg.embed_url.rstrip('/')}{endpoint_path}"
        try:
            resp = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            ROUTER_REQUESTS_TOTAL.labels(
                role=endpoint_path, backend="embed", status="502", fallback="false"
            ).inc()
            ROUTER_LATENCY_SECONDS.labels(role=endpoint_path, backend="embed").observe(
                time.monotonic() - start
            )
            if isinstance(exc, httpx.ConnectError):
                detail = (
                    f"Embed/rerank service at {cfg.embed_url.rstrip('/')} is not ready yet "
                    f"— check `docker logs thor-embed-rerank` ({exc})"
                )
            else:
                detail = f"Embed/rerank backend failed: {exc}"
            raise HTTPException(status_code=502, detail=detail) from exc

        ROUTER_REQUESTS_TOTAL.labels(
            role=endpoint_path,
            backend="embed",
            status=str(resp.status_code),
            fallback="false",
        ).inc()
        ROUTER_LATENCY_SECONDS.labels(role=endpoint_path, backend="embed").observe(
            time.monotonic() - start
        )
        try:
            return JSONResponse(content=resp.json(), status_code=resp.status_code)
        except ValueError:
            return PlainTextResponse(content=resp.text, status_code=resp.status_code)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Any:
        return await _proxy_embed_endpoint(request, "/v1/embeddings", cfg.embed_model)

    @app.post("/v1/rerank")
    async def rerank(request: Request) -> Any:
        return await _proxy_embed_endpoint(request, "/v1/rerank", cfg.rerank_model)

    return app


def main() -> None:
    """Run the model router server via uvicorn."""
    import uvicorn

    cfg = get_settings()
    uvicorn.run(create_router_app(cfg), host="127.0.0.1", port=cfg.router_port)


if __name__ == "__main__":
    main()
