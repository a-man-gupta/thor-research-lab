#!/usr/bin/env python3
"""Inference latency, tool-calling, and scientific domain benchmark suite for thor-research-lab.

Usage:
  python benchmarks/run_bench.py \\
      --endpoint http://127.0.0.1:8080/v1 \\
      --model lab/principal \\
      --out /home/profziad-thor-128gb-devkit/thor-lab-data/benchmarks/vllm_primary
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_DATA_DIR = Path(
    os.getenv("THOR_DATA_DIR", "/home/profziad-thor-128gb-devkit/thor-lab-data")
)


# -----------------------------------------------------------------------------
# Unified RAM sampler (/proc/meminfo)
# -----------------------------------------------------------------------------


def read_unified_mem_gib() -> dict[str, float]:
    """Read unified memory usage in GiB from /proc/meminfo."""
    values_kb: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            try:
                values_kb[parts[0][:-1]] = int(parts[1])
            except ValueError:
                continue
    total_kb = values_kb.get("MemTotal", 0)
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree", 0))
    used_kb = max(0, total_kb - avail_kb)
    gib = 1024.0 * 1024.0
    return {
        "total_gib": round(total_kb / gib, 3),
        "available_gib": round(avail_kb / gib, 3),
        "used_gib": round(used_kb / gib, 3),
    }


class MemorySampler:
    """Background /proc/meminfo sampler during streaming inference benchmarks."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples_used_gib: list[float] = []
        self.baseline_used_gib: float = 0.0

    def __enter__(self) -> MemorySampler:
        self.baseline_used_gib = read_unified_mem_gib()["used_gib"]
        self.samples_used_gib = [self.baseline_used_gib]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self.samples_used_gib.append(read_unified_mem_gib()["used_gib"])

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def peak_used_gib(self) -> float:
        return max(self.samples_used_gib) if self.samples_used_gib else 0.0

    @property
    def delta_peak_gib(self) -> float:
        return round(max(0.0, self.peak_used_gib - self.baseline_used_gib), 3)


# -----------------------------------------------------------------------------
# Result dataclasses
# -----------------------------------------------------------------------------


@dataclass
class StreamingResult:
    prompt_target_tokens: int
    prompt_chars: int
    max_tokens: int
    ttft_sec: float | None = None
    total_sec: float | None = None
    completion_tokens: int = 0
    decode_tok_per_sec: float | None = None
    ram_baseline_gib: float = 0.0
    ram_peak_gib: float = 0.0
    ram_delta_gib: float = 0.0
    error: str | None = None


@dataclass
class ToolCallCaseResult:
    name: str
    passed: bool
    returned_tool: str | None = None
    valid_json: bool = False
    missing_fields: list[str] = field(default_factory=list)
    latency_sec: float = 0.0
    error: str | None = None


@dataclass
class DomainCaseResult:
    name: str
    passed: bool
    latency_sec: float = 0.0
    details: str = ""
    error: str | None = None


# -----------------------------------------------------------------------------
# 1. Streaming TTFT & decode tok/s across short (1K) and long (16K/32K) prompts
# -----------------------------------------------------------------------------


def _build_synthetic_prompt(target_tokens: int) -> str:
    """Build a deterministic scientific-log prompt of approximately `target_tokens` tokens."""
    unit = (
        "Experiment telemetry frame: state_error=0.0142 rad, torque_rms=4.81 Nm, "
        "ekf_innovation_norm=0.0089, solver_iterations=12, converged=true. "
    )
    # ~24 tokens per unit (~4 chars/token heuristic)
    repeats = max(1, target_tokens // 24)
    body = "".join(f"[{i:05d}] {unit}\n" for i in range(repeats))
    instruction = (
        "\nSummarize the stability trend across the telemetry frames above in 6 concise bullet "
        "points, citing the steady torque RMS and convergence behavior."
    )
    return body + instruction


def run_streaming_benchmark(
    client: httpx.Client,
    endpoint: str,
    model: str,
    prompt_lengths: list[int],
    max_tokens: int,
    api_key: str,
) -> list[StreamingResult]:
    results: list[StreamingResult] = []
    url = f"{endpoint.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    for target_tokens in prompt_lengths:
        prompt = _build_synthetic_prompt(target_tokens)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        res = StreamingResult(
            prompt_target_tokens=target_tokens,
            prompt_chars=len(prompt),
            max_tokens=max_tokens,
        )

        with MemorySampler() as sampler:
            t_start = time.perf_counter()
            t_first_token: float | None = None
            chunk_tokens = 0
            usage_completion_tokens: int | None = None

            try:
                with client.stream(
                    "POST", url, json=payload, headers=headers, timeout=300.0
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        data_str = raw_line[len("data:") :].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = event.get("usage")
                        if isinstance(usage, dict) and isinstance(
                            usage.get("completion_tokens"), int
                        ):
                            usage_completion_tokens = usage["completion_tokens"]

                        choices = event.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            text = delta.get("content") or delta.get("reasoning_content") or ""
                            if text:
                                if t_first_token is None:
                                    t_first_token = time.perf_counter()
                                chunk_tokens += 1

                t_end = time.perf_counter()
                res.total_sec = round(t_end - t_start, 4)
                res.completion_tokens = (
                    usage_completion_tokens if usage_completion_tokens is not None else chunk_tokens
                )
                if t_first_token is not None:
                    res.ttft_sec = round(t_first_token - t_start, 4)
                    decode_time = max(1e-6, t_end - t_first_token)
                    # Exclude the first token when computing steady decode rate if > 1 token
                    decode_tokens = (
                        max(1, res.completion_tokens - 1)
                        if res.completion_tokens > 1
                        else res.completion_tokens
                    )
                    res.decode_tok_per_sec = round(decode_tokens / decode_time, 2)
            except Exception as exc:
                res.error = f"{type(exc).__name__}: {exc}"

        res.ram_baseline_gib = sampler.baseline_used_gib
        res.ram_peak_gib = sampler.peak_used_gib
        res.ram_delta_gib = sampler.delta_peak_gib
        results.append(res)

    return results


# -----------------------------------------------------------------------------
# 2. Structured JSON Tool-Calling Reliability Benchmark (5 schemas)
# -----------------------------------------------------------------------------


TOOL_CALL_CASES: list[dict[str, Any]] = [
    {
        "name": "search_literature",
        "prompt": (
            "Search the literature database for 5 recent papers on NVFP4 quantization "
            "on Blackwell GPUs published from 2024 onward."
        ),
        "expected_tool": "search_literature",
        "required_fields": ["query", "top_k", "year_from"],
        "tool": {
            "type": "function",
            "function": {
                "name": "search_literature",
                "description": "Search the indexed scientific literature corpus.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                        "year_from": {"type": "integer"},
                    },
                    "required": ["query", "top_k", "year_from"],
                },
            },
        },
    },
    {
        "name": "run_sandbox_experiment",
        "prompt": (
            "Run a Python MuJoCo simulation experiment named 'cartpole_lqr' using "
            "script 'sim/cartpole.py' with a 120 second timeout and GPU enabled."
        ),
        "expected_tool": "run_sandbox_experiment",
        "required_fields": ["experiment_name", "script_path", "timeout_sec", "use_gpu"],
        "tool": {
            "type": "function",
            "function": {
                "name": "run_sandbox_experiment",
                "description": "Execute a scientific experiment inside the isolated CUDA sandbox.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "experiment_name": {"type": "string"},
                        "script_path": {"type": "string"},
                        "timeout_sec": {"type": "integer"},
                        "use_gpu": {"type": "boolean"},
                    },
                    "required": ["experiment_name", "script_path", "timeout_sec", "use_gpu"],
                },
            },
        },
    },
    {
        "name": "query_knowledge_graph",
        "prompt": (
            "Query the Neo4j scientific graph for entity 'Model Predictive Control' "
            "with hop depth 2 and relationship type 'CITES'."
        ),
        "expected_tool": "query_knowledge_graph",
        "required_fields": ["entity", "max_hops", "relation_type"],
        "tool": {
            "type": "function",
            "function": {
                "name": "query_knowledge_graph",
                "description": "Traverse entities and claims in the Neo4j knowledge graph.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string"},
                        "max_hops": {"type": "integer"},
                        "relation_type": {"type": "string"},
                    },
                    "required": ["entity", "max_hops", "relation_type"],
                },
            },
        },
    },
    {
        "name": "create_hypothesis_record",
        "prompt": (
            "Record a new hypothesis titled 'FP8 KV cache preserves LQR synthesis accuracy' "
            "with confidence 0.85 and tags ['quantization', 'control']."
        ),
        "expected_tool": "create_hypothesis_record",
        "required_fields": ["title", "confidence", "tags"],
        "tool": {
            "type": "function",
            "function": {
                "name": "create_hypothesis_record",
                "description": "Persist a structured scientific hypothesis in PostgreSQL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "confidence": {"type": "number"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["title", "confidence", "tags"],
                },
            },
        },
    },
    {
        "name": "compute_control_gains",
        "prompt": (
            "Compute discrete-time LQR gains with state weight Q_diag [10.0, 1.0], "
            "control weight R 0.5, and sampling period dt 0.01."
        ),
        "expected_tool": "compute_control_gains",
        "required_fields": ["q_diag", "r_weight", "dt"],
        "tool": {
            "type": "function",
            "function": {
                "name": "compute_control_gains",
                "description": "Synthesize discrete-time LQR feedback gains.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "q_diag": {"type": "array", "items": {"type": "number"}},
                        "r_weight": {"type": "number"},
                        "dt": {"type": "number"},
                    },
                    "required": ["q_diag", "r_weight", "dt"],
                },
            },
        },
    },
]


def run_tool_calling_benchmark(
    client: httpx.Client,
    endpoint: str,
    model: str,
    api_key: str,
) -> list[ToolCallCaseResult]:
    results: list[ToolCallCaseResult] = []
    url = f"{endpoint.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    for case in TOOL_CALL_CASES:
        t0 = time.perf_counter()
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise scientific tool-calling agent. Invoke the "
                        "provided tool with valid JSON arguments matching its schema."
                    ),
                },
                {"role": "user", "content": case["prompt"]},
            ],
            "tools": [case["tool"]],
            "tool_choice": {"type": "function", "function": {"name": case["expected_tool"]}},
            "temperature": 0.0,
            "max_tokens": 512,
        }
        try:
            resp = client.post(url, json=payload, headers=headers, timeout=120.0)
            resp.raise_for_status()
            data = resp.json()
            elapsed = round(time.perf_counter() - t0, 4)

            msg = data["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                results.append(
                    ToolCallCaseResult(
                        name=case["name"],
                        passed=False,
                        latency_sec=elapsed,
                        error="No tool_calls returned in assistant message",
                    )
                )
                continue

            fn = tool_calls[0].get("function") or {}
            returned_name = fn.get("name")
            raw_args = fn.get("arguments", "")
            parsed_args: dict[str, Any] = {}
            valid_json = False
            if isinstance(raw_args, dict):
                parsed_args = raw_args
                valid_json = True
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                        valid_json = True
                except json.JSONDecodeError:
                    valid_json = False

            missing = [f for f in case["required_fields"] if f not in parsed_args]
            passed = (returned_name == case["expected_tool"]) and valid_json and (not missing)
            results.append(
                ToolCallCaseResult(
                    name=case["name"],
                    passed=passed,
                    returned_tool=returned_name,
                    valid_json=valid_json,
                    missing_fields=missing,
                    latency_sec=elapsed,
                )
            )
        except Exception as exc:
            results.append(
                ToolCallCaseResult(
                    name=case["name"],
                    passed=False,
                    latency_sec=round(time.perf_counter() - t0, 4),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return results


# -----------------------------------------------------------------------------
# 3. Domain Mini-Suite: (a) SymPy math, (b) Python bugfix, (c) Robotics LQR DARE
# -----------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or markdown-fenced text."""
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    for block in fenced:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*([\s\S]*?)```", text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _safe_eval_math_expr(expr_str: str, x_val: float) -> float:
    """Evaluate a restricted scalar math expression in x without using eval()."""
    import ast
    import operator

    bin_ops: dict[type[ast.operator], Any] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    unary_ops: dict[type[ast.unaryop], Any] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }
    tree = ast.parse(expr_str.replace("^", "**"), mode="eval")

    def _visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "x":
                return float(x_val)
            if node.id in {"e", "E"}:
                return math.e
            raise ValueError(f"Disallowed symbol: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in bin_ops:
            return float(bin_ops[type(node.op)](_visit(node.left), _visit(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
            return float(unary_ops[type(node.op)](_visit(node.operand)))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "exp"
            and len(node.args) == 1
            and not node.keywords
        ):
            return math.exp(_visit(node.args[0]))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _visit(tree)


def verify_sympy_derivation(expr_str: str) -> tuple[bool, str]:
    """Verify exact closed-form integral of x^2 * exp(2*x) dx = exp(2*x)*(2*x^2 - 2*x + 1)/4."""
    try:
        import sympy as sp
    except ImportError:
        # Fallback numeric check at multiple sample points if sympy is absent
        try:
            diffs = []
            for xv in (0.0, 0.5, 1.0, 1.5):
                expected = math.exp(2 * xv) * (2 * xv * xv - 2 * xv + 1) / 4.0
                diffs.append(_safe_eval_math_expr(expr_str, xv) - expected)
            # Antiderivatives may differ by a constant C
            spread = max(diffs) - min(diffs)
            ok = spread < 1e-6
            return ok, f"numeric fallback spread={spread:.2e} (sympy not installed)"
        except Exception as exc:
            return False, f"numeric fallback failed: {exc}"

    try:
        x = sp.Symbol("x", real=True)
        parsed = sp.sympify(expr_str.replace("^", "**"), locals={"x": x, "exp": sp.exp, "E": sp.E})
        derivative = sp.simplify(sp.diff(parsed, x) - (x**2 * sp.exp(2 * x)))
        ok = derivative == 0
        return ok, f"d/dx(answer) - x^2*exp(2*x) = {derivative}"
    except Exception as exc:
        return False, f"sympy parse/verify error: {exc}"


def verify_python_bugfix(code: str) -> tuple[bool, str]:
    """Execute returned merge_intervals(intervals) against edge cases in a subprocess."""
    test_harness = f"""
{code}

assert merge_intervals([]) == [], "empty failed"
assert merge_intervals([(5, 7)]) == [(5, 7)], "single failed"
assert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)], "touching failed"
assert merge_intervals([(6, 8), (1, 9), (2, 4), (4, 7)]) == [(1, 9)], "nested failed"
assert merge_intervals([(1, 3), (8, 10), (2, 6), (15, 18)]) == [
    (1, 6),
    (8, 10),
    (15, 18),
], "standard failed"
print("ALL_TESTS_PASSED")
"""
    with tempfile.TemporaryDirectory(prefix="thor_bench_py_") as tmpdir:
        script_path = Path(tmpdir) / "test_bugfix.py"
        script_path.write_text(test_harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
            detail = proc.stdout.strip() if ok else (proc.stderr.strip() or proc.stdout.strip())
            return ok, detail[:400]
        except subprocess.TimeoutExpired:
            return False, "subprocess timed out after 15s"


def verify_lqr_dare(payload: dict[str, Any]) -> tuple[bool, str]:
    """Verify exact DARE solution for x_{k+1} = x_k + u_k, Q=4, R=3 -> P=6, K=2/3, eig=1/3."""
    try:
        p_val = float(payload["P"])
        k_val = float(payload["K"])
        eig_val = float(payload["closed_loop_eigenvalue"])
        stable = bool(payload["is_stable"])
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Missing or non-numeric fields in JSON: {exc}"

    p_ok = math.isclose(p_val, 6.0, rel_tol=1e-3, abs_tol=1e-3)
    k_ok = math.isclose(k_val, 2.0 / 3.0, rel_tol=1e-3, abs_tol=1e-3)
    eig_ok = math.isclose(eig_val, 1.0 / 3.0, rel_tol=1e-3, abs_tol=1e-3)
    ok = p_ok and k_ok and eig_ok and stable
    return (
        ok,
        f"P={p_val} (exp 6.0), K={k_val:.6f} (exp 0.666667), "
        f"eig={eig_val:.6f} (exp 0.333333), stable={stable}",
    )


def _chat_once(
    client: httpx.Client,
    endpoint: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
) -> tuple[str, float]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    resp = client.post(url, json=payload, headers=headers, timeout=180.0)
    resp.raise_for_status()
    elapsed = round(time.perf_counter() - t0, 4)
    content = resp.json()["choices"][0]["message"].get("content") or ""
    return content, elapsed


def run_domain_suite(
    client: httpx.Client,
    endpoint: str,
    model: str,
    api_key: str,
) -> list[DomainCaseResult]:
    results: list[DomainCaseResult] = []

    # (a) Symbolic math derivation verified with SymPy
    try:
        content, elapsed = _chat_once(
            client,
            endpoint,
            model,
            api_key,
            system_prompt="You are a symbolic mathematics assistant. Return strictly JSON.",
            user_prompt=(
                "Compute the exact indefinite integral of f(x) = x**2 * exp(2*x) with respect to x "
                "(omit the constant of integration). Return ONLY a JSON object of the form "
                '{"antiderivative": "<valid Python/SymPy expression using x and exp(...)>"}.'
            ),
        )
        obj = _extract_json_object(content)
        if obj and isinstance(obj.get("antiderivative"), str):
            ok, details = verify_sympy_derivation(obj["antiderivative"])
            results.append(
                DomainCaseResult(
                    name="sympy_symbolic_integral", passed=ok, latency_sec=elapsed, details=details
                )
            )
        else:
            results.append(
                DomainCaseResult(
                    name="sympy_symbolic_integral",
                    passed=False,
                    latency_sec=elapsed,
                    error=f"Could not parse antiderivative JSON from response: {content[:200]}",
                )
            )
    except Exception as exc:
        results.append(
            DomainCaseResult(
                name="sympy_symbolic_integral", passed=False, error=f"{type(exc).__name__}: {exc}"
            )
        )

    # (b) Algorithmic Python bugfix executed in subprocess
    buggy_code = """
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # BUGGY: forgets to sort and mishandles nested/touching intervals
    merged = []
    for start, end in intervals:
        if not merged or merged[-1][1] < start:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], end)
    return merged
"""
    try:
        content, elapsed = _chat_once(
            client,
            endpoint,
            model,
            api_key,
            system_prompt=(
                "You are an expert Python engineer. Return only a single ```python``` "
                "code block with the fixed function."
            ),
            user_prompt=(
                "Fix all bugs in the following Python function so it merges overlapping or "
                "touching closed intervals and returns a sorted list of tuples:\n"
                f"```python\n{buggy_code.strip()}\n```"
            ),
        )
        fixed_code = _extract_python_code(content)
        ok, details = verify_python_bugfix(fixed_code)
        results.append(
            DomainCaseResult(
                name="python_algorithm_bugfix", passed=ok, latency_sec=elapsed, details=details
            )
        )
    except Exception as exc:
        results.append(
            DomainCaseResult(
                name="python_algorithm_bugfix", passed=False, error=f"{type(exc).__name__}: {exc}"
            )
        )

    # (c) Robotics control: discrete-time LQR Riccati & closed-loop eigenvalue stability
    try:
        content, elapsed = _chat_once(
            client,
            endpoint,
            model,
            api_key,
            system_prompt="You are a robotics control theorist. Return strictly valid JSON.",
            user_prompt=(
                "Consider the scalar discrete-time LTI system x_{k+1} = A*x_k + B*u_k with "
                "A = 1, B = 1, and infinite-horizon LQR cost sum_{k=0}^inf (Q*x_k^2 + R*u_k^2) "
                "with Q = 4, R = 3.\n"
                "Solve the discrete-time algebraic Riccati equation (DARE) for the unique "
                "positive solution P, the optimal state-feedback gain K (where u_k = -K*x_k), "
                "the closed-loop eigenvalue (A - B*K), and whether the closed-loop system is "
                "Schur-stable.\n"
                'Return ONLY JSON: {"P": <float>, "K": <float>, '
                '"closed_loop_eigenvalue": <float>, "is_stable": <bool>}.'
            ),
        )
        obj = _extract_json_object(content)
        if obj:
            ok, details = verify_lqr_dare(obj)
            results.append(
                DomainCaseResult(
                    name="robotics_lqr_dare_stability",
                    passed=ok,
                    latency_sec=elapsed,
                    details=details,
                )
            )
        else:
            results.append(
                DomainCaseResult(
                    name="robotics_lqr_dare_stability",
                    passed=False,
                    latency_sec=elapsed,
                    error=f"Could not parse JSON from response: {content[:200]}",
                )
            )
    except Exception as exc:
        results.append(
            DomainCaseResult(
                name="robotics_lqr_dare_stability",
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        )

    return results


# -----------------------------------------------------------------------------
# Report rendering (JSON + Markdown, with optional baseline comparison)
# -----------------------------------------------------------------------------


def render_markdown_report(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    lines: list[str] = [
        f"# Thor Research Lab Benchmark Report — `{report['model']}`",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Endpoint:** `{report['endpoint']}`",
        f"- **Host Unified Memory Total:** {report['host_memory_total_gib']:.2f} GiB",
        "",
        "## 1. Streaming Latency & Throughput",
        "",
        "| Target Prompt Tokens | TTFT (s) | Decode (tok/s) | Completion Tokens | "
        "Total (s) | Peak Unified RAM (GiB) | Δ RAM (GiB) | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["streaming"]:
        ttft = f"{item['ttft_sec']:.3f}" if item["ttft_sec"] is not None else "N/A"
        tps = (
            f"{item['decode_tok_per_sec']:.2f}" if item["decode_tok_per_sec"] is not None else "N/A"
        )
        tot = f"{item['total_sec']:.3f}" if item["total_sec"] is not None else "N/A"
        status = "OK" if not item["error"] else f"ERR: {item['error'][:60]}"
        lines.append(
            f"| {item['prompt_target_tokens']} | {ttft} | {tps} | {item['completion_tokens']} | "
            f"{tot} | {item['ram_peak_gib']:.2f} | +{item['ram_delta_gib']:.2f} | {status} |"
        )

    tc_passed = sum(1 for c in report["tool_calling"] if c["passed"])
    tc_total = len(report["tool_calling"])
    lines.extend(
        [
            "",
            f"## 2. Structured JSON Tool-Calling Reliability ({tc_passed}/{tc_total})",
            "",
            "| Case | Passed | Returned Tool | Valid JSON | Missing Fields | Latency (s) | Notes |",
            "|---|---|---|---|---|---:|---|",
        ]
    )
    for c in report["tool_calling"]:
        missing = ", ".join(c["missing_fields"]) if c["missing_fields"] else "-"
        notes = c["error"] or "-"
        lines.append(
            f"| `{c['name']}` | {'PASS' if c['passed'] else 'FAIL'} | "
            f"`{c['returned_tool'] or '-'}` | {'yes' if c['valid_json'] else 'no'} | "
            f"{missing} | {c['latency_sec']:.3f} | {notes[:60]} |"
        )

    dom_passed = sum(1 for d in report["domain_suite"] if d["passed"])
    dom_total = len(report["domain_suite"])
    lines.extend(
        [
            "",
            f"## 3. Scientific & Engineering Domain Mini-Suite ({dom_passed}/{dom_total})",
            "",
            "| Benchmark | Passed | Latency (s) | Verification Details |",
            "|---|---|---:|---|",
        ]
    )
    for d in report["domain_suite"]:
        detail = d["details"] if d["details"] else (d["error"] or "-")
        lines.append(
            f"| `{d['name']}` | {'PASS' if d['passed'] else 'FAIL'} | "
            f"{d['latency_sec']:.3f} | {detail} |"
        )

    if baseline:
        lines.extend(
            [
                "",
                f"## 4. Comparison vs Baseline (`{baseline.get('model', 'baseline')}`)",
                "",
                "| Target Prompt Tokens | Current Decode (tok/s) | "
                "Baseline Decode (tok/s) | Speedup |",
                "|---:|---:|---:|---:|",
            ]
        )
        base_map = {s["prompt_target_tokens"]: s for s in baseline.get("streaming", [])}
        for cur in report["streaming"]:
            tok = cur["prompt_target_tokens"]
            b = base_map.get(tok, {})
            cur_tps = cur.get("decode_tok_per_sec")
            base_tps = b.get("decode_tok_per_sec")
            if cur_tps and base_tps and base_tps > 0:
                speedup = f"{cur_tps / base_tps:.2f}x"
            else:
                speedup = "N/A"
            lines.append(
                f"| {tok} | {cur_tps if cur_tps is not None else 'N/A'} | "
                f"{base_tps if base_tps is not None else 'N/A'} | {speedup} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_dry_run_self_check() -> int:
    """Verify local verifiers and /proc/meminfo sampling without a live model endpoint."""
    mem = read_unified_mem_gib()
    ok_sym, msg_sym = verify_sympy_derivation("exp(2*x)*(2*x**2 - 2*x + 1)/4")
    ok_py, msg_py = verify_python_bugfix(
        "def merge_intervals(intervals):\n"
        "    if not intervals: return []\n"
        "    s = sorted(intervals)\n"
        "    out = [s[0]]\n"
        "    for a, b in s[1:]:\n"
        "        if a <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))\n"
        "        else: out.append((a, b))\n"
        "    return out\n"
    )
    ok_lqr, msg_lqr = verify_lqr_dare(
        {"P": 6.0, "K": 2.0 / 3.0, "closed_loop_eigenvalue": 1.0 / 3.0, "is_stable": True}
    )
    print(f"[dry-run] meminfo={mem}")
    print(f"[dry-run] sympy_verifier={ok_sym} ({msg_sym})")
    print(f"[dry-run] python_bugfix_verifier={ok_py} ({msg_py})")
    print(f"[dry-run] robotics_lqr_verifier={ok_lqr} ({msg_lqr})")
    return 0 if (ok_sym and ok_py and ok_lqr) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="thor-research-lab inference & domain benchmark suite"
    )
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL"
    )
    parser.add_argument("--model", default="lab/principal", help="Model name or router alias")
    parser.add_argument(
        "--api-key", default=os.getenv("OPENAI_API_KEY", "thor-local-router"), help="Bearer API key"
    )
    parser.add_argument(
        "--prompt-lengths",
        default="1000,16000,32000",
        help="Comma-separated synthetic prompt lengths in tokens (default: 1000,16000,32000)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256, help="Max completion tokens for streaming benchmark"
    )
    parser.add_argument(
        "--out",
        default="",
        help=(
            "Output path prefix (writes <out>.json and <out>.md). "
            "Defaults to $THOR_DATA_DIR/benchmarks/bench_<ts>."
        ),
    )
    parser.add_argument(
        "--compare", default="", help="Optional baseline benchmark JSON file to compare against"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run local verifier self-checks without contacting endpoint",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run_self_check()

    prompt_lengths = [int(x.strip()) for x in args.prompt_lengths.split(",") if x.strip()]
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.out:
        out_prefix = Path(args.out)
        if out_prefix.suffix in {".json", ".md"}:
            out_prefix = out_prefix.with_suffix("")
    else:
        out_prefix = DEFAULT_DATA_DIR / "benchmarks" / f"bench_{ts}"

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    host_mem = read_unified_mem_gib()

    with httpx.Client() as client:
        streaming = run_streaming_benchmark(
            client, args.endpoint, args.model, prompt_lengths, args.max_tokens, args.api_key
        )
        tool_calling = run_tool_calling_benchmark(client, args.endpoint, args.model, args.api_key)
        domain_suite = run_domain_suite(client, args.endpoint, args.model, args.api_key)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "endpoint": args.endpoint,
        "model": args.model,
        "host_memory_total_gib": host_mem["total_gib"],
        "streaming": [asdict(s) for s in streaming],
        "tool_calling": [asdict(t) for t in tool_calling],
        "domain_suite": [asdict(d) for d in domain_suite],
    }

    baseline: dict[str, Any] | None = None
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))

    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report, baseline), encoding="utf-8")

    print(f"Wrote JSON report:     {json_path}")
    print(f"Wrote Markdown report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
