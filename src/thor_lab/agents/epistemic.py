"""Epistemic Claim Ledger, strict claim promotion rules, and report rendering."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EpistemicStatus(StrEnum):
    """Strict epistemic classification for every research claim."""

    ESTABLISHED_FACT = "established_fact"
    PUBLISHED_FINDING = "published_finding"
    MATHEMATICAL_DEDUCTION = "mathematical_deduction"
    COMPUTATIONAL_RESULT = "computational_result"
    HYPOTHESIS = "hypothesis"
    SPECULATION = "speculation"


PROVENANCE_REQUIRED_STATUSES: frozenset[EpistemicStatus] = frozenset(
    {
        EpistemicStatus.PUBLISHED_FINDING,
        EpistemicStatus.MATHEMATICAL_DEDUCTION,
        EpistemicStatus.COMPUTATIONAL_RESULT,
    }
)

VERIFICATION_REQUIRED_STATUSES: frozenset[EpistemicStatus] = frozenset(
    {
        EpistemicStatus.MATHEMATICAL_DEDUCTION,
        EpistemicStatus.COMPUTATIONAL_RESULT,
    }
)


class ClaimRecord(BaseModel):
    """Structured claim tracked in the epistemic ledger."""

    statement: str = Field(..., min_length=1, description="Falsifiable scientific claim statement")
    status: EpistemicStatus = Field(
        default=EpistemicStatus.HYPOTHESIS,
        description="Epistemic status assigned to the claim",
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence score in [0, 1]",
    )
    provenance: list[str] = Field(
        default_factory=list,
        description="Citations, SymPy proof hashes, or experiment run_ids supporting the claim",
    )
    verified: bool = Field(
        default=False,
        description="Whether independent verification passed for this claim",
    )
    critique_notes: str = Field(
        default="",
        description="Adversarial critique notes or automatic downgrade explanations",
    )


def _append_note(existing: str, addition: str) -> str:
    existing_clean = existing.strip()
    if not existing_clean:
        return addition
    if addition in existing_clean:
        return existing_clean
    return f"{existing_clean} | {addition}"


def validate_claim_promotion(claim: ClaimRecord) -> ClaimRecord:
    """Enforce strict epistemic hygiene on a claim before persistence or publication.

    Rules:
    - A claim CANNOT hold ``PUBLISHED_FINDING``, ``MATHEMATICAL_DEDUCTION``, or
      ``COMPUTATIONAL_RESULT`` without non-empty ``provenance`` (citations, proof
      hashes, or experiment ``run_id``s). Missing provenance forces an automatic
      downgrade to ``HYPOTHESIS`` with ``verified=False``.
    - A claim holding ``MATHEMATICAL_DEDUCTION`` or ``COMPUTATIONAL_RESULT`` with
      ``verified=False`` is automatically downgraded to ``HYPOTHESIS`` with an
      explanatory note in ``critique_notes``.
    """
    cleaned_provenance = [item.strip() for item in claim.provenance if item and item.strip()]
    status = claim.status
    verified = claim.verified
    confidence = claim.confidence
    notes = claim.critique_notes

    if status in PROVENANCE_REQUIRED_STATUSES and not cleaned_provenance:
        original = status.value
        status = EpistemicStatus.HYPOTHESIS
        verified = False
        confidence = min(confidence, 0.55)
        notes = _append_note(
            notes,
            f"Auto-downgraded from {original} to hypothesis: missing required provenance.",
        )
    elif status in VERIFICATION_REQUIRED_STATUSES and not verified:
        original = status.value
        status = EpistemicStatus.HYPOTHESIS
        confidence = min(confidence, 0.65)
        notes = _append_note(
            notes,
            f"Auto-downgraded from {original} to hypothesis: independent verification not passed.",
        )

    return claim.model_copy(
        update={
            "status": status,
            "confidence": round(max(0.0, min(1.0, confidence)), 4),
            "provenance": cleaned_provenance,
            "verified": verified,
            "critique_notes": notes,
        }
    )


def _format_metrics(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return "none"
    parts: list[str] = []
    for key, val in sorted(metrics.items()):
        if isinstance(val, float):
            parts.append(f"`{key}={val:.6g}`")
        else:
            parts.append(f"`{key}={val}`")
    return ", ".join(parts)


def render_epistemic_report(
    mission: dict[str, Any],
    claims: list[ClaimRecord],
    experiments: list[dict[str, Any]],
    literature: list[dict[str, Any]],
    critiques: list[str],
) -> str:
    """Generate a publication-style Markdown research report with epistemic separation."""
    validated_claims = [validate_claim_promotion(c) for c in claims]

    verified_statuses = {
        EpistemicStatus.ESTABLISHED_FACT,
        EpistemicStatus.PUBLISHED_FINDING,
        EpistemicStatus.MATHEMATICAL_DEDUCTION,
        EpistemicStatus.COMPUTATIONAL_RESULT,
    }
    verified_findings = [c for c in validated_claims if c.status in verified_statuses]
    open_hypotheses = [c for c in validated_claims if c.status not in verified_statuses]

    succeeded_experiments = [e for e in experiments if e.get("success", False)]
    failed_experiments = [e for e in experiments if not e.get("success", False)]

    title = mission.get("title") or "Autonomous Research Mission"
    mission_id = mission.get("id") or mission.get("mission_id") or "unknown"
    domain = mission.get("domain") or "ml_cs_math"
    objective = mission.get("objective") or ""
    status = mission.get("status") or "completed"
    iteration = mission.get("current_iteration", mission.get("iteration", 0))
    max_iterations = mission.get("max_iterations", iteration)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        f"# {title}",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Mission ID | `{mission_id}` |",
        f"| Domain | `{domain}` |",
        f"| Status | `{status}` |",
        f"| Iterations | `{iteration} / {max_iterations}` |",
        f"| Generated | `{generated_at}` |",
        "",
        "## Objective",
        "",
        objective or "_No objective provided._",
        "",
        "## Verified Findings & Deductions",
        "",
    ]

    if verified_findings:
        for idx, claim in enumerate(verified_findings, start=1):
            prov = ", ".join(f"`{p}`" for p in claim.provenance) if claim.provenance else "_none_"
            lines.append(
                f"{idx}. **[{claim.status.value.upper()}]** (confidence: `{claim.confidence:.2f}`, "
                f"verified: `{claim.verified}`): {claim.statement}"
            )
            lines.append(f"   - **Provenance**: {prov}")
            if claim.critique_notes:
                lines.append(f"   - **Notes**: {claim.critique_notes}")
    else:
        lines.append(
            "_No claims reached verified computational, mathematical, or published status._"
        )

    lines.extend(["", "## Hypotheses, Speculations & Downgraded Claims", ""])
    if open_hypotheses:
        for idx, claim in enumerate(open_hypotheses, start=1):
            prov = ", ".join(f"`{p}`" for p in claim.provenance) if claim.provenance else "_none_"
            lines.append(
                f"{idx}. **[{claim.status.value.upper()}]** "
                f"(confidence: `{claim.confidence:.2f}`): {claim.statement}"
            )
            lines.append(f"   - **Provenance**: {prov}")
            if claim.critique_notes:
                lines.append(f"   - **Critique / Hygiene Note**: {claim.critique_notes}")
    else:
        lines.append("_No remaining unverified hypotheses._")

    lines.extend(["", "## Successful Computational Experiments", ""])
    if succeeded_experiments:
        for exp in succeeded_experiments:
            run_id = exp.get("run_id") or exp.get("id") or "unknown"
            exp_title = exp.get("title") or f"Iteration {exp.get('iteration', '?')} run"
            duration = exp.get("duration_sec")
            dur_str = f"{duration:.2f}s" if isinstance(duration, (int, float)) else "n/a"
            sha = (exp.get("code_sha256") or "")[:12] or "n/a"
            commit = (exp.get("git_commit") or "")[:12] or "n/a"
            metrics_str = _format_metrics(exp.get("metrics") or exp.get("metrics_json"))
            lines.append(f"### `{run_id}` — {exp_title}")
            lines.append(
                f"- **Iteration**: `{exp.get('iteration', '?')}` | "
                f"**Mode**: `{exp.get('execution_mode', 'unknown')}` | "
                f"**Duration**: `{dur_str}` | **Code SHA**: `{sha}` | **Git Commit**: `{commit}`"
            )
            lines.append(f"- **Metrics**: {metrics_str}")
            plot_paths = exp.get("plot_paths") or exp.get("plot_paths_json") or []
            if plot_paths:
                plot_list = ", ".join(f"`{p}`" for p in plot_paths)
                lines.append(f"- **Plots**: {plot_list}")
            lines.append("")
    else:
        lines.append("_No successful experiments recorded._")
        lines.append("")

    lines.extend(["## Failed Experiments & Negative Results", ""])
    if failed_experiments:
        for exp in failed_experiments:
            run_id = exp.get("run_id") or exp.get("id") or "unknown"
            exp_title = exp.get("title") or f"Iteration {exp.get('iteration', '?')} run"
            exit_code = exp.get("exit_code", "?")
            stderr_preview = (
                (exp.get("stderr") or exp.get("stderr_tail") or exp.get("error") or "")
                .strip()
                .splitlines()
            )
            tail = stderr_preview[-1][:240] if stderr_preview else "No stderr captured."
            lines.append(f"- **`{run_id}` ({exp_title}, exit={exit_code})**: {tail}")
    else:
        lines.append("_No failed experiments recorded._")

    lines.extend(["", "## Adversarial Critiques & Unresolved Questions", ""])
    cleaned_critiques = [c.strip() for c in critiques if c and c.strip()]
    if cleaned_critiques:
        for idx, critique in enumerate(cleaned_critiques, start=1):
            lines.append(f"{idx}. {critique}")
    else:
        lines.append("_No unresolved adversarial critiques recorded._")

    lines.extend(["", "## Literature & Citations", ""])
    if literature:
        seen: set[str] = set()
        for item in literature:
            ref_title = str(item.get("title") or item.get("source") or "Untitled source").strip()
            ref_id = str(
                item.get("citation_key")
                or item.get("arxiv_id")
                or item.get("doi")
                or item.get("url")
                or item.get("doc_id")
                or ref_title
            ).strip()
            if ref_id in seen:
                continue
            seen.add(ref_id)
            authors = item.get("authors")
            author_str = (
                ", ".join(authors[:4])
                if isinstance(authors, list) and authors
                else (str(authors) if authors else "")
            )
            year = item.get("year") or ""
            url = item.get("url") or ""
            entry = f"- **{ref_title}**"
            if author_str:
                entry += f" — {author_str}"
            if year:
                entry += f" ({year})"
            if url:
                entry += f" — {url}"
            elif ref_id != ref_title:
                entry += f" [`{ref_id}`]"
            lines.append(entry)
    else:
        lines.append("_No external literature citations retrieved for this mission._")

    lines.append("")
    return "\n".join(lines)
