#!/usr/bin/env python3
"""
Helpers to evaluate QA gates and write markdown reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def evaluate_er_gates(final_results: Dict[str, Any], qa_cfg: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Evaluate Stage 3 QA gates using available metrics from final_results.
    Returns (passed, markdown_report).
    """
    stage_cfg = qa_cfg.get("stage3", {})

    # Derived metrics from final_results
    stats = final_results.get("statistics", {})
    total_original = sum(v.get("original_unique_count", 0) for v in stats.values())
    total_canonical = sum(v.get("canonical_count", 0) for v in stats.values())
    reduction_pct = (1 - total_canonical / total_original) * 100 if total_original else 0.0

    # Some metrics (confidence/unresolved) are not produced by the current resolver
    # Mark them N/A and treat as warnings only.
    unresolved_pct = None
    low_conf_pct = None

    lines = []
    lines.append("# QA Report — Stage 3: Entity Resolution\n")
    lines.append("## Metrics\n")
    lines.append(f"- Total unique before: {total_original:,}")
    lines.append(f"- Total canonical after: {total_canonical:,}")
    lines.append(f"- Overall reduction: {_pct(reduction_pct)}\n")

    lines.append("## Thresholds\n")
    lines.append(f"- low_confidence_max_pct: {stage_cfg.get('low_confidence_max_pct', 'N/A')}")
    lines.append(f"- unresolved_max_pct: {stage_cfg.get('unresolved_max_pct', 'N/A')}")
    lines.append(f"- confidence_thresholds: {stage_cfg.get('confidence_thresholds', 'N/A')}\n")

    status = "PASS"
    warnings = []

    if unresolved_pct is None:
        warnings.append("Unresolved share: N/A (not produced by current resolver)")
    if low_conf_pct is None:
        warnings.append("Low-confidence share: N/A (not produced by current resolver)")

    if warnings:
        status = "WARN"

    lines.append("## Status\n")
    lines.append(f"- Gate result: {status}")
    if warnings:
        lines.append("- Notes:")
        for w in warnings:
            lines.append(f"  - {w}")

    md = "\n".join(lines) + "\n"
    return (status == "PASS", md)


def write_md_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


