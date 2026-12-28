"""Human-readable Markdown reporting and directory auto-discovery for `sim_evaluator`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .adapters.nsys import NsysParseMode, prepare_exec_result_from_files
from .types import (
    AIInfraExecResult,
    EvaluationOutcome,
    EvaluationReport,
    EvaluatorSpec,
    MultiRun,
)

DEFAULT_METRIC_IDS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
)

_RUN_INDEX_PATTERNS = (
    re.compile(r"^(?P<prefix>gt|ground_truth|real|ref)[_-]?(?P<idx>\d+)", re.IGNORECASE),
    re.compile(r"^(?P<prefix>sim|simulated|zero_gpu|zerogpu)[_-]?(?P<idx>\d+)", re.IGNORECASE),
)


def _discover_group_files(
    root: Path,
    *,
    is_sim: bool,
) -> tuple[dict[int, Path], dict[int, Path]]:
    """Auto-discover callwatch and nsys files indexed by run integer."""
    prefixes = (
        ("sim", "simulated", "zero_gpu", "zerogpu")
        if is_sim
        else ("gt", "ground_truth", "real", "ref")
    )
    cw_files: dict[int, Path] = {}
    nsys_files: dict[int, Path] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        lower = name.lower()

        matched_idx: int | None = None
        for pat in _RUN_INDEX_PATTERNS:
            m = pat.match(name)
            if m and m.group("prefix").lower() in prefixes:
                matched_idx = int(m.group("idx"))
                break
        if matched_idx is None:
            continue

        if lower.endswith(("_cw.json", "_callwatch.json", ".callwatch.json")):
            cw_files.setdefault(matched_idx, path)
        elif lower.endswith(
            (".nsys-rep", ".sqlite", ".db", "_nsys.json", ".nsys.json", ".jsonl", ".jsonl.gz")
        ):
            prev = nsys_files.get(matched_idx)
            if prev is None or _nsys_priority(lower) < _nsys_priority(prev.name.lower()):
                nsys_files[matched_idx] = path

    return cw_files, nsys_files


def _nsys_priority(lower_name: str) -> int:
    if lower_name.endswith((".sqlite", ".db")):
        return 0
    if lower_name.endswith(".nsys-rep"):
        return 1
    if lower_name.endswith(("_nsys.json", ".nsys.json")):
        return 2
    return 3


def discover_request_from_dir(
    data_dir: str | Path,
    *,
    metric_ids: tuple[str, ...] = DEFAULT_METRIC_IDS,
    weights: tuple[float, ...] | None = None,
    nsys_mode: NsysParseMode | None = None,
) -> tuple[MultiRun[AIInfraExecResult], EvaluatorSpec, NsysParseMode]:
    """Load raw `gt_i` / `sim_i` traces in a directory into prepared `MultiRun` runs."""
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    gt_cw, gt_nsys = _discover_group_files(root, is_sim=False)
    sim_cw, sim_nsys = _discover_group_files(root, is_sim=True)

    gt_indices = sorted(set(gt_cw) & set(gt_nsys))
    sim_indices = sorted(set(sim_cw) & set(sim_nsys))
    n = min(len(gt_indices), len(sim_indices))
    if n < 2:
        raise ValueError(
            f"Need at least N=2 complete (callwatch + nsys) runs for both ground_truth "
            f"(found indices {gt_indices}) and simulated (found indices {sim_indices}) in {root}"
        )

    gt_indices = gt_indices[:n]
    sim_indices = sim_indices[:n]

    resolved_mode: NsysParseMode
    if nsys_mode is not None:
        resolved_mode = nsys_mode
    else:
        sample_nsys = gt_nsys[gt_indices[0]].name.lower()
        resolved_mode = (
            "raw_threads" if sample_nsys.endswith(".json") else "canonical_cuda"
        )

    gt_runs = tuple(
        prepare_exec_result_from_files(gt_cw[i], gt_nsys[i], nsys_mode=resolved_mode)
        for i in gt_indices
    )
    sim_runs = tuple(
        prepare_exec_result_from_files(sim_cw[i], sim_nsys[i], nsys_mode=resolved_mode)
        for i in sim_indices
    )

    resolved_weights = (
        weights if weights is not None else tuple(1.0 / len(metric_ids) for _ in metric_ids)
    )
    spec = EvaluatorSpec(metric_ids=metric_ids, weights=resolved_weights)
    return MultiRun(ground_truth=gt_runs, simulated=sim_runs), spec, resolved_mode


def format_report_markdown(
    outcome: EvaluationOutcome,
    *,
    title: str = "Simulation Evaluation",
) -> str:
    """Format an `EvaluationOutcome` as a clean, low-density Markdown report table."""
    if not outcome.is_ok or outcome.report is None:
        return f"### {title}\n\n**Status**: `ERROR`\n\n> {outcome.error}\n"

    report: EvaluationReport = outcome.report
    first_metric = report.metrics[report.spec.metric_ids[0]]
    n_runs = len(first_metric.comparison_runs)

    lines: list[str] = [
        f"### {title}",
        "",
        (
            f"- **Runs**: `N = {n_runs}` (Ground Truth vs Simulated)"
            f" | **GT Total**: `{first_metric.ground_truth_total_score:.6f}`"
            f" | **Sim Total**: `{first_metric.simulated_total_score:.6f}`"
            f" | **Compare Mean ± Std**: "
            f"`{first_metric.comparison_total_scores.mean:.6f} ± "
            f"{first_metric.comparison_total_scores.stddev:.6f}`"
        ),
        "",
        (
            "| Metric | Weight | Tag | Threads (K) | GT Intrinsic | Sim Intrinsic "
            "| Compare Mean | Compare Std |"
        ),
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mid, weight in zip(report.spec.metric_ids, report.spec.weights, strict=True):
        m = report.metrics[mid]
        unit_suffix = f" {m.ground_truth_value.unit}" if m.ground_truth_value.unit else ""
        k_cols = m.matched_threads.num_columns
        lines.append(
            f"| `{mid}` | {weight:.2f} | `{m.ground_truth_value.tag}` | {k_cols} "
            f"| {m.ground_truth_value.value:.6f}{unit_suffix} "
            f"| {m.simulated_value.value:.6f}{unit_suffix} "
            f"| **{m.comparison_statistics.mean.value:.6f}**{unit_suffix} "
            f"| {m.comparison_statistics.stddev:.6f} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_request_json(
    output_path: str | Path,
    *,
    result: MultiRun[AIInfraExecResult],
    spec: EvaluatorSpec,
    thread_matcher: str | None = None,
    nsys_matcher: str | None = None,
) -> Path:
    """Serialize a self-contained prepared `sim-evaluator` request JSON to disk."""
    payload: dict[str, Any] = {
        "spec": spec.to_dict(),
        "result": result.to_dict(lambda r: r.to_dict()),
    }
    if thread_matcher is not None:
        payload["thread_matcher"] = thread_matcher
    if nsys_matcher is not None:
        payload["nsys_matcher"] = nsys_matcher
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
