"""Human-readable Markdown reporting and directory auto-discovery for `sim_evaluator`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .adapters.code_diff import count_repomix_source_lines
from .adapters.nsys import NsysParseMode
from .types import (
    AIInfraExecResult,
    AIInfraSimResult,
    CallwatchData,
    EvaluationOutcome,
    EvaluationReport,
    EvaluatorSpec,
    ExecutedCodeDiffData,
    NsysData,
    OptExecutedCodeDiffMixin,
)

DEFAULT_METRIC_IDS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
    "executed_code_line_difference",
)

NO_CODE_DIFF_METRIC_IDS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
)

_RUN_INDEX_PATTERNS = (
    re.compile(r"^(?P<prefix>gt|ground_truth|real|ref)[_-]?(?P<idx>\d+)", re.IGNORECASE),
    re.compile(r"^(?P<prefix>sim|simulated|zero_gpu|zerogpu)[_-]?(?P<idx>\d+)", re.IGNORECASE),
)

_REPOMIX_SUFFIXES: tuple[str, ...] = (
    "_repomix.txt",
    "_repomix.md",
    "_repomix.xml",
    ".repomix.txt",
    ".repomix.md",
    ".repomix.xml",
)


def _discover_group_files(
    root: Path,
    *,
    is_sim: bool,
) -> tuple[dict[int, str], dict[int, str], dict[int, str], dict[int, str]]:
    """Auto-discover callwatch, nsys, optional code_diff, and optional repomix files by index."""
    prefixes = (
        ("sim", "simulated", "zero_gpu", "zerogpu")
        if is_sim
        else ("gt", "ground_truth", "real", "ref")
    )
    cw_files: dict[int, str] = {}
    nsys_files: dict[int, str] = {}
    diff_files: dict[int, str] = {}
    repomix_files: dict[int, str] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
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
            cw_files.setdefault(matched_idx, rel)
        elif lower.endswith(
            (".nsys-rep", ".sqlite", ".db", "_nsys.json", ".nsys.json", ".jsonl", ".jsonl.gz")
        ):
            prev = nsys_files.get(matched_idx)
            if prev is None or _nsys_priority(lower) < _nsys_priority(prev.lower()):
                nsys_files[matched_idx] = rel
        elif lower.endswith((".diff", ".patch")):
            diff_files.setdefault(matched_idx, rel)
        elif lower.endswith(_REPOMIX_SUFFIXES):
            repomix_files.setdefault(matched_idx, rel)

    return cw_files, nsys_files, diff_files, repomix_files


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
    metric_ids: tuple[str, ...] | None = None,
    weights: tuple[float, ...] | None = None,
    nsys_mode: NsysParseMode | None = None,
    nsys_thread_name: str | None = None,
    code_diff_text: str = "",
    repomix_line_count: int = 0,
    include_code_diff: bool = True,
) -> tuple[AIInfraSimResult, EvaluatorSpec, str, str | None, NsysParseMode]:
    """Build an evaluation request automatically from a directory of `gt_i` and `sim_i` traces.

    Expected naming convention (flexible prefixes: ``gt_0`` / ``real_0`` / ``ref_0`` and
    ``sim_0`` / ``zero_gpu_0``):
      - Callwatch: ``gt_0_cw.json`` or ``gt_0_callwatch.json``
      - NSYS: ``gt_0.sqlite``, ``gt_0.nsys-rep``, ``gt_0_nsys.json``, or ``gt_0.jsonl(.gz)``
      - Optional code diff: ``sim_0.diff`` / ``sim_0.patch`` (defaults to ``code_diff_text``)
      - Optional repomix bundle: ``gt_0_repomix.txt`` / ``.md`` / ``.xml``
        (defaults to ``repomix_line_count``)
    """
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    gt_cw, gt_nsys, gt_diff, gt_repomix = _discover_group_files(root, is_sim=False)
    sim_cw, sim_nsys, sim_diff, sim_repomix = _discover_group_files(root, is_sim=True)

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

    resolved_metrics = (
        metric_ids
        if metric_ids is not None
        else (DEFAULT_METRIC_IDS if include_code_diff else NO_CODE_DIFF_METRIC_IDS)
    )
    use_code_diff = include_code_diff or ("executed_code_line_difference" in resolved_metrics)

    def _build_code_diff(
        diff_map: dict[int, str],
        repomix_map: dict[int, str],
        idx: int,
    ) -> OptExecutedCodeDiffMixin:
        if not use_code_diff:
            return None
        diff_rel = diff_map.get(idx)
        diff_str = (
            (root / diff_rel).read_text(encoding="utf-8")
            if diff_rel is not None
            else code_diff_text
        )
        repomix_rel = repomix_map.get(idx)
        lines_cnt = (
            count_repomix_source_lines((root / repomix_rel).read_text(encoding="utf-8"))
            if repomix_rel is not None
            else repomix_line_count
        )
        return ExecutedCodeDiffData(code_diff=diff_str, repomix_line_count=lines_cnt)

    gt_runs = tuple(
        AIInfraExecResult(
            callwatch=CallwatchData(relative_file_path=gt_cw[i]),
            nsys=NsysData(relative_file_path=gt_nsys[i]),
            code_diff=_build_code_diff(gt_diff, gt_repomix, i),
        )
        for i in gt_indices
    )
    sim_runs = tuple(
        AIInfraExecResult(
            callwatch=CallwatchData(relative_file_path=sim_cw[i]),
            nsys=NsysData(relative_file_path=sim_nsys[i]),
            code_diff=_build_code_diff(sim_diff, sim_repomix, i),
        )
        for i in sim_indices
    )

    resolved_weights = (
        weights
        if weights is not None
        else tuple(1.0 / len(resolved_metrics) for _ in resolved_metrics)
    )
    spec = EvaluatorSpec(metric_ids=resolved_metrics, weights=resolved_weights)

    resolved_mode: NsysParseMode
    if nsys_mode is not None:
        resolved_mode = nsys_mode
    else:
        sample_nsys = gt_nsys[gt_indices[0]].lower()
        resolved_mode = (
            "raw_threads" if sample_nsys.endswith(".json") else "canonical_cuda"
        )

    resolved_thread = nsys_thread_name
    if resolved_thread is None and resolved_mode == "canonical_cuda":
        resolved_thread = "cuda_runtime"

    return (
        AIInfraSimResult(ground_truth=gt_runs, simulated=sim_runs),
        spec,
        str(root),
        resolved_thread,
        resolved_mode,
    )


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
        "| Metric | Weight | Tag | GT Intrinsic | Sim Intrinsic | Compare Mean | Compare Std |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]

    for mid, weight in zip(report.spec.metric_ids, report.spec.weights, strict=True):
        m = report.metrics[mid]
        unit_suffix = f" {m.ground_truth_value.unit}" if m.ground_truth_value.unit else ""
        lines.append(
            f"| `{mid}` | {weight:.2f} | `{m.ground_truth_value.tag}` "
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
    result: AIInfraSimResult,
    spec: EvaluatorSpec,
    extra_data_root_dir: str,
    nsys_mode: NsysParseMode = "canonical_cuda",
    nsys_thread_name: str | None = None,
) -> Path:
    """Serialize a ready-to-run `sim-evaluator` request JSON to disk."""
    payload: dict[str, Any] = {
        "extra_data_root_dir": extra_data_root_dir,
        "nsys_mode": nsys_mode,
        "spec": spec.to_dict(),
        "result": result.to_dict(),
    }
    if nsys_thread_name is not None:
        payload["nsys_thread_name"] = nsys_thread_name
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
