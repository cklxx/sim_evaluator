"""CLI for `evaluate_general_metrics`, directory discovery, and Perfetto export."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .adapters import VALID_NSYS_PARSE_MODES, NsysParseMode
from .evaluator import evaluate_general_metrics
from .perfetto import export_perfetto_comparison
from .registry import default_evaluator_methods
from .reporting import (
    discover_request_from_dir,
    format_report_markdown,
    write_request_json,
)
from .rp_expr_adapter import RpExprAdapter
from .types import AIInfraSimResult, EvaluationOutcome, EvaluatorSpec


def load_evaluation_request(
    input_path: str | Path,
) -> tuple[AIInfraSimResult, EvaluatorSpec, str, str | None, NsysParseMode]:
    """Load `(result, spec, extra_data_root_dir, nsys_thread_name, nsys_mode)` from JSON."""
    path = Path(input_path)
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Input JSON root must be an object")

    if "result" not in raw or "spec" not in raw:
        raise ValueError("Input JSON must contain 'result' and 'spec' objects")

    result = AIInfraSimResult.from_dict(raw["result"])
    spec = EvaluatorSpec.from_dict(raw["spec"])

    root_raw = raw.get("extra_data_root_dir", ".")
    if not isinstance(root_raw, str) or not root_raw.strip():
        raise ValueError("'extra_data_root_dir' must be a non-empty string")
    root_path = Path(root_raw)
    if not root_path.is_absolute():
        root_path = (path.parent / root_path).resolve()

    thread_name = raw.get("nsys_thread_name")
    if thread_name is not None and (not isinstance(thread_name, str) or not thread_name):
        raise ValueError("'nsys_thread_name' must be a non-empty string when provided")

    mode_raw = raw.get("nsys_mode", "raw_threads")
    if not isinstance(mode_raw, str) or mode_raw not in VALID_NSYS_PARSE_MODES:
        raise ValueError(
            f"'nsys_mode' must be one of {sorted(VALID_NSYS_PARSE_MODES)}, got {mode_raw!r}"
        )
    nsys_mode = cast(NsysParseMode, mode_raw)

    return result, spec, str(root_path), thread_name, nsys_mode


def run_from_json(
    input_path: str | Path,
    *,
    extra_data_root_dir_override: str | None = None,
    nsys_thread_override: str | None = None,
    nsys_mode_override: NsysParseMode | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Parse an input JSON file and execute `evaluate_general_metrics`."""
    try:
        result, spec, root_dir, thread_name, nsys_mode = load_evaluation_request(input_path)
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")

    resolved_root = extra_data_root_dir_override or root_dir
    resolved_thread = nsys_thread_override if nsys_thread_override is not None else thread_name
    resolved_mode = nsys_mode_override if nsys_mode_override is not None else nsys_mode
    methods = default_evaluator_methods(
        nsys_thread_name=resolved_thread,
        nsys_mode=resolved_mode,
    )
    return evaluate_general_metrics(
        result=result,
        spec=spec,
        methods=methods,
        extra_data_root_dir=resolved_root,
        rp_expr_adapter=rp_expr_adapter,
    )


def run_from_dir(
    data_dir: str | Path,
    *,
    metric_ids: tuple[str, ...] | None = None,
    weights: tuple[float, ...] | None = None,
    nsys_mode: NsysParseMode | None = None,
    nsys_thread: str | None = None,
    repomix_line_count: int = 0,
    include_code_diff: bool = True,
    save_request_path: str | Path | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Auto-discover `gt_i` and `sim_i` traces in `data_dir` and evaluate."""
    try:
        result, spec, root_dir, resolved_thread, resolved_mode = discover_request_from_dir(
            data_dir,
            metric_ids=metric_ids,
            weights=weights,
            nsys_mode=nsys_mode,
            nsys_thread_name=nsys_thread,
            repomix_line_count=repomix_line_count,
            include_code_diff=include_code_diff,
        )
        if save_request_path is not None:
            write_request_json(
                save_request_path,
                result=result,
                spec=spec,
                extra_data_root_dir=root_dir,
                nsys_mode=resolved_mode,
                nsys_thread_name=resolved_thread,
            )
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")

    methods = default_evaluator_methods(
        nsys_thread_name=resolved_thread,
        nsys_mode=resolved_mode,
    )
    return evaluate_general_metrics(
        result=result,
        spec=spec,
        methods=methods,
        extra_data_root_dir=root_dir,
        rp_expr_adapter=rp_expr_adapter,
    )


def _add_output_format_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format: 'json' (default) or 'markdown' summary table.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write the rendered output (also printed to stdout).",
    )
    parser.add_argument(
        "--title",
        default="Simulation Evaluation",
        help="Report heading used when --format markdown is selected.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level for stdout output (default: 2).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator",
        description="Evaluate AI Infra simulation runs using general-purpose metrics.",
        epilog=(
            "Additional subcommands:\n"
            "  sim-evaluator from-dir <dir> [--format markdown] [--nsys-mode canonical_cuda]\n"
            "  sim-evaluator perfetto <real_trace> <sim_trace> -o <out.json.gz>\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_json",
        help="Path to the evaluation request JSON containing 'spec' and 'result'.",
    )
    parser.add_argument(
        "--extra-data-root-dir",
        default=None,
        help="Override extra_data_root_dir from input JSON.",
    )
    parser.add_argument(
        "--nsys-thread",
        default=None,
        help="Logical thread name to select from multi-thread nsys traces (e.g. 'cuda_runtime').",
    )
    parser.add_argument(
        "--nsys-mode",
        choices=sorted(VALID_NSYS_PARSE_MODES),
        default=None,
        help="NSYS SQLite/.nsys-rep parse mode: 'raw_threads' (default) or 'canonical_cuda'.",
    )
    _add_output_format_args(parser)
    return parser


def _build_from_dir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator from-dir",
        description="Auto-discover gt_i / sim_i traces in a directory and evaluate.",
    )
    parser.add_argument(
        "data_dir",
        help="Directory containing gt_0..N-1 and sim_0..N-1 callwatch and nsys trace files.",
    )
    parser.add_argument(
        "--nsys-thread",
        default=None,
        help="Logical thread name to select (defaults to 'cuda_runtime' in canonical_cuda mode).",
    )
    parser.add_argument(
        "--nsys-mode",
        choices=sorted(VALID_NSYS_PARSE_MODES),
        default=None,
        help="NSYS parse mode override (auto-selects canonical_cuda for binary/jsonl traces).",
    )
    parser.add_argument(
        "--save-request",
        default=None,
        help="Optional path to persist the auto-generated request JSON.",
    )
    parser.add_argument(
        "--repomix-lines",
        type=int,
        default=0,
        help="Fallback repomix source line count when no *_repomix.* files are present.",
    )
    parser.add_argument(
        "--no-code-diff",
        action="store_true",
        help="Omit executed_code_line_difference and emit no_code_diff on runs.",
    )
    _add_output_format_args(parser)
    return parser


def _build_perfetto_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator perfetto",
        description="Export paired Real-GPU and Zero-GPU traces as a dual-track Perfetto .json.gz.",
    )
    parser.add_argument(
        "real_trace",
        help="Real-GPU trace path (.nsys-rep, .sqlite, or .jsonl/.jsonl.gz).",
    )
    parser.add_argument(
        "sim_trace",
        help="Zero-GPU simulated trace path (.nsys-rep, .sqlite, or .jsonl/.jsonl.gz).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination Perfetto Chrome-Trace path (e.g. compare.perfetto.json.gz).",
    )
    parser.add_argument(
        "--real-label",
        default="Real GPU — nsys CUPTI",
        help="Process track label for the real GPU trace.",
    )
    parser.add_argument(
        "--sim-label",
        default="Zero-GPU — nsys NVTX (MetaOps)",
        help="Process track label for the Zero-GPU trace.",
    )
    parser.add_argument(
        "--zoom-start",
        type=int,
        default=None,
        help="Optional 0-based event index to start a steady-state zoom window.",
    )
    parser.add_argument(
        "--zoom-count",
        type=int,
        default=None,
        help="Number of canonical CUDA calls to include in the zoom window.",
    )
    return parser


def _emit_outcome(
    outcome: EvaluationOutcome,
    *,
    fmt: str,
    indent: int,
    title: str,
    output_path: str | None,
) -> int:
    if fmt == "markdown":
        rendered = format_report_markdown(outcome, title=title)
    else:
        rendered = json.dumps(outcome.to_dict(), indent=indent, ensure_ascii=False)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + ("\n" if not rendered.endswith("\n") else ""), encoding="utf-8")
    print(rendered)
    return 0 if outcome.is_ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    if raw_args and raw_args[0] == "from-dir":
        args = _build_from_dir_parser().parse_args(raw_args[1:])
        outcome = run_from_dir(
            args.data_dir,
            nsys_mode=cast(NsysParseMode | None, args.nsys_mode),
            nsys_thread=args.nsys_thread,
            repomix_line_count=args.repomix_lines,
            include_code_diff=not args.no_code_diff,
            save_request_path=args.save_request,
        )
        return _emit_outcome(
            outcome,
            fmt=args.format,
            indent=args.indent,
            title=args.title,
            output_path=args.output,
        )

    if raw_args and raw_args[0] == "perfetto":
        args = _build_perfetto_parser().parse_args(raw_args[1:])
        try:
            summary = export_perfetto_comparison(
                args.real_trace,
                args.sim_trace,
                args.output,
                real_label=args.real_label,
                sim_label=args.sim_label,
                zoom_start_idx=args.zoom_start,
                zoom_count=args.zoom_count,
            )
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2))
            return 1
        print(json.dumps({"ok": summary.to_dict()}, indent=2, ensure_ascii=False))
        return 0

    parser = build_parser()
    args = parser.parse_args(raw_args)
    outcome = run_from_json(
        args.input_json,
        extra_data_root_dir_override=args.extra_data_root_dir,
        nsys_thread_override=args.nsys_thread,
        nsys_mode_override=cast(NsysParseMode | None, args.nsys_mode),
    )
    return _emit_outcome(
        outcome,
        fmt=args.format,
        indent=args.indent,
        title=args.title,
        output_path=args.output,
    )


if __name__ == "__main__":
    raise SystemExit(main())
