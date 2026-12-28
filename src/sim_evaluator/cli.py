"""CLI for `evaluate_general_metrics`, directory preparation, and Perfetto export."""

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
    DEFAULT_METRIC_IDS,
    discover_request_from_dir,
    format_report_markdown,
    write_request_json,
)
from .rp_expr_adapter import RpExprAdapter
from .types import (
    BUILTIN_THREAD_MATCHER_NAMES,
    AIInfraExecResult,
    BuiltinThreadMatcherName,
    EvaluationOutcome,
    EvaluatorSpec,
    MultiRun,
    multi_run_exec_result_from_dict,
)


def _validate_matcher_name(raw: Any, *, field_name: str) -> BuiltinThreadMatcherName | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in BUILTIN_THREAD_MATCHER_NAMES:
        raise ValueError(
            f"{field_name!r} must be one of {sorted(BUILTIN_THREAD_MATCHER_NAMES)}, got {raw!r}"
        )
    return cast(BuiltinThreadMatcherName, raw)


def load_evaluation_request(
    input_path: str | Path,
) -> tuple[
    MultiRun[AIInfraExecResult],
    EvaluatorSpec,
    BuiltinThreadMatcherName | None,
    BuiltinThreadMatcherName | None,
]:
    """Load `(result, spec, thread_matcher, nsys_matcher)` from a prepared request JSON."""
    path = Path(input_path)
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Input JSON root must be an object")

    if "result" not in raw or "spec" not in raw:
        raise ValueError("Input JSON must contain 'result' and 'spec' objects")

    result = multi_run_exec_result_from_dict(raw["result"])
    spec = EvaluatorSpec.from_dict(raw["spec"])
    thread_matcher = _validate_matcher_name(raw.get("thread_matcher"), field_name="thread_matcher")
    nsys_matcher = _validate_matcher_name(raw.get("nsys_matcher"), field_name="nsys_matcher")
    return result, spec, thread_matcher, nsys_matcher


def run_from_json(
    input_path: str | Path,
    *,
    thread_matcher_override: BuiltinThreadMatcherName | None = None,
    nsys_matcher_override: BuiltinThreadMatcherName | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Parse a prepared input JSON file and execute `evaluate_general_metrics`."""
    try:
        result, spec, thread_matcher, nsys_matcher = load_evaluation_request(input_path)
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")

    resolved_matcher = (
        thread_matcher_override if thread_matcher_override is not None else thread_matcher
    )
    resolved_nsys_matcher = (
        nsys_matcher_override if nsys_matcher_override is not None else nsys_matcher
    )
    methods = default_evaluator_methods(
        thread_matcher=resolved_matcher,
        nsys_matcher=resolved_nsys_matcher,
    )
    return evaluate_general_metrics(
        result=result,
        spec=spec,
        methods=methods,
        rp_expr_adapter=rp_expr_adapter,
    )


def run_from_dir(
    data_dir: str | Path,
    *,
    metric_ids: tuple[str, ...] = DEFAULT_METRIC_IDS,
    weights: tuple[float, ...] | None = None,
    nsys_mode: NsysParseMode | None = None,
    thread_matcher: BuiltinThreadMatcherName | None = None,
    nsys_matcher: BuiltinThreadMatcherName | None = None,
    save_request_path: str | Path | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Auto-discover `gt_i` and `sim_i` traces in `data_dir`, prepare per-thread data, and eval."""
    try:
        result, spec, _resolved_mode = discover_request_from_dir(
            data_dir,
            metric_ids=metric_ids,
            weights=weights,
            nsys_mode=nsys_mode,
        )
        if save_request_path is not None:
            write_request_json(
                save_request_path,
                result=result,
                spec=spec,
                thread_matcher=thread_matcher,
                nsys_matcher=nsys_matcher,
            )
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")

    methods = default_evaluator_methods(
        thread_matcher=thread_matcher,
        nsys_matcher=nsys_matcher,
    )
    return evaluate_general_metrics(
        result=result,
        spec=spec,
        methods=methods,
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


def _add_matcher_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--thread-matcher",
        choices=sorted(BUILTIN_THREAD_MATCHER_NAMES),
        default=None,
        help="Default built-in two-star ThreadMatcher (default: MatchThreadByStackSet).",
    )
    parser.add_argument(
        "--nsys-matcher",
        choices=sorted(BUILTIN_THREAD_MATCHER_NAMES),
        default=None,
        help="Optional ThreadMatcher override for nsys_structure_distance.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator",
        description="Evaluate AI Infra simulation runs using thread-aligned general metrics.",
        epilog=(
            "Additional subcommands:\n"
            "  sim-evaluator from-dir <dir> [--format markdown] [--nsys-mode canonical_cuda]\n"
            "  sim-evaluator perfetto <real_trace> <sim_trace> -o <out.json.gz>\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_json",
        help="Path to the prepared evaluation request JSON containing 'spec' and 'result'.",
    )
    _add_matcher_args(parser)
    _add_output_format_args(parser)
    return parser


def _build_from_dir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator from-dir",
        description="Auto-discover gt_i / sim_i traces, align threads, and evaluate.",
    )
    parser.add_argument(
        "data_dir",
        help="Directory containing gt_0..N-1 and sim_0..N-1 callwatch and nsys trace files.",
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
        help="Optional path to persist the prepared rev-3075 request JSON.",
    )
    _add_matcher_args(parser)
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
            thread_matcher=cast(BuiltinThreadMatcherName | None, args.thread_matcher),
            nsys_matcher=cast(BuiltinThreadMatcherName | None, args.nsys_matcher),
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
        thread_matcher_override=cast(BuiltinThreadMatcherName | None, args.thread_matcher),
        nsys_matcher_override=cast(BuiltinThreadMatcherName | None, args.nsys_matcher),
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
