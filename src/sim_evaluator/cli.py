"""Command-line interface for running `evaluate_general_metrics` from JSON input."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .adapters import VALID_NSYS_PARSE_MODES, NsysParseMode
from .evaluator import evaluate_general_metrics
from .registry import default_evaluator_methods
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-evaluator",
        description="Evaluate AI Infra simulation runs using general-purpose metrics.",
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
        help="Logical thread name to select from multi-thread nsys traces (e.g. 'execute').",
    )
    parser.add_argument(
        "--nsys-mode",
        choices=sorted(VALID_NSYS_PARSE_MODES),
        default=None,
        help="NSYS SQLite/.nsys-rep parse mode: 'raw_threads' (default) or 'canonical_cuda'.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level for stdout output (default: 2).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    outcome = run_from_json(
        args.input_json,
        extra_data_root_dir_override=args.extra_data_root_dir,
        nsys_thread_override=args.nsys_thread,
        nsys_mode_override=cast(NsysParseMode | None, args.nsys_mode),
    )
    print(json.dumps(outcome.to_dict(), indent=args.indent, ensure_ascii=False))
    return 0 if outcome.is_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
