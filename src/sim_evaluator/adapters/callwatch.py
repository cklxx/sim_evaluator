"""Callwatch (`callwatch/1`) JSON parser and general-metric feature extractors."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import (
    AIInfraExecResult,
    ComparableFeature,
    CompareCase,
    MultiSetFeature,
    flatten_compare_case,
    is_strict_int,
    unflatten_compare_case,
)
from ..validation import normalize_relative_path

DEFAULT_STACK_SEPARATOR = " -> "


@dataclass(frozen=True)
class ParsedCallwatchReport:
    """Normalized stacks and ordered first-seen hit sequence from a `callwatch/1` report."""

    stack_counts: dict[str, int]
    call_order: tuple[str, ...]


def resolve_extra_data_path(extra_data_root_dir: str, relative_file_path: str) -> Path:
    """Safely join `extra_data_root_dir` with a validated relative file path."""
    norm = normalize_relative_path(relative_file_path, field_name="relative_file_path")
    return Path(extra_data_root_dir) / norm


def parse_callwatch_report(
    file_path: str | Path,
    *,
    stack_separator: str = DEFAULT_STACK_SEPARATOR,
) -> ParsedCallwatchReport:
    """Parse a `lixinqi/callwatch` `callwatch/1` JSON report.

    Aggregates repeated hit counts per function-name tuple (ignoring file paths,
    line numbers, and hit indices) for ``callwatch_stack_distance``, and preserves
    ordered hits (sorted by ``first_seen_us`` if present on all hits, otherwise by
    ``index``) for ``callwatch_call_order_distance``.
    """
    path = Path(file_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"callwatch report {path} must be a JSON object")
    if raw.get("format") != "callwatch/1":
        raise ValueError(
            f"callwatch report {path} must have format='callwatch/1', got {raw.get('format')!r}"
        )
    hits = raw.get("hits")
    if not isinstance(hits, list):
        raise ValueError(f"callwatch report {path} must contain a 'hits' list")

    stack_counts: dict[str, int] = {}
    ordered_entries: list[tuple[float, int, str]] = []
    all_have_timestamps = bool(hits) and all(
        isinstance(h, Mapping) and h.get("first_seen_us") is not None for h in hits
    )

    for pos, hit in enumerate(hits):
        if not isinstance(hit, Mapping):
            raise ValueError(f"callwatch report {path}: hit[{pos}] must be an object")
        frames = hit.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"callwatch report {path}: hit[{pos}] must have non-empty frames")
        count = hit.get("count")
        if not is_strict_int(count) or count < 1:
            raise ValueError(
                f"callwatch report {path}: hit[{pos}] count must be positive int, got {count!r}"
            )
        func_names: list[str] = []
        for frame_idx, frame in enumerate(frames):
            func = frame.get("function") if isinstance(frame, Mapping) else None
            if not isinstance(func, str) or not func:
                raise ValueError(
                    f"callwatch report {path}: hit[{pos}].frames[{frame_idx}] missing function str"
                )
            func_names.append(func)

        stack_key = stack_separator.join(func_names)
        stack_counts[stack_key] = stack_counts.get(stack_key, 0) + count

        hit_index = hit.get("index", pos + 1)
        if not is_strict_int(hit_index) or hit_index < 0:
            raise ValueError(
                f"callwatch report {path}: hit[{pos}].index must be non-negative int"
            )
        if all_have_timestamps:
            ts_raw: Any = hit["first_seen_us"]
            if not isinstance(ts_raw, (int, float)) or isinstance(ts_raw, bool):
                raise ValueError(
                    f"callwatch report {path}: hit[{pos}].first_seen_us must be numeric"
                )
            sort_key = float(ts_raw)
        else:
            sort_key = float(hit_index)
        ordered_entries.append((sort_key, pos, stack_key))

    ordered_entries.sort(key=lambda item: (item[0], item[1]))
    call_order = tuple(item[2] for item in ordered_entries)
    return ParsedCallwatchReport(stack_counts=stack_counts, call_order=call_order)


def _extract_run_callwatch_stack(
    run: AIInfraExecResult,
    extra_data_root_dir: str,
) -> ComparableFeature:
    path = resolve_extra_data_path(extra_data_root_dir, run.callwatch.relative_file_path)
    parsed = parse_callwatch_report(path)
    return ComparableFeature.set_feature(MultiSetFeature.from_counts(parsed.stack_counts))


def _extract_run_callwatch_order(
    run: AIInfraExecResult,
    extra_data_root_dir: str,
) -> ComparableFeature:
    path = resolve_extra_data_path(extra_data_root_dir, run.callwatch.relative_file_path)
    parsed = parse_callwatch_report(path)
    return ComparableFeature.seq_feature(parsed.call_order)


def extract_callwatch_stack_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Extract call-stack multiset features while preserving CompareCase branch & order."""
    flat_runs, index_case = flatten_compare_case(case)
    features = [_extract_run_callwatch_stack(r, extra_data_root_dir) for r in flat_runs]
    return unflatten_compare_case(features, index_case)


def extract_callwatch_call_order_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Extract call-order sequence features while preserving CompareCase branch & order."""
    flat_runs, index_case = flatten_compare_case(case)
    features = [_extract_run_callwatch_order(r, extra_data_root_dir) for r in flat_runs]
    return unflatten_compare_case(features, index_case)
