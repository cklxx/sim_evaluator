"""Callwatch (`callwatch/1`) JSON parser and `CallwatchData` preparation adapter."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import (
    CallwatchData,
    CallwatchThreadData,
    ThreadId,
    is_strict_int,
    parse_thread_id,
)
from ..validation import normalize_relative_path

DEFAULT_STACK_SEPARATOR = " -> "


@dataclass(frozen=True)
class ParsedCallwatchReport:
    """Normalized stacks and full repetition-preserving sequence from a `callwatch/1` report."""

    stack_counts: dict[str, int]
    stack_seq: tuple[str, ...]
    per_thread: dict[ThreadId, CallwatchThreadData]
    has_explicit_thread_ids: bool


def resolve_extra_data_path(extra_data_root_dir: str, relative_file_path: str) -> Path:
    """Safely join `extra_data_root_dir` with a validated relative file path."""
    norm = normalize_relative_path(relative_file_path, field_name="relative_file_path")
    return Path(extra_data_root_dir) / norm


def _parse_hits_into_thread_data(
    hits: list[Any],
    *,
    location: str,
    stack_separator: str,
    explicit_seq: Any = None,
) -> CallwatchThreadData:
    stack_counts: dict[str, int] = {}
    ordered_entries: list[tuple[float, int, str, int]] = []
    all_have_timestamps = bool(hits) and all(
        isinstance(h, Mapping) and h.get("first_seen_us") is not None for h in hits
    )

    for pos, hit in enumerate(hits):
        if not isinstance(hit, Mapping):
            raise ValueError(f"{location}: hit[{pos}] must be an object")
        frames = hit.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"{location}: hit[{pos}] must have non-empty frames")
        count = hit.get("count")
        if not is_strict_int(count) or count < 1:
            raise ValueError(
                f"{location}: hit[{pos}] count must be positive int, got {count!r}"
            )
        func_names: list[str] = []
        for frame_idx, frame in enumerate(frames):
            func = frame.get("function") if isinstance(frame, Mapping) else None
            if not isinstance(func, str) or not func:
                raise ValueError(
                    f"{location}: hit[{pos}].frames[{frame_idx}] missing function str"
                )
            func_names.append(func)

        stack_key = stack_separator.join(func_names)
        stack_counts[stack_key] = stack_counts.get(stack_key, 0) + count

        hit_index = hit.get("index", pos + 1)
        if not is_strict_int(hit_index) or hit_index < 0:
            raise ValueError(f"{location}: hit[{pos}].index must be non-negative int")
        if all_have_timestamps:
            ts_raw: Any = hit["first_seen_us"]
            if not isinstance(ts_raw, (int, float)) or isinstance(ts_raw, bool):
                raise ValueError(f"{location}: hit[{pos}].first_seen_us must be numeric")
            sort_key = float(ts_raw)
        else:
            sort_key = float(hit_index)
        ordered_entries.append((sort_key, pos, stack_key, count))

    if explicit_seq is not None:
        if not isinstance(explicit_seq, list):
            raise ValueError(f"{location}: stack_seq must be a list of stack strings")
        seq = tuple(explicit_seq)
        return CallwatchThreadData(stack_counts=stack_counts, stack_seq=seq)

    ordered_entries.sort(key=lambda item: (item[0], item[1]))
    expanded_seq: list[str] = []
    for _sort_key, _pos, stack_key, count in ordered_entries:
        expanded_seq.extend([stack_key] * count)
    return CallwatchThreadData(stack_counts=stack_counts, stack_seq=tuple(expanded_seq))


def parse_callwatch_report(
    file_path: str | Path,
    *,
    stack_separator: str = DEFAULT_STACK_SEPARATOR,
    default_pid: int = 0,
    default_tid: int | None = None,
) -> ParsedCallwatchReport:
    """Parse a `callwatch/1` or prepared `CallwatchData` JSON into per-thread features."""
    path = Path(file_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"callwatch report {path} must be a JSON object")

    # 1. Prepared CallwatchData schema
    if "thread_id2stack_sets" in raw:
        cw = CallwatchData.from_dict(raw)
        merged_counts: Counter[str] = Counter()
        merged_seq: list[str] = []
        for tid in sorted(cw.thread_id2stack_sets):
            td = cw.thread_id2stack_sets[tid]
            merged_counts.update(td.stack_counts)
            merged_seq.extend(td.stack_seq)
        return ParsedCallwatchReport(
            stack_counts=dict(merged_counts),
            stack_seq=tuple(merged_seq),
            per_thread=dict(cw.thread_id2stack_sets),
            has_explicit_thread_ids=True,
        )

    if raw.get("format") != "callwatch/1":
        raise ValueError(
            f"callwatch report {path} must have format='callwatch/1' or 'thread_id2stack_sets', "
            f"got {raw.get('format')!r}"
        )

    # 2. Multi-thread callwatch/1 with explicit 'threads' mapping
    if "threads" in raw:
        threads_raw = raw["threads"]
        if not isinstance(threads_raw, Mapping):
            raise ValueError(f"callwatch report {path}: 'threads' must be an object")
        per_thread: dict[ThreadId, CallwatchThreadData] = {}
        merged_counts = Counter()
        merged_seq = []
        for raw_tid, entry in threads_raw.items():
            tid = parse_thread_id(raw_tid)
            if not isinstance(entry, Mapping):
                raise ValueError(f"callwatch report {path}: threads[{raw_tid!r}] must be an object")
            if "stack_counts" in entry and "stack_seq" in entry:
                td = CallwatchThreadData.from_dict(entry)
            elif "hits" in entry and isinstance(entry["hits"], list):
                td = _parse_hits_into_thread_data(
                    entry["hits"],
                    location=f"{path}:threads[{raw_tid!r}]",
                    stack_separator=stack_separator,
                    explicit_seq=entry.get("stack_seq"),
                )
            else:
                raise ValueError(
                    f"callwatch report {path}: threads[{raw_tid!r}] needs 'hits' or "
                    "'stack_counts'+'stack_seq'"
                )
            per_thread[tid] = td
            merged_counts.update(td.stack_counts)
            merged_seq.extend(td.stack_seq)
        return ParsedCallwatchReport(
            stack_counts=dict(merged_counts),
            stack_seq=tuple(merged_seq),
            per_thread=per_thread,
            has_explicit_thread_ids=True,
        )

    # 3. Standard single- or multi-thread callwatch/1 with top-level 'hits'
    hits = raw.get("hits")
    if not isinstance(hits, list):
        raise ValueError(f"callwatch report {path} must contain a 'hits' list")

    report_pid_raw = raw.get("pid")
    report_tid_raw = raw.get("tid")
    has_report_id = is_strict_int(report_pid_raw) or is_strict_int(report_tid_raw)
    base_pid = report_pid_raw if is_strict_int(report_pid_raw) else default_pid
    base_tid = (
        report_tid_raw
        if is_strict_int(report_tid_raw)
        else (default_tid if default_tid is not None else base_pid)
    )

    any_hit_has_tid = any(
        isinstance(h, Mapping) and (is_strict_int(h.get("pid")) or is_strict_int(h.get("tid")))
        for h in hits
    )
    has_explicit_ids = has_report_id or any_hit_has_tid

    if any_hit_has_tid:
        grouped_hits: dict[ThreadId, list[Any]] = {}
        for pos, hit in enumerate(hits):
            if not isinstance(hit, Mapping):
                raise ValueError(f"callwatch report {path}: hit[{pos}] must be an object")
            h_pid = hit.get("pid", base_pid)
            h_tid = hit.get("tid", h_pid if is_strict_int(h_pid) else base_tid)
            if not is_strict_int(h_pid) or not is_strict_int(h_tid):
                raise ValueError(
                    f"callwatch report {path}: hit[{pos}] pid/tid must be int"
                )
            grouped_hits.setdefault((h_pid, h_tid), []).append(hit)

        per_thread = {}
        merged_counts = Counter()
        merged_seq = []
        for tid in sorted(grouped_hits):
            td = _parse_hits_into_thread_data(
                grouped_hits[tid],
                location=f"{path}:thread[{tid}]",
                stack_separator=stack_separator,
            )
            per_thread[tid] = td
            merged_counts.update(td.stack_counts)
            merged_seq.extend(td.stack_seq)
        return ParsedCallwatchReport(
            stack_counts=dict(merged_counts),
            stack_seq=tuple(merged_seq),
            per_thread=per_thread,
            has_explicit_thread_ids=True,
        )

    td = _parse_hits_into_thread_data(
        hits,
        location=str(path),
        stack_separator=stack_separator,
        explicit_seq=raw.get("stack_seq"),
    )
    tid = (base_pid, base_tid)
    return ParsedCallwatchReport(
        stack_counts=dict(td.stack_counts),
        stack_seq=td.stack_seq,
        per_thread={tid: td},
        has_explicit_thread_ids=has_explicit_ids,
    )


def load_callwatch_data(
    file_path: str | Path,
    *,
    stack_separator: str = DEFAULT_STACK_SEPARATOR,
    default_pid: int = 0,
    default_tid: int | None = None,
) -> CallwatchData:
    """Load a `callwatch/1` or prepared JSON file into `CallwatchData`."""
    parsed = parse_callwatch_report(
        file_path,
        stack_separator=stack_separator,
        default_pid=default_pid,
        default_tid=default_tid,
    )
    return CallwatchData(thread_id2stack_sets=parsed.per_thread)
