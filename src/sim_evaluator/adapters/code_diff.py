"""Executed code diff parser and general-metric feature extractors."""

from __future__ import annotations

from collections import Counter

from ..types import (
    AIInfraExecResult,
    ComparableFeature,
    CompareCase,
    MultiSetFeature,
    flatten_compare_case,
    unflatten_compare_case,
)


def parse_code_diff_changed_lines(code_diff: str) -> dict[str, int]:
    """Parse changed source lines from a unified diff (or plain-text diff) into line counts.

    For unified diffs (containing ``@@`` hunks or ``+++``/``---`` file headers), only added
    (``+``) and removed (``-``) content lines are counted, ignoring file headers (``+++``/``---``),
    hunk markers (``@@``), ``diff --git`` metadata, and unchanged context lines.
    For non-unified plain text, each non-empty line is counted.
    An empty or whitespace-only diff produces an empty dictionary (distance 0 when identical).
    """
    if not isinstance(code_diff, str):
        raise TypeError(f"code_diff must be str, got {type(code_diff).__name__}")
    lines = code_diff.splitlines()
    if not any(line.strip() for line in lines):
        return {}

    is_unified = any(
        line.startswith(("diff --git ", "--- ", "+++ ", "@@ "))
        for line in lines
    )

    counts: Counter[str] = Counter()
    if is_unified:
        for line in lines:
            if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "@@ ", "\\ ")):
                continue
            if line.startswith(("+", "-")):
                counts[line] += 1
    else:
        for line in lines:
            if line.strip():
                counts[line] += 1

    return dict(counts)


def _extract_run_code_diff_set(run: AIInfraExecResult) -> ComparableFeature:
    counts = parse_code_diff_changed_lines(run.code_diff)
    return ComparableFeature.set_feature(MultiSetFeature.from_counts(counts))


def _extract_run_code_diff_line_count(run: AIInfraExecResult) -> ComparableFeature:
    counts = parse_code_diff_changed_lines(run.code_diff)
    return ComparableFeature.int_feature(sum(counts.values()), unit="lines")


def extract_executed_code_diff_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Extract changed-line multiset features from `AIInfraExecResult.code_diff`."""
    del extra_data_root_dir
    flat_runs, index_case = flatten_compare_case(case)
    features = [_extract_run_code_diff_set(r) for r in flat_runs]
    return unflatten_compare_case(features, index_case)


def extract_executed_code_diff_line_count_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Optional scalar extractor returning total changed line count (`int_feature`)."""
    del extra_data_root_dir
    flat_runs, index_case = flatten_compare_case(case)
    features = [_extract_run_code_diff_line_count(r) for r in flat_runs]
    return unflatten_compare_case(features, index_case)
