"""Executed code diff parser, repomix line counter, and normalized ratio metric."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

from ..types import (
    AIInfraExecResult,
    ComparableFeature,
    CompareCase,
    ExecutedCodeDiffData,
    MetricFunction,
    MetricValue,
    flatten_compare_case,
    is_strict_int,
    unflatten_compare_case,
)

_DIFF_HEADER_PREFIXES: tuple[str, ...] = (
    "diff --git ",
    "index ",
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "copy from ",
    "copy to ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "dissimilarity index ",
    "Binary files ",
    "--- ",
    "+++ ",
    "@@ ",
    "\\ ",
)

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_REPOMIX_XML_FILE_OPEN = re.compile(r'^\s*<file\s+path="[^"]*"\s*>\s*$')
_REPOMIX_XML_FILE_CLOSE = re.compile(r"^\s*</file>\s*$")
_REPOMIX_TEXT_DIVIDER = re.compile(r"^={8,}\s*$")


def _iter_diff_changes(code_diff: str) -> list[tuple[str, str]]:
    """Yield `(file_path, changed_line)` for added (`+`) and deleted (`-`) lines.

    Tracks unified-diff hunk line counts so source lines starting with `++` or `--`
    inside a `@@ ... @@` hunk (encoded as `+++` / `---`) are counted accurately instead
    of being dropped as file headers, while keeping file context so identical edits in
    different files remain distinct.
    """
    if not isinstance(code_diff, str):
        raise TypeError(f"code_diff must be str, got {type(code_diff).__name__}")
    lines = code_diff.splitlines()
    if not any(line.strip() for line in lines):
        return []

    changes: list[tuple[str, str]] = []
    current_file = ""
    old_rem = 0
    new_rem = 0
    in_hunk = False

    for line in lines:
        if in_hunk:
            if line.startswith("\\ "):
                continue
            if line.startswith("+"):
                changes.append((current_file, line))
                new_rem -= 1
            elif line.startswith("-"):
                changes.append((current_file, line))
                old_rem -= 1
            elif line.startswith(" ") or line == "":
                old_rem -= 1
                new_rem -= 1
            else:
                # Unexpected header before hunk exhausted: exit hunk and re-process below
                in_hunk = False
                old_rem = 0
                new_rem = 0
            if in_hunk:
                if old_rem <= 0 and new_rem <= 0:
                    in_hunk = False
                continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None:
            old_rem = int(hunk_match.group("old_count") or "1")
            new_rem = int(hunk_match.group("new_count") or "1")
            in_hunk = old_rem > 0 or new_rem > 0
            continue

        if line.startswith("+++ "):
            target = line[4:].strip().split("\t", 1)[0]
            if target.startswith("b/"):
                target = target[2:]
            current_file = target
            continue
        if line.startswith(_DIFF_HEADER_PREFIXES):
            continue
        if line.startswith(("+", "-")):
            changes.append((current_file, line))

    return changes


def parse_code_diff_changed_lines(code_diff: str) -> dict[str, int]:
    """Count added (`+`) and deleted (`-`) source lines from diff text.

    Ignores diff file headers (`diff --git`, `index`, `--- `, `+++ `), hunk markers
    (`@@ `), mode/rename metadata, no-newline markers (`\\ `), and unchanged context lines.
    """
    counts: Counter[str] = Counter()
    for _file_path, line in _iter_diff_changes(code_diff):
        counts[line] += 1
    return dict(counts)


def count_code_diff_added_deleted_lines(code_diff: str) -> tuple[int, int]:
    """Return `(added_lines, deleted_lines)` excluding diff headers and unchanged context."""
    added = 0
    deleted = 0
    for _file_path, line in _iter_diff_changes(code_diff):
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return added, deleted


def count_repomix_source_lines(repomix_document: str) -> int:
    """Count actual source-code lines inside a repomix bundle, excluding packaging wrappers.

    Supports:
      - Repomix XML format (`<file path="..."> ... </file>`)
      - Repomix plain-text format (`================\\nFile: ...\\n================\\n...`)
      - Repomix Markdown format (`## File: ...` fenced code blocks)
      - Raw concatenated source text (when no repomix wrapper sections are present)
    """
    if not isinstance(repomix_document, str):
        raise TypeError(
            f"repomix_document must be str, got {type(repomix_document).__name__}"
        )
    lines = repomix_document.splitlines()
    if not lines:
        return 0

    # 1. XML format: count strictly inside <file path="..."> ... </file>
    if any(_REPOMIX_XML_FILE_OPEN.match(line) for line in lines):
        in_file = False
        total = 0
        for line in lines:
            if not in_file:
                if _REPOMIX_XML_FILE_OPEN.match(line):
                    in_file = True
            else:
                if _REPOMIX_XML_FILE_CLOSE.match(line):
                    in_file = False
                else:
                    total += 1
        return total

    # 2. Plain-text repomix format: sections delimited by ====\nFile: ...\n====
    has_text_file_header = any(
        i + 2 < len(lines)
        and _REPOMIX_TEXT_DIVIDER.match(lines[i])
        and lines[i + 1].startswith("File: ")
        and _REPOMIX_TEXT_DIVIDER.match(lines[i + 2])
        for i in range(len(lines))
    )
    if has_text_file_header:
        in_file = False
        total = 0
        current_block: list[str] = []
        idx = 0
        while idx < len(lines):
            if (
                idx + 2 < len(lines)
                and _REPOMIX_TEXT_DIVIDER.match(lines[idx])
                and lines[idx + 1].startswith("File: ")
                and _REPOMIX_TEXT_DIVIDER.match(lines[idx + 2])
            ):
                if in_file:
                    # Repomix plain style inserts 1 blank separator line before next File: block
                    if current_block and current_block[-1] == "":
                        current_block.pop()
                    total += len(current_block)
                    current_block = []
                in_file = True
                idx += 3
                continue
            if (
                idx + 2 < len(lines)
                and _REPOMIX_TEXT_DIVIDER.match(lines[idx])
                and _REPOMIX_TEXT_DIVIDER.match(lines[idx + 2])
                and not lines[idx + 1].startswith("File: ")
            ):
                if in_file:
                    # Repomix plain style pads blank lines before the End of Codebase footer
                    while current_block and current_block[-1] == "":
                        current_block.pop()
                    total += len(current_block)
                    current_block = []
                in_file = False
                idx += 3
                continue
            if in_file:
                current_block.append(lines[idx])
            idx += 1
        if in_file and current_block:
            total += len(current_block)
        return total

    # 3. Markdown repomix format: ## File: ... followed by fenced code block
    if any(line.startswith("## File: ") for line in lines):
        saw_file_heading = False
        in_fence = False
        fence_marker = ""
        total = 0
        for line in lines:
            if not in_fence:
                if line.startswith("## File: "):
                    saw_file_heading = True
                elif saw_file_heading and line.startswith("```"):
                    in_fence = True
                    fence_marker = line[: len(line) - len(line.lstrip("`"))]
            else:
                if line.strip() == fence_marker:
                    in_fence = False
                    saw_file_heading = False
                else:
                    total += 1
        return total

    # 4. Raw source text fallback
    return len(lines)


def _compute_distance_from_counts(
    added: int,
    deleted: int,
    left_repomix_line_count: int,
    right_repomix_line_count: int,
) -> MetricValue:
    if not is_strict_int(left_repomix_line_count) or left_repomix_line_count < 0:
        raise ValueError(
            f"left_repomix_line_count must be a non-negative int, got {left_repomix_line_count!r}"
        )
    if not is_strict_int(right_repomix_line_count) or right_repomix_line_count < 0:
        raise ValueError(
            f"right_repomix_line_count must be a non-negative int, got {right_repomix_line_count!r}"
        )
    changed = added + deleted
    denom = left_repomix_line_count + right_repomix_line_count
    if denom == 0:
        if changed == 0:
            return MetricValue.distance(0.0)
        raise ValueError(
            f"Code diff has {changed} added/deleted lines but repomix line sum is 0 "
            "(inconsistent source scope; refusing to clamp)"
        )
    if changed > denom:
        raise ValueError(
            f"Code diff changed lines ({changed}) exceed repomix line sum ({denom}) "
            "(inconsistent source scope; refusing to clamp)"
        )
    return MetricValue.distance(changed / denom)


def compute_code_diff_distance(
    code_diff: str,
    left_repomix_line_count: int,
    right_repomix_line_count: int,
) -> MetricValue:
    """Compute normalized code-change ratio distance: `d_code = (A + D) / (L_left + L_right)`.

    Returns `MetricValue.distance(0.0)` when both sides are empty and unchanged.
    Raises `ValueError` (never clamps) when denominator is 0 with non-zero changes,
    or when `A + D > L_left + L_right`.
    """
    added, deleted = count_code_diff_added_deleted_lines(code_diff)
    return _compute_distance_from_counts(
        added, deleted, left_repomix_line_count, right_repomix_line_count
    )


def _require_code_diff_data(run: AIInfraExecResult) -> ExecutedCodeDiffData:
    if run.code_diff is None:
        raise ValueError(
            "AIInfraExecResult has no_code_diff (None), but executed_code_line_difference "
            "requires ExecutedCodeDiffData(code_diff, repomix_line_count)"
        )
    if not isinstance(run.code_diff, ExecutedCodeDiffData):
        raise TypeError(
            f"AIInfraExecResult.code_diff must be ExecutedCodeDiffData, "
            f"got {type(run.code_diff).__name__}"
        )
    return run.code_diff


def extract_executed_code_diff_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Extract `(repomix_line_count, code_diff)` per run as `ComparableFeature.seq_feature`."""
    del extra_data_root_dir
    flat_runs, index_case = flatten_compare_case(case)
    features: list[ComparableFeature] = []
    for run in flat_runs:
        data = _require_code_diff_data(run)
        features.append(ComparableFeature.seq_feature((data.repomix_line_count, data.code_diff)))
    return unflatten_compare_case(features, index_case)


def _unpack_code_diff_feature(
    feat: ComparableFeature,
    *,
    index: int,
) -> tuple[int, str]:
    if not isinstance(feat, ComparableFeature) or feat.tag != "seq_feature":
        raise TypeError(
            f"executed_code_line_difference sample {index} must be seq_feature, "
            f"got {type(feat).__name__}"
        )
    seq = feat.value
    if not isinstance(seq, tuple) or len(seq) != 2:
        raise ValueError(
            f"executed_code_line_difference sample {index} must hold "
            "(repomix_line_count: int, code_diff: str)"
        )
    line_count, diff_text = seq
    if not is_strict_int(line_count) or line_count < 0:
        raise ValueError(
            f"executed_code_line_difference sample {index} repomix_line_count must be "
            f"non-negative int, got {line_count!r}"
        )
    if not isinstance(diff_text, str):
        raise TypeError(
            f"executed_code_line_difference sample {index} code_diff must be str, "
            f"got {type(diff_text).__name__}"
        )
    return line_count, diff_text


def _pairwise_code_diff_distance(
    left_lines: int,
    left_diff: str,
    right_lines: int,
    right_diff: str,
) -> MetricValue:
    left_add, left_del = count_code_diff_added_deleted_lines(left_diff)
    right_add, right_del = count_code_diff_added_deleted_lines(right_diff)
    left_changed = left_add + left_del
    right_changed = right_add + right_del

    if left_changed == 0 and right_changed == 0:
        return _compute_distance_from_counts(0, 0, left_lines, right_lines)
    if left_changed == 0:
        return _compute_distance_from_counts(right_add, right_del, left_lines, right_lines)
    if right_changed == 0:
        return _compute_distance_from_counts(left_add, left_del, left_lines, right_lines)

    if Counter(_iter_diff_changes(left_diff)) == Counter(_iter_diff_changes(right_diff)):
        return _compute_distance_from_counts(0, 0, left_lines, right_lines)

    raise ValueError(
        "Cannot derive exact pairwise diff when both compared runs carry distinct non-empty "
        "code_diff texts; provide an explicit pair_diff_resolver via "
        "make_executed_code_diff_metric(pair_diff_resolver=...) so the diff matches the "
        "compared pair directly."
    )


def calc_executed_code_line_difference(features: Sequence[ComparableFeature]) -> MetricValue:
    """Compute normalized code-change ratio distance across 2 or N >= 2 runs.

    - For 2 samples: returns `d_code = (A + D) / (L_0 + L_1)` as `MetricValue.distance`.
    - For N > 2 samples: returns equal-weighted mean of `d_code` across all unordered pairs
      `0 <= i < j < N`.
    """
    n = len(features)
    if n < 2:
        raise ValueError(f"executed_code_line_difference requires at least 2 samples, got {n}")

    unpacked = [_unpack_code_diff_feature(feat, index=idx) for idx, feat in enumerate(features)]
    pair_values: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = _pairwise_code_diff_distance(
                unpacked[i][0],
                unpacked[i][1],
                unpacked[j][0],
                unpacked[j][1],
            )
            pair_values.append(dist.value)

    mean_dist = math.fsum(pair_values) / len(pair_values)
    if mean_dist < 0.0 and mean_dist > -1e-12:
        mean_dist = 0.0
    elif mean_dist > 1.0 and mean_dist < 1.0 + 1e-12:
        mean_dist = 1.0
    return MetricValue.distance(mean_dist)


PairDiffResolver = Callable[[AIInfraExecResult, AIInfraExecResult], str]


def make_executed_code_diff_metric(
    *,
    pair_diff_resolver: PairDiffResolver | None = None,
) -> MetricFunction:
    """Build the `MetricFunction` for `executed_code_line_difference`.

    When `pair_diff_resolver` is supplied, the extractor invokes
    `pair_diff_resolver(run_i, run_j)` for every unordered pair inside the `CompareCase`
    and computes exact `(A + D) / (L_i + L_j)` from that pair's diff.
    """
    if pair_diff_resolver is None:
        return MetricFunction(
            extractor=extract_executed_code_diff_feature,
            calc_metric=calc_executed_code_line_difference,
        )

    def _extract_with_pair_resolver(
        case: CompareCase[AIInfraExecResult],
        extra_data_root_dir: str,
    ) -> CompareCase[ComparableFeature]:
        del extra_data_root_dir
        flat_runs, index_case = flatten_compare_case(case)
        line_counts = [_require_code_diff_data(r).repomix_line_count for r in flat_runs]
        n = len(flat_runs)
        encoded_features: list[ComparableFeature] = []
        for i in range(n):
            diffs_from_i: dict[str, str] = {}
            for j in range(i + 1, n):
                diff_text = pair_diff_resolver(flat_runs[i], flat_runs[j])
                if not isinstance(diff_text, str):
                    raise TypeError(
                        f"pair_diff_resolver({i}, {j}) must return str, "
                        f"got {type(diff_text).__name__}"
                    )
                diffs_from_i[str(j)] = diff_text
            encoded_features.append(
                ComparableFeature.seq_feature(
                    (i, line_counts[i], json.dumps(diffs_from_i, ensure_ascii=False))
                )
            )
        return unflatten_compare_case(encoded_features, index_case)

    def _calc_with_pair_resolver(features: Sequence[ComparableFeature]) -> MetricValue:
        n = len(features)
        if n < 2:
            raise ValueError(
                f"executed_code_line_difference requires at least 2 samples, got {n}"
            )
        decoded: list[tuple[int, int, dict[str, str]]] = []
        for idx, feat in enumerate(features):
            if not isinstance(feat, ComparableFeature) or feat.tag != "seq_feature":
                raise TypeError(
                    f"executed_code_line_difference sample {idx} must be seq_feature"
                )
            seq = feat.value
            if not isinstance(seq, tuple) or len(seq) != 3:
                raise ValueError(
                    f"executed_code_line_difference sample {idx} must contain "
                    "(run_idx, repomix_line_count, pair_diffs_json)"
                )
            run_idx, line_count, diffs_json = seq
            if not is_strict_int(run_idx) or not is_strict_int(line_count) or line_count < 0:
                raise ValueError(f"Invalid encoded code-diff header at sample {idx}")
            if not isinstance(diffs_json, str):
                raise TypeError(f"Invalid encoded pair_diffs_json at sample {idx}")
            parsed_map = json.loads(diffs_json)
            if not isinstance(parsed_map, dict):
                raise ValueError(f"Invalid pair_diffs map at sample {idx}")
            decoded.append((run_idx, line_count, parsed_map))

        pair_values: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                idx_a, lines_a, map_a = decoded[i]
                idx_b, lines_b, map_b = decoded[j]
                if idx_a < idx_b:
                    diff_text = map_a[str(idx_b)]
                    dist = compute_code_diff_distance(diff_text, lines_a, lines_b)
                else:
                    diff_text = map_b[str(idx_a)]
                    dist = compute_code_diff_distance(diff_text, lines_b, lines_a)
                pair_values.append(dist.value)

        mean_dist = math.fsum(pair_values) / len(pair_values)
        if mean_dist < 0.0 and mean_dist > -1e-12:
            mean_dist = 0.0
        elif mean_dist > 1.0 and mean_dist < 1.0 + 1e-12:
            mean_dist = 1.0
        return MetricValue.distance(mean_dist)

    return MetricFunction(
        extractor=_extract_with_pair_resolver,
        calc_metric=_calc_with_pair_resolver,
    )


def extract_executed_code_diff_line_count_feature(
    case: CompareCase[AIInfraExecResult],
    extra_data_root_dir: str,
) -> CompareCase[ComparableFeature]:
    """Optional scalar extractor returning total added+deleted line count (`int_feature`)."""
    del extra_data_root_dir
    flat_runs, index_case = flatten_compare_case(case)
    features: list[ComparableFeature] = []
    for run in flat_runs:
        data = _require_code_diff_data(run)
        added, deleted = count_code_diff_added_deleted_lines(data.code_diff)
        features.append(ComparableFeature.int_feature(added + deleted, unit="lines"))
    return unflatten_compare_case(features, index_case)
