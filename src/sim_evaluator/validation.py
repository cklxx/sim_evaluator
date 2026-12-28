"""Runtime input validation (`ValidateEvaluationInputs`) per rev 3075 thread-aligned spec."""

from __future__ import annotations

import math
import posixpath
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_MATCHER_NAMES,
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    EvaluatorSpec,
    MetricFunction,
    MetricId,
    MetricValue,
    MultiRun,
    NsysData,
    NsysRowId,
    ValidationResult,
    is_strict_int,
    is_strict_number,
    is_valid_thread_id,
)

WEIGHT_SUM_ABS_TOL = 1e-9


def normalize_relative_path(raw_path: str, *, field_name: str) -> str:
    """Validate and normalize a relative file path without allowing parent traversal."""
    if not isinstance(raw_path, str):
        raise ValueError(f"{field_name} must be a str, got {type(raw_path).__name__}")
    stripped = raw_path.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    if "\\" in raw_path:
        raise ValueError(f"{field_name} must use POSIX '/' separators, got {raw_path!r}")
    if PurePosixPath(raw_path).is_absolute() or Path(raw_path).is_absolute():
        raise ValueError(f"{field_name} must be a relative path, got {raw_path!r}")
    normalized = posixpath.normpath(raw_path)
    if normalized in (".", "..") or normalized.startswith("../") or normalized.startswith("/"):
        raise ValueError(f"{field_name} must stay within root dir, got {raw_path!r}")
    return normalized


def validate_metric_id(metric_id: object, *, position: str) -> str | None:
    """Return an error string if metric_id is invalid, else None."""
    if not isinstance(metric_id, str) or not metric_id.strip():
        return f"{position} must be a non-empty string"
    if metric_id.startswith("$"):
        return f"{position} must not start with '$': {metric_id!r}"
    if metric_id != metric_id.strip():
        return f"{position} must not have leading/trailing whitespace: {metric_id!r}"
    return None


def validate_evaluation_inputs(
    result: MultiRun[AIInfraExecResult],
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction] | None = None,
) -> ValidationResult:
    """Validate `MultiRun[AIInfraExecResult]`, `EvaluatorSpec`, and `EvaluatorMethods`.

    Returns ``ValidationResult.ok()`` if all pre-matching runtime constraints hold,
    or ``ValidationResult.err(reason)`` describing the first detected violation.
    """
    if not isinstance(result, MultiRun):
        return ValidationResult.err(
            f"result must be MultiRun[AIInfraExecResult], got {type(result).__name__}"
        )
    if not isinstance(spec, EvaluatorSpec):
        return ValidationResult.err(f"spec must be EvaluatorSpec, got {type(spec).__name__}")

    n_gt = len(result.ground_truth)
    n_sim = len(result.simulated)
    if n_gt != n_sim:
        return ValidationResult.err(
            f"ground_truth and simulated must have equal length, got {n_gt} and {n_sim}"
        )
    if n_sim < 2:
        return ValidationResult.err(
            f"ground_truth and simulated must each have at least 2 runs (N >= 2), got N={n_sim}"
        )

    for group_name, runs in (
        ("ground_truth", result.ground_truth),
        ("simulated", result.simulated),
    ):
        for idx, run in enumerate(runs):
            loc = f"{group_name}[{idx}]"
            if not isinstance(run, AIInfraExecResult):
                return ValidationResult.err(
                    f"{loc} must be AIInfraExecResult, got {type(run).__name__}"
                )
            if not isinstance(run.callwatch, CallwatchData):
                return ValidationResult.err(
                    f"{loc}.callwatch must be CallwatchData, got {type(run.callwatch).__name__}"
                )
            for tid, tdata in run.callwatch.thread_id2stack_sets.items():
                if not is_valid_thread_id(tid):
                    return ValidationResult.err(
                        f"{loc}.callwatch contains invalid ThreadId {tid!r}"
                    )
                if not isinstance(tdata, CallwatchThreadData):
                    return ValidationResult.err(
                        f"{loc}.callwatch[{tid!r}] must be CallwatchThreadData"
                    )
                for skey, cnt in tdata.stack_counts.items():
                    if not isinstance(skey, str) or not skey:
                        return ValidationResult.err(
                            f"{loc}.callwatch[{tid!r}] has invalid stack key {skey!r}"
                        )
                    if not is_strict_int(cnt) or cnt < 1:
                        return ValidationResult.err(
                            f"{loc}.callwatch[{tid!r}][{skey!r}] count must be positive int"
                        )
                if dict(Counter(tdata.stack_seq)) != dict(tdata.stack_counts):
                    return ValidationResult.err(
                        f"{loc}.callwatch[{tid!r}] stack_seq counts disagree with stack_counts"
                    )

            if not isinstance(run.nsys, NsysData):
                return ValidationResult.err(
                    f"{loc}.nsys must be NsysData, got {type(run.nsys).__name__}"
                )
            for row_id, seq in run.nsys.row2timeline_data.items():
                if not isinstance(row_id, NsysRowId):
                    return ValidationResult.err(
                        f"{loc}.nsys contains invalid row key {row_id!r}"
                    )
                for ev_idx, ev in enumerate(seq):
                    if not isinstance(ev, str) or not ev:
                        return ValidationResult.err(
                            f"{loc}.nsys[{row_id!r}][{ev_idx}] must be non-empty str"
                        )

    if len(spec.metric_ids) == 0:
        return ValidationResult.err("spec.metric_ids must be non-empty")
    if len(spec.metric_ids) != len(spec.weights):
        return ValidationResult.err(
            f"spec.weights length ({len(spec.weights)}) must equal "
            f"spec.metric_ids length ({len(spec.metric_ids)})"
        )

    seen_metric_ids: set[str] = set()
    for idx, metric_id in enumerate(spec.metric_ids):
        err = validate_metric_id(metric_id, position=f"spec.metric_ids[{idx}]")
        if err is not None:
            return ValidationResult.err(err)
        if metric_id in seen_metric_ids:
            return ValidationResult.err(
                f"Duplicate metric_id {metric_id!r} at spec.metric_ids[{idx}]"
            )
        seen_metric_ids.add(metric_id)

    clean_weights: list[float] = []
    for idx, weight in enumerate(spec.weights):
        if not is_strict_number(weight):
            return ValidationResult.err(
                f"spec.weights[{idx}] must be a finite non-negative number, "
                f"got {type(weight).__name__}"
            )
        fweight = float(weight)
        if not math.isfinite(fweight) or fweight < 0.0:
            return ValidationResult.err(
                f"spec.weights[{idx}] must be finite and non-negative, got {weight!r}"
            )
        clean_weights.append(fweight)

    weight_sum = math.fsum(clean_weights)
    if not math.isfinite(weight_sum) or not math.isclose(
        weight_sum, 1.0, rel_tol=0.0, abs_tol=WEIGHT_SUM_ABS_TOL
    ):
        return ValidationResult.err(
            f"spec.weights must sum to 1.0 (within {WEIGHT_SUM_ABS_TOL}), got {weight_sum!r}"
        )

    if methods is not None:
        if not isinstance(methods, Mapping):
            return ValidationResult.err(
                f"methods must be a mapping or EvaluatorMethods, got {type(methods).__name__}"
            )
        for metric_id in spec.metric_ids:
            if metric_id not in methods:
                return ValidationResult.err(
                    f"spec.metric_ids entry {metric_id!r} is not registered in methods"
                )
            metric_fn = methods[metric_id]
            if not isinstance(metric_fn, MetricFunction):
                return ValidationResult.err(
                    f"methods[{metric_id!r}] must be MetricFunction, "
                    f"got {type(metric_fn).__name__}"
                )
            matcher = metric_fn.thread_matcher
            if matcher is not None:
                if isinstance(matcher, str):
                    if matcher not in BUILTIN_THREAD_MATCHER_NAMES:
                        return ValidationResult.err(
                            f"methods[{metric_id!r}].thread_matcher {matcher!r} is not a valid "
                            f"built-in ThreadMatcher ({sorted(BUILTIN_THREAD_MATCHER_NAMES)})"
                        )
                elif not callable(matcher):
                    return ValidationResult.err(
                        f"methods[{metric_id!r}].thread_matcher must be built-in name, callable, "
                        "or None"
                    )
            calc = metric_fn.calc_metric
            if isinstance(calc, str):
                if calc not in BUILTIN_CALC_METRIC_NAMES:
                    return ValidationResult.err(
                        f"methods[{metric_id!r}].calc_metric {calc!r} is not a valid "
                        f"built-in CalcMetric ({sorted(BUILTIN_CALC_METRIC_NAMES)})"
                    )
            elif not callable(calc):
                return ValidationResult.err(
                    f"methods[{metric_id!r}].calc_metric must be a built-in name or callable"
                )
            if metric_fn.missing_thread_value is not None and not isinstance(
                metric_fn.missing_thread_value, MetricValue
            ):
                return ValidationResult.err(
                    f"methods[{metric_id!r}].missing_thread_value must be MetricValue or None"
                )

    return ValidationResult.ok()
