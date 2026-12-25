"""Runtime input validation (`ValidateEvaluationInputs`) per formal spec."""

from __future__ import annotations

import math
import posixpath
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .types import (
    BUILTIN_CALC_METRIC_NAMES,
    AIInfraExecResult,
    AIInfraSimResult,
    CallwatchData,
    EvaluatorSpec,
    ExecutedCodeDiffData,
    MetricFunction,
    MetricId,
    NsysData,
    ValidationResult,
    is_strict_int,
    is_strict_number,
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
        raise ValueError(
            f"{field_name} must stay within extra_data_root_dir, got {raw_path!r}"
        )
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
    result: AIInfraSimResult,
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction] | None = None,
) -> ValidationResult:
    """Validate AIInfraSimResult, EvaluatorSpec, and (optionally) EvaluatorMethods coverage.

    Returns ``ValidationResult.ok()`` if all pre-extraction runtime constraints hold,
    or ``ValidationResult.err(reason)`` describing the first detected violation.
    """
    if not isinstance(result, AIInfraSimResult):
        return ValidationResult.err(
            f"result must be AIInfraSimResult, got {type(result).__name__}"
        )
    if not isinstance(spec, EvaluatorSpec):
        return ValidationResult.err(
            f"spec must be EvaluatorSpec, got {type(spec).__name__}"
        )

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

    seen_callwatch_paths: dict[str, str] = {}
    seen_nsys_paths: dict[str, str] = {}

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
            if not isinstance(run.nsys, NsysData):
                return ValidationResult.err(
                    f"{loc}.nsys must be NsysData, got {type(run.nsys).__name__}"
                )
            if run.code_diff is not None:
                if not isinstance(run.code_diff, ExecutedCodeDiffData):
                    return ValidationResult.err(
                        f"{loc}.code_diff must be ExecutedCodeDiffData or None, "
                        f"got {type(run.code_diff).__name__}"
                    )
                if not isinstance(run.code_diff.code_diff, str):
                    return ValidationResult.err(
                        f"{loc}.code_diff.code_diff must be str, "
                        f"got {type(run.code_diff.code_diff).__name__}"
                    )
                if (
                    not is_strict_int(run.code_diff.repomix_line_count)
                    or run.code_diff.repomix_line_count < 0
                ):
                    return ValidationResult.err(
                        f"{loc}.code_diff.repomix_line_count must be a non-negative int, "
                        f"got {run.code_diff.repomix_line_count!r}"
                    )

            try:
                cw_norm = normalize_relative_path(
                    run.callwatch.relative_file_path,
                    field_name=f"{loc}.callwatch.relative_file_path",
                )
            except ValueError as exc:
                return ValidationResult.err(str(exc))

            if cw_norm in seen_callwatch_paths:
                return ValidationResult.err(
                    f"Duplicate callwatch relative_file_path {cw_norm!r} at {loc} "
                    f"(already used by {seen_callwatch_paths[cw_norm]})"
                )
            seen_callwatch_paths[cw_norm] = loc

            try:
                nsys_norm = normalize_relative_path(
                    run.nsys.relative_file_path,
                    field_name=f"{loc}.nsys.relative_file_path",
                )
            except ValueError as exc:
                return ValidationResult.err(str(exc))

            if nsys_norm in seen_nsys_paths:
                return ValidationResult.err(
                    f"Duplicate nsys relative_file_path {nsys_norm!r} at {loc} "
                    f"(already used by {seen_nsys_paths[nsys_norm]})"
                )
            seen_nsys_paths[nsys_norm] = loc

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
            if not callable(metric_fn.extractor):
                return ValidationResult.err(
                    f"methods[{metric_id!r}].extractor must be callable"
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

    return ValidationResult.ok()
