"""Runtime input validation (`ValidateEvaluationInputs`) per rev-3318 thread-aligned spec."""

from __future__ import annotations

import math
import posixpath
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_FEATURE_SELECTOR_NAMES,
    BUILTIN_THREAD_MATCHER_NAMES,
    DEFAULT_THREAD_MATCHER_NAME,
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    EvaluatorSpec,
    MetricBoundary,
    MetricFunction,
    MetricId,
    MultiRun,
    NsysData,
    NsysRowId,
    ValidationResult,
    is_strict_int,
    is_strict_number,
    is_valid_thread_id,
)

WEIGHT_SUM_ABS_TOL = 1e-9

_BUILTIN_METRIC_SELECTOR_DEFAULTS: dict[str, str] = {
    "callwatch_stack_distance": "CallwatchStackCounts",
    "callwatch_call_order_distance": "CallwatchStackSeq",
    "nsys_structure_distance": "NsysTimeline",
}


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


def _validate_metric_function_contract(
    metric_id: MetricId,
    metric_fn: MetricFunction,
) -> tuple[str | None, bool, bool]:
    """Validate a participating `MetricFunction` and return `(error, needs_cw, needs_nsys)`."""
    if not isinstance(metric_fn, MetricFunction):
        return (
            f"methods[{metric_id!r}] must be MetricFunction, got {type(metric_fn).__name__}",
            False,
            False,
        )

    matcher = metric_fn.thread_matcher
    resolved_matcher_name: str | None = None
    if matcher is None:
        resolved_matcher_name = DEFAULT_THREAD_MATCHER_NAME
    elif isinstance(matcher, str):
        if matcher not in BUILTIN_THREAD_MATCHER_NAMES:
            return (
                f"methods[{metric_id!r}].thread_matcher {matcher!r} is not a valid built-in "
                f"ThreadMatcher ({sorted(BUILTIN_THREAD_MATCHER_NAMES)})",
                False,
                False,
            )
        resolved_matcher_name = matcher
    elif not callable(matcher):
        return (
            f"methods[{metric_id!r}].thread_matcher must be built-in name, callable, or None",
            False,
            False,
        )

    calc = metric_fn.calc_metric
    if isinstance(calc, str):
        if calc not in BUILTIN_CALC_METRIC_NAMES:
            return (
                f"methods[{metric_id!r}].calc_metric {calc!r} is not a valid built-in "
                f"CalcMetric ({sorted(BUILTIN_CALC_METRIC_NAMES)})",
                False,
                False,
            )
    elif not callable(calc):
        return (
            f"methods[{metric_id!r}].calc_metric must be a built-in name or callable",
            False,
            False,
        )

    selector = metric_fn.resolved_feature_selector()
    resolved_selector_name: str | None = None
    if selector is None:
        if metric_id in _BUILTIN_METRIC_SELECTOR_DEFAULTS:
            resolved_selector_name = _BUILTIN_METRIC_SELECTOR_DEFAULTS[metric_id]
        else:
            return (
                f"methods[{metric_id!r}].feature_selector is required for non-builtin metric",
                False,
                False,
            )
    elif isinstance(selector, str):
        if selector not in BUILTIN_THREAD_FEATURE_SELECTOR_NAMES:
            return (
                f"methods[{metric_id!r}].feature_selector {selector!r} is not a valid built-in "
                f"ThreadFeatureSelector ({sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)})",
                False,
                False,
            )
        resolved_selector_name = selector
    elif not callable(selector):
        return (
            f"methods[{metric_id!r}].feature_selector must be a built-in name or callable",
            False,
            False,
        )

    if metric_fn.boundary is not None and not isinstance(metric_fn.boundary, MetricBoundary):
        return (
            f"methods[{metric_id!r}].boundary must be MetricBoundary, "
            f"got {type(metric_fn.boundary).__name__}",
            False,
            False,
        )
    boundary = metric_fn.resolved_boundary()
    if boundary is None:
        return (
            f"methods[{metric_id!r}].boundary must be an explicit MetricBoundary "
            "(fixed empty_value tag/unit and unmatched_value rule)",
            False,
            False,
        )

    # Check feature_selector <-> calc_metric compatibility
    if isinstance(calc, str) and resolved_selector_name is not None:
        if calc == "FeaturewiseGini" and resolved_selector_name != "CallwatchStackCounts":
            return (
                f"methods[{metric_id!r}]: calc_metric 'FeaturewiseGini' is incompatible with "
                f"feature_selector {resolved_selector_name!r}",
                False,
                False,
            )
        if calc == "StructuralDiff" and resolved_selector_name not in (
            "CallwatchStackSeq",
            "NsysTimeline",
        ):
            return (
                f"methods[{metric_id!r}]: calc_metric 'StructuralDiff' is incompatible with "
                f"feature_selector {resolved_selector_name!r}",
                False,
                False,
            )
        if calc in ("ScalarStddev", "ScalarCV"):
            return (
                f"methods[{metric_id!r}]: scalar calc_metric {calc!r} requires a custom "
                f"SelectThreadFeature returning int_feature/float_feature, not "
                f"{resolved_selector_name!r}",
                False,
                False,
            )

    # Check calc_metric <-> boundary compatibility
    if isinstance(calc, str):
        if calc in ("FeaturewiseGini", "StructuralDiff"):
            if boundary.empty_value.tag != "distance" or boundary.empty_value.unit is not None:
                return (
                    f"methods[{metric_id!r}]: built-in {calc!r} requires a unitless 'distance' "
                    f"MetricBoundary, got tag={boundary.empty_value.tag!r} "
                    f"unit={boundary.empty_value.unit!r}",
                    False,
                    False,
                )
        elif calc == "ScalarStddev":
            if boundary.empty_value.tag != "smaller_is_better":
                return (
                    f"methods[{metric_id!r}]: 'ScalarStddev' requires 'smaller_is_better' "
                    f"MetricBoundary, got {boundary.empty_value.tag!r}",
                    False,
                    False,
                )
        elif calc == "ScalarCV" and (
            boundary.empty_value.tag != "smaller_is_better"
            or boundary.empty_value.unit is not None
        ):
            return (
                f"methods[{metric_id!r}]: 'ScalarCV' requires unitless 'smaller_is_better' "
                f"MetricBoundary, got tag={boundary.empty_value.tag!r} "
                f"unit={boundary.empty_value.unit!r}",
                False,
                False,
            )

    needs_cw = resolved_selector_name in (
        "CallwatchStackCounts",
        "CallwatchStackSeq",
    ) or resolved_matcher_name in ("MatchThreadByStackSet", "MatchThreadByStackSeq")
    needs_nsys = (
        resolved_selector_name == "NsysTimeline"
        or resolved_matcher_name == "MatchThreadByNsysTimeline"
    )
    return None, needs_cw, needs_nsys


def validate_evaluation_inputs(
    result: MultiRun[AIInfraExecResult],
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction] | None = None,
) -> ValidationResult:
    """Validate `MultiRun[AIInfraExecResult]`, `EvaluatorSpec`, and `EvaluatorMethods` (rev 3318).

    Checks N >= 2 equal lengths, spec/weight validity, participating metric contracts
    (`feature_selector`, `thread_matcher`, `calc_metric`, `boundary`), and prepared feature
    consistency for participating metrics and matchers without running matchers or metrics.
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

    needs_cw = methods is None
    needs_nsys = methods is None
    if methods is not None:
        if not isinstance(methods, Mapping):
            return ValidationResult.err(
                f"methods must be a mapping or EvaluatorMethods, got {type(methods).__name__}"
            )
        expected_boundary_tag: str | None = None
        for metric_id in spec.metric_ids:
            if metric_id not in methods:
                return ValidationResult.err(
                    f"spec.metric_ids entry {metric_id!r} is not registered in methods"
                )
            metric_fn = methods[metric_id]
            err, m_cw, m_nsys = _validate_metric_function_contract(metric_id, metric_fn)
            if err is not None:
                return ValidationResult.err(err)
            needs_cw = needs_cw or m_cw
            needs_nsys = needs_nsys or m_nsys
            boundary = metric_fn.resolved_boundary()
            assert boundary is not None
            btag = boundary.empty_value.tag
            if expected_boundary_tag is None:
                expected_boundary_tag = btag
            elif btag != expected_boundary_tag:
                return ValidationResult.err(
                    f"Participating metrics must share the same tag for Dot: "
                    f"expected {expected_boundary_tag!r}, got {btag!r} for {metric_id!r}"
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
            if not isinstance(run.nsys, NsysData):
                return ValidationResult.err(
                    f"{loc}.nsys must be NsysData, got {type(run.nsys).__name__}"
                )

            if needs_cw:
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

            if needs_nsys:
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

            # Rev-3318 contract: source absence for any candidate thread in a required source
            # is an input contract error (must not silently turn into an unmatched nil thread).
            candidate_tids = run.candidate_thread_ids()
            if needs_cw:
                for tid in candidate_tids:
                    if tid not in run.callwatch.thread_id2stack_sets:
                        return ValidationResult.err(
                            f"{loc}: candidate thread {tid!r} missing required callwatch feature "
                            "(source absence is a contract error, not an unmatched nil thread)"
                        )
            if needs_nsys:
                nsys_tids = run.nsys.thread_timelines()
                for tid in candidate_tids:
                    if tid not in nsys_tids:
                        return ValidationResult.err(
                            f"{loc}: candidate thread {tid!r} missing required nsys feature "
                            "(source absence is a contract error, not an unmatched nil thread)"
                        )

    return ValidationResult.ok()
