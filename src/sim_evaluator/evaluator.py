"""Top-level thread-aligned evaluation engine (`EvaluateGeneralMetrics`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .metrics import (
    dot,
    featurewise_gini,
    scalar_cv,
    scalar_mean,
    scalar_stddev,
    structural_diff,
    summarize_metric_values,
)
from .registry import resolve_thread_feature_getter
from .rp_expr_adapter import RpExprAdapter
from .thread_matching import (
    match_thread_by_nsys_timeline,
    match_thread_by_stack_seq,
    match_thread_by_stack_set,
    validate_matched_thread_matrix,
)
from .types import (
    DEFAULT_THREAD_MATCHER_NAME,
    AIInfraExecResult,
    CalcMetric,
    ComparableFeature,
    EvaluationOutcome,
    EvaluationReport,
    EvaluatorSpec,
    MatchedThreadMatrix,
    MetricEvaluation,
    MetricFunction,
    MetricId,
    MetricRunSample,
    MetricStatistics,
    MetricValue,
    MultiRun,
    MultiSetFeature,
    SeqFeature,
    ThreadFeatureGetter,
    ThreadId,
    ThreadMatcher,
    TotalScoreSamples,
)
from .validation import validate_evaluation_inputs


@dataclass(frozen=True)
class _PerMetricIntermediate:
    metric_id: MetricId
    ground_truth_value: MetricValue
    simulated_value: MetricValue
    comparison_runs: tuple[MetricRunSample, ...]
    comparison_statistics: MetricStatistics
    matched_threads: MatchedThreadMatrix
    ground_truth_thread_values: tuple[MetricValue | None, ...]
    simulated_thread_values: tuple[MetricValue | None, ...]
    ground_truth_scalar_mean: float | None
    simulated_scalar_mean: float | None


def _validate_feature_list(
    features: Sequence[ComparableFeature],
    *,
    expected_len: int,
    context: str,
) -> tuple[str, tuple[ComparableFeature, ...]]:
    if len(features) != expected_len:
        raise ValueError(
            f"{context}: expected {expected_len} features, got {len(features)}"
        )
    if expected_len < 2:
        raise ValueError(f"{context}: requires at least 2 features, got {expected_len}")

    validated: list[ComparableFeature] = []
    branch_tag: str | None = None
    for idx, feat in enumerate(features):
        if not isinstance(feat, ComparableFeature):
            raise TypeError(
                f"{context}[{idx}]: expected ComparableFeature, got {type(feat).__name__}"
            )
        if branch_tag is None:
            branch_tag = feat.tag
        elif feat.tag != branch_tag:
            raise ValueError(
                f"{context}[{idx}]: inconsistent ComparableFeature branch "
                f"(expected {branch_tag!r}, got {feat.tag!r})"
            )
        validated.append(feat)

    assert branch_tag is not None
    return branch_tag, tuple(validated)


def _invoke_calc_metric(
    calc_metric: CalcMetric,
    features: Sequence[ComparableFeature],
    *,
    context: str,
    rp_expr_adapter: RpExprAdapter | None,
) -> MetricValue:
    branch_tag, validated = _validate_feature_list(
        features, expected_len=len(features), context=context
    )

    if isinstance(calc_metric, str):
        if calc_metric == "FeaturewiseGini":
            if branch_tag != "set_feature":
                raise ValueError(
                    f"{context}: FeaturewiseGini requires 'set_feature', got {branch_tag!r}"
                )
            unpacked_sets: list[MultiSetFeature[str | int]] = []
            for feat in validated:
                assert isinstance(feat.value, MultiSetFeature)
                unpacked_sets.append(feat.value)
            return featurewise_gini(unpacked_sets)
        if calc_metric == "StructuralDiff":
            if branch_tag != "seq_feature":
                raise ValueError(
                    f"{context}: StructuralDiff requires 'seq_feature', got {branch_tag!r}"
                )
            unpacked_seqs: list[SeqFeature] = []
            for feat in validated:
                assert isinstance(feat.value, tuple)
                unpacked_seqs.append(feat.value)
            return structural_diff(
                unpacked_seqs,
                gini=featurewise_gini,
                adapter=rp_expr_adapter,
            )
        if calc_metric == "ScalarStddev":
            if branch_tag not in ("int_feature", "float_feature"):
                raise ValueError(
                    f"{context}: ScalarStddev requires 'int_feature' or 'float_feature', "
                    f"got {branch_tag!r}"
                )
            return scalar_stddev(validated)
        if calc_metric == "ScalarCV":
            if branch_tag not in ("int_feature", "float_feature"):
                raise ValueError(
                    f"{context}: ScalarCV requires 'int_feature' or 'float_feature', "
                    f"got {branch_tag!r}"
                )
            return scalar_cv(validated)
        raise ValueError(f"{context}: unsupported built-in CalcMetric {calc_metric!r}")

    raw_result = calc_metric(validated)
    if not isinstance(raw_result, MetricValue):
        raise TypeError(
            f"{context}: custom metric must return MetricValue, "
            f"got {type(raw_result).__name__}"
        )
    return raw_result


def _select_best_candidate(candidates: Sequence[MetricValue]) -> tuple[int, MetricValue]:
    """Select the best candidate by `MetricValue.tag`; break ties by smallest index."""
    best_idx = 0
    best_val = candidates[0]
    for idx in range(1, len(candidates)):
        cand = candidates[idx]
        if best_val.prefers_smaller:
            if cand.value < best_val.value:
                best_idx = idx
                best_val = cand
        else:
            if cand.value > best_val.value:
                best_idx = idx
                best_val = cand
    return best_idx, best_val


def _resolve_matched_threads(
    matcher: ThreadMatcher,
    result: MultiRun[AIInfraExecResult],
    *,
    cache: dict[str, MatchedThreadMatrix],
    rp_expr_adapter: RpExprAdapter | None,
) -> MatchedThreadMatrix:
    if matcher is None:
        key: str = DEFAULT_THREAD_MATCHER_NAME
        if key not in cache:
            cache[key] = match_thread_by_stack_set(result)
        matrix = cache[key]
    elif isinstance(matcher, str):
        if matcher not in cache:
            if matcher == "MatchThreadByStackSet":
                cache[matcher] = match_thread_by_stack_set(result)
            elif matcher == "MatchThreadByStackSeq":
                cache[matcher] = match_thread_by_stack_seq(
                    result, rp_expr_adapter=rp_expr_adapter
                )
            elif matcher == "MatchThreadByNsysTimeline":
                cache[matcher] = match_thread_by_nsys_timeline(
                    result, rp_expr_adapter=rp_expr_adapter
                )
            else:
                raise ValueError(f"Unsupported built-in ThreadMatcher {matcher!r}")
        matrix = cache[matcher]
    else:
        matrix = matcher(result)

    validate_matched_thread_matrix(matrix, result)
    return matrix


def _infer_known_metric_tag(metric_fn: MetricFunction) -> tuple[str | None, str | None]:
    """Return `(tag, unit)` known a priori before evaluating any complete thread column."""
    if metric_fn.missing_thread_value is not None:
        return metric_fn.missing_thread_value.tag, metric_fn.missing_thread_value.unit
    calc = metric_fn.calc_metric
    if isinstance(calc, str):
        if calc in ("FeaturewiseGini", "StructuralDiff"):
            return "distance", None
        if calc == "ScalarCV":
            return "smaller_is_better", None
        if calc == "ScalarStddev":
            return "smaller_is_better", None
    return None, None


def _resolve_missing_penalty(
    metric_id: MetricId,
    metric_fn: MetricFunction,
    *,
    observed_tag: str | None,
    observed_unit: str | None,
) -> MetricValue:
    """Resolve the penalty `MetricValue` for a partially missing thread column."""
    if metric_fn.missing_thread_value is not None:
        mv = metric_fn.missing_thread_value
        if observed_tag is not None and (mv.tag != observed_tag or mv.unit != observed_unit):
            raise ValueError(
                f"metric {metric_id!r}: missing_thread_value ({mv.tag!r}, {mv.unit!r}) "
                f"mismatches metric ({observed_tag!r}, {observed_unit!r})"
            )
        return mv

    tag = observed_tag
    if tag is None and isinstance(metric_fn.calc_metric, str):
        if metric_fn.calc_metric in ("FeaturewiseGini", "StructuralDiff"):
            tag = "distance"
        elif metric_fn.calc_metric in ("ScalarStddev", "ScalarCV"):
            tag = "smaller_is_better"

    if tag == "distance":
        return MetricValue.distance(1.0)
    if tag == "similarity":
        return MetricValue.similarity(0.0)
    if tag in ("bigger_is_better", "smaller_is_better"):
        raise ValueError(
            f"metric {metric_id!r}: missing thread encountered for {tag!r} metric "
            "without a predefined missing_thread_value"
        )
    raise ValueError(
        f"metric {metric_id!r}: cannot determine missing-thread score because no complete "
        "thread column established a bounded tag and no missing_thread_value was provided"
    )


def _extract_group_feature_matrix(
    runs: Sequence[AIInfraExecResult],
    tid_rows: Sequence[tuple[ThreadId | None, ...]],
    getter: ThreadFeatureGetter,
    *,
    metric_id: MetricId,
    group_name: str,
) -> tuple[list[list[ComparableFeature | None]], str | None]:
    """Return `col -> [feat_run_0, ..., feat_run_{N-1}]` plus observed feature branch tag."""
    n = len(runs)
    k = len(tid_rows[0]) if n > 0 else 0
    cols: list[list[ComparableFeature | None]] = []
    observed_branch: str | None = None

    for c in range(k):
        col_feats: list[ComparableFeature | None] = []
        for r in range(n):
            tid = tid_rows[r][c]
            if tid is None:
                col_feats.append(None)
                continue
            feat = getter(runs[r], tid)
            if feat is not None:
                if not isinstance(feat, ComparableFeature):
                    raise TypeError(
                        f"metric {metric_id!r} {group_name}[{r}] col {c}: "
                        f"expected ComparableFeature or None, got {type(feat).__name__}"
                    )
                if observed_branch is None:
                    observed_branch = feat.tag
                elif feat.tag != observed_branch:
                    raise ValueError(
                        f"metric {metric_id!r} {group_name}[{r}] col {c}: "
                        f"inconsistent feature branch {feat.tag!r} vs {observed_branch!r}"
                    )
            col_feats.append(feat)
        cols.append(col_feats)

    return cols, observed_branch


def _evaluate_single_metric(
    *,
    metric_id: MetricId,
    metric_fn: MetricFunction,
    result: MultiRun[AIInfraExecResult],
    matcher_cache: dict[str, MatchedThreadMatrix],
    rp_expr_adapter: RpExprAdapter | None,
) -> _PerMetricIntermediate:
    n = len(result.simulated)
    matched = _resolve_matched_threads(
        metric_fn.thread_matcher,
        result,
        cache=matcher_cache,
        rp_expr_adapter=rp_expr_adapter,
    )
    k = matched.num_columns
    getter = resolve_thread_feature_getter(metric_id, metric_fn)

    gt_cols, gt_branch = _extract_group_feature_matrix(
        result.ground_truth,
        matched.thread_id_matrix.ground_truth,
        getter,
        metric_id=metric_id,
        group_name="ground_truth",
    )
    sim_cols, sim_branch = _extract_group_feature_matrix(
        result.simulated,
        matched.thread_id_matrix.simulated,
        getter,
        metric_id=metric_id,
        group_name="simulated",
    )
    if gt_branch is not None and sim_branch is not None and gt_branch != sim_branch:
        raise ValueError(
            f"metric {metric_id!r}: feature branch mismatch between ground_truth "
            f"({gt_branch!r}) and simulated ({sim_branch!r})"
        )
    feature_branch = gt_branch or sim_branch
    is_scalar_metric = feature_branch in ("int_feature", "float_feature")

    # Track consistent MetricValue (tag, unit) across all complete calculations
    known_tag, known_unit = _infer_known_metric_tag(metric_fn)
    observed_tag: str | None = known_tag
    observed_unit: str | None = known_unit
    has_observed_unit: bool = metric_fn.missing_thread_value is not None or (
        isinstance(metric_fn.calc_metric, str)
        and metric_fn.calc_metric in ("FeaturewiseGini", "StructuralDiff", "ScalarCV")
    )

    def _record_value(val: MetricValue, *, where: str) -> MetricValue:
        nonlocal observed_tag, observed_unit, has_observed_unit
        if observed_tag is None:
            observed_tag = val.tag
            observed_unit = val.unit
            has_observed_unit = True
        else:
            if val.tag != observed_tag:
                raise ValueError(
                    f"metric {metric_id!r} ({where}): inconsistent MetricValue tag "
                    f"{val.tag!r} vs {observed_tag!r}"
                )
            if not has_observed_unit:
                observed_unit = val.unit
                has_observed_unit = True
            elif val.unit != observed_unit:
                raise ValueError(
                    f"metric {metric_id!r} ({where}): inconsistent MetricValue unit "
                    f"{val.unit!r} vs {observed_unit!r}"
                )
        return val

    # Pass 1: Evaluate all complete thread columns first so tag & unit are established
    gt_complete_vals: dict[int, MetricValue] = {}
    gt_incomplete_cols: set[int] = set()
    gt_col_scalar_means: list[float] = []
    for c in range(k):
        feats = gt_cols[c]
        if all(f is None for f in feats):
            continue
        if all(f is not None for f in feats):
            clean = [f for f in feats if f is not None]
            val = _invoke_calc_metric(
                metric_fn.calc_metric,
                clean,
                context=f"metric {metric_id!r} ground_truth col {c}",
                rp_expr_adapter=rp_expr_adapter,
            )
            gt_complete_vals[c] = _record_value(val, where=f"ground_truth col {c}")
            if is_scalar_metric:
                gt_col_scalar_means.append(scalar_mean(clean).value)
        else:
            gt_incomplete_cols.add(c)

    sim_complete_vals: dict[int, MetricValue] = {}
    sim_incomplete_cols: set[int] = set()
    sim_col_scalar_means: list[float] = []
    for c in range(k):
        feats = sim_cols[c]
        if all(f is None for f in feats):
            continue
        if all(f is not None for f in feats):
            clean = [f for f in feats if f is not None]
            val = _invoke_calc_metric(
                metric_fn.calc_metric,
                clean,
                context=f"metric {metric_id!r} simulated col {c}",
                rp_expr_adapter=rp_expr_adapter,
            )
            sim_complete_vals[c] = _record_value(val, where=f"simulated col {c}")
            if is_scalar_metric:
                sim_col_scalar_means.append(scalar_mean(clean).value)
        else:
            sim_incomplete_cols.add(c)

    pair_complete_vals: dict[tuple[int, int, int], MetricValue] = {}
    pair_incomplete_keys: set[tuple[int, int, int]] = set()
    for sim_idx in range(n):
        for gt_idx in range(n):
            for c in range(k):
                gf = gt_cols[c][gt_idx]
                sf = sim_cols[c][sim_idx]
                if gf is None and sf is None:
                    continue
                if gf is not None and sf is not None:
                    val = _invoke_calc_metric(
                        metric_fn.calc_metric,
                        (gf, sf),
                        context=f"metric {metric_id!r} sim[{sim_idx}] vs gt[{gt_idx}] col {c}",
                        rp_expr_adapter=rp_expr_adapter,
                    )
                    pair_complete_vals[(sim_idx, gt_idx, c)] = _record_value(
                        val, where=f"sim[{sim_idx}] vs gt[{gt_idx}] col {c}"
                    )
                else:
                    pair_incomplete_keys.add((sim_idx, gt_idx, c))

    # Resolve missing-thread penalty if ANY incomplete column exists anywhere
    missing_penalty: MetricValue | None = None
    if gt_incomplete_cols or sim_incomplete_cols or pair_incomplete_keys:
        missing_penalty = _resolve_missing_penalty(
            metric_id,
            metric_fn,
            observed_tag=observed_tag,
            observed_unit=observed_unit if has_observed_unit else None,
        )
        _record_value(missing_penalty, where="missing_thread_penalty")

    def _zero_threads_default(where: str) -> MetricValue:
        if observed_tag == "distance" or (
            isinstance(metric_fn.calc_metric, str)
            and metric_fn.calc_metric in ("FeaturewiseGini", "StructuralDiff")
        ):
            return _record_value(MetricValue.distance(0.0), where=where)
        raise ValueError(
            f"metric {metric_id!r} ({where}): no active thread columns available "
            f"for non-distance metric"
        )

    # Assemble ground_truth thread values and group mean
    gt_thread_vals: list[MetricValue | None] = []
    gt_active_vals: list[MetricValue] = []
    for c in range(k):
        if c in gt_complete_vals:
            v = gt_complete_vals[c]
            gt_thread_vals.append(v)
            gt_active_vals.append(v)
        elif c in gt_incomplete_cols:
            assert missing_penalty is not None
            gt_thread_vals.append(missing_penalty)
            gt_active_vals.append(missing_penalty)
        else:
            gt_thread_vals.append(None)

    gt_value = (
        summarize_metric_values(gt_active_vals).mean
        if gt_active_vals
        else _zero_threads_default("ground_truth")
    )
    gt_scalar_mean: float | None = (
        math.fsum(gt_col_scalar_means) / len(gt_col_scalar_means)
        if (is_scalar_metric and gt_col_scalar_means and not gt_incomplete_cols)
        else None
    )

    # Assemble simulated thread values and group mean
    sim_thread_vals: list[MetricValue | None] = []
    sim_active_vals: list[MetricValue] = []
    for c in range(k):
        if c in sim_complete_vals:
            v = sim_complete_vals[c]
            sim_thread_vals.append(v)
            sim_active_vals.append(v)
        elif c in sim_incomplete_cols:
            assert missing_penalty is not None
            sim_thread_vals.append(missing_penalty)
            sim_active_vals.append(missing_penalty)
        else:
            sim_thread_vals.append(None)

    sim_value = (
        summarize_metric_values(sim_active_vals).mean
        if sim_active_vals
        else _zero_threads_default("simulated")
    )
    sim_scalar_mean: float | None = (
        math.fsum(sim_col_scalar_means) / len(sim_col_scalar_means)
        if (is_scalar_metric and sim_col_scalar_means and not sim_incomplete_cols)
        else None
    )

    # Assemble N comparison runs: per-reference thread average FIRST, then select best GT run
    comparison_runs: list[MetricRunSample] = []
    for sim_idx in range(n):
        candidates: list[MetricValue] = []
        cand_thread_rows: list[tuple[MetricValue | None, ...]] = []
        for gt_idx in range(n):
            row_vals: list[MetricValue | None] = []
            active_row_vals: list[MetricValue] = []
            for c in range(k):
                key = (sim_idx, gt_idx, c)
                if key in pair_complete_vals:
                    v = pair_complete_vals[key]
                    row_vals.append(v)
                    active_row_vals.append(v)
                elif key in pair_incomplete_keys:
                    assert missing_penalty is not None
                    row_vals.append(missing_penalty)
                    active_row_vals.append(missing_penalty)
                else:
                    row_vals.append(None)
            cand_thread_rows.append(tuple(row_vals))
            cand_val = (
                summarize_metric_values(active_row_vals).mean
                if active_row_vals
                else _zero_threads_default(f"sim[{sim_idx}] vs gt[{gt_idx}]")
            )
            candidates.append(cand_val)

        best_gt_idx, best_value = _select_best_candidate(candidates)
        comparison_runs.append(
            MetricRunSample(
                simulated_index=sim_idx,
                ground_truth_index=best_gt_idx,
                candidates=tuple(candidates),
                best_value=best_value,
                candidate_thread_values=tuple(cand_thread_rows),
            )
        )

    comparison_stats = summarize_metric_values([run.best_value for run in comparison_runs])
    if comparison_stats.count != n:
        raise RuntimeError(
            f"metric {metric_id!r}: comparison_statistics count {comparison_stats.count} != {n}"
        )

    return _PerMetricIntermediate(
        metric_id=metric_id,
        ground_truth_value=gt_value,
        simulated_value=sim_value,
        comparison_runs=tuple(comparison_runs),
        comparison_statistics=comparison_stats,
        matched_threads=matched,
        ground_truth_thread_values=tuple(gt_thread_vals),
        simulated_thread_values=tuple(sim_thread_vals),
        ground_truth_scalar_mean=gt_scalar_mean,
        simulated_scalar_mean=sim_scalar_mean,
    )


def evaluate_general_metrics(
    result: MultiRun[AIInfraExecResult],
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Evaluate all metrics in `spec` over prepared multi-thread ground-truth and simulated runs.

    Any validation, thread-matching, missing-feature, compatibility, candidate, or
    aggregation failure immediately returns ``EvaluationOutcome.err(...)`` with no partial report.
    """
    validation = validate_evaluation_inputs(result, spec, methods)
    if not validation.is_ok:
        return EvaluationOutcome.err(validation.error or "Input validation failed")

    n = len(result.simulated)
    intermediates: dict[MetricId, _PerMetricIntermediate] = {}
    matcher_cache: dict[str, MatchedThreadMatrix] = {}

    try:
        for metric_id in spec.metric_ids:
            intermediates[metric_id] = _evaluate_single_metric(
                metric_id=metric_id,
                metric_fn=methods[metric_id],
                result=result,
                matcher_cache=matcher_cache,
                rp_expr_adapter=rp_expr_adapter,
            )

        weights = list(spec.weights)
        gt_total = dot(
            [intermediates[mid].ground_truth_value for mid in spec.metric_ids],
            weights,
        )
        sim_total = dot(
            [intermediates[mid].simulated_value for mid in spec.metric_ids],
            weights,
        )
        comparison_total_values = tuple(
            dot(
                [
                    intermediates[mid].comparison_runs[sim_idx].best_value
                    for mid in spec.metric_ids
                ],
                weights,
            )
            for sim_idx in range(n)
        )
        total_mean = math.fsum(comparison_total_values) / n
        total_var = math.fsum((val - total_mean) ** 2 for val in comparison_total_values) / n
        total_stddev = math.sqrt(max(0.0, total_var))
        if not math.isfinite(total_mean) or not math.isfinite(total_stddev):
            raise ValueError("Non-finite total score summary statistics")

        comparison_total_scores = TotalScoreSamples(
            values=comparison_total_values,
            mean=total_mean,
            stddev=total_stddev,
        )

        metrics_map: dict[MetricId, MetricEvaluation] = {}
        for metric_id in spec.metric_ids:
            inter = intermediates[metric_id]
            metrics_map[metric_id] = MetricEvaluation(
                metric_id=metric_id,
                ground_truth_value=inter.ground_truth_value,
                simulated_value=inter.simulated_value,
                comparison_runs=inter.comparison_runs,
                comparison_statistics=inter.comparison_statistics,
                ground_truth_total_score=gt_total,
                simulated_total_score=sim_total,
                comparison_total_scores=comparison_total_scores,
                matched_threads=inter.matched_threads,
                ground_truth_thread_values=inter.ground_truth_thread_values,
                simulated_thread_values=inter.simulated_thread_values,
                ground_truth_scalar_mean=inter.ground_truth_scalar_mean,
                simulated_scalar_mean=inter.simulated_scalar_mean,
            )

        return EvaluationOutcome.ok(EvaluationReport(spec=spec, metrics=metrics_map))
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")
