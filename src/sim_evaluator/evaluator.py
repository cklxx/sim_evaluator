"""Top-level thread-aligned evaluation engine (`EvaluateGeneralMetrics`, rev 3318)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .metrics import (
    featurewise_gini,
    scalar_cv,
    scalar_mean,
    scalar_stddev,
    structural_diff,
    summarize_metric_values,
    weighted_metric_sum,
)
from .registry import resolve_thread_feature_selector
from .rp_expr_adapter import RpExprAdapter
from .thread_matching import (
    match_thread_by_nsys_timeline,
    match_thread_by_stack_seq,
    match_thread_by_stack_set,
    validate_matched_threads,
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
    MetricBoundary,
    MetricComputation,
    MetricComputationOutcome,
    MetricEvaluation,
    MetricFunction,
    MetricId,
    MetricRunSample,
    MetricValue,
    MultiRun,
    MultiSetFeature,
    SelectThreadFeature,
    SeqFeature,
    ThreadId,
    ThreadMatcher,
    TotalScoreSamples,
    WeightedMetricSum,
)
from .validation import validate_evaluation_inputs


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

    validation = validate_matched_threads(result, matrix)
    if not validation.is_ok:
        raise ValueError(validation.error or "MatchedThreadMatrix validation failed")
    return matrix


def _extract_group_feature_matrix(
    runs: Sequence[AIInfraExecResult],
    tid_rows: Sequence[tuple[ThreadId | None, ...]],
    selector: SelectThreadFeature,
    *,
    metric_id: MetricId,
    group_name: str,
) -> tuple[list[list[ComparableFeature | None]], str | None]:
    """Return `col -> [feat_run_0, ..., feat_run_{N-1}]`; `None` comes ONLY from matrix `nil`."""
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
            feat = selector(runs[r], tid)
            if feat is None:
                raise ValueError(
                    f"metric {metric_id!r} {group_name}[{r}] col {c} thread {tid!r}: "
                    "feature_selector returned None (source absence is a contract error, "
                    "not an unmatched nil thread)"
                )
            if not isinstance(feat, ComparableFeature):
                raise TypeError(
                    f"metric {metric_id!r} {group_name}[{r}] col {c}: "
                    f"expected ComparableFeature, got {type(feat).__name__}"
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


def evaluate_metric(
    result: MultiRun[AIInfraExecResult],
    metric_id: MetricId,
    method: MetricFunction,
    *,
    matcher_cache: dict[str, MatchedThreadMatrix] | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MetricComputationOutcome:
    """Match threads and compute a single metric without total scores (`EvaluateMetric`)."""
    if not isinstance(method, MetricFunction):
        return MetricComputationOutcome.err(
            f"metric {metric_id!r}: method must be MetricFunction, got {type(method).__name__}"
        )
    if method.boundary is not None and not isinstance(method.boundary, MetricBoundary):
        return MetricComputationOutcome.err(
            f"metric {metric_id!r}: method.boundary must be MetricBoundary, "
            f"got {type(method.boundary).__name__}"
        )
    boundary = method.resolved_boundary()
    if boundary is None:
        return MetricComputationOutcome.err(
            f"metric {metric_id!r}: method.boundary must be an explicit MetricBoundary"
        )
    expected_tag = boundary.empty_value.tag
    expected_unit = boundary.empty_value.unit
    cache = matcher_cache if matcher_cache is not None else {}

    def _check_boundary_compat(val: MetricValue, *, where: str) -> MetricValue:
        if val.tag != expected_tag:
            raise ValueError(
                f"metric {metric_id!r} ({where}): MetricValue tag {val.tag!r} "
                f"mismatches boundary.empty_value tag {expected_tag!r}"
            )
        if val.unit != expected_unit:
            raise ValueError(
                f"metric {metric_id!r} ({where}): MetricValue unit {val.unit!r} "
                f"mismatches boundary.empty_value unit {expected_unit!r}"
            )
        return val

    def _require_unmatched(where: str) -> MetricValue:
        if boundary.unmatched_value is None:
            raise ValueError(
                f"metric {metric_id!r} ({where}): missing thread encountered with "
                "boundary.unmatched_value=None (missing_thread_value refused by contract)"
            )
        return boundary.unmatched_value

    try:
        n = len(result.simulated)
        if len(result.ground_truth) != n or n < 2:
            raise ValueError(
                f"metric {metric_id!r}: MultiRun requires equal group sizes N >= 2, "
                f"got {len(result.ground_truth)} and {n}"
            )

        matched = _resolve_matched_threads(
            method.thread_matcher,
            result,
            cache=cache,
            rp_expr_adapter=rp_expr_adapter,
        )
        k = matched.num_columns
        selector = resolve_thread_feature_selector(metric_id, method)

        gt_cols, gt_branch = _extract_group_feature_matrix(
            result.ground_truth,
            matched.thread_id_matrix.ground_truth,
            selector,
            metric_id=metric_id,
            group_name="ground_truth",
        )
        sim_cols, sim_branch = _extract_group_feature_matrix(
            result.simulated,
            matched.thread_id_matrix.simulated,
            selector,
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

        # Ground-truth intra-group per-column evaluation
        gt_thread_vals: list[MetricValue | None] = []
        gt_active_vals: list[MetricValue] = []
        gt_col_scalar_means: list[float] = []
        gt_has_incomplete = False
        for c in range(k):
            feats = gt_cols[c]
            if all(f is None for f in feats):
                gt_thread_vals.append(None)
                continue
            if all(f is not None for f in feats):
                clean = [f for f in feats if f is not None]
                val = _check_boundary_compat(
                    _invoke_calc_metric(
                        method.calc_metric,
                        clean,
                        context=f"metric {metric_id!r} ground_truth col {c}",
                        rp_expr_adapter=rp_expr_adapter,
                    ),
                    where=f"ground_truth col {c}",
                )
                gt_thread_vals.append(val)
                gt_active_vals.append(val)
                if is_scalar_metric:
                    gt_col_scalar_means.append(scalar_mean(clean).value)
            else:
                gt_has_incomplete = True
                penalty = _require_unmatched(f"ground_truth col {c}")
                gt_thread_vals.append(penalty)
                gt_active_vals.append(penalty)

        gt_value = (
            summarize_metric_values(gt_active_vals).mean
            if gt_active_vals
            else boundary.empty_value
        )
        gt_scalar_mean: float | None = (
            math.fsum(gt_col_scalar_means) / len(gt_col_scalar_means)
            if (is_scalar_metric and gt_col_scalar_means and not gt_has_incomplete)
            else None
        )

        # Simulated intra-group per-column evaluation
        sim_thread_vals: list[MetricValue | None] = []
        sim_active_vals: list[MetricValue] = []
        sim_col_scalar_means: list[float] = []
        sim_has_incomplete = False
        for c in range(k):
            feats = sim_cols[c]
            if all(f is None for f in feats):
                sim_thread_vals.append(None)
                continue
            if all(f is not None for f in feats):
                clean = [f for f in feats if f is not None]
                val = _check_boundary_compat(
                    _invoke_calc_metric(
                        method.calc_metric,
                        clean,
                        context=f"metric {metric_id!r} simulated col {c}",
                        rp_expr_adapter=rp_expr_adapter,
                    ),
                    where=f"simulated col {c}",
                )
                sim_thread_vals.append(val)
                sim_active_vals.append(val)
                if is_scalar_metric:
                    sim_col_scalar_means.append(scalar_mean(clean).value)
            else:
                sim_has_incomplete = True
                penalty = _require_unmatched(f"simulated col {c}")
                sim_thread_vals.append(penalty)
                sim_active_vals.append(penalty)

        sim_value = (
            summarize_metric_values(sim_active_vals).mean
            if sim_active_vals
            else boundary.empty_value
        )
        sim_scalar_mean: float | None = (
            math.fsum(sim_col_scalar_means) / len(sim_col_scalar_means)
            if (is_scalar_metric and sim_col_scalar_means and not sim_has_incomplete)
            else None
        )

        # N comparison runs: average threads per GT reference FIRST, then select best GT run
        comparison_runs: list[MetricRunSample] = []
        for sim_idx in range(n):
            candidates: list[MetricValue] = []
            cand_thread_rows: list[tuple[MetricValue | None, ...]] = []
            for gt_idx in range(n):
                row_vals: list[MetricValue | None] = []
                active_row_vals: list[MetricValue] = []
                for c in range(k):
                    gf = gt_cols[c][gt_idx]
                    sf = sim_cols[c][sim_idx]
                    if gf is None and sf is None:
                        row_vals.append(None)
                        continue
                    if gf is not None and sf is not None:
                        val = _check_boundary_compat(
                            _invoke_calc_metric(
                                method.calc_metric,
                                (gf, sf),
                                context=(
                                    f"metric {metric_id!r} sim[{sim_idx}] vs gt[{gt_idx}] col {c}"
                                ),
                                rp_expr_adapter=rp_expr_adapter,
                            ),
                            where=f"sim[{sim_idx}] vs gt[{gt_idx}] col {c}",
                        )
                        row_vals.append(val)
                        active_row_vals.append(val)
                    else:
                        penalty = _require_unmatched(f"sim[{sim_idx}] vs gt[{gt_idx}] col {c}")
                        row_vals.append(penalty)
                        active_row_vals.append(penalty)
                cand_thread_rows.append(tuple(row_vals))
                cand_val = (
                    summarize_metric_values(active_row_vals).mean
                    if active_row_vals
                    else boundary.empty_value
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
                f"metric {metric_id!r}: comparison_statistics count "
                f"{comparison_stats.count} != {n}"
            )

        return MetricComputationOutcome.ok(
            MetricComputation(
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
        )
    except Exception as exc:
        return MetricComputationOutcome.err(f"{type(exc).__name__}: {exc}")


def build_evaluation_report(
    spec: EvaluatorSpec,
    metrics: Mapping[MetricId, MetricComputation],
    *,
    dot_fn: WeightedMetricSum = weighted_metric_sum,
) -> EvaluationOutcome:
    """Validate completed `MetricComputation`s, compute `Dot` totals, and assemble the report."""
    if not isinstance(spec, EvaluatorSpec):
        return EvaluationOutcome.err(
            f"spec must be EvaluatorSpec, got {type(spec).__name__}"
        )
    if len(spec.metric_ids) == 0 or len(spec.metric_ids) != len(spec.weights):
        return EvaluationOutcome.err("Invalid spec: metric_ids/weights mismatch or empty")
    if set(metrics.keys()) != set(spec.metric_ids):
        return EvaluationOutcome.err(
            f"Metric keys {sorted(metrics.keys())} do not match spec.metric_ids "
            f"{sorted(spec.metric_ids)}"
        )

    expected_n: int | None = None
    expected_tag: str | None = None
    for metric_id in spec.metric_ids:
        comp = metrics[metric_id]
        if not isinstance(comp, MetricComputation):
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] must be MetricComputation, got {type(comp).__name__}"
            )
        if comp.metric_id != metric_id:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].metric_id={comp.metric_id!r} mismatches key"
            )
        n = len(comp.comparison_runs)
        if n < 2:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] requires N >= 2 comparison_runs, got {n}"
            )
        if expected_n is None:
            expected_n = n
        elif n != expected_n:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] run count {n} mismatches {expected_n}"
            )
        if comp.comparison_statistics.count != n:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] comparison_statistics.count "
                f"{comp.comparison_statistics.count} != {n}"
            )
        tag = comp.ground_truth_value.tag
        if comp.simulated_value.tag != tag:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] simulated_value tag "
                f"{comp.simulated_value.tag!r} != {tag!r}"
            )
        if expected_tag is None:
            expected_tag = tag
        elif tag != expected_tag:
            return EvaluationOutcome.err(
                f"All participating metrics must share the same tag for Dot: "
                f"expected {expected_tag!r}, got {tag!r} for {metric_id!r}"
            )
        for sim_idx, run_sample in enumerate(comp.comparison_runs):
            if run_sample.simulated_index != sim_idx:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].comparison_runs[{sim_idx}].simulated_index "
                    f"is {run_sample.simulated_index}, expected {sim_idx}"
                )
            if len(run_sample.candidates) != n:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].comparison_runs[{sim_idx}].candidates "
                    f"length {len(run_sample.candidates)} != {n}"
                )
            gt_idx = run_sample.ground_truth_index
            if gt_idx < 0 or gt_idx >= n:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].comparison_runs[{sim_idx}].ground_truth_index "
                    f"{gt_idx} out of range [0, {n})"
                )
            if run_sample.best_value != run_sample.candidates[gt_idx]:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].comparison_runs[{sim_idx}].best_value does not "
                    "equal candidates[ground_truth_index]"
                )
            if run_sample.best_value.tag != tag:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].comparison_runs[{sim_idx}].best_value tag "
                    f"{run_sample.best_value.tag!r} != {tag!r}"
                )

    assert expected_n is not None
    weights = list(spec.weights)

    gt_dot = dot_fn([metrics[mid].ground_truth_value for mid in spec.metric_ids], weights)
    if not gt_dot.is_ok or gt_dot.value is None:
        return EvaluationOutcome.err(gt_dot.error or "ground_truth Dot failed")

    sim_dot = dot_fn([metrics[mid].simulated_value for mid in spec.metric_ids], weights)
    if not sim_dot.is_ok or sim_dot.value is None:
        return EvaluationOutcome.err(sim_dot.error or "simulated Dot failed")

    comp_totals: list[float] = []
    for sim_idx in range(expected_n):
        c_dot = dot_fn(
            [metrics[mid].comparison_runs[sim_idx].best_value for mid in spec.metric_ids],
            weights,
        )
        if not c_dot.is_ok or c_dot.value is None:
            return EvaluationOutcome.err(c_dot.error or f"comparison[{sim_idx}] Dot failed")
        comp_totals.append(c_dot.value)

    total_mean = math.fsum(comp_totals) / expected_n
    total_var = math.fsum((val - total_mean) ** 2 for val in comp_totals) / expected_n
    total_stddev = math.sqrt(max(0.0, total_var))
    if not math.isfinite(total_mean) or not math.isfinite(total_stddev):
        return EvaluationOutcome.err("Non-finite total score summary statistics")

    comparison_total_scores = TotalScoreSamples(
        values=tuple(comp_totals),
        mean=total_mean,
        stddev=total_stddev,
    )

    final_metrics: dict[MetricId, MetricEvaluation] = {
        metric_id: MetricEvaluation.from_computation(
            metrics[metric_id],
            ground_truth_total_score=gt_dot.value,
            simulated_total_score=sim_dot.value,
            comparison_total_scores=comparison_total_scores,
        )
        for metric_id in spec.metric_ids
    }
    return EvaluationOutcome.ok(EvaluationReport(spec=spec, metrics=final_metrics))


def evaluate_general_metrics(
    result: MultiRun[AIInfraExecResult],
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Evaluate all metrics in `spec` over prepared multi-thread ground-truth and simulated runs.

    Follows rev-3318 orchestration:
      1. `validate_evaluation_inputs(result, spec, methods)`
      2. `evaluate_metric(result, metric_id, methods[metric_id])` per metric
      3. `build_evaluation_report(spec, computations)` with `weighted_metric_sum`
    Any failure returns `EvaluationOutcome.err(...)` with no partial report.
    """
    validation = validate_evaluation_inputs(result, spec, methods)
    if not validation.is_ok:
        return EvaluationOutcome.err(validation.error or "Input validation failed")

    computations: dict[MetricId, MetricComputation] = {}
    matcher_cache: dict[str, MatchedThreadMatrix] = {}
    for metric_id in spec.metric_ids:
        outcome = evaluate_metric(
            result=result,
            metric_id=metric_id,
            method=methods[metric_id],
            matcher_cache=matcher_cache,
            rp_expr_adapter=rp_expr_adapter,
        )
        if not outcome.is_ok or outcome.computation is None:
            return EvaluationOutcome.err(outcome.error or f"EvaluateMetric failed for {metric_id}")
        computations[metric_id] = outcome.computation

    return build_evaluation_report(spec, computations, dot_fn=weighted_metric_sum)
