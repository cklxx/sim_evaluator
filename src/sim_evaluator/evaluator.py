"""Top-level evaluation engine (`EvaluateGeneralMetrics`)."""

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
from .rp_expr_adapter import RpExprAdapter
from .types import (
    AIInfraSimResult,
    CalcMetric,
    ComparableFeature,
    CompareCase,
    ElementT,
    EvaluationOutcome,
    EvaluationReport,
    EvaluatorSpec,
    GTAndSim,
    MetricEvaluation,
    MetricFunction,
    MetricId,
    MetricRunSample,
    MetricStatistics,
    MetricValue,
    MultiSetFeature,
    SeqFeature,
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
            f"{context}: expected {expected_len} extracted features, got {len(features)}"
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
            unpacked_sets: list[MultiSetFeature[ElementT]] = []
            for feat in validated:
                assert isinstance(feat.value, MultiSetFeature)
                unpacked_sets.append(feat.value)
            result = featurewise_gini(unpacked_sets)
        elif calc_metric == "StructuralDiff":
            if branch_tag != "seq_feature":
                raise ValueError(
                    f"{context}: StructuralDiff requires 'seq_feature', got {branch_tag!r}"
                )
            unpacked_seqs: list[SeqFeature] = []
            for feat in validated:
                assert isinstance(feat.value, tuple)
                unpacked_seqs.append(feat.value)
            result = structural_diff(
                unpacked_seqs,
                gini=featurewise_gini,
                adapter=rp_expr_adapter,
            )
        elif calc_metric == "ScalarStddev":
            if branch_tag not in ("int_feature", "float_feature"):
                raise ValueError(
                    f"{context}: ScalarStddev requires 'int_feature' or 'float_feature', "
                    f"got {branch_tag!r}"
                )
            result = scalar_stddev(validated)
        elif calc_metric == "ScalarCV":
            if branch_tag not in ("int_feature", "float_feature"):
                raise ValueError(
                    f"{context}: ScalarCV requires 'int_feature' or 'float_feature', "
                    f"got {branch_tag!r}"
                )
            result = scalar_cv(validated)
        else:
            raise ValueError(f"{context}: unsupported built-in CalcMetric {calc_metric!r}")
    else:
        raw_result = calc_metric(validated)
        if not isinstance(raw_result, MetricValue):
            raise TypeError(
                f"{context}: custom metric must return MetricValue, "
                f"got {type(raw_result).__name__}"
            )
        result = raw_result

    return result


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


def _evaluate_single_metric(
    *,
    metric_id: MetricId,
    metric_fn: MetricFunction,
    result: AIInfraSimResult,
    extra_data_root_dir: str,
    rp_expr_adapter: RpExprAdapter | None,
) -> _PerMetricIntermediate:
    n = len(result.simulated)

    # 1. Ground truth group (whole-group intrinsic metric)
    gt_out = metric_fn.extractor(
        CompareCase.ground_truths(result.ground_truth),
        extra_data_root_dir,
    )
    if not isinstance(gt_out, CompareCase) or gt_out.tag != "ground_truths":
        raise ValueError(
            f"metric {metric_id!r}: extractor changed CompareCase branch for ground_truths"
        )
    gt_branch, gt_features = _validate_feature_list(
        gt_out.as_group(),
        expected_len=n,
        context=f"metric {metric_id!r} ground_truths",
    )
    gt_value = _invoke_calc_metric(
        metric_fn.calc_metric,
        gt_features,
        context=f"metric {metric_id!r} ground_truths",
        rp_expr_adapter=rp_expr_adapter,
    )
    gt_scalar_mean: float | None = (
        scalar_mean(gt_features).value
        if gt_branch in ("int_feature", "float_feature")
        else None
    )

    # 2. Simulated group (whole-group intrinsic metric)
    sim_out = metric_fn.extractor(
        CompareCase.simulated(result.simulated),
        extra_data_root_dir,
    )
    if not isinstance(sim_out, CompareCase) or sim_out.tag != "simulated":
        raise ValueError(
            f"metric {metric_id!r}: extractor changed CompareCase branch for simulated"
        )
    sim_branch, sim_features = _validate_feature_list(
        sim_out.as_group(),
        expected_len=n,
        context=f"metric {metric_id!r} simulated",
    )
    if sim_branch != gt_branch:
        raise ValueError(
            f"metric {metric_id!r}: feature branch mismatch between ground_truths "
            f"({gt_branch!r}) and simulated ({sim_branch!r})"
        )
    sim_value = _invoke_calc_metric(
        metric_fn.calc_metric,
        sim_features,
        context=f"metric {metric_id!r} simulated",
        rp_expr_adapter=rp_expr_adapter,
    )
    if sim_value.tag != gt_value.tag or sim_value.unit != gt_value.unit:
        raise ValueError(
            f"metric {metric_id!r}: inconsistent MetricValue tag/unit between "
            f"ground_truths ({gt_value.tag!r}, {gt_value.unit!r}) and "
            f"simulated ({sim_value.tag!r}, {sim_value.unit!r})"
        )
    sim_scalar_mean: float | None = (
        scalar_mean(sim_features).value
        if sim_branch in ("int_feature", "float_feature")
        else None
    )

    # 3. N simulated runs compared against all N ground-truth references
    comparison_runs: list[MetricRunSample] = []
    for sim_idx in range(n):
        pair_case = CompareCase.gt_and_sim(
            GTAndSim(
                ground_truth=result.ground_truth,
                compared=result.simulated[sim_idx],
            )
        )
        pair_out = metric_fn.extractor(pair_case, extra_data_root_dir)
        if not isinstance(pair_out, CompareCase) or pair_out.tag != "gt_and_sim":
            raise ValueError(
                f"metric {metric_id!r} sim[{sim_idx}]: extractor changed CompareCase branch "
                "for gt_and_sim"
            )
        pair_features = pair_out.as_gt_and_sim()
        if len(pair_features.ground_truth) != n:
            raise ValueError(
                f"metric {metric_id!r} sim[{sim_idx}]: expected {n} reference features, "
                f"got {len(pair_features.ground_truth)}"
            )
        if not isinstance(pair_features.compared, ComparableFeature):
            raise TypeError(
                f"metric {metric_id!r} sim[{sim_idx}]: compared feature must be ComparableFeature"
            )
        if pair_features.compared.tag != gt_branch:
            raise ValueError(
                f"metric {metric_id!r} sim[{sim_idx}]: compared feature branch "
                f"{pair_features.compared.tag!r} mismatches {gt_branch!r}"
            )

        candidates: list[MetricValue] = []
        for gt_idx in range(n):
            ref_feat = pair_features.ground_truth[gt_idx]
            if not isinstance(ref_feat, ComparableFeature):
                raise TypeError(
                    f"metric {metric_id!r} sim[{sim_idx}] gt[{gt_idx}]: "
                    "reference feature must be ComparableFeature"
                )
            if ref_feat.tag != gt_branch:
                raise ValueError(
                    f"metric {metric_id!r} sim[{sim_idx}] gt[{gt_idx}]: "
                    f"reference feature branch {ref_feat.tag!r} mismatches {gt_branch!r}"
                )
            cand = _invoke_calc_metric(
                metric_fn.calc_metric,
                (ref_feat, pair_features.compared),
                context=f"metric {metric_id!r} sim[{sim_idx}] vs gt[{gt_idx}]",
                rp_expr_adapter=rp_expr_adapter,
            )
            if cand.tag != gt_value.tag or cand.unit != gt_value.unit:
                raise ValueError(
                    f"metric {metric_id!r} sim[{sim_idx}] vs gt[{gt_idx}]: "
                    f"candidate MetricValue ({cand.tag!r}, {cand.unit!r}) mismatches "
                    f"({gt_value.tag!r}, {gt_value.unit!r})"
                )
            candidates.append(cand)

        best_gt_idx, best_value = _select_best_candidate(candidates)
        comparison_runs.append(
            MetricRunSample(
                simulated_index=sim_idx,
                ground_truth_index=best_gt_idx,
                candidates=tuple(candidates),
                best_value=best_value,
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
        ground_truth_scalar_mean=gt_scalar_mean,
        simulated_scalar_mean=sim_scalar_mean,
    )


def evaluate_general_metrics(
    result: AIInfraSimResult,
    spec: EvaluatorSpec,
    methods: Mapping[MetricId, MetricFunction],
    extra_data_root_dir: str,
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> EvaluationOutcome:
    """Evaluate all metrics in `spec` over ground-truth and simulated runs.

    Any validation, extraction, compatibility, candidate, or aggregation failure
    immediately returns ``EvaluationOutcome.err(...)`` with no partial report.
    """
    validation = validate_evaluation_inputs(result, spec, methods)
    if not validation.is_ok:
        return EvaluationOutcome.err(validation.error or "Input validation failed")

    if not isinstance(extra_data_root_dir, str) or not extra_data_root_dir.strip():
        return EvaluationOutcome.err("extra_data_root_dir must be a non-empty string")

    n = len(result.simulated)
    intermediates: dict[MetricId, _PerMetricIntermediate] = {}

    try:
        for metric_id in spec.metric_ids:
            intermediates[metric_id] = _evaluate_single_metric(
                metric_id=metric_id,
                metric_fn=methods[metric_id],
                result=result,
                extra_data_root_dir=extra_data_root_dir,
                rp_expr_adapter=rp_expr_adapter,
            )

        weights = list(spec.weights)
        gt_total = dot(
            [intermediates[mid].ground_truth_value.value for mid in spec.metric_ids],
            weights,
        )
        sim_total = dot(
            [intermediates[mid].simulated_value.value for mid in spec.metric_ids],
            weights,
        )
        comparison_total_values = tuple(
            dot(
                [
                    intermediates[mid].comparison_runs[sim_idx].best_value.value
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
                ground_truth_scalar_mean=inter.ground_truth_scalar_mean,
                simulated_scalar_mean=inter.simulated_scalar_mean,
            )

        return EvaluationOutcome.ok(EvaluationReport(spec=spec, metrics=metrics_map))
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")
