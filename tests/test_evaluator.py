"""Tests for EvaluateGeneralMetrics orchestration, selection, ties, stats, and error handling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    AIInfraSimResult,
    CallwatchData,
    ComparableFeature,
    CompareCase,
    EvaluatorMethods,
    EvaluatorSpec,
    GTAndSim,
    MetricFunction,
    MetricValue,
    MultiSetFeature,
    NsysData,
    evaluate_general_metrics,
    flatten_compare_case,
    unflatten_compare_case,
)


def _make_runs(
    gt_extras: list[dict[str, object]],
    sim_extras: list[dict[str, object]],
) -> AIInfraSimResult:
    gt = [
        AIInfraExecResult(
            callwatch=CallwatchData(f"gt_{i}_cw.json"),
            nsys=NsysData(f"gt_{i}_nsys.json"),
            code_diff="",
            extra=extra,
        )
        for i, extra in enumerate(gt_extras)
    ]
    sim = [
        AIInfraExecResult(
            callwatch=CallwatchData(f"sim_{i}_cw.json"),
            nsys=NsysData(f"sim_{i}_nsys.json"),
            code_diff="",
            extra=extra,
        )
        for i, extra in enumerate(sim_extras)
    ]
    return AIInfraSimResult(ground_truth=gt, simulated=sim)


def _extra_extractor(key: str):
    def _extract(
        case: CompareCase[AIInfraExecResult], _root: str
    ) -> CompareCase[ComparableFeature]:
        if case.tag == "ground_truths":
            return CompareCase.ground_truths(
                [run.extra[key] for run in case.as_group()]  # type: ignore[misc]
            )
        if case.tag == "simulated":
            return CompareCase.simulated(
                [run.extra[key] for run in case.as_group()]  # type: ignore[misc]
            )
        pair = case.as_gt_and_sim()
        return CompareCase.gt_and_sim(
            GTAndSim(
                ground_truth=[run.extra[key] for run in pair.ground_truth],  # type: ignore[misc]
                compared=pair.compared.extra[key],  # type: ignore[arg-type]
            )
        )

    return _extract


class TestEvaluateGeneralMetrics:
    def test_different_metrics_select_different_gt_and_aggregate_n_runs(self) -> None:
        # N = 3 runs
        # Metric A (FeaturewiseGini -> distance, smaller is better):
        #   gt_0: {"a": 10}, gt_1: {"b": 10}, gt_2: {"c": 10}
        #   sim_0: {"b": 10} -> matches gt_1 (distance 0.0, others 1.0)
        #   sim_1: {"c": 10} -> matches gt_2 (distance 0.0, others 1.0)
        #   sim_2: {"a": 5, "b": 5} -> vs gt_0: (|10-5|/15 + 1)/2 = 2/3,
        #                              vs gt_1: (|10-5|/15 + 1)/2 = 2/3 (TIE -> gt_0!),
        #                              vs gt_2: 1.0
        # Metric B (ScalarStddev -> smaller_is_better, with scalar_mean):
        #   gt_0: 100.0, gt_1: 10.0, gt_2: 50.0 -> gt mean = 160/3
        #   sim_0: 98.0 -> best vs gt_0 (|100-98|/2 = 1.0)  [DIFFERENT GT from Metric A's gt_1!]
        #   sim_1: 12.0 -> best vs gt_1 (|10-12|/2 = 1.0)   [DIFFERENT GT from Metric A's gt_2!]
        #   sim_2: 54.0 -> best vs gt_2 (|50-54|/2 = 2.0)   [DIFFERENT GT from Metric A's gt_0!]
        gt_extras: list[dict[str, object]] = [
            {
                "set": ComparableFeature.set_feature(MultiSetFeature.from_counts({"a": 10})),
                "lat": ComparableFeature.float_feature(100.0, unit="ms"),
            },
            {
                "set": ComparableFeature.set_feature(MultiSetFeature.from_counts({"b": 10})),
                "lat": ComparableFeature.float_feature(10.0, unit="ms"),
            },
            {
                "set": ComparableFeature.set_feature(MultiSetFeature.from_counts({"c": 10})),
                "lat": ComparableFeature.float_feature(50.0, unit="ms"),
            },
        ]
        sim_extras: list[dict[str, object]] = [
            {
                "set": ComparableFeature.set_feature(MultiSetFeature.from_counts({"b": 10})),
                "lat": ComparableFeature.float_feature(98.0, unit="ms"),
            },
            {
                "set": ComparableFeature.set_feature(MultiSetFeature.from_counts({"c": 10})),
                "lat": ComparableFeature.float_feature(12.0, unit="ms"),
            },
            {
                "set": ComparableFeature.set_feature(
                    MultiSetFeature.from_counts({"a": 5, "b": 5})
                ),
                "lat": ComparableFeature.float_feature(54.0, unit="ms"),
            },
        ]

        methods = EvaluatorMethods(
            {
                "set_dist": MetricFunction(
                    extractor=_extra_extractor("set"),
                    calc_metric="FeaturewiseGini",
                ),
                "lat_std": MetricFunction(
                    extractor=_extra_extractor("lat"),
                    calc_metric="ScalarStddev",
                ),
            }
        )
        spec = EvaluatorSpec(metric_ids=["set_dist", "lat_std"], weights=[0.25, 0.75])
        outcome = evaluate_general_metrics(
            result=_make_runs(gt_extras, sim_extras),
            spec=spec,
            methods=methods,
            extra_data_root_dir=".",
        )

        assert outcome.is_ok and outcome.report is not None
        report = outcome.report
        assert list(report.metrics.keys()) == ["set_dist", "lat_std"]

        m_set = report.metrics["set_dist"]
        m_lat = report.metrics["lat_std"]

        # Verify different metrics chose different GT indices on every run
        assert [r.ground_truth_index for r in m_set.comparison_runs] == [1, 2, 0]
        assert [r.ground_truth_index for r in m_lat.comparison_runs] == [0, 1, 2]

        # Verify tie-break on sim_2 for set_dist: candidates[0] == candidates[1] == 2/3 -> picked 0
        assert math.isclose(m_set.comparison_runs[2].candidates[0].value, 2.0 / 3.0)
        assert math.isclose(m_set.comparison_runs[2].candidates[1].value, 2.0 / 3.0)
        assert m_set.comparison_runs[2].ground_truth_index == 0

        # Verify scalar means populated ONLY for scalar metric
        assert m_set.ground_truth_scalar_mean is None
        assert m_set.simulated_scalar_mean is None
        assert m_lat.ground_truth_scalar_mean is not None
        assert m_lat.simulated_scalar_mean is not None
        assert math.isclose(m_lat.ground_truth_scalar_mean, 160.0 / 3.0)
        assert math.isclose(m_lat.simulated_scalar_mean, 164.0 / 3.0)

        # Verify N-run comparison_statistics
        assert m_lat.comparison_statistics.count == 3
        assert math.isclose(m_lat.comparison_statistics.mean.value, 4.0 / 3.0)
        assert m_lat.comparison_statistics.mean.unit == "ms"
        expected_lat_std = math.sqrt(((1 - 4 / 3) ** 2 + (1 - 4 / 3) ** 2 + (2 - 4 / 3) ** 2) / 3)
        assert math.isclose(m_lat.comparison_statistics.stddev, expected_lat_std)

        # Verify cross-metric Dot total scores carried identically by both MetricEvaluations
        expected_totals = [
            0.25 * 0.0 + 0.75 * 1.0,
            0.25 * 0.0 + 0.75 * 1.0,
            0.25 * (2.0 / 3.0) + 0.75 * 2.0,
        ]
        assert m_set.comparison_total_scores == m_lat.comparison_total_scores
        assert m_set.ground_truth_total_score == m_lat.ground_truth_total_score
        assert m_set.simulated_total_score == m_lat.simulated_total_score
        for got, exp in zip(m_set.comparison_total_scores.values, expected_totals, strict=True):
            assert math.isclose(got, exp, abs_tol=1e-12)
        exp_t_mean = sum(expected_totals) / 3.0
        exp_t_std = math.sqrt(sum((x - exp_t_mean) ** 2 for x in expected_totals) / 3.0)
        assert math.isclose(m_set.comparison_total_scores.mean, exp_t_mean, abs_tol=1e-12)
        assert math.isclose(m_set.comparison_total_scores.stddev, exp_t_std, abs_tol=1e-12)

    @pytest.mark.parametrize(
        ("tag", "expected_best_gt_idx", "expected_best_val"),
        [
            ("distance", 1, 0.2),
            ("smaller_is_better", 1, 0.2),
            ("simularity", 0, 0.8),
            ("bigger_is_better", 0, 0.8),
        ],
    )
    def test_selection_direction_and_tie_breaking_all_four_tags(
        self,
        tag: str,
        expected_best_gt_idx: int,
        expected_best_val: float,
    ) -> None:
        # Three GT refs with values [0.8, 0.2, 0.8] vs sim_0 -> tie on max at (0, 2) -> pick 0;
        # vs sim_1 with scores [0.4, 0.2, 0.2] -> tie on min at (1, 2) -> pick 1.
        gt_vals = [0.8, 0.2, 0.8]
        gt_extras = [{"v": ComparableFeature.float_feature(v)} for v in gt_vals]
        sim_extras = [
            {"v": ComparableFeature.float_feature(0.0)},
            {"v": ComparableFeature.float_feature(1.0)},
            {"v": ComparableFeature.float_feature(2.0)},
        ]

        def custom_calc(features: Sequence[ComparableFeature]) -> MetricValue:
            if len(features) > 2:
                return MetricValue(tag=tag, value=0.5)  # type: ignore[arg-type]
            ref_val = float(features[0].value)  # type: ignore[arg-type]
            sim_id = float(features[1].value)  # type: ignore[arg-type]
            if sim_id == 1.0:
                # Create a min-tie between gt_1 and gt_2
                score = 0.4 if ref_val == 0.8 and features[0] is gt_extras[0]["v"] else 0.2
            else:
                score = ref_val
            return MetricValue(tag=tag, value=score)  # type: ignore[arg-type]

        methods = EvaluatorMethods(
            {"m": MetricFunction(extractor=_extra_extractor("v"), calc_metric=custom_calc)}
        )
        outcome = evaluate_general_metrics(
            result=_make_runs(gt_extras, sim_extras),
            spec=EvaluatorSpec(["m"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert outcome.is_ok and outcome.report is not None
        run0 = outcome.report.metrics["m"].comparison_runs[0]
        assert run0.ground_truth_index == expected_best_gt_idx
        assert math.isclose(run0.best_value.value, expected_best_val)

        # Verify min-tie breaking picks index 1 over index 2 when tag prefers smaller
        run1 = outcome.report.metrics["m"].comparison_runs[1]
        if tag in ("distance", "smaller_is_better"):
            assert run1.candidates[1].value == run1.candidates[2].value == 0.2
            assert run1.ground_truth_index == 1

    def test_no_adjacent_gt_batch_comparison_is_ever_invoked(self) -> None:
        observed_calls: list[tuple[str, int]] = []

        def recording_extractor(
            case: CompareCase[AIInfraExecResult], _root: str
        ) -> CompareCase[ComparableFeature]:
            if case.tag == "ground_truths":
                runs = case.as_group()
                observed_calls.append(("ground_truths", len(runs)))
                return CompareCase.ground_truths(
                    [ComparableFeature.int_feature(i + 1) for i in range(len(runs))]
                )
            if case.tag == "simulated":
                runs = case.as_group()
                observed_calls.append(("simulated", len(runs)))
                return CompareCase.simulated(
                    [ComparableFeature.int_feature(i + 1) for i in range(len(runs))]
                )
            pair = case.as_gt_and_sim()
            observed_calls.append(("gt_and_sim", len(pair.ground_truth)))
            return CompareCase.gt_and_sim(
                GTAndSim(
                    ground_truth=[
                        ComparableFeature.int_feature(i + 1)
                        for i in range(len(pair.ground_truth))
                    ],
                    compared=ComparableFeature.int_feature(1),
                )
            )

        methods = EvaluatorMethods(
            {"m": MetricFunction(extractor=recording_extractor, calc_metric="ScalarCV")}
        )
        outcome = evaluate_general_metrics(
            result=_make_runs([{}, {}, {}], [{}, {}, {}]),
            spec=EvaluatorSpec(["m"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert outcome.is_ok
        assert observed_calls == [
            ("ground_truths", 3),
            ("simulated", 3),
            ("gt_and_sim", 3),
            ("gt_and_sim", 3),
            ("gt_and_sim", 3),
        ]

    def test_candidate_failure_aborts_whole_evaluation_even_with_zero_weight(self) -> None:
        # Metric 0 has weight 0.0 and fails on the 2nd candidate of sim[1];
        # Metric 1 has weight 1.0 and succeeds. Entire evaluation MUST return error!
        gt_extras: list[dict[str, object]] = [
            {"v": ComparableFeature.int_feature(1)},
            {"v": ComparableFeature.int_feature(2)},
        ]
        sim_extras: list[dict[str, object]] = [
            {"v": ComparableFeature.int_feature(1)},
            {"v": ComparableFeature.int_feature(99)},
        ]

        def failing_on_one_candidate(features: Sequence[ComparableFeature]) -> MetricValue:
            if len(features) == 2 and features[0].value == 2 and features[1].value == 99:
                raise RuntimeError("candidate computation failed")
            return MetricValue.distance(0.0)

        methods = EvaluatorMethods(
            {
                "zero_w_failing": MetricFunction(
                    extractor=_extra_extractor("v"),
                    calc_metric=failing_on_one_candidate,
                ),
                "ok_metric": MetricFunction(
                    extractor=_extra_extractor("v"),
                    calc_metric="ScalarStddev",
                ),
            }
        )
        outcome = evaluate_general_metrics(
            result=_make_runs(gt_extras, sim_extras),
            spec=EvaluatorSpec(["zero_w_failing", "ok_metric"], [0.0, 1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.report is None
        assert outcome.error is not None
        assert "candidate computation failed" in outcome.error

    def test_incompatible_feature_branch_returns_error(self) -> None:
        # Extractor returns seq_feature, but calc_metric is FeaturewiseGini (requires set_feature)
        gt_extras = [{"x": ComparableFeature.seq_feature(["a", "b"])} for _ in range(2)]
        sim_extras = [{"x": ComparableFeature.seq_feature(["a", "b"])} for _ in range(2)]
        methods = EvaluatorMethods(
            {"bad": MetricFunction(extractor=_extra_extractor("x"), calc_metric="FeaturewiseGini")}
        )
        outcome = evaluate_general_metrics(
            result=_make_runs(gt_extras, sim_extras),
            spec=EvaluatorSpec(["bad"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.error is not None
        assert "FeaturewiseGini requires 'set_feature'" in outcome.error

    def test_inconsistent_extractor_branch_or_length_returns_error(self) -> None:
        def wrong_branch_extractor(
            case: CompareCase[AIInfraExecResult], _root: str
        ) -> CompareCase[ComparableFeature]:
            # Always returns simulated branch even when given ground_truths
            return CompareCase.simulated(
                [ComparableFeature.int_feature(1), ComparableFeature.int_feature(2)]
            )

        methods = EvaluatorMethods(
            {"bad": MetricFunction(extractor=wrong_branch_extractor, calc_metric="ScalarStddev")}
        )
        outcome = evaluate_general_metrics(
            result=_make_runs([{}, {}], [{}, {}]),
            spec=EvaluatorSpec(["bad"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.error is not None
        assert "changed CompareCase branch" in outcome.error

    def test_inconsistent_metric_value_tag_across_candidates_returns_error(self) -> None:
        call_count = 0

        def flipping_tag(features: Sequence[ComparableFeature]) -> MetricValue:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                return MetricValue.simularity(0.5)
            return MetricValue.distance(0.1)

        gt_extras = [{"v": ComparableFeature.int_feature(1)} for _ in range(2)]
        sim_extras = [{"v": ComparableFeature.int_feature(1)} for _ in range(2)]
        methods = EvaluatorMethods(
            {"flip": MetricFunction(extractor=_extra_extractor("v"), calc_metric=flipping_tag)}
        )
        outcome = evaluate_general_metrics(
            result=_make_runs(gt_extras, sim_extras),
            spec=EvaluatorSpec(["flip"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.error is not None
        assert "mismatches" in outcome.error


class TestFlattenCompareCase:
    def test_ground_truths_and_simulated_roundtrip(self) -> None:
        gt_case = CompareCase.ground_truths(["g0", "g1", "g2"])
        flat_gt, idx_gt = flatten_compare_case(gt_case)
        assert flat_gt == ["g0", "g1", "g2"]
        assert idx_gt == CompareCase.ground_truths([0, 1, 2])
        assert unflatten_compare_case([s.upper() for s in flat_gt], idx_gt) == (
            CompareCase.ground_truths(["G0", "G1", "G2"])
        )

        sim_case = CompareCase.simulated(["s0", "s1"])
        flat_sim, idx_sim = flatten_compare_case(sim_case)
        assert flat_sim == ["s0", "s1"]
        assert idx_sim == CompareCase.simulated([0, 1])
        assert unflatten_compare_case([s.upper() for s in flat_sim], idx_sim) == (
            CompareCase.simulated(["S0", "S1"])
        )

    def test_gt_and_sim_preserves_reference_boundary(self) -> None:
        pair_case = CompareCase.gt_and_sim(GTAndSim(ground_truth=["g0", "g1"], compared="s0"))
        flat, idx_case = flatten_compare_case(pair_case)
        assert flat == ["g0", "g1", "s0"]
        assert idx_case == CompareCase.gt_and_sim(GTAndSim(ground_truth=[0, 1], compared=2))

        restored = unflatten_compare_case([f"feat:{x}" for x in flat], idx_case)
        assert restored == CompareCase.gt_and_sim(
            GTAndSim(ground_truth=["feat:g0", "feat:g1"], compared="feat:s0")
        )
