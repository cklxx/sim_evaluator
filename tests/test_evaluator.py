"""Tests for EvaluateGeneralMetrics thread-aligned orchestration, nil scoring, and selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    ComparableCase,
    ComparableFeature,
    EvaluatorMethods,
    EvaluatorSpec,
    GTAndSim,
    MetricFunction,
    MetricValue,
    MultiRun,
    MultiSetFeature,
    NsysData,
    NsysRowId,
    Pair,
    ThreadId,
    ThreadwiseComparableCase,
    default_evaluator_methods,
    evaluate_general_metrics,
    flatten_comparable_case,
    unflatten_comparable_case,
)


def _exec_run(
    cw_map: dict[ThreadId, list[str]],
    nsys_map: dict[ThreadId, list[str]] | None = None,
    extra: dict[ThreadId, dict[str, ComparableFeature]] | None = None,
) -> AIInfraExecResult:
    cw = CallwatchData(
        {tid: CallwatchThreadData.from_stack_seq(seq) for tid, seq in cw_map.items()}
    )
    row_map: dict[NsysRowId, list[str]] = {}
    if nsys_map is not None:
        for tid, seq in nsys_map.items():
            row_map[NsysRowId.from_thread_id(tid)] = seq
    return AIInfraExecResult(callwatch=cw, nsys=NsysData(row_map), extra=extra or {})


def _extra_getter(key: str):
    def _get(run: AIInfraExecResult, tid: ThreadId) -> ComparableFeature | None:
        per_tid = run.extra.get(tid)
        if not isinstance(per_tid, dict):
            return None
        return per_tid.get(key)

    return _get


class TestEvaluateGeneralMetrics:
    def test_thread_average_happens_before_reference_run_selection(self) -> None:
        # Adversarial test:
        #   gt_0: col 0 (A) has count 10, col 1 (B) has count 1
        #   gt_1: col 0 (A) has count 1,  col 1 (B) has count 10
        #   sim_0: col 0 (A) has count 10, col 1 (B) has count 10
        #   sim_1: col 0 (A) has count 10, col 1 (B) has count 1 (exact match to gt_0!)
        # For sim_0:
        #   - If one illegally picked best GT PER THREAD, col 0 -> gt_0 (0.0) & col 1 -> gt_1 (0.0)
        #     giving 0.0!
        #   - Under spec (average threads per GT run FIRST, then select best GT run):
        #     vs gt_0: col 0 = 0.0, col 1 = |1 - 10|/11 = 9/11 -> mean = 9/22
        #     vs gt_1: col 0 = |1 - 10|/11 = 9/11, col 1 = 0.0 -> mean = 9/22 (TIE -> gt_0!)
        gt_0 = _exec_run({(1, 1): ["A"] * 10, (1, 2): ["B"] * 1})
        gt_1 = _exec_run({(2, 1): ["A"] * 1, (2, 2): ["B"] * 10})
        sim_0 = _exec_run({(3, 1): ["A"] * 10, (3, 2): ["B"] * 10})
        sim_1 = _exec_run({(4, 1): ["A"] * 10, (4, 2): ["B"] * 1})

        outcome = evaluate_general_metrics(
            result=MultiRun([gt_0, gt_1], [sim_0, sim_1]),
            spec=EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            methods=default_evaluator_methods(),
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["callwatch_stack_distance"]

        run0 = me.comparison_runs[0]
        expected = 9.0 / 22.0
        assert math.isclose(run0.candidates[0].value, expected, abs_tol=1e-12)
        assert math.isclose(run0.candidates[1].value, expected, abs_tol=1e-12)
        assert math.isclose(run0.best_value.value, expected, abs_tol=1e-12)
        assert run0.ground_truth_index == 0  # tie -> smallest GT index

        # Check per-thread candidate matrix recorded cleanly
        assert len(run0.candidate_thread_values) == 2
        assert run0.candidate_thread_values[0][0] == MetricValue.distance(0.0)
        assert run0.candidate_thread_values[0][1] is not None
        assert math.isclose(run0.candidate_thread_values[0][1].value, 9.0 / 11.0, abs_tol=1e-12)

        run1 = me.comparison_runs[1]
        assert run1.ground_truth_index == 0
        assert run1.best_value.value == 0.0

    def test_missing_thread_scoring_and_genuine_empty_thread_distinction(self) -> None:
        # GT runs have thread A (main) + thread E (genuine empty thread, {} / ())
        # Sim run 0 has thread A + thread E (genuine empty)
        # Sim run 1 has thread A + thread E (genuine empty) + extra unmatched thread X!
        # Let's verify:
        #   - Genuine empty thread E vs E -> FeaturewiseGini([empty, empty]) == 0.0 (NOT penalty 1!)
        #   - Extra unmatched thread X in sim_1 only ->
        #       * GT group: col X is all-None -> excluded from GT denom! GT intrinsic = 0.0
        #       * Sim group: col X present in sim_1, missing in sim_0 -> penalty 1.0 in Sim group!
        #         Sim has 3 active cols: A(0.0), E(0.0), X(1.0) -> Sim intrinsic = 1/3!
        #       * sim_0 vs gt_0: col X is None on BOTH sides -> nil (excluded from denom)!
        #         Active cols = {A(0.0), E(0.0)} -> candidate = 0.0!
        #       * Comparison sim_1 vs gt_0: col X present in sim_1, missing in gt_0 -> penalty 1.0
        #         INCLUDED in denom! Active cols = {A(0.0), E(0.0), X(1.0)} -> candidate = 1/3!
        gt_0 = _exec_run({(10, 1): ["step"], (10, 2): []})
        gt_1 = _exec_run({(11, 1): ["step"], (11, 2): []})
        sim_0 = _exec_run({(20, 1): ["step"], (20, 2): []})
        sim_1 = _exec_run({(21, 1): ["step"], (21, 2): [], (21, 3): ["rogue"]})

        outcome = evaluate_general_metrics(
            result=MultiRun([gt_0, gt_1], [sim_0, sim_1]),
            spec=EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            methods=default_evaluator_methods(),
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["callwatch_stack_distance"]
        assert me.matched_threads.num_columns == 3

        # GT group ignores all-None column 2
        assert me.ground_truth_thread_values == (
            MetricValue.distance(0.0),
            MetricValue.distance(0.0),
            None,
        )
        assert me.ground_truth_value == MetricValue.distance(0.0)

        # Sim group penalizes incomplete column 2 with 1.0
        assert me.simulated_thread_values == (
            MetricValue.distance(0.0),
            MetricValue.distance(0.0),
            MetricValue.distance(1.0),
        )
        assert math.isclose(me.simulated_value.value, 1.0 / 3.0, abs_tol=1e-12)

        # sim_0 vs gt_0: col 2 is None on both -> excluded from denom -> 0.0
        assert me.comparison_runs[0].candidate_thread_values[0] == (
            MetricValue.distance(0.0),
            MetricValue.distance(0.0),
            None,
        )
        assert me.comparison_runs[0].best_value == MetricValue.distance(0.0)

        # sim_1 vs gt_0: col 2 missing on GT side -> penalty 1.0 included in denom -> 1/3
        assert me.comparison_runs[1].candidate_thread_values[0] == (
            MetricValue.distance(0.0),
            MetricValue.distance(0.0),
            MetricValue.distance(1.0),
        )
        assert math.isclose(me.comparison_runs[1].best_value.value, 1.0 / 3.0, abs_tol=1e-12)

    def test_both_sides_zero_threads_returns_zero_for_default_distance_metrics(self) -> None:
        empty = _exec_run({}, {})
        outcome = evaluate_general_metrics(
            result=MultiRun([empty, empty], [empty, empty]),
            spec=EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            methods=default_evaluator_methods(),
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["callwatch_stack_distance"]
        assert me.matched_threads.num_columns == 0
        assert me.ground_truth_value == MetricValue.distance(0.0)
        assert me.simulated_value == MetricValue.distance(0.0)
        assert me.comparison_statistics.mean == MetricValue.distance(0.0)

    def test_thread_collected_only_by_callwatch_becomes_nil_in_nsys(self) -> None:
        # Thread (1, 1) in both callwatch & nsys; thread (1, 2) in callwatch ONLY in sim_1
        # MatchThreadByStackSet succeeds (all candidate threads have callwatch).
        # In nsys_structure_distance (reusing MatchThreadByStackSet):
        #   - GT runs have col 1 absent in nsys (None) -> GT nsys only averages col 0 -> 0.0
        #   - Sim runs have col 1 present in nsys only in sim_1? Here absent in both sim_0 & sim_1
        #     except gt_0 has nsys for col 1 -> 1-sided missing in nsys -> distance 1.0!
        gt_0 = _exec_run(
            {(1, 1): ["main"], (1, 2): ["helper"]},
            {(1, 1): ["cudaMalloc"], (1, 2): ["osrt:read"]},
        )
        gt_1 = _exec_run(
            {(2, 1): ["main"], (2, 2): ["helper"]},
            {(2, 1): ["cudaMalloc"], (2, 2): ["osrt:read"]},
        )
        # Sim has helper thread in callwatch ONLY (missing from nsys!)
        sim_0 = _exec_run(
            {(3, 1): ["main"], (3, 2): ["helper"]},
            {(3, 1): ["cudaMalloc"]},
        )
        sim_1 = _exec_run(
            {(4, 1): ["main"], (4, 2): ["helper"]},
            {(4, 1): ["cudaMalloc"]},
        )

        # Using custom simple sequence metric so this test runs even without rp_expr
        def exact_seq_diff(feats: Sequence[ComparableFeature]) -> MetricValue:
            return MetricValue.distance(0.0 if all(f == feats[0] for f in feats) else 1.0)

        methods = EvaluatorMethods(
            {
                "nsys_structure_distance": MetricFunction(
                    thread_matcher="MatchThreadByStackSet",
                    calc_metric=exact_seq_diff,
                ),
            }
        )
        outcome = evaluate_general_metrics(
            result=MultiRun([gt_0, gt_1], [sim_0, sim_1]),
            spec=EvaluatorSpec(["nsys_structure_distance"], [1.0]),
            methods=methods,
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["nsys_structure_distance"]
        # Both col 0 (matched 0.0) and col 1 (present in GT nsys, missing in Sim nsys -> 1.0)
        assert me.comparison_runs[0].candidate_thread_values[0] == (
            MetricValue.distance(0.0),
            MetricValue.distance(1.0),
        )
        assert math.isclose(me.comparison_runs[0].best_value.value, 0.5, abs_tol=1e-12)

    def test_unbounded_scalar_metric_missing_thread_requires_predefined_worst_value(self) -> None:
        gt_0 = _exec_run(
            {(1, 1): ["A"]},
            extra={(1, 1): {"lat": ComparableFeature.float_feature(10.0, unit="ms")}},
        )
        gt_1 = _exec_run(
            {(2, 1): ["A"]},
            extra={(2, 1): {"lat": ComparableFeature.float_feature(12.0, unit="ms")}},
        )
        sim_0 = _exec_run(
            {(3, 1): ["A"]},
            extra={(3, 1): {"lat": ComparableFeature.float_feature(11.0, unit="ms")}},
        )
        sim_1 = _exec_run(
            {(4, 1): ["A"], (4, 2): ["EXTRA"]},
            extra={
                (4, 1): {"lat": ComparableFeature.float_feature(11.0, unit="ms")},
                (4, 2): {"lat": ComparableFeature.float_feature(50.0, unit="ms")},
            },
        )
        multi = MultiRun([gt_0, gt_1], [sim_0, sim_1])

        # Without missing_thread_value -> MUST fail with error!
        methods_no_penalty = EvaluatorMethods(
            {
                "lat_std": MetricFunction(
                    thread_matcher="MatchThreadByStackSet",
                    calc_metric="ScalarStddev",
                    feature_getter=_extra_getter("lat"),
                )
            }
        )
        out_err = evaluate_general_metrics(
            result=multi,
            spec=EvaluatorSpec(["lat_std"], [1.0]),
            methods=methods_no_penalty,
        )
        assert not out_err.is_ok
        assert out_err.error is not None and "missing_thread_value" in out_err.error

        # With predefined missing_thread_value -> succeeds AND sets simulated_scalar_mean = None
        # because simulated group has an incomplete thread column, while GT is complete!
        methods_with_penalty = EvaluatorMethods(
            {
                "lat_std": MetricFunction(
                    thread_matcher="MatchThreadByStackSet",
                    calc_metric="ScalarStddev",
                    feature_getter=_extra_getter("lat"),
                    missing_thread_value=MetricValue.smaller_is_better(100.0, unit="ms"),
                )
            }
        )
        out_ok = evaluate_general_metrics(
            result=multi,
            spec=EvaluatorSpec(["lat_std"], [1.0]),
            methods=methods_with_penalty,
        )
        assert out_ok.is_ok and out_ok.report is not None
        me = out_ok.report.metrics["lat_std"]
        assert me.ground_truth_scalar_mean == 11.0  # GT active column is complete!
        assert me.simulated_scalar_mean is None  # Sim has incomplete column -> MUST be None!
        assert me.simulated_thread_values[1] == MetricValue.smaller_is_better(100.0, unit="ms")

    @pytest.mark.parametrize(
        ("tag", "expected_best_gt_idx", "expected_best_val"),
        [
            ("distance", 1, 0.2),
            ("smaller_is_better", 1, 0.2),
            ("similarity", 0, 0.8),
            ("bigger_is_better", 0, 0.8),
        ],
    )
    def test_selection_direction_and_tie_breaking_all_four_tags(
        self,
        tag: str,
        expected_best_gt_idx: int,
        expected_best_val: float,
    ) -> None:
        gt_vals = [0.8, 0.2, 0.8]
        gt_runs = [
            _exec_run(
                {(i, 1): ["t"]},
                extra={(i, 1): {"v": ComparableFeature.float_feature(v)}},
            )
            for i, v in enumerate(gt_vals)
        ]
        sim_runs = [
            _exec_run(
                {(10 + i, 1): ["t"]},
                extra={(10 + i, 1): {"v": ComparableFeature.float_feature(float(i))}},
            )
            for i in range(3)
        ]

        def custom_calc(features: Sequence[ComparableFeature]) -> MetricValue:
            if len(features) > 2:
                return MetricValue(tag=tag, value=0.5)  # type: ignore[arg-type]
            ref_val = float(features[0].value)  # type: ignore[arg-type]
            return MetricValue(tag=tag, value=ref_val)  # type: ignore[arg-type]

        methods = EvaluatorMethods(
            {
                "m": MetricFunction(
                    thread_matcher="MatchThreadByStackSet",
                    calc_metric=custom_calc,
                    feature_getter=_extra_getter("v"),
                )
            }
        )
        outcome = evaluate_general_metrics(
            result=MultiRun(gt_runs, sim_runs),
            spec=EvaluatorSpec(["m"], [1.0]),
            methods=methods,
        )
        assert outcome.is_ok and outcome.report is not None
        run0 = outcome.report.metrics["m"].comparison_runs[0]
        assert run0.ground_truth_index == expected_best_gt_idx
        assert math.isclose(run0.best_value.value, expected_best_val)

    def test_mixed_metric_tags_in_spec_returns_error(self) -> None:
        runs = [
            _exec_run(
                {(i, 1): ["a"]},
                extra={(i, 1): {"lat": ComparableFeature.float_feature(10.0 + i, unit="ms")}},
            )
            for i in range(2)
        ]
        methods = EvaluatorMethods(
            {
                "callwatch_stack_distance": MetricFunction(calc_metric="FeaturewiseGini"),
                "lat_std": MetricFunction(
                    calc_metric="ScalarStddev",
                    feature_getter=_extra_getter("lat"),
                ),
            }
        )
        outcome = evaluate_general_metrics(
            result=MultiRun(runs, runs),
            spec=EvaluatorSpec(["callwatch_stack_distance", "lat_std"], [0.5, 0.5]),
            methods=methods,
        )
        assert not outcome.is_ok
        assert outcome.report is None
        assert outcome.error is not None and "same tag" in outcome.error

    def test_different_metrics_can_select_different_gt_runs_with_homogeneous_tag(self) -> None:
        gt_0 = _exec_run(
            {(1, 1): ["a"]},
            extra={
                (1, 1): {
                    "s1": ComparableFeature.set_feature(MultiSetFeature.from_counts({"a": 1})),
                    "s2": ComparableFeature.set_feature(MultiSetFeature.from_counts({"x": 1})),
                }
            },
        )
        gt_1 = _exec_run(
            {(2, 1): ["a"]},
            extra={
                (2, 1): {
                    "s1": ComparableFeature.set_feature(MultiSetFeature.from_counts({"b": 1})),
                    "s2": ComparableFeature.set_feature(MultiSetFeature.from_counts({"y": 1})),
                }
            },
        )
        # sim_0 matches gt_1 on m1 and gt_0 on m2!
        sim_0 = _exec_run(
            {(3, 1): ["a"]},
            extra={
                (3, 1): {
                    "s1": ComparableFeature.set_feature(MultiSetFeature.from_counts({"b": 1})),
                    "s2": ComparableFeature.set_feature(MultiSetFeature.from_counts({"x": 1})),
                }
            },
        )
        sim_1 = _exec_run(
            {(4, 1): ["a"]},
            extra={
                (4, 1): {
                    "s1": ComparableFeature.set_feature(MultiSetFeature.from_counts({"a": 1})),
                    "s2": ComparableFeature.set_feature(MultiSetFeature.from_counts({"y": 1})),
                }
            },
        )
        methods = EvaluatorMethods(
            {
                "m1": MetricFunction(
                    calc_metric="FeaturewiseGini",
                    feature_getter=_extra_getter("s1"),
                ),
                "m2": MetricFunction(
                    calc_metric="FeaturewiseGini",
                    feature_getter=_extra_getter("s2"),
                ),
            }
        )
        outcome = evaluate_general_metrics(
            result=MultiRun([gt_0, gt_1], [sim_0, sim_1]),
            spec=EvaluatorSpec(["m1", "m2"], [0.5, 0.5]),
            methods=methods,
        )
        assert outcome.is_ok and outcome.report is not None
        m1_runs = outcome.report.metrics["m1"].comparison_runs
        m2_runs = outcome.report.metrics["m2"].comparison_runs
        assert [r.ground_truth_index for r in m1_runs] == [1, 0]
        assert [r.ground_truth_index for r in m2_runs] == [0, 1]
        assert outcome.report.metrics["m1"].comparison_total_scores.values == (0.0, 0.0)


class TestFlattenComparableCase:
    def test_thread_matched_preserves_none_without_occupying_data_slots(self) -> None:
        case = ComparableCase.thread_matched(
            {
                0: ThreadwiseComparableCase.gt_and_sim(
                    GTAndSim(ground_truth=["g0", None], compared="s0")
                ),
                1: ThreadwiseComparableCase.ground_truths([None, "g1"]),
            }
        )
        flat = flatten_comparable_case(case)
        assert flat.data == ("g0", "s0", "g1")
        idx_cols = flat.indexes.as_thread_matched()
        assert idx_cols[0].as_gt_and_sim() == GTAndSim(ground_truth=[0, None], compared=1)
        assert idx_cols[1].as_group() == (None, 2)

        restored = unflatten_comparable_case([x.upper() for x in flat.data], flat.indexes)
        restored_cols = restored.as_thread_matched()
        assert restored_cols[0].as_gt_and_sim() == GTAndSim(
            ground_truth=["G0", None], compared="S0"
        )
        assert restored_cols[1].as_group() == (None, "G1")

    @pytest.mark.parametrize(
        "branch",
        ["to_be_matched_gt", "to_be_matched_sim", "to_be_matched_gt_and_sim"],
    )
    def test_thread_unmatched_all_three_prematch_branches_roundtrip(self, branch: str) -> None:
        tw: ThreadwiseComparableCase[str] = ThreadwiseComparableCase(
            tag=branch,  # type: ignore[arg-type]
            payload=Pair("left", "right"),
        )
        case = ComparableCase.thread_unmatched(tw)
        flat = flatten_comparable_case(case)
        assert flat.data == ("left", "right")
        assert flat.indexes.as_thread_unmatched().as_pair() == Pair(0, 1)

        restored = unflatten_comparable_case([s.upper() for s in flat.data], flat.indexes)
        assert restored.as_thread_unmatched().tag == branch
        assert restored.as_thread_unmatched().as_pair() == Pair("LEFT", "RIGHT")
