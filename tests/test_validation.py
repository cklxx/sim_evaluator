"""Tests for ValidateEvaluationInputs and rev-3075 thread-data invariants."""

from __future__ import annotations

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    EvaluatorMethods,
    EvaluatorSpec,
    MetricFunction,
    MultiRun,
    NsysData,
    NsysRowId,
    default_evaluator_methods,
    validate_evaluation_inputs,
)


def _make_run(pid: int) -> AIInfraExecResult:
    return AIInfraExecResult(
        callwatch=CallwatchData({(pid, pid): CallwatchThreadData.from_stack_seq(["a", "b"])}),
        nsys=NsysData({NsysRowId.thread_id(pid, pid): ["cudaMalloc", "cudaFree"]}),
    )


def _make_valid_result(n: int = 2) -> MultiRun[AIInfraExecResult]:
    return MultiRun(
        ground_truth=[_make_run(100 + i) for i in range(n)],
        simulated=[_make_run(200 + i) for i in range(n)],
    )


class TestValidateEvaluationInputs:
    def test_valid_n2_and_zero_weight_on_one_metric(self) -> None:
        result = _make_valid_result(2)
        spec = EvaluatorSpec(
            metric_ids=["callwatch_stack_distance", "nsys_structure_distance"],
            weights=[0.0, 1.0],
        )
        res = validate_evaluation_inputs(result, spec, default_evaluator_methods())
        assert res.is_ok

    @pytest.mark.parametrize("n", [0, 1])
    def test_rejects_n_less_than_2(self, n: int) -> None:
        result = _make_valid_result(n)
        spec = EvaluatorSpec(metric_ids=["callwatch_stack_distance"], weights=[1.0])
        res = validate_evaluation_inputs(result, spec, default_evaluator_methods())
        assert not res.is_ok
        assert res.error is not None and "N >= 2" in res.error

    def test_rejects_mismatched_gt_and_sim_lengths(self) -> None:
        result = MultiRun(
            ground_truth=[_make_run(100 + i) for i in range(2)],
            simulated=[_make_run(200 + i) for i in range(3)],
        )
        spec = EvaluatorSpec(metric_ids=["callwatch_stack_distance"], weights=[1.0])
        res = validate_evaluation_inputs(result, spec)
        assert not res.is_ok
        assert res.error is not None and "equal length" in res.error

    def test_callwatch_thread_data_enforces_seq_and_counts_consistency(self) -> None:
        # Genuine empty thread is valid
        empty = CallwatchThreadData.empty()
        assert empty.stack_counts == {} and empty.stack_seq == ()

        # Inconsistent counts vs stack_seq MUST raise ValueError
        with pytest.raises(ValueError, match="stack_seq counts must equal stack_counts"):
            CallwatchThreadData(stack_counts={"a": 2}, stack_seq=["a"])
        with pytest.raises(ValueError, match="stack_seq counts must equal stack_counts"):
            CallwatchThreadData(stack_counts={"a": 1}, stack_seq=["a", "b"])
        with pytest.raises(ValueError, match="positive int"):
            CallwatchThreadData(stack_counts={"a": 0}, stack_seq=[])

    def test_nsys_row_id_serialization_and_filtering(self) -> None:
        ndata = NsysData.from_dict(
            {
                "row2timeline_data": {
                    "thread:100:101": ["cudaMalloc"],
                    "raw:42": ["gpu_meta"],
                }
            }
        )
        assert ndata.thread_timelines() == {(100, 101): ("cudaMalloc",)}
        roundtrip = NsysData.from_dict(ndata.to_dict())
        assert roundtrip == ndata

    def test_rejects_invalid_spec_weights_and_metric_ids(self) -> None:
        result = _make_valid_result(2)
        methods = default_evaluator_methods()

        bad_specs = [
            EvaluatorSpec([], []),
            EvaluatorSpec(["callwatch_stack_distance"], [0.5, 0.5]),
            EvaluatorSpec(["$callwatch_stack_distance"], [1.0]),
            EvaluatorSpec(["callwatch_stack_distance", "callwatch_stack_distance"], [0.5, 0.5]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [0.0, 0.0]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [-0.2, 1.2]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [0.4, 0.4]),
            EvaluatorSpec(["callwatch_stack_distance"], [float("nan")]),
            EvaluatorSpec(["callwatch_stack_distance"], [float("inf")]),
            EvaluatorSpec(["unknown_metric"], [1.0]),
            EvaluatorSpec(["executed_code_line_difference"], [1.0]),
        ]
        for spec in bad_specs:
            res = validate_evaluation_inputs(result, spec, methods)
            assert not res.is_ok, f"Expected spec {spec} to fail validation"

    def test_rejects_scalar_mean_and_unknown_thread_matcher(self) -> None:
        bad_calc = {
            "bad_scalar": MetricFunction(
                calc_metric="ScalarMean",  # type: ignore[arg-type]
            )
        }
        res = validate_evaluation_inputs(
            _make_valid_result(2),
            EvaluatorSpec(["bad_scalar"], [1.0]),
            bad_calc,
        )
        assert not res.is_ok and res.error is not None and "ScalarMean" in res.error
        with pytest.raises(ValueError, match="ScalarMean"):
            EvaluatorMethods(bad_calc)

        bad_matcher = {
            "bad_m": MetricFunction(
                thread_matcher="UnknownMatcher",  # type: ignore[arg-type]
                calc_metric="FeaturewiseGini",
            )
        }
        res2 = validate_evaluation_inputs(
            _make_valid_result(2),
            EvaluatorSpec(["bad_m"], [1.0]),
            bad_matcher,
        )
        assert not res2.is_ok and res2.error is not None and "UnknownMatcher" in res2.error
        with pytest.raises(ValueError, match="UnknownMatcher"):
            EvaluatorMethods(bad_matcher)
