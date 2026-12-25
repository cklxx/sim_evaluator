"""Tests for ValidateEvaluationInputs and spec/path constraints."""

from __future__ import annotations

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    AIInfraSimResult,
    CallwatchData,
    ComparableFeature,
    CompareCase,
    EvaluatorMethods,
    EvaluatorSpec,
    MetricFunction,
    NsysData,
    default_evaluator_methods,
    validate_evaluation_inputs,
)


def _make_run(prefix: str, idx: int) -> AIInfraExecResult:
    return AIInfraExecResult(
        callwatch=CallwatchData(f"{prefix}_{idx}_cw.json"),
        nsys=NsysData(f"{prefix}_{idx}_nsys.json"),
        code_diff="",
    )


def _make_valid_result(n: int = 2) -> AIInfraSimResult:
    return AIInfraSimResult(
        ground_truth=[_make_run("gt", i) for i in range(n)],
        simulated=[_make_run("sim", i) for i in range(n)],
    )


class TestValidateEvaluationInputs:
    def test_valid_n2_and_zero_weight_on_one_metric(self) -> None:
        result = _make_valid_result(2)
        spec = EvaluatorSpec(
            metric_ids=["callwatch_stack_distance", "executed_code_line_difference"],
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
        result = AIInfraSimResult(
            ground_truth=[_make_run("gt", i) for i in range(2)],
            simulated=[_make_run("sim", i) for i in range(3)],
        )
        spec = EvaluatorSpec(metric_ids=["callwatch_stack_distance"], weights=[1.0])
        res = validate_evaluation_inputs(result, spec)
        assert not res.is_ok
        assert res.error is not None and "equal length" in res.error

    def test_rejects_duplicate_callwatch_paths_across_gt_and_sim(self) -> None:
        gt = [_make_run("gt", 0), _make_run("gt", 1)]
        # Reuse gt_0's callwatch path via ./ normalization
        sim = [
            AIInfraExecResult(
                callwatch=CallwatchData("./gt_0_cw.json"),
                nsys=NsysData("sim_0_nsys.json"),
                code_diff="",
            ),
            _make_run("sim", 1),
        ]
        res = validate_evaluation_inputs(
            AIInfraSimResult(gt, sim),
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
        )
        assert not res.is_ok
        assert res.error is not None and "Duplicate callwatch" in res.error

    def test_rejects_duplicate_nsys_paths(self) -> None:
        gt = [
            _make_run("gt", 0),
            AIInfraExecResult(
                callwatch=CallwatchData("gt_1_cw.json"),
                nsys=NsysData("gt_0_nsys.json"),
                code_diff="",
            ),
        ]
        sim = [_make_run("sim", 0), _make_run("sim", 1)]
        res = validate_evaluation_inputs(
            AIInfraSimResult(gt, sim),
            EvaluatorSpec(["nsys_structure_distance"], [1.0]),
        )
        assert not res.is_ok
        assert res.error is not None and "Duplicate nsys" in res.error

    @pytest.mark.parametrize(
        "bad_path", ["", "  ", "/abs/path.json", "../escape.json", "a\\b.json"]
    )
    def test_rejects_invalid_relative_paths(self, bad_path: str) -> None:
        gt = [
            AIInfraExecResult(CallwatchData(bad_path), NsysData("gt_0_nsys.json"), ""),
            _make_run("gt", 1),
        ]
        sim = [_make_run("sim", 0), _make_run("sim", 1)]
        res = validate_evaluation_inputs(
            AIInfraSimResult(gt, sim),
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
        )
        assert not res.is_ok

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
        ]
        for spec in bad_specs:
            res = validate_evaluation_inputs(result, spec, methods)
            assert not res.is_ok, f"Expected spec {spec} to fail validation"

    def test_rejects_scalar_mean_as_calc_metric(self) -> None:
        def dummy_ext(
            case: CompareCase[AIInfraExecResult], _root: str
        ) -> CompareCase[ComparableFeature]:
            return CompareCase.ground_truths([])

        methods_dict = {
            "bad_scalar": MetricFunction(
                extractor=dummy_ext,
                calc_metric="ScalarMean",  # type: ignore[arg-type]
            )
        }
        res = validate_evaluation_inputs(
            _make_valid_result(2),
            EvaluatorSpec(["bad_scalar"], [1.0]),
            methods_dict,
        )
        assert not res.is_ok
        assert res.error is not None and "ScalarMean" in res.error

        with pytest.raises(ValueError, match="ScalarMean"):
            EvaluatorMethods(methods_dict)
