"""Tests for StructuralDiff and isolated `lixinqi/rp_expr` adapter integration."""

from __future__ import annotations

import builtins
import math
from collections.abc import Sequence
from typing import Any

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
    LixinqiRpExprAdapter,
    MetricFunction,
    MetricValue,
    MultiSetFeature,
    NsysData,
    RpExprUnavailableError,
    SeqFeature,
    evaluate_general_metrics,
    is_rp_expr_available,
    structural_diff,
)


class _StubRpExprAdapter:
    """Deterministic stub adapter verifying StructuralDiff isolation boundary."""

    def __init__(self, outputs: list[MultiSetFeature[int]]) -> None:
        self.outputs = outputs
        self.received_sequences: list[tuple[SeqFeature, ...]] = []

    def sequences_to_multisets(
        self,
        sequences: Sequence[SeqFeature],
    ) -> list[MultiSetFeature[int]]:
        self.received_sequences.append(tuple(sequences))
        return list(self.outputs)


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
class TestRealLixinqiRpExprIntegration:
    def test_joint_parse_single_call_per_body_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import rp_expr

        real_fn = rp_expr.get_unique_symbols_in_lets
        call_count = 0

        def counting_get_unique(expr: Any) -> Any:
            nonlocal call_count
            call_count += 1
            return real_fn(expr)

        monkeypatch.setattr(rp_expr, "get_unique_symbols_in_lets", counting_get_unique)

        adapter = LixinqiRpExprAdapter(window_size=8, fold_policy="default")
        seq_a = tuple([0, 1] * 5)
        seq_b = tuple([0, 1] * 4)

        multisets = adapter.sequences_to_multisets([seq_a, seq_b])
        # Under rp_expr@2433e655, get_unique_symbols_in_lets is called ONCE on the joint expr
        assert call_count == 1
        assert len(multisets) == 2

        ms_a, ms_b = multisets
        assert dict(sorted(ms_a.elem2counts.items())) == {0: 5, 1: 5, 2: 1, 3: 2}
        assert dict(sorted(ms_b.elem2counts.items())) == {0: 4, 1: 4, 2: 1, 3: 1}

        # StructuralDiff delegates internally to FeaturewiseGini and reflects count differences
        gini_calls = 0

        def spy_gini(sets: Sequence[MultiSetFeature[Any]]) -> MetricValue:
            nonlocal gini_calls
            gini_calls += 1
            from sim_evaluator import featurewise_gini

            return featurewise_gini(sets)

        diff = structural_diff([seq_a, seq_b], gini=spy_gini, adapter=adapter)
        assert gini_calls == 1
        assert diff.tag == "distance"
        assert 0.0 < diff.value < 1.0

    def test_identical_sequences_return_zero(self) -> None:
        seq = tuple(["launch", "memcpy", "sync"] * 4)
        res = structural_diff([seq, seq])
        assert res == MetricValue.distance(0.0)

        res3 = structural_diff([seq, seq, seq])
        assert res3 == MetricValue.distance(0.0)

    def test_order_difference_produces_positive_distance(self) -> None:
        seq_a = tuple(["a", "b", "c"] * 4)
        seq_b = tuple(["a", "c", "b"] * 4)
        res = structural_diff([seq_a, seq_b])
        assert res.tag == "distance"
        assert res.value > 0.0

    def test_empty_sequences_and_mixed_empty_sequences(self) -> None:
        # All empty -> distance 0.0
        assert structural_diff([(), ()]) == MetricValue.distance(0.0)
        assert structural_diff([(), (), ()]) == MetricValue.distance(0.0)

        # One non-empty, one empty -> distance 1.0
        non_empty = tuple(["op_a", "op_b"] * 3)
        assert structural_diff([non_empty, ()]) == MetricValue.distance(1.0)
        assert structural_diff([(), non_empty]) == MetricValue.distance(1.0)

        # N=3: two identical non-empty + one empty -> each token has counts [c, c, 0],
        # pair_sum = 2c, (N-1)*total = 2*(2c) = 4c -> contribution = 0.5
        res_mixed = structural_diff([non_empty, (), non_empty])
        assert res_mixed.tag == "distance"
        assert math.isclose(res_mixed.value, 0.5, rel_tol=0.0, abs_tol=1e-12)

    def test_str_and_int_primitives_do_not_collide(self) -> None:
        res = structural_diff([(0, 0, 0), ("0", "0", "0")])
        assert res == MetricValue.distance(1.0)

    def test_n3_joint_parsing_preserves_order(self) -> None:
        seq_a = tuple([0, 1] * 4)
        seq_b = tuple([0, 1] * 3)
        seq_c = tuple([0, 1] * 2)
        res = structural_diff([seq_a, seq_b, seq_c])
        assert res.tag == "distance"
        assert 0.0 < res.value < 1.0


class TestIsolatedAdapterBehavior:
    def test_custom_adapter_delegates_to_gini(self) -> None:
        stub = _StubRpExprAdapter(
            [
                MultiSetFeature.from_counts({10: 3, 20: 1}),
                MultiSetFeature.from_counts({10: 1}),
            ]
        )
        # token 10: |3-1|/4 = 0.5; token 20: |1-0|/1 = 1.0 -> mean = 0.75
        res = structural_diff([("a", "b"), ("a",)], adapter=stub)
        assert math.isclose(res.value, 0.75, rel_tol=0.0, abs_tol=1e-12)
        assert stub.received_sequences == [(("a", "b"), ("a",))]

    def test_missing_rp_expr_raises_explicit_error_and_fails_evaluation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "rp_expr" or name.startswith("rp_expr."):
                raise ImportError("simulated missing rp_expr")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        with pytest.raises(RpExprUnavailableError):
            structural_diff([("a", "b"), ("a", "b")])

        # Also verify EvaluateGeneralMetrics surfaces error instead of faking a score
        def seq_extractor(
            case: CompareCase[AIInfraExecResult], _root: str
        ) -> CompareCase[ComparableFeature]:
            if case.tag == "ground_truths":
                return CompareCase.ground_truths(
                    [ComparableFeature.seq_feature(("a", "b")) for _ in case.as_group()]
                )
            if case.tag == "simulated":
                return CompareCase.simulated(
                    [ComparableFeature.seq_feature(("a", "b")) for _ in case.as_group()]
                )
            pair = case.as_gt_and_sim()
            return CompareCase.gt_and_sim(
                GTAndSim(
                    ground_truth=[
                        ComparableFeature.seq_feature(("a", "b")) for _ in pair.ground_truth
                    ],
                    compared=ComparableFeature.seq_feature(("a", "b")),
                )
            )

        methods = EvaluatorMethods(
            {"seq_metric": MetricFunction(extractor=seq_extractor, calc_metric="StructuralDiff")}
        )
        runs_gt = [
            AIInfraExecResult(CallwatchData(f"gt_{i}.json"), NsysData(f"gt_{i}.nsys.json"), None)
            for i in range(2)
        ]
        runs_sim = [
            AIInfraExecResult(CallwatchData(f"sim_{i}.json"), NsysData(f"sim_{i}.nsys.json"), None)
            for i in range(2)
        ]
        outcome = evaluate_general_metrics(
            result=AIInfraSimResult(ground_truth=runs_gt, simulated=runs_sim),
            spec=EvaluatorSpec(metric_ids=["seq_metric"], weights=[1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.error is not None
        assert "RpExprUnavailableError" in outcome.error

    @pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
    def test_incompatible_legacy_tuple_return_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import rp_expr

        monkeypatch.setattr(
            rp_expr,
            "get_unique_symbols_in_lets",
            lambda _expr: ([{0}, {0}], {0: 2}),
        )
        with pytest.raises(RuntimeError, match="2433e655"):
            structural_diff([(0, 1, 0, 1), (0, 1, 0, 1)])
