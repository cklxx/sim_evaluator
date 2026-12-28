"""End-to-end verification of the complete multi-thread walkthrough case."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sim_evaluator import (
    EvaluatorSpec,
    MetricValue,
    default_evaluator_methods,
    evaluate_general_metrics,
    is_rp_expr_available,
    multi_run_exec_result_from_dict,
)

CASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "complete_case"
    / "multithread_walkthrough.json"
)


@pytest.mark.skipif(not is_rp_expr_available(), reason="requires lixinqi/rp_expr")
def test_complete_multithread_walkthrough_intermediate_and_final_results() -> None:
    payload = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    result = multi_run_exec_result_from_dict(payload["result"])
    spec = EvaluatorSpec.from_dict(payload["spec"])

    outcome = evaluate_general_metrics(
        result=result,
        spec=spec,
        methods=default_evaluator_methods(),
    )
    assert outcome.is_ok and outcome.report is not None, outcome.error
    report = outcome.report

    # 1. callwatch_stack_distance: PID/TID renumbering + same-stack-different-order => 0.0
    m_stack = report.metrics["callwatch_stack_distance"]
    assert m_stack.matched_threads.ground_truth_star.center_run_index == 0
    assert m_stack.matched_threads.simulated_star.center_run_index == 0
    assert m_stack.matched_threads.thread_id_matrix.ground_truth == (
        ((101, 1001), (101, 1002), (101, 1003)),
        ((102, 2008), (102, 2005), (102, 2009)),
        ((103, 3004), (103, 3001), None),
    )
    assert m_stack.matched_threads.thread_id_matrix.simulated == (
        ((201, 4007), (201, 4002), (201, 4009)),
        ((202, 5003), (202, 5008), (202, 5006)),
        ((203, 6002), (203, 6005), None),
    )
    assert math.isclose(m_stack.ground_truth_value.value, 1 / 3, abs_tol=1e-9)
    assert math.isclose(m_stack.simulated_value.value, 1 / 3, abs_tol=1e-9)
    assert [r.ground_truth_index for r in m_stack.comparison_runs] == [0, 0, 2]
    assert all(r.best_value == MetricValue.distance(0.0) for r in m_stack.comparison_runs)
    # Sim[2] vs GT[2] excludes (nil, nil) from denominator; Sim[2] vs GT[0] penalizes nil as 1.0
    assert m_stack.comparison_runs[2].candidate_thread_values[0] == (
        MetricValue.distance(0.0),
        MetricValue.distance(0.0),
        MetricValue.distance(1.0),
    )
    assert m_stack.comparison_runs[2].candidate_thread_values[2] == (
        MetricValue.distance(0.0),
        MetricValue.distance(0.0),
        None,
    )

    # 2. callwatch_call_order_distance & nsys_structure_distance:
    #    Sim[0] autograd batched order surfaces 0.500000 on col 1 -> 1/6 across 3 cols,
    #    and causes simulated_star center to shift from 0 -> 1!
    for mid in ("callwatch_call_order_distance", "nsys_structure_distance"):
        me = report.metrics[mid]
        assert me.matched_threads.ground_truth_star.center_run_index == 0
        assert me.matched_threads.simulated_star.center_run_index == 1
        assert [r.ground_truth_index for r in me.comparison_runs] == [0, 0, 2]
        assert math.isclose(me.comparison_runs[0].best_value.value, 1 / 6, abs_tol=1e-9)
        assert math.isclose(me.comparison_runs[1].best_value.value, 0.0, abs_tol=1e-9)
        assert math.isclose(me.comparison_runs[2].best_value.value, 0.0, abs_tol=1e-9)
        assert math.isclose(me.comparison_statistics.mean.value, 1 / 18, abs_tol=1e-9)

    # 3. Dot weighted totals across all 3 equal-weight metrics
    totals = m_stack.comparison_total_scores
    assert math.isclose(m_stack.ground_truth_total_score, 1 / 3, abs_tol=1e-9)
    assert math.isclose(totals.values[0], 1 / 9, abs_tol=1e-9)
    assert math.isclose(totals.values[1], 0.0, abs_tol=1e-9)
    assert math.isclose(totals.values[2], 0.0, abs_tol=1e-9)
    assert math.isclose(totals.mean, 1 / 27, abs_tol=1e-9)
