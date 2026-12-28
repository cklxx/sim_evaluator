"""End-to-end CLI tests against `examples/sample_input.json` and error cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim_evaluator import is_rp_expr_available
from sim_evaluator.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_INPUT = REPO_ROOT / "examples" / "sample_input.json"


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
def test_cli_runs_sample_input_successfully(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([str(SAMPLE_INPUT)])
    assert exit_code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert "ok" in payload
    report = payload["ok"]
    assert report["spec"]["metric_ids"] == [
        "callwatch_stack_distance",
        "callwatch_call_order_distance",
        "nsys_structure_distance",
    ]
    assert report["spec"]["weights"] == [0.4, 0.3, 0.3]

    metrics = report["metrics"]
    assert set(metrics.keys()) == set(report["spec"]["metric_ids"])
    # sim_0 matches gt_0 identically across both matched threads -> best_value == 0.0, total == 0.0
    for mid in report["spec"]["metric_ids"]:
        assert metrics[mid]["ground_truth_value"]["value"] == 0.0
        assert metrics[mid]["comparison_runs"][0]["best_value"]["value"] == 0.0
        assert metrics[mid]["comparison_runs"][0]["ground_truth_index"] == 0
        assert len(metrics[mid]["comparison_runs"][0]["candidate_thread_values"]) == 2
        assert len(metrics[mid]["ground_truth_thread_values"]) == 2
        assert metrics[mid]["matched_threads"]["ground_truth_star"]["center_run_index"] == 0
        assert metrics[mid]["comparison_statistics"]["count"] == 2
        assert metrics[mid]["ground_truth_scalar_mean"] is None
        assert metrics[mid]["simulated_scalar_mean"] is None

    # sim_1 differs in thread 0 stack count, stack order, and nsys length -> total > 0
    totals = metrics["callwatch_stack_distance"]["comparison_total_scores"]["values"]
    assert len(totals) == 2
    assert totals[0] == 0.0
    assert totals[1] > 0.0


def test_cli_returns_nonzero_and_error_json_on_invalid_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_json = tmp_path / "bad_input.json"
    bad_json.write_text(
        json.dumps(
            {
                "spec": {
                    "metric_ids": ["callwatch_stack_distance"],
                    "weights": [1.0],
                },
                "result": {
                    "ground_truth": [
                        {
                            "callwatch": {
                                "thread_id2stack_sets": {
                                    "1:1": {
                                        "stack_counts": {"a": 2},
                                        "stack_seq": ["a"],  # violates counts == seq invariant!
                                    }
                                }
                            },
                            "nsys": {"row2timeline_data": {}},
                        },
                        {
                            "callwatch": {"thread_id2stack_sets": {}},
                            "nsys": {"row2timeline_data": {}},
                        },
                    ],
                    "simulated": [
                        {
                            "callwatch": {"thread_id2stack_sets": {}},
                            "nsys": {"row2timeline_data": {}},
                        },
                        {
                            "callwatch": {"thread_id2stack_sets": {}},
                            "nsys": {"row2timeline_data": {}},
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    exit_code = main([str(bad_json)])
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert "error" in payload
    assert "ok" not in payload
