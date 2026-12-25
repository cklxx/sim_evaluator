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
        "executed_code_line_difference",
    ]
    assert report["spec"]["weights"] == [0.25, 0.25, 0.25, 0.25]

    metrics = report["metrics"]
    assert set(metrics.keys()) == set(report["spec"]["metric_ids"])
    # sim_0 matches gt_0 identically across all 4 metrics -> best_value == 0.0, total == 0.0
    for mid in report["spec"]["metric_ids"]:
        assert metrics[mid]["ground_truth_value"]["value"] == 0.0
        assert metrics[mid]["comparison_runs"][0]["best_value"]["value"] == 0.0
        assert metrics[mid]["comparison_runs"][0]["ground_truth_index"] == 0
        assert metrics[mid]["comparison_statistics"]["count"] == 2
        assert metrics[mid]["ground_truth_scalar_mean"] is None
        assert metrics[mid]["simulated_scalar_mean"] is None

    # sim_1 differs in callwatch stack counts, nsys sequence length, and code_diff -> total > 0
    totals = metrics["callwatch_stack_distance"]["comparison_total_scores"]["values"]
    assert len(totals) == 2
    assert totals[0] == 0.0
    assert totals[1] > 0.0


def test_cli_returns_nonzero_and_error_json_on_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_json = tmp_path / "bad_input.json"
    bad_json.write_text(
        json.dumps(
            {
                "extra_data_root_dir": str(tmp_path),
                "spec": {
                    "metric_ids": ["callwatch_stack_distance"],
                    "weights": [1.0],
                },
                "result": {
                    "ground_truth": [
                        {
                            "callwatch": {"relative_file_path": "missing_0.json"},
                            "nsys": {"relative_file_path": "gt_0.nsys.json"},
                            "no_code_diff": None,
                        },
                        {
                            "callwatch": {"relative_file_path": "missing_1.json"},
                            "nsys": {"relative_file_path": "gt_1.nsys.json"},
                            "no_code_diff": None,
                        },
                    ],
                    "simulated": [
                        {
                            "callwatch": {"relative_file_path": "sim_0.json"},
                            "nsys": {"relative_file_path": "sim_0.nsys.json"},
                            "no_code_diff": None,
                        },
                        {
                            "callwatch": {"relative_file_path": "sim_1.json"},
                            "nsys": {"relative_file_path": "sim_1.nsys.json"},
                            "no_code_diff": None,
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
