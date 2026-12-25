"""Tests for callwatch, nsys (JSON & synthetic SQLite), code_diff adapters, and registry."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    AIInfraSimResult,
    CallwatchData,
    ComparableFeature,
    CompareCase,
    EvaluatorSpec,
    ExecutedCodeDiffData,
    MetricFunction,
    MetricValue,
    NsysData,
    compute_code_diff_distance,
    count_code_diff_added_deleted_lines,
    count_repomix_source_lines,
    default_evaluator_methods,
    evaluate_general_metrics,
    extract_executed_code_diff_line_count_feature,
    load_nsys_timelines,
    make_executed_code_diff_metric,
    make_nsys_structure_extractor,
    parse_callwatch_report,
    parse_code_diff_changed_lines,
    parse_nsys_sqlite_threads,
    parse_nsys_timeline_json,
)


def _create_synthetic_nsys_sqlite(path: Path) -> None:
    """Build a synthetic nsys-style SQLite DB with two processes and isolated threads."""
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS (
                globalTid INTEGER, start INTEGER, text TEXT, textId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                globalTid INTEGER, start INTEGER, nameId INTEGER
            );
            CREATE TABLE OSRT_API (globalTid INTEGER, start INTEGER, nameId INTEGER);
            """
        )
        conn.executemany(
            "INSERT INTO StringIds (id, value) VALUES (?, ?)",
            [
                (1, "cudaLaunchKernel"),
                (2, "cudaMemcpyAsync"),
                (3, "epoll_wait"),
                (4, "pthread_cond_wait"),
            ],
        )
        pid_main = 1000
        tid_main = 1000
        tid_exec = 1001
        tid_bg = 1002
        pid_other = 2000

        gtid_main = (pid_main << 24) | tid_main
        gtid_exec = (pid_main << 24) | tid_exec
        gtid_bg = (pid_main << 24) | tid_bg
        gtid_other = (pid_other << 24) | pid_other

        # Main thread events
        conn.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)",
            (gtid_main, 100, "03 enqueue"),
        )
        conn.execute("INSERT INTO OSRT_API VALUES (?, ?, ?)", (gtid_main, 200, 3))

        # Execute thread events
        conn.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)",
            (gtid_exec, 150, "05 execute"),
        )
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)",
            [
                (gtid_exec, 160, 1),
                (gtid_exec, 170, 2),
                (gtid_exec, 180, 1),
            ],
        )

        # Unrelated background thread in same process (must NEVER merge into execute!)
        conn.execute("INSERT INTO OSRT_API VALUES (?, ?, ?)", (gtid_bg, 165, 4))

        # Smaller unrelated helper process
        conn.execute("INSERT INTO OSRT_API VALUES (?, ?, ?)", (gtid_other, 50, 3))
        conn.commit()
    finally:
        conn.close()


def _frame(file: str, path: str, line: int, func: str, module: str) -> dict[str, object]:
    return {
        "file": file,
        "path": path,
        "line": line,
        "function": func,
        "qualname": func,
        "module": module,
        "source": None,
    }


class TestCallwatchAdapter:
    def test_aggregates_duplicate_function_stacks_and_orders_hits(self, tmp_path: Path) -> None:
        report_path = tmp_path / "cw.json"
        report_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
                    "filter": "python",
                    "scope": "user-code",
                    "allowed_dirs": [],
                    "stats": {"calls": 8, "hits": 8, "unique": 3, "suppressed": 0},
                    "hits": [
                        {
                            "index": 2,
                            "target": "a.b",
                            "count": 3,
                            "frames": [
                                _frame("a.py", "/a.py", 1, "main", "a"),
                                _frame("b.py", "/b.py", 2, "step", "b"),
                            ],
                        },
                        {
                            "index": 1,
                            "target": "a.init",
                            "count": 1,
                            "frames": [
                                _frame("a.py", "/a.py", 1, "main", "a"),
                                _frame("a.py", "/a.py", 5, "init", "a"),
                            ],
                        },
                        {
                            "index": 3,
                            "target": "a.b_other_line",
                            "count": 4,
                            "frames": [
                                _frame("other.py", "/other.py", 99, "main", "o"),
                                _frame("b.py", "/b.py", 88, "step", "b"),
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        parsed = parse_callwatch_report(report_path)
        # Same function tuple ("main", "step") aggregated across files/lines: 3 + 4 = 7
        assert parsed.stack_counts == {"main -> init": 1, "main -> step": 7}
        # Ordered by hit index: 1, 2, 3
        assert parsed.call_order == ("main -> init", "main -> step", "main -> step")

    def test_rejects_wrong_format(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"format": "other/1", "hits": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="callwatch/1"):
            parse_callwatch_report(bad)


class TestNsysAdapter:
    def test_json_multi_thread_selection_never_merges(self, tmp_path: Path) -> None:
        p = tmp_path / "trace.json"
        p.write_text(
            json.dumps(
                {
                    "format": "nsys-timeline/1",
                    "threads": {
                        "worker_a": ["nvtx:step", "cuda:cudaLaunchKernel"],
                        "worker_b": ["osrt:epoll_wait"],
                    },
                }
            ),
            encoding="utf-8",
        )
        tl = parse_nsys_timeline_json(p)
        # Without explicit thread_name (and no 'execute' thread), must refuse to merge!
        with pytest.raises(ValueError, match="refusing to merge"):
            tl.select_thread(None)
        assert tl.select_thread("worker_a") == ("nvtx:step", "cuda:cudaLaunchKernel")
        assert tl.select_thread("worker_b") == ("osrt:epoll_wait") or tl.select_thread(
            "worker_b"
        ) == ("osrt:epoll_wait",)

    def test_synthetic_sqlite_keeps_threads_strictly_isolated(self, tmp_path: Path) -> None:
        db_path = tmp_path / "synthetic.sqlite"
        _create_synthetic_nsys_sqlite(db_path)

        tl = parse_nsys_sqlite_threads(db_path)
        assert set(tl.threads.keys()) == {"main", "execute", "tid:1002"}
        assert tl.select_thread("main") == ("nvtx:03 enqueue", "osrt:epoll_wait")
        assert tl.select_thread("execute") == (
            "nvtx:05 execute",
            "cuda:cudaLaunchKernel",
            "cuda:cudaMemcpyAsync",
            "cuda:cudaLaunchKernel",
        )
        # Background thread event must NOT appear in execute or main
        assert "osrt:pthread_cond_wait" not in tl.select_thread("execute")
        assert tl.select_thread("tid:1002") == ("osrt:pthread_cond_wait",)
        assert load_nsys_timelines(db_path).select_thread("execute") == tl.select_thread("execute")

    def test_nsys_extractor_respects_thread_selector(self, tmp_path: Path) -> None:
        for name in ("gt_0.json", "gt_1.json"):
            (tmp_path / name).write_text(
                json.dumps(
                    {
                        "format": "nsys-timeline/1",
                        "threads": {
                            "main": ["nvtx:enqueue"],
                            "execute": ["nvtx:execute", "cuda:launch"],
                        },
                    }
                ),
                encoding="utf-8",
            )
        runs = [
            AIInfraExecResult(CallwatchData(f"cw_{i}.json"), NsysData(f"gt_{i}.json"), None)
            for i in range(2)
        ]
        ext_main = make_nsys_structure_extractor(thread_name="main")
        out = ext_main(CompareCase.ground_truths(runs), str(tmp_path))
        assert out.tag == "ground_truths"
        assert all(f == ComparableFeature.seq_feature(("nvtx:enqueue",)) for f in out.as_group())


class TestCodeDiffAndRegistryExtensibility:
    def test_parse_unified_diff_ignores_headers_and_context(self) -> None:
        diff = (
            "diff --git a/foo.py b/foo.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/foo.py\n"
            "+++ b/foo.py\n"
            "@@ -1,3 +1,4 @@\n"
            " unchanged()\n"
            "-old_line()\n"
            "+new_line()\n"
            "+new_line()\n"
            "\\ No newline at end of file\n"
        )
        counts = parse_code_diff_changed_lines(diff)
        assert counts == {"-old_line()": 1, "+new_line()": 2}
        assert count_code_diff_added_deleted_lines(diff) == (2, 1)
        assert parse_code_diff_changed_lines("") == {}
        assert parse_code_diff_changed_lines("   \n\t\n") == {}

        # Inside a unified-diff hunk, source lines starting with '++' or '--' become '+++' / '---'
        # and MUST be counted as real additions/deletions rather than dropped as file headers!
        hunk_triple_prefix = (
            "--- a/notes.md\n"
            "+++ b/notes.md\n"
            "@@ -1,2 +1,2 @@\n"
            "--- old horizontal rule\n"
            "+++ new plus prefix\n"
            " unchanged\n"
        )
        assert count_code_diff_added_deleted_lines(hunk_triple_prefix) == (1, 1)

    def test_same_line_edit_in_different_files_not_falsely_zero(self) -> None:
        diff_a = "--- a/foo.py\n+++ b/foo.py\n@@ -1,1 +1,2 @@\n pass\n+x = 1\n"
        diff_b = "--- a/bar.py\n+++ b/bar.py\n@@ -1,1 +1,2 @@\n pass\n+x = 1\n"
        gt = [
            AIInfraExecResult(
                CallwatchData(f"gt_{i}.json"),
                NsysData(f"gt_{i}.nsys.json"),
                ExecutedCodeDiffData("", 10),
            )
            for i in range(2)
        ]
        sim = [
            AIInfraExecResult(
                CallwatchData("sim_0.json"),
                NsysData("sim_0.nsys.json"),
                ExecutedCodeDiffData(diff_a, 11),
            ),
            AIInfraExecResult(
                CallwatchData("sim_1.json"),
                NsysData("sim_1.nsys.json"),
                ExecutedCodeDiffData(diff_b, 11),
            ),
        ]
        out = evaluate_general_metrics(
            result=AIInfraSimResult(gt, sim),
            spec=EvaluatorSpec(["executed_code_line_difference"], [1.0]),
            methods=default_evaluator_methods(),
            extra_data_root_dir=".",
        )
        assert not out.is_ok
        assert out.error is not None and "pair_diff_resolver" in out.error

    def test_count_repomix_source_lines_ignores_packaging_wrappers(self) -> None:
        xml_doc = (
            "<file_summary>Ignored summary</file_summary>\n"
            "<directory_structure>\nfoo.py\n</directory_structure>\n"
            "<files>\n"
            '<file path="foo.py">\n'
            "def f():\n"
            "    return 1\n"
            "</file>\n"
            '<file path="bar.py">\n'
            "x = 2\n"
            "</file>\n"
            "</files>\n"
        )
        assert count_repomix_source_lines(xml_doc) == 3

        txt_doc = (
            "This file is a merged representation.\n"
            "================\n"
            "File Summary\n"
            "================\n"
            "wrapper line\n"
            "================\n"
            "File: a.py\n"
            "================\n"
            "line1\n"
            "line2\n"
            "\n"
            "================\n"
            "File: b.py\n"
            "================\n"
            "line3\n"
            "\n\n\n"
            "================\n"
            "End of Codebase\n"
            "================\n"
        )
        assert count_repomix_source_lines(txt_doc) == 3

        md_doc = (
            "# File Summary\nignored\n"
            "## File: a.py\n"
            "```python\n"
            "a = 1\n"
            "b = 2\n"
            "```\n"
        )
        assert count_repomix_source_lines(md_doc) == 2

    def test_compute_code_diff_distance_formula_and_error_bounds(self) -> None:
        # Both empty and unchanged -> distance 0
        assert compute_code_diff_distance("", 0, 0) == MetricValue.distance(0.0)
        # Normal ratio: A=2, D=1, L_gt=10, L_sim=11 -> 3 / 21
        res = compute_code_diff_distance("-a\n+b\n+c\n", 10, 11)
        assert res.tag == "distance"
        assert math.isclose(res.value, 3.0 / 21.0, abs_tol=1e-12)
        # Full rewrite: A=5, D=5, L_gt=5, L_sim=5 -> 10 / 10 = 1.0
        full_diff = "-1\n-2\n-3\n-4\n-5\n+a\n+b\n+c\n+d\n+e\n"
        assert compute_code_diff_distance(full_diff, 5, 5) == MetricValue.distance(1.0)
        # Full deletion: L_gt=3, L_sim=0, D=3 -> 3 / 3 = 1.0
        assert compute_code_diff_distance("-1\n-2\n-3\n", 3, 0) == MetricValue.distance(1.0)

        # Zero denominator with non-zero changes -> error (no clamping)
        with pytest.raises(ValueError, match="repomix line sum is 0"):
            compute_code_diff_distance("+x\n", 0, 0)
        # Changed lines exceed denominator -> error (no clamping)
        with pytest.raises(ValueError, match="exceed repomix line sum"):
            compute_code_diff_distance("+a\n+b\n+c\n", 1, 1)

    def test_executed_code_line_difference_multirun_and_same_patch_intragroup_zero(self) -> None:
        patch = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,4 @@\n x = 1\n+y = 2\n+z = 3\n"
        gt = [
            AIInfraExecResult(
                CallwatchData(f"gt_{i}.json"),
                NsysData(f"gt_{i}.nsys.json"),
                ExecutedCodeDiffData("", 100),
            )
            for i in range(3)
        ]
        # sim_0 and sim_1 apply the EXACT same 2-line patch; sim_2 has 0 changes
        sim = [
            AIInfraExecResult(
                CallwatchData("sim_0.json"),
                NsysData("sim_0.nsys.json"),
                ExecutedCodeDiffData(patch, 102),
            ),
            AIInfraExecResult(
                CallwatchData("sim_1.json"),
                NsysData("sim_1.nsys.json"),
                ExecutedCodeDiffData(patch, 102),
            ),
            AIInfraExecResult(
                CallwatchData("sim_2.json"),
                NsysData("sim_2.nsys.json"),
                ExecutedCodeDiffData("", 100),
            ),
        ]
        outcome = evaluate_general_metrics(
            result=AIInfraSimResult(gt, sim),
            spec=EvaluatorSpec(["executed_code_line_difference"], [1.0]),
            methods=default_evaluator_methods(),
            extra_data_root_dir=".",
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["executed_code_line_difference"]
        assert me.ground_truth_value == MetricValue.distance(0.0)
        # Unordered pairs in sim: (0,1)=0.0, (0,2)=2/202, (1,2)=2/202 -> mean = (4/202)/3
        expected_sim_intra = (0.0 + 2.0 / 202.0 + 2.0 / 202.0) / 3.0
        assert math.isclose(me.simulated_value.value, expected_sim_intra, abs_tol=1e-12)
        assert math.isclose(me.comparison_runs[0].best_value.value, 2.0 / 202.0, abs_tol=1e-12)
        assert math.isclose(me.comparison_runs[1].best_value.value, 2.0 / 202.0, abs_tol=1e-12)
        assert me.comparison_runs[2].best_value.value == 0.0

    def test_executed_code_diff_rejects_no_code_diff_and_ambiguous_distinct_diffs(self) -> None:
        # Missing ExecutedCodeDiffData ($no_code_diff) fails when metric is evaluated
        gt_none = [
            AIInfraExecResult(CallwatchData(f"gt_{i}.json"), NsysData(f"gt_{i}.nsys.json"), None)
            for i in range(2)
        ]
        sim_none = [
            AIInfraExecResult(CallwatchData(f"sim_{i}.json"), NsysData(f"sim_{i}.nsys.json"), None)
            for i in range(2)
        ]
        outcome = evaluate_general_metrics(
            result=AIInfraSimResult(gt_none, sim_none),
            spec=EvaluatorSpec(["executed_code_line_difference"], [1.0]),
            methods=default_evaluator_methods(),
            extra_data_root_dir=".",
        )
        assert not outcome.is_ok
        assert outcome.error is not None and "no_code_diff" in outcome.error

        # Two distinct non-empty diffs without pair_diff_resolver must NOT fake one as pair diff
        gt = [
            AIInfraExecResult(
                CallwatchData(f"gt_{i}.json"),
                NsysData(f"gt_{i}.nsys.json"),
                ExecutedCodeDiffData("", 10),
            )
            for i in range(2)
        ]
        sim = [
            AIInfraExecResult(
                CallwatchData("sim_0.json"),
                NsysData("sim_0.nsys.json"),
                ExecutedCodeDiffData("+a = 1\n", 11),
                extra={"id": "s0"},
            ),
            AIInfraExecResult(
                CallwatchData("sim_1.json"),
                NsysData("sim_1.nsys.json"),
                ExecutedCodeDiffData("+b = 2\n+c = 3\n", 12),
                extra={"id": "s1"},
            ),
        ]
        out_ambig = evaluate_general_metrics(
            result=AIInfraSimResult(gt, sim),
            spec=EvaluatorSpec(["executed_code_line_difference"], [1.0]),
            methods=default_evaluator_methods(),
            extra_data_root_dir=".",
        )
        assert not out_ambig.is_ok
        assert out_ambig.error is not None and "pair_diff_resolver" in out_ambig.error

        # Providing explicit pair_diff_resolver evaluates exact pairwise diffs cleanly
        def resolver(a: AIInfraExecResult, b: AIInfraExecResult) -> str:
            if a.extra.get("id") == "s0" and b.extra.get("id") == "s1":
                return "-a = 1\n+b = 2\n+c = 3\n"
            assert a.code_diff is not None and b.code_diff is not None
            return b.code_diff.code_diff or a.code_diff.code_diff

        methods = default_evaluator_methods(code_diff_pair_resolver=resolver)
        out_exact = evaluate_general_metrics(
            result=AIInfraSimResult(gt, sim),
            spec=EvaluatorSpec(["executed_code_line_difference"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert out_exact.is_ok and out_exact.report is not None
        me = out_exact.report.metrics["executed_code_line_difference"]
        # sim_0 vs sim_1 exact diff has 1 del + 2 add = 3 over (11 + 12) = 23
        assert math.isclose(me.simulated_value.value, 3.0 / 23.0, abs_tol=1e-12)
        assert math.isclose(me.comparison_runs[0].best_value.value, 1.0 / 21.0, abs_tol=1e-12)
        assert math.isclose(me.comparison_runs[1].best_value.value, 2.0 / 22.0, abs_tol=1e-12)
        # Also test direct make_executed_code_diff_metric constructor
        assert make_executed_code_diff_metric(pair_diff_resolver=resolver).extractor is not None

    def test_registry_allows_registering_extra_general_metric(self) -> None:
        methods = default_evaluator_methods()
        methods.register(
            "code_diff_line_count_stddev",
            MetricFunction(
                extractor=extract_executed_code_diff_line_count_feature,
                calc_metric="ScalarStddev",
            ),
        )
        assert "code_diff_line_count_stddev" in methods

        gt = [
            AIInfraExecResult(
                CallwatchData("gt_0.json"),
                NsysData("gt_0.nsys.json"),
                ExecutedCodeDiffData("", 20),
            ),
            AIInfraExecResult(
                CallwatchData("gt_1.json"),
                NsysData("gt_1.nsys.json"),
                ExecutedCodeDiffData("", 20),
            ),
        ]
        sim = [
            AIInfraExecResult(
                CallwatchData("sim_0.json"),
                NsysData("sim_0.nsys.json"),
                ExecutedCodeDiffData("+a = 1\n+b = 2\n", 22),
            ),
            AIInfraExecResult(
                CallwatchData("sim_1.json"),
                NsysData("sim_1.nsys.json"),
                ExecutedCodeDiffData("+a = 1\n+b = 2\n+c = 3\n+d = 4\n", 24),
            ),
        ]
        outcome = evaluate_general_metrics(
            result=AIInfraSimResult(gt, sim),
            spec=EvaluatorSpec(["code_diff_line_count_stddev"], [1.0]),
            methods=methods,
            extra_data_root_dir=".",
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["code_diff_line_count_stddev"]
        assert me.ground_truth_value == MetricValue.smaller_is_better(0.0, unit="lines")
        assert me.simulated_value == MetricValue.smaller_is_better(1.0, unit="lines")
        assert me.ground_truth_scalar_mean == 0.0
        assert me.simulated_scalar_mean == 3.0
