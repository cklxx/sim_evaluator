"""Tests for callwatch, nsys (JSON & synthetic SQLite), code_diff adapters, and registry."""

from __future__ import annotations

import json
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
    MetricFunction,
    MetricValue,
    NsysData,
    default_evaluator_methods,
    evaluate_general_metrics,
    extract_executed_code_diff_line_count_feature,
    load_nsys_timelines,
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
            AIInfraExecResult(CallwatchData(f"cw_{i}.json"), NsysData(f"gt_{i}.json"), "")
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
            "--- a/foo.py\n"
            "+++ b/foo.py\n"
            "@@ -1,3 +1,4 @@\n"
            " unchanged()\n"
            "-old_line()\n"
            "+new_line()\n"
            "+new_line()\n"
        )
        counts = parse_code_diff_changed_lines(diff)
        assert counts == {"-old_line()": 1, "+new_line()": 2}
        assert parse_code_diff_changed_lines("") == {}
        assert parse_code_diff_changed_lines("   \n\t\n") == {}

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
            AIInfraExecResult(CallwatchData("gt_0.json"), NsysData("gt_0.nsys.json"), ""),
            AIInfraExecResult(CallwatchData("gt_1.json"), NsysData("gt_1.nsys.json"), ""),
        ]
        sim = [
            AIInfraExecResult(
                CallwatchData("sim_0.json"),
                NsysData("sim_0.nsys.json"),
                "+a = 1\n+b = 2\n",
            ),
            AIInfraExecResult(
                CallwatchData("sim_1.json"),
                NsysData("sim_1.nsys.json"),
                "+a = 1\n+b = 2\n+c = 3\n+d = 4\n",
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
