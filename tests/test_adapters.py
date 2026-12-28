"""Tests for callwatch and nsys (JSON & SQLite) preparation adapters and registry."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    ComparableFeature,
    EvaluatorSpec,
    MetricBoundary,
    MetricFunction,
    MetricValue,
    MultiRun,
    NsysData,
    NsysRowId,
    default_evaluator_methods,
    evaluate_general_metrics,
    load_callwatch_data,
    load_nsys_data,
    load_nsys_timelines,
    parse_callwatch_report,
    parse_nsys_sqlite_threads,
    parse_nsys_timeline_json,
    prepare_exec_result_from_files,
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

        conn.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)",
            (gtid_main, 100, "03 enqueue"),
        )
        conn.execute("INSERT INTO OSRT_API VALUES (?, ?, ?)", (gtid_main, 200, 3))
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
        conn.execute("INSERT INTO OSRT_API VALUES (?, ?, ?)", (gtid_bg, 165, 4))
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
    def test_aggregates_duplicate_stacks_and_preserves_full_repetitions(
        self, tmp_path: Path
    ) -> None:
        report_path = tmp_path / "cw.json"
        report_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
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
        assert parsed.stack_counts == {"main -> init": 1, "main -> step": 7}
        # stack_seq retains full count repetitions so Counter(stack_seq) == stack_counts
        assert len(parsed.stack_seq) == 8
        assert parsed.stack_seq[0] == "main -> init"
        assert parsed.stack_seq.count("main -> step") == 7

        cw_data = load_callwatch_data(report_path)
        assert (0, 0) in cw_data.thread_id2stack_sets
        assert cw_data.thread_id2stack_sets[(0, 0)].stack_counts == parsed.stack_counts

    def test_rejects_wrong_format(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"format": "other/1", "hits": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="callwatch/1"):
            parse_callwatch_report(bad)


class TestNsysAdapterAndPreparation:
    def test_json_multi_thread_selection_never_merges(self, tmp_path: Path) -> None:
        p = tmp_path / "trace.json"
        p.write_text(
            json.dumps(
                {
                    "format": "nsys-timeline/1",
                    "threads": {
                        "10:10": ["nvtx:step", "cuda:cudaLaunchKernel"],
                        "10:11": ["osrt:epoll_wait"],
                    },
                    "raw_rows": {"501": ["gpu:summary"]},
                }
            ),
            encoding="utf-8",
        )
        tl = parse_nsys_timeline_json(p)
        with pytest.raises(ValueError, match="refusing to merge"):
            tl.select_thread(None)
        ndata = load_nsys_data(p)
        assert ndata.thread_timelines() == {
            (10, 10): ("nvtx:step", "cuda:cudaLaunchKernel"),
            (10, 11): ("osrt:epoll_wait",),
        }
        assert ndata.row2timeline_data[NsysRowId.raw_row_uid(501)] == ("gpu:summary",)

    def test_synthetic_sqlite_keeps_threads_isolated_with_real_pid_tid(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "synthetic.sqlite"
        _create_synthetic_nsys_sqlite(db_path)

        tl = parse_nsys_sqlite_threads(db_path)
        assert set(tl.threads.keys()) == {"main", "execute", "tid:1002"}
        assert tl.select_thread("execute") == (
            "nvtx:05 execute",
            "cuda:cudaLaunchKernel",
            "cuda:cudaMemcpyAsync",
            "cuda:cudaLaunchKernel",
        )
        assert "osrt:pthread_cond_wait" not in tl.select_thread("execute")
        assert load_nsys_timelines(db_path).select_thread("execute") == tl.select_thread("execute")

        ndata = load_nsys_data(db_path, mode="raw_threads")
        assert set(ndata.thread_timelines().keys()) == {(1000, 1000), (1000, 1001), (1000, 1002)}

    def test_prepare_exec_result_aligns_single_thread_callwatch_to_nsys_main_tid(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "run.sqlite"
        _create_synthetic_nsys_sqlite(db_path)
        cw_path = tmp_path / "run_cw.json"
        cw_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
                    "hits": [
                        {
                            "index": 1,
                            "count": 2,
                            "frames": [_frame("a.py", "/a.py", 1, "main", "a")],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        exec_res = prepare_exec_result_from_files(cw_path, db_path, nsys_mode="raw_threads")
        assert exec_res.candidate_thread_ids() == ((1000, 1000), (1000, 1001), (1000, 1002))
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1000)].stack_counts == {"main": 2}
        # Remaining C++-only nsys threads get genuine empty CallwatchThreadData
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1001)] == CallwatchThreadData.empty()
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1002)] == CallwatchThreadData.empty()

    def test_prepare_exec_result_with_explicit_callwatch_pid_tid_completes_union(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "run.sqlite"
        _create_synthetic_nsys_sqlite(db_path)
        cw_path = tmp_path / "run_cw.json"
        cw_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
                    "hits": [
                        {
                            "index": 1,
                            "count": 2,
                            "pid": 1000,
                            "tid": 1000,
                            "frames": [_frame("a.py", "/a.py", 1, "main", "a")],
                        },
                        {
                            "index": 2,
                            "count": 1,
                            "pid": 1000,
                            "tid": 1099,
                            "frames": [_frame("bg.py", "/bg.py", 5, "report", "bg")],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        exec_res = prepare_exec_result_from_files(cw_path, db_path, nsys_mode="raw_threads")
        assert exec_res.candidate_thread_ids() == (
            (1000, 1000),
            (1000, 1001),
            (1000, 1002),
            (1000, 1099),
        )
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1000)].stack_counts == {"main": 2}
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1099)].stack_counts == {"report": 1}
        assert exec_res.callwatch.thread_id2stack_sets[(1000, 1001)] == CallwatchThreadData.empty()
        assert exec_res.nsys.thread_timelines()[(1000, 1099)] == ()

    def test_registry_allows_registering_extra_general_metric(self) -> None:
        methods = default_evaluator_methods()
        methods.register(
            "custom_thread_latency_stddev",
            MetricFunction(
                feature_selector=lambda run, tid: run.extra[tid],
                thread_matcher="MatchThreadByStackSet",
                calc_metric="ScalarStddev",
                boundary=MetricBoundary(
                    empty_value=MetricValue.smaller_is_better(0.0, unit="ms"),
                    unmatched_value=None,
                ),
            ),
        )
        assert "custom_thread_latency_stddev" in methods

        gt = [
            AIInfraExecResult(
                CallwatchData({(10, 10): CallwatchThreadData.from_stack_seq(["step"])}),
                NsysData({}),
                extra={(10, 10): ComparableFeature.int_feature(10, unit="ms")},
            ),
            AIInfraExecResult(
                CallwatchData({(11, 11): CallwatchThreadData.from_stack_seq(["step"])}),
                NsysData({}),
                extra={(11, 11): ComparableFeature.int_feature(10, unit="ms")},
            ),
        ]
        sim = [
            AIInfraExecResult(
                CallwatchData({(20, 20): CallwatchThreadData.from_stack_seq(["step"])}),
                NsysData({}),
                extra={(20, 20): ComparableFeature.int_feature(12, unit="ms")},
            ),
            AIInfraExecResult(
                CallwatchData({(21, 21): CallwatchThreadData.from_stack_seq(["step"])}),
                NsysData({}),
                extra={(21, 21): ComparableFeature.int_feature(16, unit="ms")},
            ),
        ]
        outcome = evaluate_general_metrics(
            result=MultiRun(gt, sim),
            spec=EvaluatorSpec(["custom_thread_latency_stddev"], [1.0]),
            methods=methods,
        )
        assert outcome.is_ok and outcome.report is not None
        me = outcome.report.metrics["custom_thread_latency_stddev"]
        assert me.ground_truth_value == MetricValue.smaller_is_better(0.0, unit="ms")
        assert me.simulated_value == MetricValue.smaller_is_better(2.0, unit="ms")
        assert me.ground_truth_scalar_mean == 10.0
        assert me.simulated_scalar_mean == 14.0
