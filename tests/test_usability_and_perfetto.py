"""Tests for directory discovery, Markdown reporting, JSONL traces, and Perfetto export."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest

from sim_evaluator import (
    discover_request_from_dir,
    export_perfetto_comparison,
    format_report_markdown,
    is_rp_expr_available,
    load_nsys_timelines,
    parse_metaops_jsonl_trace,
)
from sim_evaluator.cli import main


def _write_callwatch_json(path: Path, calls: list[str]) -> None:
    payload = {
        "format": "callwatch/1",
        "filter": "python",
        "scope": "user-code",
        "allowed_dirs": [],
        "stats": {"calls": len(calls), "hits": len(calls), "unique": len(calls), "suppressed": 0},
        "hits": [
            {
                "index": idx + 1,
                "target": name,
                "count": 2,
                "frames": [
                    {
                        "file": "train.py",
                        "path": "/app/train.py",
                        "line": 10 + idx,
                        "function": name.split(":")[-1],
                        "qualname": name.split(":")[-1],
                        "module": "train",
                        "source": None,
                    }
                ],
            }
            for idx, name in enumerate(calls)
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_cupti_sqlite(path: Path, apis: list[str], *, pid: int = 100) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME ("
            "start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER, correlationId INTEGER)"
        )
        name_to_id: dict[str, int] = {}
        for idx, api in enumerate(apis):
            if api not in name_to_id:
                sid = len(name_to_id) + 1
                name_to_id[api] = sid
                conn.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, api))
            gtid = (pid << 24) | pid
            start_ns = (idx + 1) * 100_000
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                (start_ns, start_ns + 5_000, gtid, name_to_id[api], idx + 1),
            )
        conn.commit()
    finally:
        conn.close()


def _write_metaops_jsonl_gz(path: Path, apis: list[str]) -> None:
    lines = [
        json.dumps({"api": api, "t_us": float(idx * 100), "dur_us": 5.0, "tid": 1})
        for idx, api in enumerate(apis)
    ]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    with gzip.open(path, "wb") as gz:
        gz.write(data)


def test_parse_metaops_jsonl_and_gz(tmp_path: Path) -> None:
    raw_apis = [
        "cudaMalloc_v3020",
        "cudaMemcpyAsync_ptsz",
        "cudaLaunchKernel",
        "cudaDeviceGetAttribute",
    ]
    plain = tmp_path / "trace.jsonl"
    plain.write_text(
        "\n".join(json.dumps({"api": a, "t_us": i * 10.0}) for i, a in enumerate(raw_apis)) + "\n",
        encoding="utf-8",
    )
    gz = tmp_path / "trace.jsonl.gz"
    _write_metaops_jsonl_gz(gz, raw_apis)

    tl_plain = parse_metaops_jsonl_trace(plain, mode="canonical_cuda")
    tl_gz = load_nsys_timelines(gz, mode="canonical_cuda")

    expected = ("cudaMalloc", "cudaMemcpyAsync", "cudaLaunchKernel")
    assert tl_plain.threads["cuda_runtime"] == expected
    assert tl_gz.threads["cuda_runtime"] == expected
    assert tl_gz.threads["main"] == expected

    tl_raw = load_nsys_timelines(plain, mode="raw_threads")
    assert tl_raw.threads["main"][0] == "cuda:cudaMalloc_v3020"
    assert len(tl_raw.threads["main"]) == 4

    # Mixed stream JSONL (cuda_runtime + math_comm) must isolate cuda_runtime stream
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        "\n".join(
            [
                json.dumps({"api": "cudaMalloc", "stream": "cuda_runtime", "t_us": 1.0}),
                json.dumps({"api": "cudaLaunchKernel", "stream": "cuda_runtime", "t_us": 2.0}),
                json.dumps({"api": "cudaDeviceSynchronize", "stream": "math_comm", "t_us": 3.0}),
                json.dumps({"api": "cublasLtMatmul", "stream": "math_comm", "t_us": 4.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tl_mixed = load_nsys_timelines(mixed, mode="canonical_cuda")
    assert tl_mixed.threads["cuda_runtime"] == ("cudaMalloc", "cudaLaunchKernel")


def test_discover_request_from_dir_errors_when_too_few_runs(tmp_path: Path) -> None:
    _write_callwatch_json(tmp_path / "gt_0_cw.json", ["step"])
    _write_cupti_sqlite(tmp_path / "gt_0.sqlite", ["cudaMalloc"])
    with pytest.raises(ValueError, match="Need at least N=2"):
        discover_request_from_dir(tmp_path)


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
def test_cli_from_dir_markdown_and_save_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seq = [
        "cudaMalloc_v3020",
        "cudaMemcpyAsync",
        "cudaLaunchKernel",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
        "cudaFree",
    ]
    calls = ["train.py:load_batch", "train.py:forward", "train.py:backward", "train.py:step"]

    for i in range(2):
        _write_callwatch_json(tmp_path / f"gt_{i}_cw.json", calls)
        _write_cupti_sqlite(tmp_path / f"gt_{i}.sqlite", seq, pid=200 + i)
        _write_callwatch_json(tmp_path / f"sim_{i}_cw.json", calls)
        _write_metaops_jsonl_gz(tmp_path / f"sim_{i}.jsonl.gz", seq)

    req_out = tmp_path / "out" / "request.json"
    md_out = tmp_path / "out" / "report.md"

    rc = main(
        [
            "from-dir",
            str(tmp_path),
            "--format",
            "markdown",
            "--title",
            "Zero-GPU Test",
            "--save-request",
            str(req_out),
            "--output",
            str(md_out),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "### Zero-GPU Test" in stdout
    assert "| `nsys_structure_distance`" in stdout
    assert "**0.000000**" in stdout
    assert req_out.is_file()
    assert md_out.is_file()
    assert md_out.read_text(encoding="utf-8").strip() == stdout.strip()

    # Re-running the persisted request JSON must produce identical zero scores
    rc2 = main([str(req_out)])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert "ok" in payload
    for mid, m in payload["ok"]["metrics"].items():
        assert m["comparison_statistics"]["mean"]["value"] == 0.0, mid


def test_perfetto_export_and_cli_zoom(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seq = ["cudaMalloc", "cudaMemcpyAsync", "cudaLaunchKernel", "cudaLaunchKernel", "cudaFree"]
    real_db = tmp_path / "real.sqlite"
    sim_gz = tmp_path / "sim.jsonl.gz"
    _write_cupti_sqlite(real_db, seq)
    _write_metaops_jsonl_gz(sim_gz, seq)

    full_out = tmp_path / "full.perfetto.json.gz"
    summary = export_perfetto_comparison(real_db, sim_gz, full_out)
    assert summary.real_events == 5
    assert summary.sim_events == 5
    assert full_out.is_file()

    with gzip.open(full_out, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    x_events = [e for e in data["traceEvents"] if e["ph"] == "X"]
    assert len(x_events) == 10
    assert {e["pid"] for e in x_events} == {1, 2}

    zoom_out = tmp_path / "zoom.perfetto.json.gz"
    rc = main(
        [
            "perfetto",
            str(real_db),
            str(sim_gz),
            "-o",
            str(zoom_out),
            "--zoom-start",
            "1",
            "--zoom-count",
            "3",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"]["real_events"] == 3
    assert res["ok"]["sim_events"] == 3
    assert zoom_out.is_file()


def test_format_report_markdown_on_error() -> None:
    from sim_evaluator.types import EvaluationOutcome

    rendered = format_report_markdown(EvaluationOutcome.err("boom"), title="Fail Case")
    assert "### Fail Case" in rendered
    assert "`ERROR`" in rendered
    assert "boom" in rendered


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
def test_cli_from_dir_no_code_diff_and_repomix_auto_discovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seq = ["cudaMalloc", "cudaLaunchKernel", "cudaFree"]
    calls = ["train.py:forward", "train.py:step"]
    for i in range(2):
        _write_callwatch_json(tmp_path / f"gt_{i}_cw.json", calls)
        _write_cupti_sqlite(tmp_path / f"gt_{i}.sqlite", seq, pid=300 + i)
        _write_callwatch_json(tmp_path / f"sim_{i}_cw.json", calls)
        _write_metaops_jsonl_gz(tmp_path / f"sim_{i}.jsonl.gz", seq)

    # 1. --no-code-diff omits executed_code_line_difference and emits no_code_diff
    req_no_cd = tmp_path / "req_no_cd.json"
    rc = main(["from-dir", str(tmp_path), "--no-code-diff", "--save-request", str(req_no_cd)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "executed_code_line_difference" not in payload["ok"]["metrics"]
    saved = json.loads(req_no_cd.read_text(encoding="utf-8"))
    assert "no_code_diff" in saved["result"]["ground_truth"][0]

    # 2. Auto-discover *_repomix.xml + *.diff
    for i in range(2):
        (tmp_path / f"gt_{i}_repomix.xml").write_text(
            '<files>\n<file path="a.py">\nline1\nline2\nline3\nline4\n</file>\n</files>\n',
            encoding="utf-8",
        )
        (tmp_path / f"sim_{i}_repomix.xml").write_text(
            '<files>\n<file path="a.py">\nline1\nline2\nline3\nline4\nline5\n</file>\n</files>\n',
            encoding="utf-8",
        )
        (tmp_path / f"sim_{i}.diff").write_text("+line5\n", encoding="utf-8")

    rc2 = main(["from-dir", str(tmp_path)])
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    cd_metric = payload2["ok"]["metrics"]["executed_code_line_difference"]
    # 1 added line / (4 + 5) = 1/9; both sim runs share identical diff -> sim intrinsic 0.0
    assert cd_metric["simulated_value"]["value"] == 0.0
    assert abs(cd_metric["comparison_statistics"]["mean"]["value"] - 1.0 / 9.0) < 1e-12
