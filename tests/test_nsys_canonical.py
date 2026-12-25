"""Tests for canonical real-GPU CUPTI vs Zero-GPU NVTX nsys SQLite & .nsys-rep handling."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from sim_evaluator.adapters.nsys import (
    canonicalize_cuda_api_name,
    export_nsys_rep_to_sqlite,
    load_nsys_timelines,
    parse_nsys_sqlite_canonical_cuda,
)
from sim_evaluator.cli import run_from_json
from sim_evaluator.metrics import structural_diff
from sim_evaluator.rp_expr_adapter import is_rp_expr_available


def _global_tid(pid: int, tid: int) -> int:
    return (pid << 24) | tid


def _build_real_gpu_cupti_sqlite(path: Path, *, pid: int = 1000, autograd_tid: int = 1055) -> None:
    """Create a realistic real-GPU nsys SQLite with CUPTI suffixes + cuBLAS/cuDNN/NCCL internals."""
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                globalTid INTEGER, start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER
            );
            CREATE TABLE NVTX_EVENTS (
                globalTid INTEGER, start INTEGER, end INTEGER,
                eventType INTEGER, text TEXT, textId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                globalPid INTEGER, correlationId INTEGER, demangledName INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
                globalPid INTEGER, correlationId INTEGER, bytes INTEGER
            );
            """
        )
        strings = [
            (1, "cudaMalloc_v3020"),
            (2, "cudaMemcpyAsync_v3020"),
            (3, "cudaLaunchKernel_v7000"),
            (4, "cudaStreamSynchronize_v3020"),
            (5, "cudaEventRecord_v3020"),
            (6, "cudaStreamWaitEvent_v3020"),
            (7, "cudaFree_v3020"),
            (8, "cudaMemsetAsync_v3020"),
            (9, "cudaGetDeviceProperties_v2_v12000"),
            (10, "cublasLtMatmul"),
            (11, "cudnn_graph_flash_fwd_kernel"),
            (12, "ncclAllReduce"),
            (13, "cuLibraryLoadData"),
            (14, "cudaStreamIsCapturing_v10000"),
        ]
        conn.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

        gt_main = _global_tid(pid, pid)
        gt_bwd = _global_tid(pid, autograd_tid)

        # Direct PyTorch runtime calls on main & autograd + closed-source internals to strip
        rt_rows = [
            # Non-canonical query ignored
            (gt_main, 50, 60, 9, 1),
            # PyTorch direct calls on main
            (gt_main, 100, 110, 1, 2),  # cudaMalloc
            (gt_main, 200, 210, 2, 3),  # cudaMemcpyAsync
            (gt_main, 300, 310, 3, 4),  # cudaLaunchKernel
            # Closed-source cuBLAS internal launch inside NVTX span [350, 450] -> MUST be stripped
            (gt_main, 370, 380, 3, 5),
            # Closed-source cuDNN v9 handle-init scratchpad (malloc + memset + cuLibraryLoadData)
            (gt_main, 500, 505, 1, 6),
            (gt_main, 510, 515, 8, 7),  # small 4 KiB memset
            (gt_main, 517, 519, 13, 15),  # cuLibraryLoadData (cuDNN init marker)
            (gt_main, 520, 525, 3, 8),  # cudnn kernel launch
            # Genuine PyTorch CUDACachingAllocator cudaMalloc right before a cuDNN SDPA launch:
            # MUST NOT be stripped (preceded by cudaStreamIsCapturing, no cuDNN init marker).
            (gt_main, 540, 542, 14, 16),  # cudaStreamIsCapturing_v10000
            (gt_main, 545, 550, 1, 17),  # PyTorch cudaMalloc (MUST BE KEPT)
            (gt_main, 555, 557, 8, 18),  # cuDNN 4-byte scratch memset (MUST BE STRIPPED)
            (gt_main, 560, 565, 3, 19),  # cuDNN kernel launch (MUST BE STRIPPED)
            # PyTorch direct calls on main
            (gt_main, 600, 610, 5, 9),  # cudaEventRecord
            (gt_main, 700, 710, 6, 10),  # cudaStreamWaitEvent
            # Closed-source NCCL internal launch inside NVTX span [750, 850] -> stripped
            (gt_main, 770, 780, 3, 11),
            # PyTorch autograd backward thread direct calls
            (gt_bwd, 900, 910, 3, 12),  # cudaLaunchKernel
            (gt_bwd, 1000, 1010, 3, 13),  # cudaLaunchKernel
            (gt_main, 1100, 1110, 4, 14),  # cudaStreamSynchronize
        ]
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", rt_rows
        )
        conn.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?)",
            [
                (gt_main, 350, 450, 59, None, 10),  # cublasLtMatmul
                (gt_main, 750, 850, 59, None, 12),  # ncclAllReduce
            ],
        )
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)",
            [
                (gt_main, 8, 11),
                (gt_main, 19, 11),
            ],
        )
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?)",
            [
                (gt_main, 7, 4096),
                (gt_main, 18, 4),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _build_zero_gpu_nvtx_sqlite(path: Path, *, pid: int = 2000, autograd_tid: int = 2099) -> None:
    """Create a realistic Zero-GPU `nsys -t nvtx` SQLite emitted by `libmetaops_cuda.so`."""
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS (
                globalTid INTEGER, start INTEGER, end INTEGER,
                eventType INTEGER, text TEXT, textId INTEGER
            );
            """
        )
        gt_main = _global_tid(pid, pid)
        gt_bwd = _global_tid(pid, autograd_tid)
        events = [
            # Domain registration eventType=75 -> ignored
            (gt_main, 10, None, 75, "metaops_cuda", None),
            # Exact matching canonical PyTorch runtime calls
            (gt_main, 100, 101, 59, "cudaMalloc", None),
            (gt_main, 200, 201, 59, "cudaMemcpyAsync", None),
            (gt_main, 300, 301, 59, "cudaLaunchKernel", None),
            (gt_main, 400, 401, 59, "cublasLtMatmul", None),  # non-runtime math API ignored here
            (gt_main, 545, 546, 59, "cudaMalloc", None),  # PyTorch allocator malloc before SDPA
            (gt_main, 600, 601, 59, "cudaEventRecord", None),
            (gt_main, 700, 701, 59, "cudaStreamWaitEvent", None),
            (gt_bwd, 900, 901, 59, "cudaLaunchKernel", None),
            (gt_bwd, 1000, 1001, 59, "cudaLaunchKernel", None),
            (gt_main, 1100, 1101, 59, "cudaStreamSynchronize", None),
        ]
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?)", events)
        conn.commit()
    finally:
        conn.close()


def test_canonicalize_cuda_api_name() -> None:
    assert canonicalize_cuda_api_name("cudaLaunchKernel_v7000") == "cudaLaunchKernel"
    assert canonicalize_cuda_api_name("cudaLaunchKernelExC") == "cudaLaunchKernel"
    assert canonicalize_cuda_api_name("cudaMemcpyAsync_ptsz") == "cudaMemcpyAsync"
    assert canonicalize_cuda_api_name("cudaEventRecordWithFlags_ptsz") == "cudaEventRecord"


def test_canonical_cuda_aligns_real_cupti_and_zero_gpu_nvtx(tmp_path: Path) -> None:
    real_db = tmp_path / "real_gpu.sqlite"
    sim_db = tmp_path / "zero_gpu.sqlite"
    _build_real_gpu_cupti_sqlite(real_db)
    _build_zero_gpu_nvtx_sqlite(sim_db)

    tl_real = parse_nsys_sqlite_canonical_cuda(real_db)
    tl_sim = parse_nsys_sqlite_canonical_cuda(sim_db)

    assert tl_real.source == "nsys_cupti_real_gpu"
    assert tl_sim.source == "nsys_nvtx_zero_gpu"

    expected_main = (
        "cudaMalloc",
        "cudaMemcpyAsync",
        "cudaLaunchKernel",
        "cudaMalloc",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
        "cudaStreamSynchronize",
    )
    expected_bwd = ("cudaLaunchKernel", "cudaLaunchKernel")
    expected_full = (
        "cudaMalloc",
        "cudaMemcpyAsync",
        "cudaLaunchKernel",
        "cudaMalloc",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
        "cudaLaunchKernel",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
    )

    assert tl_real.select_thread("main") == expected_main
    assert tl_sim.select_thread("main") == expected_main
    assert tl_real.select_thread("autograd") == expected_bwd
    assert tl_sim.select_thread("autograd") == expected_bwd
    assert tl_real.select_thread("cuda_runtime") == expected_full
    assert tl_sim.select_thread("cuda_runtime") == expected_full

    if is_rp_expr_available():
        d_full = structural_diff(
            [tl_real.select_thread("cuda_runtime"), tl_sim.select_thread("cuda_runtime")]
        )
        d_main = structural_diff([tl_real.select_thread("main"), tl_sim.select_thread("main")])
        assert d_full.value == 0.0
        assert d_main.value == 0.0


def test_nsys_rep_reuses_sibling_sqlite_and_errors_without_nsys_cli(tmp_path: Path) -> None:
    rep = tmp_path / "run.nsys-rep"
    rep.write_bytes(b"dummy")
    # Without sibling sqlite and without `nsys` CLI -> clear RuntimeError
    with (
        patch("sim_evaluator.adapters.nsys.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="nsys"),
    ):
        export_nsys_rep_to_sqlite(rep)

    # With up-to-date sibling .sqlite -> directly reused without invoking nsys binary
    sib = tmp_path / "run.sqlite"
    _build_zero_gpu_nvtx_sqlite(sib)
    with patch("sim_evaluator.adapters.nsys.shutil.which", return_value=None):
        resolved = export_nsys_rep_to_sqlite(rep)
        assert resolved == sib
        tl = load_nsys_timelines(rep, mode="canonical_cuda")
        assert len(tl.select_thread("cuda_runtime")) == 9


@pytest.mark.skipif(not is_rp_expr_available(), reason="requires lixinqi/rp_expr")
def test_cli_end_to_end_canonical_cuda_mode(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cw_payload = {
        "format": "callwatch/1",
        "hits": [
            {
                "index": 1,
                "count": 4,
                "first_seen_us": 100.0,
                "frames": [{"function": "step"}, {"function": "forward"}],
            },
            {
                "index": 2,
                "count": 4,
                "first_seen_us": 200.0,
                "frames": [{"function": "step"}, {"function": "backward"}],
            },
        ],
    }
    for name in ("gt_0", "gt_1", "sim_0", "sim_1"):
        (data_dir / f"{name}_cw.json").write_text(json.dumps(cw_payload), encoding="utf-8")
    _build_real_gpu_cupti_sqlite(data_dir / "gt_0.sqlite", pid=1001, autograd_tid=1051)
    _build_real_gpu_cupti_sqlite(data_dir / "gt_1.sqlite", pid=1002, autograd_tid=1052)
    _build_zero_gpu_nvtx_sqlite(data_dir / "sim_0.sqlite", pid=2001, autograd_tid=2051)
    _build_zero_gpu_nvtx_sqlite(data_dir / "sim_1.sqlite", pid=2002, autograd_tid=2052)

    req = {
        "extra_data_root_dir": "data",
        "nsys_mode": "canonical_cuda",
        "nsys_thread_name": "cuda_runtime",
        "spec": {
            "metric_ids": [
                "callwatch_stack_distance",
                "callwatch_call_order_distance",
                "nsys_structure_distance",
                "executed_code_line_difference",
            ],
            "weights": [0.25, 0.25, 0.25, 0.25],
        },
        "result": {
            "ground_truth": [
                {
                    "callwatch": {"relative_file_path": "gt_0_cw.json"},
                    "nsys": {"relative_file_path": "gt_0.sqlite"},
                    "code_diff": {"code_diff": "", "repomix_line_count": 100},
                },
                {
                    "callwatch": {"relative_file_path": "gt_1_cw.json"},
                    "nsys": {"relative_file_path": "gt_1.sqlite"},
                    "code_diff": {"code_diff": "", "repomix_line_count": 100},
                },
            ],
            "simulated": [
                {
                    "callwatch": {"relative_file_path": "sim_0_cw.json"},
                    "nsys": {"relative_file_path": "sim_0.sqlite"},
                    "code_diff": {"code_diff": "", "repomix_line_count": 100},
                },
                {
                    "callwatch": {"relative_file_path": "sim_1_cw.json"},
                    "nsys": {"relative_file_path": "sim_1.sqlite"},
                    "code_diff": {"code_diff": "", "repomix_line_count": 100},
                },
            ],
        },
    }
    req_path = tmp_path / "req.json"
    req_path.write_text(json.dumps(req), encoding="utf-8")

    outcome = run_from_json(req_path)
    assert outcome.is_ok
    report = outcome.report
    assert report is not None
    assert report.metrics["nsys_structure_distance"].comparison_statistics.mean.value == 0.0
    assert report.metrics["nsys_structure_distance"].comparison_total_scores.mean == 0.0
