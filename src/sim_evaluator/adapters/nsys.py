"""Thread-aware NSYS timeline parser and feature extractor.

Respects the thread-matching constraint documented in the design notes:
unrelated threads are NEVER merged into one arbitrary global event sequence in
``raw_threads`` mode. For real GPU CUPTI vs Zero-GPU NVTX comparison,
``canonical_cuda`` mode normalizes CUDA Runtime API names across both capture
mechanisms and strips closed-source library internals (cuBLAS/cuDNN/NCCL).
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..types import (
    AIInfraExecResult,
    ComparableFeature,
    CompareCase,
    ExtractFeature,
    flatten_compare_case,
    unflatten_compare_case,
)
from .callwatch import resolve_extra_data_path

NsysParseMode = Literal["raw_threads", "canonical_cuda"]
VALID_NSYS_PARSE_MODES: frozenset[str] = frozenset({"raw_threads", "canonical_cuda"})

_CUDA_VER_SUFFIX = re.compile(r"_v\d+$")

CANONICAL_CUDA_RUNTIME_APIS: frozenset[str] = frozenset(
    {
        "cudaMalloc",
        "cudaFree",
        "cudaMemcpyAsync",
        "cudaMemcpy",
        "cudaMemsetAsync",
        "cudaMemset",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
    }
)


def canonicalize_cuda_api_name(raw_name: str) -> str:
    """Normalize CUPTI/nsys versioned runtime API names (`cudaMalloc_v3020` -> `cudaMalloc`)."""
    name = _CUDA_VER_SUFFIX.sub("", raw_name.strip())
    if name in ("cudaLaunchKernelExC", "cudaLaunchKernelEx", "cuLaunchKernel", "cuLaunchKernelEx"):
        return "cudaLaunchKernel"
    if name == "cudaMemcpyAsync_ptsz":
        return "cudaMemcpyAsync"
    if name == "cudaMemsetAsync_ptsz":
        return "cudaMemsetAsync"
    if name == "cudaStreamSynchronize_ptsz":
        return "cudaStreamSynchronize"
    if name in (
        "cudaEventRecord_ptsz",
        "cudaEventRecordWithFlags",
        "cudaEventRecordWithFlags_ptsz",
    ):
        return "cudaEventRecord"
    if name == "cudaStreamWaitEvent_ptsz":
        return "cudaStreamWaitEvent"
    if name in ("cublasLtTSTMatmul", "cublasLtSSSMatmul", "cublasLtMatmul", "cublasGemmEx"):
        return "cublasLtMatmul"
    return name


def export_nsys_rep_to_sqlite(
    rep_path: str | Path,
    *,
    output_sqlite: str | Path | None = None,
) -> Path:
    """Export an ``.nsys-rep`` capture to SQLite via ``nsys export --type=sqlite``.

    Reuses an up-to-date sibling ``.sqlite`` file if present and newer than ``rep_path``
    when ``output_sqlite`` is not specified.
    """
    src = Path(rep_path)
    if not src.is_file():
        raise FileNotFoundError(f"nsys report file not found: {src}")

    if output_sqlite is not None:
        dst = Path(output_sqlite)
    else:
        sibling = src.with_suffix(".sqlite")
        if sibling.is_file() and sibling.stat().st_mtime >= src.stat().st_mtime:
            return sibling
        dst = sibling

    nsys_bin = shutil.which("nsys")
    if nsys_bin is None:
        raise RuntimeError(
            f"Cannot parse {src.name}: `nsys` CLI is not installed in PATH. "
            "Export externally with `nsys export --type=sqlite` and pass the `.sqlite` path."
        )

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        probe = dst.parent / f".{src.stem}.write_check"
        probe.touch()
        probe.unlink(missing_ok=True)
    except OSError:
        tmp_dir = Path(tempfile.mkdtemp(prefix="sim_eval_nsys_"))
        dst = tmp_dir / f"{src.stem}.sqlite"

    cmd = [
        nsys_bin,
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        "-o",
        str(dst),
        str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dst.is_file():
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"`nsys export --type=sqlite` failed for {src} (rc={proc.returncode}): {err_msg}"
        )
    return dst


@dataclass(frozen=True)
class NsysThreadTimelines:
    """Per-thread ordered event sequences extracted from a normalized JSON or SQLite trace."""

    source: str
    threads: dict[str, tuple[str, ...]]

    def select_thread(self, thread_name: str | None = None) -> tuple[str, ...]:
        """Select one logical thread's event sequence without merging unrelated threads."""
        if thread_name is not None:
            if thread_name not in self.threads:
                available = sorted(self.threads.keys())
                raise ValueError(
                    f"Requested nsys thread {thread_name!r} not found; "
                    f"available threads: {available}"
                )
            return self.threads[thread_name]

        if "execute" in self.threads:
            return self.threads["execute"]
        if len(self.threads) == 1:
            return next(iter(self.threads.values()))
        available = sorted(self.threads.keys())
        raise ValueError(
            "Multiple nsys threads present without an explicit thread_name selector "
            f"(refusing to merge unrelated threads): {available}"
        )


def parse_nsys_timeline_json(file_path: str | Path) -> NsysThreadTimelines:
    """Parse a normalized ``nsys-timeline/1`` JSON file.

    Supported schemas:
      1. Multi-thread: ``{"format": "nsys-timeline/1", "threads": {"main": [...], ...}}``
      2. Single-thread: ``{"format": "nsys-timeline/1", "events": [...]}``
    """
    path = Path(file_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"nsys JSON {path} must be an object")
    if raw.get("format") != "nsys-timeline/1":
        raise ValueError(
            f"nsys JSON {path} must have format='nsys-timeline/1', got {raw.get('format')!r}"
        )

    has_threads = "threads" in raw
    has_events = "events" in raw
    if has_threads == has_events:
        raise ValueError(
            f"nsys JSON {path} must specify exactly one of 'threads' or 'events'"
        )

    if has_events:
        events = _validate_event_list(raw["events"], location=f"{path}:events")
        return NsysThreadTimelines(source="nsys_timeline_json", threads={"default": events})

    threads_raw = raw["threads"]
    if not isinstance(threads_raw, Mapping) or not threads_raw:
        raise ValueError(f"nsys JSON {path}: 'threads' must be a non-empty object")
    threads: dict[str, tuple[str, ...]] = {}
    for name, ev_list in threads_raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"nsys JSON {path}: thread names must be non-empty strings")
        threads[name] = _validate_event_list(ev_list, location=f"{path}:threads[{name!r}]")
    return NsysThreadTimelines(source="nsys_timeline_json", threads=threads)


def parse_nsys_sqlite_threads(
    sqlite_path: str | Path,
    *,
    target_pid: int | None = None,
    include_sources: Sequence[str] = ("nvtx", "cuda_runtime", "osrt"),
    execute_marker: str = "nvtx:05 execute",
) -> NsysThreadTimelines:
    """Read per-thread event timelines from an ``nsys export --type=sqlite`` database.

    Events are partitioned strictly by ``(pid, tid)`` unpacked from ``globalTid``
    (``pid = (globalTid >> 24) & 0xFFFFFF``, ``tid = globalTid & 0xFFFFFF``) and
    sorted chronologically within each thread. Unrelated threads are never merged.

    Thread naming:
      - ``"main"`` when ``tid == pid``
      - ``"execute"`` when a non-main thread contains ``execute_marker``
      - ``"tid:<tid>"`` for all remaining threads in the selected process
    """
    path = Path(sqlite_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys sqlite file not found: {path}")

    allowed_sources = set(include_sources)
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        has_string_ids = "StringIds" in tables
        per_pid_tid: dict[tuple[int, int], list[tuple[int, int, str]]] = {}

        def _append(global_tid: int, start_ns: int, source_rank: int, label: str) -> None:
            pid = (int(global_tid) >> 24) & 0xFFFFFF
            tid = int(global_tid) & 0xFFFFFF
            per_pid_tid.setdefault((pid, tid), []).append((int(start_ns), source_rank, label))

        if "nvtx" in allowed_sources and "NVTX_EVENTS" in tables:
            if has_string_ids:
                rows = conn.execute(
                    """
                    SELECT n.globalTid, n.start, COALESCE(n.text, s.value)
                    FROM NVTX_EVENTS n
                    LEFT JOIN StringIds s ON n.textId = s.id
                    WHERE n.globalTid IS NOT NULL AND n.start IS NOT NULL
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT globalTid, start, text
                    FROM NVTX_EVENTS
                    WHERE globalTid IS NOT NULL AND start IS NOT NULL
                    """
                ).fetchall()
            for gtid, start_ns, text in rows:
                if text:
                    _append(gtid, start_ns, 0, f"nvtx:{text}")

        if (
            "cuda_runtime" in allowed_sources
            and "CUPTI_ACTIVITY_KIND_RUNTIME" in tables
            and has_string_ids
        ):
            rows = conn.execute(
                """
                SELECT r.globalTid, r.start, s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId = s.id
                WHERE r.globalTid IS NOT NULL AND r.start IS NOT NULL
                """
            ).fetchall()
            for gtid, start_ns, name in rows:
                if name:
                    _append(gtid, start_ns, 1, f"cuda:{name}")

        if "osrt" in allowed_sources and "OSRT_API" in tables and has_string_ids:
            rows = conn.execute(
                """
                SELECT o.globalTid, o.start, s.value
                FROM OSRT_API o
                JOIN StringIds s ON o.nameId = s.id
                WHERE o.globalTid IS NOT NULL AND o.start IS NOT NULL
                """
            ).fetchall()
            for gtid, start_ns, name in rows:
                if name:
                    _append(gtid, start_ns, 2, f"osrt:{name}")
    finally:
        conn.close()

    if not per_pid_tid:
        return NsysThreadTimelines(source="nsys_sqlite", threads={"default": ()})

    pid_event_totals: dict[int, int] = {}
    for (pid, _tid), events in per_pid_tid.items():
        pid_event_totals[pid] = pid_event_totals.get(pid, 0) + len(events)

    selected_pid = target_pid
    if selected_pid is None:
        selected_pid = max(
            pid_event_totals.items(),
            key=lambda item: (item[1], -item[0]),
        )[0]
    elif selected_pid not in pid_event_totals:
        raise ValueError(
            f"target_pid={selected_pid} not found in nsys sqlite {path}; "
            f"available pids: {sorted(pid_event_totals.keys())}"
        )

    named_threads: dict[str, tuple[str, ...]] = {}
    execute_assigned = False
    for (pid, tid), events in sorted(per_pid_tid.items()):
        if pid != selected_pid:
            continue
        events.sort(key=lambda item: (item[0], item[1]))
        seq = tuple(item[2] for item in events)
        if tid == pid and "main" not in named_threads:
            key = "main"
        elif not execute_assigned and execute_marker in seq:
            key = "execute"
            execute_assigned = True
        else:
            key = f"tid:{tid}"
        named_threads[key] = seq

    return NsysThreadTimelines(source="nsys_sqlite", threads=named_threads)


def parse_nsys_sqlite_canonical_cuda(
    sqlite_path: str | Path,
    *,
    target_pid: int | None = None,
    rank_index: int = 0,
    allowed_apis: frozenset[str] = CANONICAL_CUDA_RUNTIME_APIS,
) -> NsysThreadTimelines:
    """Extract canonical PyTorch-direct CUDA Runtime API timelines from real nsys SQLite.

    Handles both real-GPU captures (``CUPTI_ACTIVITY_KIND_RUNTIME``, stripping CUPTI ABI
    suffixes and closed-source ``cuBLAS``/``NCCL``/``cuDNN v9`` internal sub-calls) and
    Zero-GPU captures (``nsys profile -t nvtx`` emitting ``metaops_cuda`` NVTX push/pop
    events with ``eventType = 59``).

    Populates stable logical thread keys:
      - ``"main"``: primary Python thread (``tid == pid``)
      - ``"autograd"``: largest non-main CUDA worker thread (if present)
      - ``"tid:<tid>"``: any additional CUDA worker threads
      - ``"cuda_runtime"``: full chronologically ordered process-level canonical stream
        across forward and autograd threads (selectable explicitly via
        ``thread_name="cuda_runtime"``)
    """
    path = Path(sqlite_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys sqlite file not found: {path}")

    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        has_string_ids = "StringIds" in tables
        has_cupti_rt = "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and has_string_ids
        cupti_rt_count = 0
        if has_cupti_rt:
            row_cnt = conn.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()
            cupti_rt_count = int(row_cnt[0]) if row_cnt is not None else 0

        if cupti_rt_count == 0 and "NVTX_EVENTS" in tables:
            return _parse_nvtx_zero_gpu_canonical(
                conn,
                tables=tables,
                has_string_ids=has_string_ids,
                target_pid=target_pid,
                rank_index=rank_index,
                allowed_apis=allowed_apis,
            )

        if not has_cupti_rt:
            return NsysThreadTimelines(source="nsys_canonical_empty", threads={"cuda_runtime": ()})

        return _parse_cupti_real_gpu_canonical(
            conn,
            tables=tables,
            target_pid=target_pid,
            rank_index=rank_index,
            allowed_apis=allowed_apis,
        )
    finally:
        conn.close()


def _select_worker_pid(
    pid_counts: list[tuple[int, int]],
    *,
    min_activity: int,
    target_pid: int | None,
    rank_index: int,
    source_desc: str,
) -> int | None:
    if not pid_counts:
        return None
    if target_pid is not None:
        known = {pid for pid, _ in pid_counts}
        if target_pid not in known:
            raise ValueError(
                f"target_pid={target_pid} not found in {source_desc}; "
                f"available pids: {sorted(known)}"
            )
        return target_pid
    active = sorted(pid for pid, cnt in pid_counts if cnt > min_activity)
    if not active:
        active = [pid_counts[0][0]]
    return active[min(max(rank_index, 0), len(active) - 1)]


def _build_canonical_thread_map(
    selected_pid: int,
    events_with_tid: list[tuple[int, int, str]],
    *,
    source: str,
) -> NsysThreadTimelines:
    if not events_with_tid:
        return NsysThreadTimelines(source=source, threads={"cuda_runtime": ()})

    events_with_tid.sort(key=lambda item: item[0])
    per_tid: dict[int, list[str]] = {}
    all_seq: list[str] = []
    for _start_ns, tid, cname in events_with_tid:
        per_tid.setdefault(tid, []).append(cname)
        all_seq.append(cname)

    named: dict[str, tuple[str, ...]] = {"cuda_runtime": tuple(all_seq)}
    non_main_tids = [tid for tid in per_tid if tid != selected_pid]
    autograd_tid: int | None = None
    if non_main_tids:
        autograd_tid = max(non_main_tids, key=lambda t: (len(per_tid[t]), -t))

    for tid in sorted(per_tid):
        seq = tuple(per_tid[tid])
        if tid == selected_pid:
            named["main"] = seq
        elif tid == autograd_tid:
            named["autograd"] = seq
        else:
            named[f"tid:{tid}"] = seq

    return NsysThreadTimelines(source=source, threads=named)


def _parse_nvtx_zero_gpu_canonical(
    conn: sqlite3.Connection,
    *,
    tables: set[str],
    has_string_ids: bool,
    target_pid: int | None,
    rank_index: int,
    allowed_apis: frozenset[str],
) -> NsysThreadTimelines:
    del tables
    nv_cols = {row[1] for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
    has_event_type = "eventType" in nv_cols
    et_filter = "AND eventType = 59" if has_event_type else ""

    pid_rows = [
        (int(r[0]), int(r[1]))
        for r in conn.execute(
            f"""
            SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
            FROM NVTX_EVENTS
            WHERE globalTid IS NOT NULL AND start IS NOT NULL {et_filter}
            GROUP BY pid
            ORDER BY cnt DESC
            """
        ).fetchall()
    ]
    selected_pid = _select_worker_pid(
        pid_rows,
        min_activity=5,
        target_pid=target_pid,
        rank_index=rank_index,
        source_desc="nsys NVTX_EVENTS",
    )
    if selected_pid is None:
        return NsysThreadTimelines(source="nsys_nvtx_zero_gpu", threads={"cuda_runtime": ()})

    et_filter_alias = "AND n.eventType = 59" if has_event_type else ""
    if has_string_ids:
        rows = conn.execute(
            f"""
            SELECT n.start, n.globalTid & 16777215 AS tid, COALESCE(n.text, s.value) AS label
            FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE ((n.globalTid >> 24) & 16777215) = ?
              AND n.start IS NOT NULL {et_filter_alias}
            ORDER BY n.start ASC
            """,
            (selected_pid,),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT start, globalTid & 16777215 AS tid, text AS label
            FROM NVTX_EVENTS
            WHERE ((globalTid >> 24) & 16777215) = ?
              AND start IS NOT NULL {et_filter}
            ORDER BY start ASC
            """,
            (selected_pid,),
        ).fetchall()

    events_with_tid: list[tuple[int, int, str]] = []
    for start_ns, tid, raw_lbl in rows:
        if not raw_lbl or str(raw_lbl) == "metaops_cuda":
            continue
        cname = canonicalize_cuda_api_name(str(raw_lbl))
        if cname in allowed_apis:
            events_with_tid.append((int(start_ns), int(tid), cname))

    return _build_canonical_thread_map(
        selected_pid,
        events_with_tid,
        source="nsys_nvtx_zero_gpu",
    )


def _extract_cupti_real_gpu_timed_events(
    conn: sqlite3.Connection,
    *,
    tables: set[str],
    target_pid: int | None,
    rank_index: int,
    allowed_apis: frozenset[str],
) -> tuple[int | None, list[tuple[int, int, int, str]]]:
    """Extract `(start_ns, dur_ns, tid, canonical_api)` for Real-GPU CUPTI runtime traces.

    Shared by `parse_nsys_sqlite_canonical_cuda` and `perfetto.py` so structural evaluation
    and Perfetto visual timelines always apply the exact same cuBLAS/NCCL/cuDNN v9 filters.
    """
    pid_rows = [
        (int(r[0]), int(r[1]))
        for r in conn.execute(
            """
            SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
            FROM CUPTI_ACTIVITY_KIND_RUNTIME
            WHERE globalTid IS NOT NULL AND start IS NOT NULL
            GROUP BY pid
            ORDER BY cnt DESC
            """
        ).fetchall()
    ]
    selected_pid = _select_worker_pid(
        pid_rows,
        min_activity=100,
        target_pid=target_pid,
        rank_index=rank_index,
        source_desc="nsys CUPTI_ACTIVITY_KIND_RUNTIME",
    )
    if selected_pid is None:
        return None, []

    r_cols = {row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")}
    has_end = "end" in r_cols
    has_corr = "correlationId" in r_cols
    end_expr = "r.end" if has_end else "r.start"
    corr_expr = "r.correlationId" if has_corr else "-1"

    rt_rows = [
        (int(r[0]), int(r[1]), int(r[2]), str(r[3]), int(r[4]))
        for r in conn.execute(
            f"""
            SELECT r.start, {end_expr}, r.globalTid & 16777215, s.value, {corr_expr}
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId = s.id
            WHERE ((r.globalTid >> 24) & 16777215) = ? AND r.start IS NOT NULL
            ORDER BY r.start ASC
            """,
            (selected_pid,),
        ).fetchall()
        if r[3]
    ]

    lib_nvtx_ranges: list[tuple[int, int]] = []
    if "NVTX_EVENTS" in tables:
        nv_cols = {row[1] for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
        if "end" in nv_cols:
            nv_rows = conn.execute(
                """
                SELECT n.start, n.end, COALESCE(n.text, s.value)
                FROM NVTX_EVENTS n
                LEFT JOIN StringIds s ON n.textId = s.id
                WHERE ((n.globalTid >> 24) & 16777215) = ?
                  AND n.start IS NOT NULL AND n.end IS NOT NULL AND n.end > n.start
                ORDER BY n.start ASC
                """,
                (selected_pid,),
            ).fetchall()
            for ns_s, ns_e, lbl in nv_rows:
                if not lbl:
                    continue
                ls = str(lbl)
                ll = ls.lower()
                if ls.startswith(("nccl", "cublas", "cudnn")) or "cublas" in ll or "nccl" in ll:
                    lib_nvtx_ranges.append((int(ns_s), int(ns_e)))

    cudnn_kernel_corrs: set[int] = set()
    small_memset_corrs: set[int] = set()
    if has_corr:
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            k_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
            }
            if "correlationId" in k_cols and "globalPid" in k_cols:
                name_col = "demangledName" if "demangledName" in k_cols else "shortName"
                if name_col in k_cols:
                    for cid, kname in conn.execute(
                        f"""
                        SELECT k.correlationId, s.value
                        FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON k.{name_col} = s.id
                        WHERE ((k.globalPid >> 24) & 16777215) = ?
                        """,
                        (selected_pid,),
                    ).fetchall():
                        if kname and "cudnn" in str(kname).lower():
                            cudnn_kernel_corrs.add(int(cid))
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            ms_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMSET)")
            }
            if "correlationId" in ms_cols and "bytes" in ms_cols and "globalPid" in ms_cols:
                for cid, nbytes in conn.execute(
                    """
                    SELECT correlationId, bytes
                    FROM CUPTI_ACTIVITY_KIND_MEMSET
                    WHERE ((globalPid >> 24) & 16777215) = ?
                    """,
                    (selected_pid,),
                ).fetchall():
                    if nbytes is not None and int(nbytes) <= 16384:
                        small_memset_corrs.add(int(cid))

    n_rt = len(rt_rows)
    is_lib_internal = [False] * n_rt
    nv_idx = 0
    n_nv = len(lib_nvtx_ranges)
    for idx_r, (start_ns, end_ns, _tid, _raw_name, corr_id) in enumerate(rt_rows):
        while nv_idx < n_nv and lib_nvtx_ranges[nv_idx][1] < start_ns:
            nv_idx += 1
        in_lib = False
        for k_idx in range(nv_idx, min(nv_idx + 8, n_nv)):
            rs_i, re_i = lib_nvtx_ranges[k_idx]
            if rs_i <= start_ns and end_ns <= re_i:
                in_lib = True
                break
            if rs_i > start_ns:
                break
        if in_lib or (corr_id >= 0 and corr_id in cudnn_kernel_corrs):
            is_lib_internal[idx_r] = True

    # cuDNN v9 init-time allocations (before cuModuleLoadData / cuLibraryLoadData /
    # cudaStreamCreateWithFlags) are library-internal, whereas PyTorch CUDACachingAllocator
    # cudaMalloc calls (always preceded on the same thread by cudaStreamIsCapturing) must
    # NEVER be stripped even when immediately followed by a cuDNN 4-byte memset + launch.
    cudnn_init_markers = (
        "cuModuleLoadData",
        "cuLibraryLoadData",
        "cudaStreamCreateWithFlags",
        "cudaHostAlloc",
    )
    if cudnn_kernel_corrs:
        for idx_r, (_st, _en, tid, _raw_name, corr_id) in enumerate(rt_rows):
            if corr_id not in cudnn_kernel_corrs:
                continue
            j = idx_r - 1
            saw_cudnn_init = False
            while j >= 0:
                if rt_rows[j][2] != tid:
                    j -= 1
                    continue
                if is_lib_internal[j]:
                    j -= 1
                    continue
                raw_j = rt_rows[j][3]
                if any(raw_j.startswith(m) for m in cudnn_init_markers):
                    saw_cudnn_init = True
                    j -= 1
                    continue
                prev_cname = canonicalize_cuda_api_name(raw_j)
                prev_corr = rt_rows[j][4]
                if prev_cname not in allowed_apis:
                    j -= 1
                    continue
                if prev_cname == "cudaMemsetAsync" and prev_corr in small_memset_corrs:
                    is_lib_internal[j] = True
                    j -= 1
                    continue
                if prev_cname in ("cudaMalloc", "cudaFree"):
                    if not saw_cudnn_init:
                        break
                    # Check if immediately preceded on the same thread by cudaStreamIsCapturing
                    # (PyTorch CUDACachingAllocator signature).
                    preceded_by_capture = False
                    seen_same_tid = 0
                    k = j - 1
                    while k >= 0 and seen_same_tid < 2:
                        if rt_rows[k][2] == tid:
                            seen_same_tid += 1
                            if rt_rows[k][3].startswith("cudaStreamIsCapturing"):
                                preceded_by_capture = True
                                break
                        k -= 1
                    if preceded_by_capture:
                        break
                    is_lib_internal[j] = True
                    j -= 1
                    continue
                break

    timed_events: list[tuple[int, int, int, str]] = []
    for idx_r, (start_ns, end_ns, tid, raw_name, _corr_id) in enumerate(rt_rows):
        if is_lib_internal[idx_r]:
            continue
        cname = canonicalize_cuda_api_name(raw_name)
        if cname in allowed_apis:
            dur_ns = max(end_ns - start_ns, 1000)
            timed_events.append((start_ns, dur_ns, tid, cname))

    return selected_pid, timed_events


def _parse_cupti_real_gpu_canonical(
    conn: sqlite3.Connection,
    *,
    tables: set[str],
    target_pid: int | None,
    rank_index: int,
    allowed_apis: frozenset[str],
) -> NsysThreadTimelines:
    selected_pid, timed_events = _extract_cupti_real_gpu_timed_events(
        conn,
        tables=tables,
        target_pid=target_pid,
        rank_index=rank_index,
        allowed_apis=allowed_apis,
    )
    if selected_pid is None:
        return NsysThreadTimelines(source="nsys_cupti_real_gpu", threads={"cuda_runtime": ()})

    events_with_tid = [(st, tid, cname) for st, _dur, tid, cname in timed_events]
    return _build_canonical_thread_map(
        selected_pid,
        events_with_tid,
        source="nsys_cupti_real_gpu",
    )


def parse_metaops_jsonl_trace(
    file_path: str | Path,
    *,
    mode: NsysParseMode = "canonical_cuda",
    allowed_apis: frozenset[str] = CANONICAL_CUDA_RUNTIME_APIS,
) -> NsysThreadTimelines:
    """Parse a MetaOps CUDA Runtime trace (``.jsonl`` or ``.jsonl.gz``).

    Each line is a JSON object emitted by ``METAOPS_CUDA_TRACE_LOG`` containing at least
    ``api`` (or ``name``) and optionally ``t_us``/``ts`` and ``tid``.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"MetaOps trace file not found: {path}")

    opener = gzip.open if path.name.lower().endswith(".gz") else open
    indexed_events: list[tuple[float, int, str, str, str | None]] = []
    has_cuda_runtime_stream = False
    with opener(path, "rt", encoding="utf-8") as fh:
        for seq_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                continue
            raw_api = obj.get("api") or obj.get("name")
            if not isinstance(raw_api, str) or not raw_api:
                continue
            t_val = obj.get("t_us", obj.get("ts", float(seq_idx)))
            ts = float(t_val) if isinstance(t_val, (int, float)) else float(seq_idx)
            tid_raw = obj.get("tid")
            tid_key = str(tid_raw) if tid_raw is not None else "main"
            stream_raw = obj.get("stream")
            stream_name = str(stream_raw) if isinstance(stream_raw, str) else None
            if stream_name == "cuda_runtime":
                has_cuda_runtime_stream = True
            indexed_events.append((ts, seq_idx, tid_key, raw_api, stream_name))

    indexed_events.sort(key=lambda item: (item[0], item[1]))

    if mode == "canonical_cuda":
        all_seq: list[str] = []
        per_tid: dict[str, list[str]] = {}
        for _ts, _idx, tid_key, raw_api, stream_name in indexed_events:
            if has_cuda_runtime_stream and stream_name != "cuda_runtime":
                continue
            cname = canonicalize_cuda_api_name(raw_api)
            if cname not in allowed_apis:
                continue
            all_seq.append(cname)
            per_tid.setdefault(tid_key, []).append(cname)
        threads: dict[str, tuple[str, ...]] = {"cuda_runtime": tuple(all_seq)}
        if not per_tid:
            return NsysThreadTimelines(source="metaops_jsonl", threads=threads)
        if list(per_tid.keys()) == ["main"]:
            threads["main"] = tuple(per_tid["main"])
        else:
            sorted_tids = sorted(per_tid.keys(), key=lambda k: (-len(per_tid[k]), k))
            threads["main"] = tuple(per_tid[sorted_tids[0]])
            if len(sorted_tids) > 1:
                threads["autograd"] = tuple(per_tid[sorted_tids[1]])
            for extra_tid in sorted_tids[2:]:
                threads[f"tid:{extra_tid}"] = tuple(per_tid[extra_tid])
        return NsysThreadTimelines(source="metaops_jsonl", threads=threads)

    raw_per_tid: dict[str, list[str]] = {}
    for _ts, _idx, tid_key, raw_api, _stream_name in indexed_events:
        raw_per_tid.setdefault(tid_key, []).append(f"cuda:{raw_api}")
    if not raw_per_tid:
        return NsysThreadTimelines(source="metaops_jsonl", threads={"main": ()})
    return NsysThreadTimelines(
        source="metaops_jsonl",
        threads={k: tuple(v) for k, v in raw_per_tid.items()},
    )


def load_nsys_timelines(
    file_path: str | Path,
    *,
    mode: NsysParseMode = "raw_threads",
    target_pid: int | None = None,
    rank_index: int = 0,
) -> NsysThreadTimelines:
    """Load NSYS event timelines from `.json`, `.jsonl(.gz)`, `.sqlite`, or `.nsys-rep`."""
    if mode not in VALID_NSYS_PARSE_MODES:
        raise ValueError(
            f"Unsupported nsys parse mode {mode!r}; expected one of "
            f"{sorted(VALID_NSYS_PARSE_MODES)}"
        )
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys data file not found: {path}")
    lower_name = path.name.lower()
    if lower_name.endswith((".jsonl", ".jsonl.gz")):
        return parse_metaops_jsonl_trace(path, mode=mode)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return parse_nsys_timeline_json(path)
    if suffix == ".nsys-rep":
        path = export_nsys_rep_to_sqlite(path)
        suffix = ".sqlite"
    if suffix in (".sqlite", ".db"):
        if mode == "canonical_cuda":
            return parse_nsys_sqlite_canonical_cuda(
                path,
                target_pid=target_pid,
                rank_index=rank_index,
            )
        return parse_nsys_sqlite_threads(path, target_pid=target_pid)
    raise ValueError(
        f"Unsupported nsys file extension {suffix!r} for {path}; "
        "expected '.json' (nsys-timeline/1), '.jsonl(.gz)', '.sqlite', or '.nsys-rep'"
    )


def make_nsys_structure_extractor(
    *,
    thread_name: str | None = None,
    mode: NsysParseMode = "raw_threads",
    target_pid: int | None = None,
    rank_index: int = 0,
) -> ExtractFeature:
    """Create an `ExtractFeature` for `nsys_structure_distance` pinned to a logical thread."""
    if mode not in VALID_NSYS_PARSE_MODES:
        raise ValueError(
            f"Unsupported nsys parse mode {mode!r}; expected one of "
            f"{sorted(VALID_NSYS_PARSE_MODES)}"
        )

    def _extract_run(run: AIInfraExecResult, extra_data_root_dir: str) -> ComparableFeature:
        path = resolve_extra_data_path(extra_data_root_dir, run.nsys.relative_file_path)
        timelines = load_nsys_timelines(
            path,
            mode=mode,
            target_pid=target_pid,
            rank_index=rank_index,
        )
        effective_thread = thread_name
        if (
            effective_thread is None
            and mode == "canonical_cuda"
            and "cuda_runtime" in timelines.threads
        ):
            effective_thread = "cuda_runtime"
        seq = timelines.select_thread(thread_name=effective_thread)
        return ComparableFeature.seq_feature(seq)

    def _extractor(
        case: CompareCase[AIInfraExecResult],
        extra_data_root_dir: str,
    ) -> CompareCase[ComparableFeature]:
        flat_runs, index_case = flatten_compare_case(case)
        features = [_extract_run(r, extra_data_root_dir) for r in flat_runs]
        return unflatten_compare_case(features, index_case)

    return _extractor


extract_nsys_structure_feature: ExtractFeature = make_nsys_structure_extractor()


def _validate_event_list(raw: Any, *, location: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{location} must be a list of event name strings")
    result: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{location}[{idx}] must be a non-empty event string")
        result.append(item)
    return tuple(result)
