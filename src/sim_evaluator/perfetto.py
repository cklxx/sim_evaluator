"""Dual-track Perfetto Chrome-Trace exporter for Real-GPU vs Zero-GPU visual inspection.

Generates `.json.gz` files directly openable at https://ui.perfetto.dev showing aligned
Real GPU (nsys CUPTI) and Zero-GPU (nsys NVTX / MetaOps) CUDA Runtime API timelines
(both full span and optional steady-state zoom window) for automated screenshot pipelines.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters.nsys import (
    CANONICAL_CUDA_RUNTIME_APIS,
    canonicalize_cuda_api_name,
    export_nsys_rep_to_sqlite,
)


@dataclass(frozen=True)
class PerfettoExportSummary:
    """Summary metadata for an exported Perfetto dual-track trace."""

    output_path: str
    real_events: int
    sim_events: int
    real_span_ms: float
    sim_span_ms: float
    zoom_start_idx: int | None = None
    zoom_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "real_events": self.real_events,
            "sim_events": self.sim_events,
            "real_span_ms": round(self.real_span_ms, 3),
            "sim_span_ms": round(self.sim_span_ms, 3),
            "zoom_start_idx": self.zoom_start_idx,
            "zoom_count": self.zoom_count,
        }


def _load_timed_canonical_events(
    path: str | Path,
    *,
    rank_index: int = 0,
) -> list[tuple[float, float, str]]:
    """Return chronologically sorted `(rel_start_us, dur_us, canonical_api)` events."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")

    lower = p.name.lower()
    if lower.endswith((".jsonl", ".jsonl.gz")):
        return _load_timed_jsonl(p)

    if lower.endswith(".nsys-rep"):
        p = export_nsys_rep_to_sqlite(p)

    conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        has_sids = "StringIds" in tables
        cupti_cnt = 0
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and has_sids:
            row = conn.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()
            cupti_cnt = int(row[0]) if row is not None else 0

        raw_timed: list[tuple[int, int, str]] = []
        if cupti_cnt > 0:
            pid_rows = conn.execute(
                """
                SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
                FROM CUPTI_ACTIVITY_KIND_RUNTIME
                WHERE globalTid IS NOT NULL AND start IS NOT NULL
                GROUP BY pid
                ORDER BY cnt DESC
                """
            ).fetchall()
            active = sorted(int(r[0]) for r in pid_rows if int(r[1]) > 100)
            if not active and pid_rows:
                active = [int(pid_rows[0][0])]
            if not active:
                return []
            target_pid = active[min(rank_index, len(active) - 1)]

            r_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")
            }
            end_expr = "r.end" if "end" in r_cols else "r.start + 1000"
            corr_expr = "r.correlationId" if "correlationId" in r_cols else "-1"
            rt_rows = [
                (int(st), int(en), str(name), int(cid))
                for st, en, name, cid in conn.execute(
                    f"""
                    SELECT r.start, {end_expr}, s.value, {corr_expr}
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON r.nameId = s.id
                    WHERE ((r.globalTid >> 24) & 16777215) = ? AND r.start IS NOT NULL
                    ORDER BY r.start ASC
                    """,
                    (target_pid,),
                ).fetchall()
                if name
            ]
            lib_nvtx_ranges: list[tuple[int, int]] = []
            if "NVTX_EVENTS" in tables:
                nv_cols = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
                if "end" in nv_cols:
                    for ns_s, ns_e, lbl in conn.execute(
                        """
                        SELECT n.start, n.end, COALESCE(n.text, s.value)
                        FROM NVTX_EVENTS n
                        LEFT JOIN StringIds s ON n.textId = s.id
                        WHERE ((n.globalTid >> 24) & 16777215) = ?
                          AND n.start IS NOT NULL AND n.end IS NOT NULL AND n.end > n.start
                        ORDER BY n.start ASC
                        """,
                        (target_pid,),
                    ).fetchall():
                        if not lbl:
                            continue
                        ls = str(lbl)
                        ll = ls.lower()
                        if (
                            ls.startswith(("nccl", "cublas", "cudnn"))
                            or "cublas" in ll
                            or "nccl" in ll
                        ):
                            lib_nvtx_ranges.append((int(ns_s), int(ns_e)))

            nv_idx = 0
            n_nv = len(lib_nvtx_ranges)
            for st, en, name, _cid in rt_rows:
                while nv_idx < n_nv and lib_nvtx_ranges[nv_idx][1] < st:
                    nv_idx += 1
                in_lib = False
                for k_idx in range(nv_idx, min(nv_idx + 8, n_nv)):
                    rs_i, re_i = lib_nvtx_ranges[k_idx]
                    if rs_i <= st and en <= re_i:
                        in_lib = True
                        break
                    if rs_i > st:
                        break
                if in_lib:
                    continue
                cname = canonicalize_cuda_api_name(name)
                if cname in CANONICAL_CUDA_RUNTIME_APIS:
                    dur = max(en - st, 1000)
                    raw_timed.append((st, dur, cname))
        elif "NVTX_EVENTS" in tables:
            nv_cols = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
            et_filter = "AND eventType = 59" if "eventType" in nv_cols else ""
            pid_rows = conn.execute(
                f"""
                SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
                FROM NVTX_EVENTS
                WHERE globalTid IS NOT NULL AND start IS NOT NULL {et_filter}
                GROUP BY pid
                ORDER BY cnt DESC
                """
            ).fetchall()
            active = sorted(int(r[0]) for r in pid_rows if int(r[1]) > 5)
            if not active and pid_rows:
                active = [int(pid_rows[0][0])]
            if not active:
                return []
            target_pid = active[min(rank_index, len(active) - 1)]

            et_alias = "AND n.eventType = 59" if "eventType" in nv_cols else ""
            end_expr = "COALESCE(n.end, n.start + 1000)" if "end" in nv_cols else "n.start + 1000"
            if has_sids:
                rows = conn.execute(
                    f"""
                    SELECT n.start, {end_expr}, COALESCE(n.text, s.value)
                    FROM NVTX_EVENTS n
                    LEFT JOIN StringIds s ON n.textId = s.id
                    WHERE ((n.globalTid >> 24) & 16777215) = ?
                      AND n.start IS NOT NULL {et_alias}
                    ORDER BY n.start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT start, {end_expr.replace("n.", "")}, text
                    FROM NVTX_EVENTS
                    WHERE ((globalTid >> 24) & 16777215) = ?
                      AND start IS NOT NULL {et_filter}
                    ORDER BY start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            for st, en, lbl in rows:
                if not lbl or str(lbl) == "metaops_cuda":
                    continue
                cname = canonicalize_cuda_api_name(str(lbl))
                if cname in CANONICAL_CUDA_RUNTIME_APIS:
                    dur = max(int(en) - int(st), 1000)
                    raw_timed.append((int(st), dur, cname))
    finally:
        conn.close()

    if not raw_timed:
        return []
    t0 = raw_timed[0][0]
    return [
        ((st - t0) / 1000.0, max(dur / 1000.0, 1.0), cname)
        for st, dur, cname in raw_timed
    ]


def _load_timed_jsonl(path: Path) -> list[tuple[float, float, str]]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    events: list[tuple[float, float, str]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            raw_api = obj.get("api") or obj.get("name")
            if not isinstance(raw_api, str) or not raw_api:
                continue
            cname = canonicalize_cuda_api_name(raw_api)
            if cname not in CANONICAL_CUDA_RUNTIME_APIS:
                continue
            t_raw = obj.get("t_us", obj.get("ts", 0.0))
            dur_raw = obj.get("dur_us", obj.get("dur", 5.0))
            t_us = float(t_raw) if isinstance(t_raw, (int, float)) else 0.0
            dur_us = max(float(dur_raw) if isinstance(dur_raw, (int, float)) else 5.0, 1.0)
            events.append((t_us, dur_us, cname))
    if not events:
        return []
    events.sort(key=lambda item: item[0])
    t0 = events[0][0]
    return [(t - t0, d, name) for t, d, name in events]


def export_perfetto_comparison(
    real_trace_path: str | Path,
    sim_trace_path: str | Path,
    output_path: str | Path,
    *,
    real_label: str = "Real GPU — nsys CUPTI",
    sim_label: str = "Zero-GPU — nsys NVTX (MetaOps)",
    zoom_start_idx: int | None = None,
    zoom_count: int | None = None,
    min_visual_dur_us: float = 20.0,
) -> PerfettoExportSummary:
    """Export paired Real-GPU and Zero-GPU traces into a dual-track Perfetto `.json.gz`."""
    real_ev = _load_timed_canonical_events(real_trace_path)
    sim_ev = _load_timed_canonical_events(sim_trace_path)

    if zoom_start_idx is not None and zoom_count is not None and zoom_count > 0:
        end_idx = zoom_start_idx + zoom_count
        real_ev = real_ev[zoom_start_idx:end_idx]
        sim_ev = sim_ev[zoom_start_idx:end_idx]
        if real_ev:
            t0_r = real_ev[0][0]
            real_ev = [(t - t0_r, d, n) for t, d, n in real_ev]
        if sim_ev:
            t0_s = sim_ev[0][0]
            sim_ev = [(t - t0_s, d, n) for t, d, n in sim_ev]

    trace_events: list[dict[str, Any]] = [
        {"ph": "M", "pid": 1, "tid": 10, "name": "process_name", "args": {"name": real_label}},
        {
            "ph": "M",
            "pid": 1,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(real_ev):,} calls)"},
        },
        {"ph": "M", "pid": 2, "tid": 10, "name": "process_name", "args": {"name": sim_label}},
        {
            "ph": "M",
            "pid": 2,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(sim_ev):,} calls)"},
        },
    ]

    for pid, seq in ((1, real_ev), (2, sim_ev)):
        for ts_us, dur_us, name in seq:
            trace_events.append(
                {
                    "ph": "X",
                    "pid": pid,
                    "tid": 10,
                    "ts": round(ts_us, 1),
                    "dur": round(max(dur_us, min_visual_dur_us), 1),
                    "name": name,
                    "cat": "cuda_runtime",
                }
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"traceEvents": trace_events}, separators=(",", ":")).encode("utf-8")
    if out.name.lower().endswith(".gz"):
        with gzip.open(out, "wb") as gz:
            gz.write(payload)
    else:
        out.write_bytes(payload)

    real_span_ms = (real_ev[-1][0] / 1000.0) if real_ev else 0.0
    sim_span_ms = (sim_ev[-1][0] / 1000.0) if sim_ev else 0.0
    return PerfettoExportSummary(
        output_path=str(out),
        real_events=len(real_ev),
        sim_events=len(sim_ev),
        real_span_ms=real_span_ms,
        sim_span_ms=sim_span_ms,
        zoom_start_idx=zoom_start_idx,
        zoom_count=zoom_count,
    )
