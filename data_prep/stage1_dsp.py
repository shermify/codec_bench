"""Stage 1 — HDD-Optimized Multi-Core Deterministic DSP Forensics & Quality Tiering.

Eliminates 18-way HDD head thrashing & 36k subprocess forks:
  1. Traverses tracks in physical disk order (`ORDER BY COALESCE(inode, 0), path`), NOT random `track_id`.
  2. Single sequential reader thread (`SequentialFilePrefetcher`) streams contiguous file bytes into RAM.
  3. `total_cores - 2` CPU workers (`OMP_NUM_THREADS=1`) decode in-memory via `PyAV` (`io.BytesIO`)
     and run the full deterministic DSP battery purely in RAM with zero competing disk seeks.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from data_prep.dsp_forensics import analyze_track
from data_prep.hdd_io import SequentialFilePrefetcher
from data_prep.pipeline_db import log_stage_run, open_db
from data_prep.quality_gates import classify_track
from data_prep.stage0_ingest import default_cpu_workers


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _dsp_one(item: tuple[str, str, bytes | None]) -> tuple[str, dict[str, Any]]:
    track_id, path, raw_bytes = item
    try:
        rec = analyze_track(path, raw_bytes=raw_bytes)
        rec.update(classify_track(rec))
    except Exception as e:
        rec = {
            "path": path,
            "decode_ok": False,
            "tier": "REJECT",
            "hard_rejects": ["DSP_EXCEPTION"],
            "warnings": [],
            "quality_score": 0.0,
            "error": str(e)[:200],
        }
    return track_id, rec


def run_stage1_dsp(
    db_path: Path,
    workers: int | None = None,
    reclassify_only: bool = False,
) -> dict[str, Any]:
    workers = workers or default_cpu_workers()
    conn = open_db(db_path)
    t0 = time.perf_counter()
    started = time.time()

    if reclassify_only:
        rows = conn.execute("SELECT track_id, dsp_json FROM tracks WHERE is_duplicate=0 AND st_dsp=1").fetchall()
        for r in rows:
            d = json.loads(r["dsp_json"])
            d.update(classify_track(d))
            conn.execute(
                "UPDATE tracks SET dsp_json=?, tier=?, quality_score=?, updated_at=? WHERE track_id=?",
                (json.dumps(d), d["tier"], d["quality_score"], time.time(), r["track_id"]),
            )
        conn.commit()
        wall_s = time.perf_counter() - t0
        conn.close()
        return {"n_processed": len(rows), "workers": 1, "wall_s": round(wall_s, 3), "sec_per_track": round(wall_s / max(1, len(rows)), 4)}

    # CRITICAL FOR SPINNING HDD: walk in disk/inode order, NEVER random sha256 track_id!
    todo = conn.execute(
        """SELECT track_id, path FROM tracks
           WHERE is_duplicate=0 AND st_ingest=1 AND st_dsp=0
           ORDER BY COALESCE(inode, 0), path"""
    ).fetchall()
    items = [(r["track_id"], r["path"]) for r in todo]

    n_ok = 0
    n_done = 0
    if items:
        pending: deque[Any] = deque()
        max_inflight = max(4, min(workers * 2, 36))
        batch: list[tuple[str, dict[str, Any]]] = []

        def _commit_batch(force: bool = False) -> None:
            if not batch or (not force and len(batch) < 25):
                return
            now = time.time()
            for b_tid, b_rec in batch:
                st = 1 if b_rec.get("decode_ok") else -1
                conn.execute(
                    """UPDATE tracks SET st_dsp=?, dsp_json=?, tier=?, quality_score=?, duration_s=?, updated_at=?
                       WHERE track_id=?""",
                    (
                        st,
                        json.dumps(b_rec, ensure_ascii=False),
                        b_rec.get("tier", "REJECT"),
                        float(b_rec.get("quality_score", 0.0)),
                        float(b_rec.get("decoded_dur_s", 0.0)),
                        now,
                        b_tid,
                    ),
                )
            conn.commit()
            batch.clear()

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, mp_context=mp.get_context("forkserver")) as ex:
            prefetcher = SequentialFilePrefetcher(items, path_getter=lambda x: x[1], max_items=32, max_bytes=1200 << 20)
            try:
                for (tid, path), raw in prefetcher:
                    pending.append(ex.submit(_dsp_one, (tid, path, raw)))
                    if len(pending) >= max_inflight:
                        r_tid, rec = pending.popleft().result()
                        n_done += 1
                        if rec.get("decode_ok"):
                            n_ok += 1
                        batch.append((r_tid, rec))
                        _commit_batch(force=False)
                        if n_done % 50 == 0:
                            el = time.perf_counter() - t0
                            print(f"  [Stage 1 DSP] {n_done:5d}/{len(items)} ({el:.1f}s, {n_done/max(1e-3, el):.2f} trk/s)", flush=True)
                while pending:
                    r_tid, rec = pending.popleft().result()
                    n_done += 1
                    if rec.get("decode_ok"):
                        n_ok += 1
                    batch.append((r_tid, rec))
                    _commit_batch(force=False)
            finally:
                prefetcher.close()
        _commit_batch(force=True)
        el = time.perf_counter() - t0
        print(f"  [Stage 1 DSP] {n_done:5d}/{len(items)} ({el:.1f}s, {n_done/max(1e-3, el):.2f} trk/s)", flush=True)

    finished = time.time()
    wall_s = time.perf_counter() - t0
    if items:
        log_stage_run(conn, "stage1_dsp", started, finished, len(items), n_ok, workers)
    conn.close()
    return {
        "n_processed": len(items),
        "n_succeeded": n_ok,
        "workers": workers,
        "wall_s": round(wall_s, 3),
        "sec_per_track": round(wall_s / max(1, len(items)), 4) if items else 0.0,
    }
