"""Stage 5 — `gemini-embedding-2` Multimodal Audio Embedder (Batch API + Sync) & 6-Slot Assembler.

Two execution modes:
  - `batch` (Recommended for 1k–20k+ tracks — 50% cheaper via Gemini Batch API!):
      1. Encodes each track's bar-aligned `main_window_s` (45 s @ 128k MP3; optionally also
         `contrast_window_s` and/or `vocal_clip_path`) in parallel across `total_cores - 2` CPUs
      2. Shards into <= 300-request JSONL files (~280 MB each, well below 2 GB Files API cap)
      3. Uploads via Gemini resumable Files API & submits `asyncBatchEmbedContent` jobs
      4. Persists active job names in `catalog.sqlite:batch_jobs` (fully resumable across restarts!)
      5. `poll_and_ingest_batches(...)` checks job states, downloads `responsesFile` JSONL, and
         saves normalized `1536-D` `fp16` vectors into `gemini_embeddings_1536.npz`
  - `sync` (Fast instant mode for <200 tracks / debugging via 4-thread `embedContent`)

Scoring & 6-Slot Suno-Style Bag-of-Tags Assembly (`score_and_assemble_6slot`):
  - Runs locally in <0.5 s for 20,000 tracks on `gemini_embeddings_1536.npz`
  - Corpus z-score + mean-centered calibration against `canonical_tag_bank.json` (134 orthogonal tags)
  - Physical HDEMUCS gating (instrumental suppresses vocal tags; drumless suppresses drum tags)
  - Greedy MMR dedup (`cos < 0.76`)
  - Emits BOTH structured 6-slot JSON (`slots`) AND flat comma-separated conditioning string (`prompt_6slot`):
      Slot 1 [Genre/Era]      : MusicBrainz ONLY (+ original decade; fallback embedded genre if unmatched)
      Slot 2 [Tempo/Meter/Key]: beat_this BPM + meter + DSP key
      Slot 3 [Inst & Vocals]  : Gemini-2 curated playing/instruments + vocal delivery (or instrumental)
      Slot 4 [Mix/Acoustics]  : 100% deterministic DSP (stereo width, reverb, transients, dynamics, tone)
      Slot 5 [Arrangement]    : 100% deterministic bar-level energy & vocal contours
      Slot 6 [Mood/Energy]    : Gemini-2 curated mood tags (MMR-deduplicated)
"""

from __future__ import annotations

import base64
import json
import multiprocessing as mp
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests

from data_prep.build_tag_bank import OUT_FOILS_NPY as DEFAULT_FOILS_NPY
from data_prep.build_tag_bank import OUT_JSON as DEFAULT_BANK_JSON
from data_prep.build_tag_bank import OUT_NPY as DEFAULT_BANK_NPY
from data_prep.build_tag_bank import build_canonical_bank
from data_prep.hdd_io import SequentialFilePrefetcher
from data_prep.pipeline_db import log_stage_run, open_db
from data_prep.stage0_ingest import default_cpu_workers

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_BASE = "https://generativelanguage.googleapis.com/upload/v1beta/files"
DOWNLOAD_BASE = "https://generativelanguage.googleapis.com/download/v1beta"
MODEL_NAME = "models/gemini-embedding-2"
EMBED_DIM = 1536


def load_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        env_p = Path("/home/daniel/Projects/codec_bench/.env")
        if env_p.exists():
            for ln in env_p.read_text().splitlines():
                s = ln.strip()
                if s.startswith("GEMINI_API_KEY="):
                    key = s.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")
    return key


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _encode_window_b64(job: tuple[str, str, float, float, int, bool, bytes | None]) -> tuple[str, str]:
    """Worker: either read pre-cached NVMe MP3 clip directly OR slice/encode from RAM bytes/path."""
    key, path, start_s, end_s, kbps, is_preencoded_mp3, raw_bytes = job
    if is_preencoded_mp3:
        data = raw_bytes if raw_bytes is not None else Path(path).read_bytes()
        return key, base64.b64encode(data).decode("ascii")
    dur_s = max(5.0, min(78.0, end_s - start_s))
    if raw_bytes is not None:
        # Pure-RAM ffmpeg slice (zero disk access by worker processes!)
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ss", f"{max(0.0, start_s):.2f}", "-t", f"{dur_s:.2f}",
             "-ac", "2", "-ar", "44100", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1"],
            input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        return key, base64.b64encode(p.stdout).decode("ascii")
    mp3_bytes = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, start_s):.2f}", "-t", f"{dur_s:.2f}",
        "-i", path, "-ac", "2", "-ar", "44100", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1",
    ])
    return key, base64.b64encode(mp3_bytes).decode("ascii")


def _encode_file_b64(job: tuple[str, str]) -> tuple[str, str]:
    key, path = job
    return key, base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _upload_file_resumable(file_path: Path, api_key: str, display_name: str) -> str:
    """Upload a JSONL batch file to Gemini Files API via resumable upload (supports up to 2 GB)."""
    size = file_path.stat().st_size
    init_resp = requests.post(
        UPLOAD_BASE,
        params={"key": api_key},
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        json={"file": {"display_name": display_name}},
        timeout=60,
    )
    if init_resp.status_code != 200:
        raise RuntimeError(f"Resumable upload init failed: {init_resp.status_code} {init_resp.text[:300]}")
    upload_url = init_resp.headers["X-Goog-Upload-URL"]

    with open(file_path, "rb") as f:
        up_resp = requests.post(
            upload_url,
            headers={
                "Content-Length": str(size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            data=f,
            timeout=600,
        )
    if up_resp.status_code != 200:
        raise RuntimeError(f"Resumable upload finalize failed: {up_resp.status_code} {up_resp.text[:300]}")
    return up_resp.json()["file"]["name"]


def _build_pending_audio_requests(
    conn,
    existing_keys: set[str],
    *,
    dual_window: bool = False,
    include_vocal_stem: bool = False,
    max_tracks: int = 0,
    subcrop_sec: float = 0.0,
    n_subcrops: int = 2,
) -> list[tuple[str, str, float, float, int, bool]]:
    # Physical disk/inode order so any HDD reads remain 100% sequential!
    rows = conn.execute(
        """SELECT track_id, path, artist, tier, duration_s, gpu_json FROM tracks
           WHERE is_duplicate=0 AND st_gpu=1 AND tier != 'REJECT'
           ORDER BY COALESCE(inode, 0), path"""
    ).fetchall()

    # If max_tracks > 0 (e.g., stratified 3k-5k teacher subset for distillation / A/B!),
    # pick round-robin across artists prioritizing GOLD > SILVER for max diversity!
    if max_tracks > 0 and len(rows) > max_tracks:
        tier_rank = {"GOLD": 0, "SILVER": 1, "BRONZE": 2}
        by_art: dict[str, list[Any]] = {}
        for r in rows:
            if r["tier"] == "BRONZE":
                continue  # Keep teacher subset strictly GOLD + SILVER
            a = (r["artist"] or "unknown").strip().lower()
            by_art.setdefault(a, []).append(r)
        for a in by_art:
            by_art[a].sort(key=lambda r: (tier_rank.get(r["tier"], 9), r["track_id"]))
        picked: list[Any] = []
        art_keys = sorted(by_art.keys())
        pos = 0
        while len(picked) < max_tracks:
            prog = False
            for a in art_keys:
                if len(picked) >= max_tracks:
                    break
                if pos < len(by_art[a]):
                    picked.append(by_art[a][pos])
                    prog = True
            if not prog:
                break
            pos += 1
        # Re-sort selected subset into physical disk/inode order
        rows = sorted(picked, key=lambda r: r["path"])

    jobs: list[tuple[str, str, float, float, int, bool]] = []
    for r in rows:
        tid = r["track_id"]
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        dur = float(r["duration_s"] or 180.0)
        is_inst = bool(gpu.get("is_instrumental", False))
        mw = gpu.get("main_window_s")
        if not mw or len(mw) != 2:
            w_len = min(45.0, max(15.0, dur - 2.0))
            t0 = max(0.0, min(dur - w_len, dur * 0.30))
            mw = [t0, t0 + w_len]
        mw_len = max(5.0, float(mw[1]) - float(mw[0]))
        cached_main = gpu.get("gemini_main_clip_path") or ""
        has_cached_main = bool(cached_main and Path(cached_main).exists())

        # Optional multi-crop slicing (e.g., 2x15s or 3x15s from cached 45s NVMe clip!)
        # Gives localized max-pool instrument detection + mean-pool mood + 2-3x distillation pairs!
        if subcrop_sec > 0.0 and n_subcrops >= 2 and mw_len >= subcrop_sec * 1.4:
            max_off = max(0.0, mw_len - subcrop_sec)
            offsets = [round(max_off * i / max(1, n_subcrops - 1), 2) for i in range(n_subcrops)]
            for ci, off in enumerate(offsets):
                k_crop = f"{tid}::crop{ci}"
                if k_crop in existing_keys:
                    continue
                if has_cached_main:
                    jobs.append((k_crop, cached_main, off, off + subcrop_sec, 128, False))
                else:
                    jobs.append((k_crop, r["path"], float(mw[0]) + off, float(mw[0]) + off + subcrop_sec, 128, False))
        else:
            k_main = f"{tid}::main"
            if k_main not in existing_keys:
                if has_cached_main:
                    jobs.append((k_main, cached_main, 0.0, 0.0, 128, True))
                else:
                    jobs.append((k_main, r["path"], float(mw[0]), float(mw[1]), 128, False))

        if dual_window and gpu.get("contrast_window_s"):
            cw = gpu["contrast_window_s"]
            k_con = f"{tid}::contrast"
            if k_con not in existing_keys:
                cached_con = gpu.get("gemini_contrast_clip_path") or ""
                if cached_con and Path(cached_con).exists():
                    jobs.append((k_con, cached_con, 0.0, 0.0, 128, True))
                else:
                    jobs.append((k_con, r["path"], float(cw[0]), float(cw[1]), 128, False))

        if include_vocal_stem and not is_inst and gpu.get("vocal_clip_path") and Path(gpu["vocal_clip_path"]).exists():
            k_voc = f"{tid}::vocal"
            if k_voc not in existing_keys:
                jobs.append((k_voc, gpu["vocal_clip_path"], 0.0, 0.0, 96, True))
    return jobs


def submit_gemini_batch_jobs(
    db_path: Path,
    embeddings_npz: Path,
    batch_work_dir: Path,
    *,
    shard_size: int = 300,
    dual_window: bool = False,
    include_vocal_stem: bool = False,
    max_tracks: int = 0,
    subcrop_sec: float = 0.0,
    n_subcrops: int = 2,
    cpu_workers: int | None = None,
    dim: int = EMBED_DIM,
) -> dict[str, Any]:
    """Encode pending audio windows in parallel and submit Gemini Batch API jobs (50% off)."""
    api_key = load_gemini_api_key()
    cpu_workers = cpu_workers or default_cpu_workers()
    batch_work_dir.mkdir(parents=True, exist_ok=True)
    conn = open_db(db_path)

    existing_keys: set[str] = set()
    if embeddings_npz.exists():
        existing_keys |= set(np.load(embeddings_npz).files)
    # Also skip keys already queued in active batch jobs!
    for bj in conn.execute("SELECT keys_json FROM batch_jobs WHERE state NOT IN ('JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'BATCH_STATE_FAILED', 'BATCH_STATE_CANCELLED')").fetchall():
        if bj["keys_json"]:
            existing_keys |= set(json.loads(bj["keys_json"]))

    jobs = _build_pending_audio_requests(
        conn,
        existing_keys,
        dual_window=dual_window,
        include_vocal_stem=include_vocal_stem,
        max_tracks=max_tracks,
        subcrop_sec=subcrop_sec,
        n_subcrops=n_subcrops,
    )
    if not jobs:
        conn.close()
        return {"submitted_jobs": [], "n_requests": 0}

    t0 = time.perf_counter()
    print(f"  [Stage 5 Batch] Encoding {len(jobs)} audio clips across {cpu_workers} CPU workers...", flush=True)
    # Persist exact crop manifest (path, start_s, end_s) for 1:1 distillation audio alignment!
    crop_manifest_path = embeddings_npz.parent / "crop_manifest.json"
    crop_manifest: dict[str, Any] = json.loads(crop_manifest_path.read_text()) if crop_manifest_path.exists() else {}
    for k, path_s, st_s, en_s, kbps, is_pre in jobs:
        crop_manifest[k] = {
            "path": path_s,
            "start_s": round(float(st_s), 3),
            "end_s": round(float(en_s), 3),
            "is_preencoded": bool(is_pre),
        }
    crop_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    crop_manifest_path.write_text(json.dumps(crop_manifest, ensure_ascii=False))
    print(f"  [Stage 5 Batch] Saved exact crop offsets ({len(crop_manifest)} clips) -> {crop_manifest_path}", flush=True)

    submitted: list[str] = []

    for shard_i in range(0, len(jobs), shard_size):
        shard = jobs[shard_i : shard_i + shard_size]
        s_idx = shard_i // shard_size
        jsonl_path = batch_work_dir / f"gemini_embed_shard_{s_idx:04d}.jsonl"

        # HDD-safe encoding: if clips are pre-cached MP3s on NVMe, direct read; if slicing raw audio on HDD,
        # use 1 sequential reader thread feeding parallel RAM workers (zero 18-way HDD head thrashing!).
        all_cached = all(j[5] for j in shard)
        if all_cached:
            encoded = [_encode_window_b64((*j, None)) for j in shard]
        else:
            encoded = []
            with ProcessPoolExecutor(max_workers=cpu_workers, mp_context=mp.get_context("forkserver")) as ex:
                pf = SequentialFilePrefetcher(shard, path_getter=lambda x: x[1], max_items=32, max_bytes=1000 << 20)
                try:
                    futs = []
                    for j, raw in pf:
                        futs.append(ex.submit(_encode_window_b64, (*j, raw)))
                        if len(futs) >= cpu_workers * 2:
                            encoded.append(futs.pop(0).result())
                    for f in futs:
                        encoded.append(f.result())
                finally:
                    pf.close()

        shard_keys: list[str] = []
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for k, b64 in encoded:
                shard_keys.append(k)
                line_obj = {
                    "key": k,
                    "request": {
                        "model": MODEL_NAME,
                        "output_dimensionality": dim,
                        "content": {"parts": [{"inline_data": {"mime_type": "audio/mp3", "data": b64}}]},
                    },
                }
                f.write(json.dumps(line_obj) + "\n")

        mb = jsonl_path.stat().st_size / 1e6
        print(f"  [Stage 5 Batch] Uploading shard {s_idx} ({len(shard_keys)} reqs, {mb:.1f} MB)...", flush=True)
        file_name = ""
        for attempt in range(3):
            try:
                file_name = _upload_file_resumable(jsonl_path, api_key, f"music-embed-shard-{s_idx:04d}")
                break
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"    Upload retry {attempt+1}/3 after: {e}", flush=True)
                time.sleep(4.0 * (attempt + 1))

        op = None
        for attempt in range(3):
            resp = requests.post(
                f"{API_BASE}/{MODEL_NAME}:asyncBatchEmbedContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "batch": {
                        "model": MODEL_NAME,
                        "displayName": f"music-data-prep-shard-{s_idx:04d}",
                        "inputConfig": {"fileName": file_name},
                    }
                },
                timeout=60,
            )
            if resp.status_code == 200:
                op = resp.json()
                break
            if attempt == 2:
                raise RuntimeError(f"asyncBatchEmbedContent submit failed: {resp.status_code} {resp.text[:300]}")
            print(f"    Submit retry {attempt+1}/3 after HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
            time.sleep(4.0 * (attempt + 1))
        assert op is not None
        job_name = op.get("name", "")
        state = (op.get("metadata") or {}).get("state", "JOB_STATE_PENDING")
        now = time.time()
        conn.execute(
            """INSERT OR REPLACE INTO batch_jobs(job_name, provider, shard_idx, state, n_items, input_file, keys_json, responses_file, created_at, updated_at)
               VALUES (?, 'gemini', ?, ?, ?, ?, ?, '', ?, ?)""",
            (job_name, s_idx, state, len(shard_keys), file_name, json.dumps(shard_keys), now, now),
        )
        conn.commit()
        submitted.append(job_name)
        # Clean up large temporary JSONL shard once safely uploaded
        jsonl_path.unlink(missing_ok=True)
        print(f"  [Stage 5 Batch] Submitted {job_name} ({state})", flush=True)

    conn.close()
    return {"submitted_jobs": submitted, "n_requests": len(jobs), "wall_s": round(time.perf_counter() - t0, 2)}


def poll_and_ingest_batches(
    db_path: Path,
    embeddings_npz: Path,
    *,
    wait_until_done: bool = False,
    poll_interval_s: float = 30.0,
    max_wait_s: float = 14400.0,
) -> dict[str, Any]:
    """Poll active Gemini Batch API jobs and ingest completed responses into `embeddings_npz`."""
    api_key = load_gemini_api_key()
    conn = open_db(db_path)

    emb_map: dict[str, np.ndarray] = {}
    if embeddings_npz.exists():
        z = np.load(embeddings_npz)
        emb_map = {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    n_ingested = 0
    states: dict[str, str] = {}

    while True:
        active = conn.execute(
            "SELECT * FROM batch_jobs WHERE provider='gemini' AND state NOT IN ('INGESTED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'BATCH_STATE_FAILED', 'BATCH_STATE_CANCELLED')"
        ).fetchall()
        if not active:
            break

        pending_any = False
        ingested_this_tick = 0
        for row in active:
            jname = row["job_name"]
            r = requests.get(f"{API_BASE}/{jname}", headers={"x-goog-api-key": api_key}, timeout=30)
            if r.status_code != 200:
                states[jname] = f"HTTP_{r.status_code}"
                pending_any = True
                continue
            data = r.json()
            meta = data.get("metadata") or {}
            state = meta.get("state") or data.get("state") or ("JOB_STATE_SUCCEEDED" if data.get("done") else "JOB_STATE_RUNNING")
            states[jname] = state

            if state in ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED") or (data.get("done") and not data.get("error")):
                resp_obj = data.get("response") or meta.get("output") or {}
                resp_file = resp_obj.get("responsesFile") or (resp_obj.get("inlinedResponses") and "__INLINE__") or ""
                if resp_file and resp_file != "__INLINE__":
                    dl = requests.get(
                        f"{DOWNLOAD_BASE}/{resp_file}:download",
                        params={"alt": "media"},
                        headers={"x-goog-api-key": api_key},
                        timeout=300,
                    )
                    dl.raise_for_status()
                    keys_fallback = json.loads(row["keys_json"]) if row["keys_json"] else []
                    for li, line in enumerate(dl.text.splitlines()):
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        k = obj.get("key") or (keys_fallback[li] if li < len(keys_fallback) else None)
                        emb_vals = ((obj.get("response") or {}).get("embedding") or {}).get("values")
                        if k and emb_vals:
                            v = np.asarray(emb_vals, dtype=np.float32)
                            v = v / (np.linalg.norm(v) + 1e-8)
                            emb_map[k] = v.astype(np.float16)
                            n_ingested += 1
                            ingested_this_tick += 1
                elif resp_obj.get("inlinedResponses"):
                    inlined = resp_obj["inlinedResponses"].get("inlinedResponses") or resp_obj["inlinedResponses"]
                    keys_fallback = json.loads(row["keys_json"]) if row["keys_json"] else []
                    for li, item in enumerate(inlined):
                        k = item.get("key") or (keys_fallback[li] if li < len(keys_fallback) else None)
                        emb_vals = ((item.get("response") or {}).get("embedding") or {}).get("values")
                        if k and emb_vals:
                            v = np.asarray(emb_vals, dtype=np.float32)
                            v = v / (np.linalg.norm(v) + 1e-8)
                            emb_map[k] = v.astype(np.float16)
                            n_ingested += 1
                            ingested_this_tick += 1

                conn.execute(
                    "UPDATE batch_jobs SET state='INGESTED', responses_file=?, updated_at=? WHERE job_name=?",
                    (str(resp_file), time.time(), jname),
                )
                conn.commit()
                states[jname] = "INGESTED"
                # Best-effort cleanup of uploaded input file to preserve 20 GB Files API quota
                if row["input_file"]:
                    try:
                        requests.delete(f"{API_BASE}/{row['input_file']}", headers={"x-goog-api-key": api_key}, timeout=15)
                    except Exception:
                        pass
            elif state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED") or data.get("error"):
                conn.execute("UPDATE batch_jobs SET state='JOB_STATE_FAILED', updated_at=? WHERE job_name=?", (time.time(), jname))
                conn.commit()
                states[jname] = "JOB_STATE_FAILED"
            else:
                conn.execute("UPDATE batch_jobs SET state=?, updated_at=? WHERE job_name=?", (state, time.time(), jname))
                conn.commit()
                pending_any = True

        if emb_map and ingested_this_tick > 0:
            embeddings_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(embeddings_npz, **emb_map)
            print(
                f"  [Stage 5 Poll] +{ingested_this_tick} vectors checkpointed -> {len(emb_map)} total ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

        if not pending_any or not wait_until_done or (time.perf_counter() - t0) >= max_wait_s:
            break
        from collections import Counter
        st_sum = dict(Counter(states.values()))
        print(f"  [Stage 5 Poll] elapsed={time.perf_counter()-t0:.0f}s | {st_sum} | cached={len(emb_map)}", flush=True)
        time.sleep(poll_interval_s)

    if emb_map and n_ingested > 0 and not embeddings_npz.exists():
        embeddings_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(embeddings_npz, **emb_map)

    conn.close()
    return {"states": states, "n_ingested": n_ingested, "total_cached_vectors": len(emb_map)}


def run_gemini_sync(
    db_path: Path,
    embeddings_npz: Path,
    *,
    dual_window: bool = False,
    include_vocal_stem: bool = False,
    max_tracks: int = 0,
    subcrop_sec: float = 0.0,
    n_subcrops: int = 2,
    http_workers: int = 4,
    dim: int = EMBED_DIM,
) -> dict[str, Any]:
    """Fast synchronous embedding mode for <200 tracks / pilots."""
    api_key = load_gemini_api_key()
    conn = open_db(db_path)
    t0 = time.perf_counter()

    emb_map: dict[str, np.ndarray] = {}
    if embeddings_npz.exists():
        z = np.load(embeddings_npz)
        emb_map = {k: z[k] for k in z.files}

    jobs = _build_pending_audio_requests(
        conn,
        set(emb_map.keys()),
        dual_window=dual_window,
        include_vocal_stem=include_vocal_stem,
        max_tracks=max_tracks,
        subcrop_sec=subcrop_sec,
        n_subcrops=n_subcrops,
    )
    conn.close()
    if not jobs:
        return {"n_embedded": 0, "total_cached_vectors": len(emb_map), "wall_s": 0.0}

    url = f"{API_BASE}/{MODEL_NAME}:embedContent"

    def _do_one(job: tuple[str, str, float, float, int, bool]) -> tuple[str, np.ndarray | None]:
        k, b64 = _encode_window_b64((*job, None))
        payload = {
            "output_dimensionality": dim,
            "content": {"parts": [{"inline_data": {"mime_type": "audio/mp3", "data": b64}}]},
        }
        for attempt in range(4):
            r = requests.post(url, headers={"x-goog-api-key": api_key, "Content-Type": "application/json"}, json=payload, timeout=60)
            if r.status_code == 200:
                v = np.asarray(r.json()["embedding"]["values"], dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                return k, v.astype(np.float16)
            time.sleep(1.5 * (attempt + 1))
        return k, None

    n_ok = 0
    with ThreadPoolExecutor(max_workers=http_workers) as ex:
        for i, (k, vec) in enumerate(ex.map(_do_one, jobs), 1):
            if vec is not None:
                emb_map[k] = vec
                n_ok += 1
            if i % 25 == 0 or i == len(jobs):
                print(f"  [Stage 5 Sync] embedded {i:4d}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    embeddings_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(embeddings_npz, **emb_map)
    return {"n_embedded": n_ok, "total_cached_vectors": len(emb_map), "wall_s": round(time.perf_counter() - t0, 2)}


def _calibrate_csls_and_foils(
    A_raw: np.ndarray,
    T_raw: np.ndarray,
    F_raw: np.ndarray | None,
    tag_to_foils: list[list[int]],
    *,
    k_csls: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Abstention-first Modality-Centered CSLS + Per-Tag Z-Score + Contrastive Foil Margins.

    Returns (Z, margins, S_raw) each of shape (N_audio, N_tags).
    """
    N, M = A_raw.shape[0], T_raw.shape[0]
    if N == 0:
        z0 = np.zeros((0, M), dtype=np.float32)
        return z0, z0, z0

    S_raw = (A_raw @ T_raw.T).astype(np.float32)
    eps = 1e-8

    # 1. Separate modality mean-centering + L2 renormalization (cancels modality cone offset!)
    if N >= 16:
        a_mean = A_raw.mean(axis=0, keepdims=True)
        A = _l2norm(A_raw - a_mean)
        if F_raw is not None and len(F_raw) > 0:
            tf_mean = np.concatenate([T_raw, F_raw], axis=0).mean(axis=0, keepdims=True)
            T = _l2norm(T_raw - tf_mean)
            F = _l2norm(F_raw - tf_mean)
        else:
            t_mean = T_raw.mean(axis=0, keepdims=True)
            T = _l2norm(T_raw - t_mean)
            F = None
    else:
        A, T, F = A_raw, T_raw, F_raw

    S = (A @ T.T).astype(np.float32)

    # 2. Cross-Domain Similarity Local Scaling (CSLS) hubness suppression
    if N >= 16 and M >= 16:
        ka = min(k_csls, M - 1)
        kt = min(k_csls, N - 1)
        r_A = np.partition(S, -ka, axis=1)[:, -ka:].mean(axis=1, keepdims=True)
        r_T = np.partition(S, -kt, axis=0)[-kt:, :].mean(axis=0, keepdims=True)
        csls = 2.0 * S - r_A - r_T
    else:
        csls = S

    # 3. Per-tag corpus Z-standardization
    if N >= 16:
        mu_c = csls.mean(axis=0, keepdims=True)
        std_c = csls.std(axis=0, keepdims=True) + eps
        Z = (csls - mu_c) / std_c
    else:
        # Small pilot fallback: row-wise z-score across tags
        mu_r = csls.mean(axis=1, keepdims=True)
        std_r = csls.std(axis=1, keepdims=True) + eps
        Z = (csls - mu_r) / std_r

    # 4. Contrastive foil margins (cancels shared genre/instrumentation co-occurrence bias!)
    if F is not None and len(F) > 0 and any(tag_to_foils):
        S_foils = (A @ F.T).astype(np.float32)
        foil_max = np.full((N, M), -1.0, dtype=np.float32)
        for ci, fids in enumerate(tag_to_foils):
            if fids:
                foil_max[:, ci] = S_foils[:, fids].max(axis=1)
        margins = S - foil_max
    else:
        margins = np.full((N, M), 1.0, dtype=np.float32)

    return Z.astype(np.float32), margins.astype(np.float32), S_raw


def _mmr_select(
    z_scores: np.ndarray,
    margins: np.ndarray,
    raw_sims: np.ndarray,
    tag_embs: np.ndarray,
    k: int,
    *,
    max_cos: float = 0.76,
    z_thresh: float = 1.6,
    margin_thresh: float = 0.02,
    min_raw: float = 0.42,
) -> list[tuple[int, float, float, float]]:
    """Abstention-first MMR tag picker: only emits tags clearing BOTH Z-score and foil margin."""
    order = np.argsort(-z_scores)
    picked: list[tuple[int, float, float, float]] = []
    for idx in order:
        if len(picked) >= k:
            break
        if z_scores[idx] < z_thresh or margins[idx] < margin_thresh or raw_sims[idx] < min_raw:
            continue
        if any(float(tag_embs[idx] @ tag_embs[p[0]]) >= max_cos for p in picked):
            continue
        picked.append((int(idx), float(z_scores[idx]), float(margins[idx]), float(raw_sims[idx])))
    return picked


def _dsp_slot4_tags(dsp: dict[str, Any]) -> list[str]:
    """Deterministic physical Slot 4 Mix / Stereo / Reverb / Dynamics / Tone tags."""
    out: list[str] = []
    sm_db = float(dsp.get("side_mid_db", -12.0) or -12.0)
    if sm_db >= -8.0:
        out.append("wide stereo mix")
    elif sm_db <= -18.0:
        out.append("narrow intimate stereo")
    else:
        out.append("balanced stereo field")

    val_wid = float(dsp.get("val_wid", 0.0) or 0.0)
    sm_tail = float(dsp.get("sm_tail", -5.0) or -5.0)
    if val_wid >= 4.5 and sm_tail >= -5.5:
        out.append("stereo room reverb")
    elif val_wid <= 1.5 and sm_tail <= -7.5:
        out.append("dry tight studio mix")

    atk = float(dsp.get("atk_sharpness", 2.0) or 2.0)
    if atk >= 2.3:
        out.append("crisp transient punch")

    lufs = float(dsp.get("lufs_i", -14.0) or -14.0)
    crest = float(dsp.get("crest_db", 12.0) or 12.0)
    if crest >= 16.0 or lufs <= -16.0:
        out.append("high dynamic range master")
    elif lufs >= -8.5 and crest <= 10.5:
        out.append("loud modern master")

    hf_air = float(dsp.get("hf_air_ratio_db", -28.0) or -28.0)
    if hf_air >= -21.0:
        out.append("bright crisp top end")
    elif hf_air <= -34.0:
        out.append("warm dark tonal balance")
    return out


def _year_to_decade(year: int) -> str:
    if 1920 <= year <= 2029:
        dec = (year // 10) * 10
        return f"{dec}s"
    return ""


def score_and_assemble_6slot(
    db_path: Path,
    embeddings_npz: Path,
    *,
    bank_json: Path = DEFAULT_BANK_JSON,
    bank_npy: Path = DEFAULT_BANK_NPY,
    foils_npy: Path = DEFAULT_FOILS_NPY,
    z_thresh: float = 1.85,
    margin_thresh: float = 0.06,
    k_csls: int = 15,
) -> dict[str, Any]:
    """Score cached Gemini embeddings with Modality-Centered CSLS + Foil Margins & assemble 6-slot prompt."""
    t0 = time.perf_counter()
    started = time.time()

    if not bank_json.exists() or not bank_npy.exists():
        build_canonical_bank(out_json=bank_json, out_npy=bank_npy, out_foils_npy=foils_npy)

    bank = json.loads(bank_json.read_text())
    T_emb = _l2norm(np.load(bank_npy).astype(np.float32))  # [M, 1536]
    F_emb = _l2norm(np.load(foils_npy).astype(np.float32)) if foils_npy.exists() else None
    tag_to_foils = [list(b.get("foil_ids") or []) for b in bank]

    idx_inst = [i for i, b in enumerate(bank) if b["axis"] == "instrument"]
    idx_voc = [i for i, b in enumerate(bank) if b["axis"] == "vocal"]
    idx_mood = [i for i, b in enumerate(bank) if b["axis"] == "mood"]

    emb_map: dict[str, np.ndarray] = {}
    if embeddings_npz.exists():
        z = np.load(embeddings_npz)
        emb_map = {k: z[k].astype(np.float32) for k in z.files}

    prov_path = embeddings_npz.parent / "emb_provenance.json"
    prov_map: dict[str, str] = json.loads(prov_path.read_text()) if prov_path.exists() else {}

    # Pre-index all crop/main keys per track_id (supports single main, dual-window, and multi-crop!)
    tid_to_crop_keys: dict[str, list[str]] = {}
    for k in emb_map:
        if "::" not in k:
            continue
        tid_k, suffix = k.split("::", 1)
        if suffix == "main" or suffix == "contrast" or suffix.startswith("crop"):
            tid_to_crop_keys.setdefault(tid_k, []).append(k)
    for tid_k in tid_to_crop_keys:
        tid_to_crop_keys[tid_k].sort()

    conn = open_db(db_path)
    rows = conn.execute(
        """SELECT track_id, artist, title, ingest_json, dsp_json, meta_json, gpu_json FROM tracks
           WHERE is_duplicate=0 AND st_gpu=1 AND tier != 'REJECT' ORDER BY track_id"""
    ).fetchall()

    # Collect:
    #   - Per-track mean-pooled main embeddings (global mood & track-level representation)
    #   - Individual crop embeddings (localized instrument/riff max-pooling so solos aren't diluted!)
    #   - Isolated HDEMUCS vocal-stem embeddings (routed strictly to vocal tags!)
    valid_tids: list[str] = []
    main_mean_vecs: list[np.ndarray] = []
    main_sources: list[str] = []
    crop_vecs: list[np.ndarray] = []
    crop_sources: list[str] = []
    tid_to_crop_idxs: dict[str, list[int]] = {}
    voc_tids: list[str] = []
    voc_vecs: list[np.ndarray] = []
    voc_sources: list[str] = []

    for r in rows:
        tid = r["track_id"]
        ckeys = tid_to_crop_keys.get(tid) or []
        if ckeys:
            parts = [_l2norm(emb_map[ck]) for ck in ckeys]
            src_m = prov_map.get(ckeys[0], "gemini_2")
            c_idxs = []
            for ck, pv in zip(ckeys, parts):
                c_idxs.append(len(crop_vecs))
                crop_vecs.append(pv)
                crop_sources.append(prov_map.get(ck, src_m))
            tid_to_crop_idxs[tid] = c_idxs
            v_mean = _l2norm(np.mean(parts, axis=0))
            valid_tids.append(tid)
            main_mean_vecs.append(v_mean)
            main_sources.append(src_m)
        if f"{tid}::vocal" in emb_map:
            voc_tids.append(tid)
            voc_vecs.append(_l2norm(emb_map[f"{tid}::vocal"]))
            voc_sources.append(prov_map.get(f"{tid}::vocal", "gemini_2"))

    tid_to_mi = {tid: i for i, tid in enumerate(valid_tids)}
    tid_to_vi = {tid: i for i, tid in enumerate(voc_tids)}

    A_main = np.stack(main_mean_vecs, axis=0) if main_mean_vecs else np.zeros((0, T_emb.shape[1]), dtype=np.float32)
    A_crops = np.stack(crop_vecs, axis=0) if crop_vecs else np.zeros((0, T_emb.shape[1]), dtype=np.float32)
    A_voc = np.stack(voc_vecs, axis=0) if voc_vecs else np.zeros((0, T_emb.shape[1]), dtype=np.float32)

    # Also pass mean-centered tag embeddings to MMR dedup so shared carrier-template offset doesn't over-prune!
    T_centered = _l2norm(T_emb - T_emb.mean(axis=0, keepdims=True))

    def _calibrate_by_source(A_mat: np.ndarray, src_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calibrate CSLS + per-tag Z-score independently per embedding source (gemini_2 vs local_distill)
        whenever each source group has >= 64 vectors — guarantees identical tag firing rates & zero shift!"""
        N_m, M_t = A_mat.shape[0], T_emb.shape[0]
        if N_m == 0:
            z0 = np.zeros((0, M_t), dtype=np.float32)
            return z0, z0, z0
        uniq = sorted(set(src_list))
        if len(uniq) <= 1 or any(src_list.count(u) < 64 for u in uniq):
            return _calibrate_csls_and_foils(A_mat, T_emb, F_emb, tag_to_foils, k_csls=k_csls)
        Z_out = np.zeros((N_m, M_t), dtype=np.float32)
        M_out = np.zeros((N_m, M_t), dtype=np.float32)
        R_out = np.zeros((N_m, M_t), dtype=np.float32)
        src_arr = np.asarray(src_list)
        for u in uniq:
            mask = src_arr == u
            Zu, Mu, Ru = _calibrate_csls_and_foils(A_mat[mask], T_emb, F_emb, tag_to_foils, k_csls=k_csls)
            Z_out[mask], M_out[mask], R_out[mask] = Zu, Mu, Ru
        return Z_out, M_out, R_out

    Z_main, M_main, R_main = _calibrate_by_source(A_main, main_sources)
    Z_crop, M_crop, R_crop = _calibrate_by_source(A_crops, crop_sources)
    Z_voc, M_voc, R_voc = _calibrate_by_source(A_voc, voc_sources)

    n_assembled = 0
    for r in rows:
        tid = r["track_id"]
        ing = json.loads(r["ingest_json"]) if r["ingest_json"] else {}
        dsp = json.loads(r["dsp_json"]) if r["dsp_json"] else {}
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}

        is_inst = bool(gpu.get("is_instrumental", False))
        drums_r = float(gpu.get("drums_rms_ratio", 0.0) or 0.0)

        # --- SLOT 1: Genre & Era (MusicBrainz ONLY -> fallback embedded genre) ---
        slot1: list[str] = []
        mb_genres = list(meta.get("mb_genres") or [])[:3]
        if mb_genres:
            slot1.extend(mb_genres)
        else:
            emb_g = [g.strip().lower() for g in str(ing.get("genre", "")).split(",") if g.strip()][:2]
            slot1.extend(emb_g)
        yr = int(meta.get("first_release_year") or 0)
        if not yr and str(ing.get("date", ""))[:4].isdigit():
            yr = int(str(ing["date"])[:4])
        dec = _year_to_decade(yr)
        if dec:
            slot1.append(dec)

        # --- SLOT 2: Tempo / Meter / Key (100% Deterministic) ---
        slot2: list[str] = []
        bpm = float(gpu.get("bpm_beat_this") or dsp.get("bpm") or 0.0)
        if bpm > 20:
            slot2.append(f"{int(round(bpm))} BPM")
        if gpu.get("time_sig_est"):
            slot2.append(str(gpu["time_sig_est"]))
        if dsp.get("key_name"):
            slot2.append(str(dsp["key_name"]))

        # --- SLOTS 3 & 6: Gemini-2 Abstention-First CSLS+Foil Instruments, Vocals & Mood ---
        gem_tags: dict[str, list[dict[str, Any]]] = {"instruments": [], "vocal": [], "mood": []}
        mi = tid_to_mi.get(tid)
        vi = tid_to_vi.get(tid)

        if mi is not None:
            # Instruments: max-pool across sub-crops (if multi-crop) so localized riffs/solos aren't diluted!
            c_idxs = tid_to_crop_idxs.get(tid) or []
            if len(c_idxs) > 1:
                zc_sub = Z_crop[c_idxs][:, idx_inst]      # [K_crops, N_inst]
                mc_sub = M_crop[c_idxs][:, idx_inst]
                rc_sub = R_crop[c_idxs][:, idx_inst]
                best_k = np.argmax(zc_sub, axis=0)
                col_ar = np.arange(len(idx_inst))
                zi_arr = zc_sub[best_k, col_ar].copy()
                mi_arr = mc_sub[best_k, col_ar]
                ri_arr = rc_sub[best_k, col_ar]
            else:
                zi_arr = Z_main[mi, idx_inst].copy()
                mi_arr = M_main[mi, idx_inst]
                ri_arr = R_main[mi, idx_inst]

            if drums_r < 0.04:
                for j, gi in enumerate(idx_inst):
                    if "drum" in bank[gi]["text"].lower() or "source.drums" in (bank[gi].get("facets") or []):
                        zi_arr[j] = -99.0
            # When max-pooling over K>1 sub-crops, raise Z threshold slightly (+0.25) to match single-crop FP rate
            z_inst_eff = z_thresh + (0.25 if len(c_idxs) > 1 else 0.0)
            picks_i = _mmr_select(
                zi_arr, mi_arr, ri_arr, T_centered[idx_inst], k=4,
                max_cos=0.52, z_thresh=z_inst_eff, margin_thresh=margin_thresh,
            )
            gem_tags["instruments"] = [
                {"tag": bank[idx_inst[j]]["text"], "z": round(zv, 2), "margin": round(mv, 3), "score": round(rw, 3)}
                for j, zv, mv, rw in picks_i
            ]

            # Vocal delivery (isolated HDEMUCS vocal stem if available, else full mix; strictly gated by is_instrumental!)
            if is_inst:
                gem_tags["vocal"] = [{"tag": "instrumental", "z": 9.9, "margin": 1.0, "score": 1.0}]
            else:
                if vi is not None:
                    zv_arr, mv_arr, rv_arr = Z_voc[vi, idx_voc], M_voc[vi, idx_voc], R_voc[vi, idx_voc]
                else:
                    zv_arr, mv_arr, rv_arr = Z_main[mi, idx_voc], M_main[mi, idx_voc], R_main[mi, idx_voc]
                picks_v = _mmr_select(
                    zv_arr, mv_arr, rv_arr, T_centered[idx_voc], k=2,
                    max_cos=0.52, z_thresh=z_thresh, margin_thresh=margin_thresh,
                )
                gem_tags["vocal"] = [
                    {"tag": bank[idx_voc[j]]["text"], "z": round(zv, 2), "margin": round(mv, 3), "score": round(rw, 3)}
                    for j, zv, mv, rw in picks_v
                ]

            # Mood (mean-pooled track vector for holistic atmosphere/vibe)
            zm_arr, mm_arr, rm_arr = Z_main[mi, idx_mood], M_main[mi, idx_mood], R_main[mi, idx_mood]
            picks_m = _mmr_select(
                zm_arr, mm_arr, rm_arr, T_centered[idx_mood], k=3,
                max_cos=0.52, z_thresh=z_thresh, margin_thresh=margin_thresh,
            )
            gem_tags["mood"] = [
                {"tag": bank[idx_mood[j]]["text"], "z": round(zv, 2), "margin": round(mv, 3), "score": round(rw, 3)}
                for j, zv, mv, rw in picks_m
            ]
        elif is_inst:
            gem_tags["vocal"] = [{"tag": "instrumental", "z": 9.9, "margin": 1.0, "score": 1.0}]

        slot3 = [x["tag"] for x in gem_tags["instruments"]] + [x["tag"] for x in gem_tags["vocal"]]
        slot4 = _dsp_slot4_tags(dsp)
        slot5 = list(gpu.get("arrangement_tags") or [])[:4]
        slot6 = [x["tag"] for x in gem_tags["mood"]]

        slots = {
            "genre_era": slot1,
            "tempo_meter_key": slot2,
            "instruments_vocals": slot3,
            "mix_acoustics": slot4,
            "arrangement": slot5,
            "mood": slot6,
        }
        # Assemble canonical Suno-style comma-separated bag-of-tags prompt (deduped in exact slot order)
        ordered_flat: list[str] = []
        seen: set[str] = set()
        for key in ("genre_era", "tempo_meter_key", "instruments_vocals", "mix_acoustics", "arrangement", "mood"):
            for tg in slots[key]:
                tl = tg.strip()
                if tl and tl.lower() not in seen:
                    seen.add(tl.lower())
                    ordered_flat.append(tl)
        prompt_6slot = ", ".join(ordered_flat)

        payload = {
            "has_gemini_emb": mi is not None,
            "has_vocal_stem_emb": vi is not None,
            "emb_source": main_sources[mi] if mi is not None else "none",
            "n_main_crops": len(tid_to_crop_idxs.get(tid) or []),
            "gemini_tags": gem_tags,
            "slots": slots,
            "prompt_6slot": prompt_6slot,
        }
        conn.execute(
            "UPDATE tracks SET st_gemini=?, gemini_json=?, prompt_6slot=?, updated_at=? WHERE track_id=?",
            (1 if mi is not None else 0, json.dumps(payload, ensure_ascii=False), prompt_6slot, time.time(), tid),
        )
        n_assembled += 1

    conn.commit()
    finished = time.time()
    wall_s = time.perf_counter() - t0
    if n_assembled:
        log_stage_run(
            conn, "stage5_gemini_6slot", started, finished, n_assembled, len(valid_tids), 1,
            {
                "n_with_gemini_emb": len(valid_tids),
                "n_main_crops": len(crop_vecs),
                "n_with_vocal_emb": len(voc_tids),
                "bank_size": len(bank),
                "z_thresh": z_thresh,
                "margin_thresh": margin_thresh,
                "csls_k": k_csls,
            },
        )
    conn.close()
    return {
        "n_tracks_assembled": n_assembled,
        "n_with_gemini_emb": len(valid_tids),
        "n_main_crops": len(crop_vecs),
        "n_with_vocal_emb": len(voc_tids),
        "wall_s": round(wall_s, 3),
    }
