"""Local Zero-Cost `MERT-v2-FullSong` (LoRA or Frozen) Distilled Embedding Inference.

Generates `1536-D` Gemini-aligned `fp16` embeddings for all tracks in `catalog.sqlite` that do NOT
already have real `gemini-embedding-2` teacher vectors, streaming directly off NVMe `gemini_clips/`
and `vocal_clips/` (ZERO HDD reads, ~180-200 clips/sec on RTX 5090 = ~2.5 min for 10.3k tracks!).

Preserves 100% of existing real `gemini-embedding-2` teacher vectors and writes `emb_provenance.json`
mapping every key -> `"gemini_2"` vs `"mert_v2_lora"` / `"mert_v2_frozen"`, enabling identical
per-source CSLS+foil Z-calibration across all 15,342 tracks!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.distill_gemini import GeminiStudent
from data_prep.extract_distill_features import SR, _decode_one_file_proc
from data_prep.pipeline_db import export_manifest_parquet, open_db
from data_prep.stage5_gemini_tags import score_and_assemble_6slot
from data_prep.train_mert_lora import MERT2LoRATail, load_mert2_base


def _load_lora_tail(mert: Any, ckpt_path: Path, device: str) -> tuple[MERT2LoRATail, torch.Tensor, float, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    split_l = int(ck["split_layer"])
    r = int(ck["lora_r"])
    tail = MERT2LoRATail(
        mert.layers[split_l:], mert.embed_positions, r=r, lora_alpha=2.0 * r, lora_dropout=0.0, n_low_layers=split_l
    ).to(device).eval()
    sd = tail.state_dict()
    sd.update({k: v.to(device) for k, v in ck["trainable_state"].items()})
    tail.load_state_dict(sd)
    mu_t = torch.from_numpy(np.asarray(ck["mu_tr"], dtype=np.float32)).to(device)
    alpha = float(ck["alpha"])
    return tail, mu_t, alpha, split_l


def _load_frozen_head(ckpt_path: Path, device: str) -> tuple[GeminiStudent, torch.Tensor, float]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kw = dict(ck["model_kwargs"])
    model = GeminiStudent(**kw).to(device).eval()
    model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    mu_t = torch.from_numpy(np.asarray(ck["mu_tr"], dtype=np.float32)).to(device)
    alpha = float(ck["alpha"])
    return model, mu_t, alpha


def run_local_distill_inference(
    out_dir: Path,
    *,
    models_dir: Path | None = None,
    backend: str = "auto",
    subcrop_sec: float = 15.0,
    n_subcrops: int = 2,
    batch_main: int = 48,
    batch_voc: int = 32,
    decode_workers: int = 12,
    z_thresh: float = 1.85,
    margin_thresh: float = 0.06,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    db_path = out_dir / "catalog.sqlite"
    emb_npz_path = out_dir / "gemini_embeddings_1536.npz"
    prov_path = out_dir / "emb_provenance.json"
    models_dir = models_dir or (out_dir / "distill_models")

    # Decide backend (auto = pick whichever achieved higher unseen-artist test_cent_cos!)
    lora_m_p = models_dir / "mert_lora_main.pt"
    lora_v_p = models_dir / "mert_lora_vocal.pt"
    froz_m_p = models_dir / "student_main_mert.pt"
    froz_v_p = models_dir / "student_vocal_mert.pt"

    if backend == "auto":
        lora_sc = -1.0
        froz_sc = -1.0
        if lora_m_p.exists() and lora_v_p.exists():
            lora_sc = float(torch.load(lora_m_p, map_location="cpu", weights_only=False).get("test_cent_cos", -1.0))
        if froz_m_p.exists() and froz_v_p.exists():
            froz_sc = float(torch.load(froz_m_p, map_location="cpu", weights_only=False).get("test_cent_cos", -1.0))
        backend = "lora" if lora_sc >= froz_sc else "frozen"
        print(f"Auto-selected backend: {backend} (lora CntCos={lora_sc:.4f} vs frozen CntCos={froz_sc:.4f})", flush=True)

    prov_label = "mert_v2_lora" if backend == "lora" else "mert_v2_frozen"

    # Load existing embeddings & provenance (NEVER overwrite real gemini_2 teacher vectors!)
    emb_map: dict[str, np.ndarray] = {}
    if emb_npz_path.exists():
        z = np.load(emb_npz_path)
        emb_map = {k: z[k] for k in z.files}

    if prov_path.exists():
        prov_map: dict[str, str] = json.loads(prov_path.read_text())
    else:
        # All pre-existing keys before first local distill run came from real Gemini-2 Batch API
        prov_map = {k: "gemini_2" for k in emb_map}

    # Build pending jobs for all GPU-completed non-reject tracks missing embeddings
    conn = open_db(db_path)
    rows = conn.execute(
        """SELECT track_id, path, duration_s, gpu_json FROM tracks
           WHERE is_duplicate=0 AND st_gpu=1 AND tier != 'REJECT'
           ORDER BY track_id"""
    ).fetchall()
    conn.close()

    main_groups: dict[str, list[tuple[str, float, float, bool]]] = {}
    voc_groups: dict[str, list[tuple[str, float, float, bool]]] = {}
    n_main_pending = 0
    n_voc_pending = 0

    for r in rows:
        tid = r["track_id"]
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        dur = float(r["duration_s"] or 180.0)
        is_inst = bool(gpu.get("is_instrumental", False))
        mw = gpu.get("main_window_s") or [max(0.0, dur * 0.3), min(dur, dur * 0.3 + 45.0)]
        mw_len = max(5.0, float(mw[1]) - float(mw[0]))
        cached_main = gpu.get("gemini_main_clip_path") or ""
        has_cached_main = bool(cached_main and Path(cached_main).exists())
        src_main = cached_main if has_cached_main else r["path"]

        # Skip track main if it already has real gemini_2 main/crop keys
        has_any_main = (f"{tid}::main" in emb_map) or (f"{tid}::crop0" in emb_map)
        if not has_any_main:
            if subcrop_sec > 0.0 and n_subcrops >= 2 and mw_len >= subcrop_sec * 1.4:
                max_off = max(0.0, mw_len - subcrop_sec)
                offsets = [round(max_off * i / max(1, n_subcrops - 1), 2) for i in range(n_subcrops)]
                for ci, off in enumerate(offsets):
                    k = f"{tid}::crop{ci}"
                    st = off if has_cached_main else (float(mw[0]) + off)
                    main_groups.setdefault(src_main, []).append((k, st, st + subcrop_sec, False))
                    n_main_pending += 1
            else:
                k = f"{tid}::crop0"
                st = 0.0 if has_cached_main else float(mw[0])
                main_groups.setdefault(src_main, []).append((k, st, st + min(subcrop_sec or 15.0, mw_len), False))
                n_main_pending += 1

        if not is_inst and f"{tid}::vocal" not in emb_map:
            vpath = gpu.get("vocal_clip_path") or ""
            if vpath and Path(vpath).exists():
                voc_groups.setdefault(vpath, []).append((f"{tid}::vocal", 0.0, 0.0, True))
                n_voc_pending += 1

    print(f"Pending local {prov_label} inference: {n_main_pending} main 15s crops ({len(main_groups)} files) + {n_voc_pending} vocal 20s clips", flush=True)

    device = "cuda"
    if n_main_pending > 0 or n_voc_pending > 0:
        mert = load_mert2_base(device)
        mert_std_layers = (5, 11, 17, 23)

        def _stream_infer(
            group_name: str,
            groups: dict[str, list[tuple[str, float, float, bool]]],
            target_sec: float,
            batch_size: int,
            ckpt_path: Path,
        ) -> int:
            if not groups:
                return 0
            target_samples = int(round(target_sec * SR))
            key_list: list[str] = []
            proc_jobs = []
            for fp, specs in groups.items():
                mapped = []
                for k, st_s, en_s, is_pre in specs:
                    gi = len(key_list)
                    key_list.append(k)
                    mapped.append((gi, st_s, en_s, is_pre))
                proc_jobs.append((fp, mapped, target_samples))

            if backend == "lora":
                tail, mu_t, alpha, split_l = _load_lora_tail(mert, ckpt_path, device)
            else:
                f_head, mu_t, alpha = _load_frozen_head(ckpt_path, device)
                split_l = 24

            q: queue.Queue[Any] = queue.Queue(maxsize=8)
            _STOP = object()
            ex = ProcessPoolExecutor(max_workers=decode_workers, mp_context=mp.get_context("forkserver"))

            def _prod() -> None:
                bi, bw = [], []
                try:
                    for res in ex.map(_decode_one_file_proc, proc_jobs, chunksize=8):
                        for gi, seg in res:
                            bi.append(gi)
                            bw.append(seg)
                            if len(bi) >= batch_size:
                                q.put((bi, np.stack(bw, axis=0)))
                                bi, bw = [], []
                    if bi:
                        q.put((bi, np.stack(bw, axis=0)))
                finally:
                    ex.shutdown(wait=True)
                    q.put(_STOP)

            t0 = time.perf_counter()
            th = threading.Thread(target=_prod, daemon=True)
            th.start()
            done = 0
            while True:
                item = q.get()
                if item is _STOP:
                    break
                idxs, wav_np = item
                x = torch.from_numpy(wav_np).to(device, non_blocking=True)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if backend == "lora":
                        mel = mert.feature_extractor(x)
                        in_dt = mert.subsampling_module[0].convnext_layers[0].depthwise_block[1].weight.dtype
                        h = mert.subsampling_module(mel.to(dtype=in_dt))
                        pos = mert.embed_positions(h)
                        low_m = []
                        for li in range(split_l):
                            h = mert.layers[li](h, pos)
                            low_m.append(h.float().mean(dim=1))
                        low_st = torch.stack(low_m, dim=1)
                        out = tail(h, low_st, time_mask_p=0.0)
                    else:
                        m_out = mert(x, output_hidden_states=True)
                        mm = torch.stack([h.float().mean(dim=1) for h in m_out.hidden_states], dim=1)
                        ms = torch.stack([m_out.hidden_states[li].float().std(dim=1) for li in mert_std_layers], dim=1)
                        out = f_head({"mert_m": mm, "mert_s": ms})
                    pc = F.normalize(out.float(), dim=-1)
                    pr = F.normalize(mu_t + alpha * pc, dim=-1).cpu().numpy().astype(np.float16)

                for j, gi in enumerate(idxs):
                    k = key_list[gi]
                    emb_map[k] = pr[j]
                    prov_map[k] = prov_label
                done += len(idxs)
                if done % 2000 < batch_size or done == len(key_list):
                    dt = time.perf_counter() - t0
                    print(f"    [{group_name}] {done:5d}/{len(key_list)} ({done/max(dt,1e-3):.1f} clips/s, {dt:.1f}s)", flush=True)

            th.join()
            if backend == "lora":
                del tail
            else:
                del f_head
            torch.cuda.empty_cache()
            return done

        n_m_done = _stream_infer("MAIN_15S", main_groups, subcrop_sec, batch_main, lora_m_p if backend == "lora" else froz_m_p)
        n_v_done = _stream_infer("VOCAL_20S", voc_groups, 20.0, batch_voc, lora_v_p if backend == "lora" else froz_v_p)
        del mert
        torch.cuda.empty_cache()

        print(f"Saving {len(emb_map)} total vectors -> {emb_npz_path} + provenance -> {prov_path}...", flush=True)
        np.savez_compressed(emb_npz_path, **emb_map)
        prov_path.write_text(json.dumps(prov_map))
    else:
        n_m_done, n_v_done = 0, 0
        if not prov_path.exists():
            prov_path.write_text(json.dumps(prov_map))

    # Re-score ALL tracks with per-source CSLS+foil calibration & re-export Parquet!
    print("\nRunning per-source calibrated CSLS+foil scoring across ALL tracks...", flush=True)
    res_s5 = score_and_assemble_6slot(
        db_path, emb_npz_path, z_thresh=z_thresh, margin_thresh=margin_thresh
    )
    conn = open_db(db_path)
    n_exp = export_manifest_parquet(conn, out_dir / "dataset_manifest.parquet")
    conn.close()
    res = {
        "backend": prov_label,
        "n_main_inferred": n_m_done,
        "n_vocal_inferred": n_v_done,
        "total_vectors": len(emb_map),
        "stage5": res_s5,
        "manifest_rows": n_exp,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--backend", choices=["auto", "lora", "frozen"], default="auto")
    ap.add_argument("--z-thresh", type=float, default=1.85)
    ap.add_argument("--margin-thresh", type=float, default=0.06)
    args = ap.parse_args()
    run_local_distill_inference(
        args.out_dir, models_dir=args.models_dir, backend=args.backend,
        z_thresh=args.z_thresh, margin_thresh=args.margin_thresh,
    )


if __name__ == "__main__":
    main()
