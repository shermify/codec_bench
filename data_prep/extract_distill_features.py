"""Fast Single-Pass RTX 5090 Feature Extractor for Gemini-Embedding-2 Distillation.

Reads the exact `14,646` clips in `crop_manifest.json` (`10,000` x 15s main sub-crops +
`4,646` x 20s isolated vocal clips) directly off NVMe (ZERO HDD reads!), decodes each MP3
ONCE into 24 kHz mono via multi-threaded PyAV, and extracts:
  1. `MERT-v2-FullSong` (632M, 24 Conformer layers x 1024-D):
       - `mert_means.npy`: [N, 24, 1024] fp16 (all 24 Conformer layer temporal means)
       - `mert_stds.npy` : [N, 4, 1024]  fp16 (layers 5, 11, 17, 23 temporal stds)
  2. `MuQ-MuLan-large` + `MuQ-large-msd-iter` backbone (13 Conformer layers x 1024-D):
       - `mulan_emb.npy` : [N, 512]      fp16 (exact MuLan contrastive audio embedding)
       - `muq_means.npy` : [N, 13, 1024] fp16 (all 13 MuQ Conformer layer temporal means)
       - `muq_stds.npy`  : [N, 3, 1024]  fp16 (layers 4, 8, 12 temporal stds)

Outputs saved under `<out-dir>/distill_cache/` for instant (<30s) distillation experiments.
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import queue
import threading
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from transformers import AutoModel
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_outputs import BaseModelOutput

SR = 24000


def _decode_mono_24k(path: str) -> np.ndarray | None:
    try:
        with av.open(path, mode="r") as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=SR)
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
            if not chunks:
                return None
            return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    except Exception:
        return None


def _slice_fixed(wav: np.ndarray, start_s: float, end_s: float, target_samples: int, is_preencoded: bool) -> np.ndarray:
    if not is_preencoded and end_s > start_s:
        s0 = max(0, int(round(start_s * SR)))
        s1 = s0 + target_samples
        seg = wav[s0:s1]
    else:
        seg = wav[:target_samples]
    if len(seg) < target_samples:
        out = np.zeros(target_samples, dtype=np.float32)
        out[: len(seg)] = seg
        return out
    return seg[:target_samples].copy()


def _patch_muq_conformer(mulan: Any) -> None:
    enc = mulan.mulan_module.audio.model.model.conformer
    enc.config._attn_implementation = "sdpa"

    def patched_forward(self, hidden_states, attention_mask=None, output_hidden_states=False, **kwargs):
        all_hidden = () if output_hidden_states else None
        if attention_mask is not None:
            expand_mask = attention_mask.unsqueeze(-1).repeat(1, 1, hidden_states.shape[2])
            hidden_states = hidden_states.masked_fill(~expand_mask, 0.0)
        attn_mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=attention_mask
        )
        hidden_states = self.dropout(hidden_states)
        rel_pos = self.embed_positions(hidden_states) if self.embed_positions is not None else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden = all_hidden + (hidden_states,)
            hidden_states = layer(hidden_states, attention_mask=attn_mask, relative_position_embeddings=rel_pos)
        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            all_hidden = all_hidden + (hidden_states,)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden)

    enc.forward = types.MethodType(patched_forward, enc)


def _load_mert2(device: str) -> Any:
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--m-a-p--MERT-v2-FullSong/snapshots/*")))
    src = snaps[-1] if snaps else "m-a-p/MERT-v2-FullSong"
    return AutoModel.from_pretrained(src, trust_remote_code=True, attn_implementation="sdpa").to(device).eval()


def _decode_one_file_proc(args: tuple[str, list[tuple[int, float, float, bool]], int]) -> list[tuple[int, np.ndarray]]:
    fpath, specs, target_samples = args
    wav = _decode_mono_24k(fpath)
    if wav is None or len(wav) < SR:
        return []
    out_pairs = []
    for gi, st_s, en_s, is_pre in specs:
        out_pairs.append((gi, _slice_fixed(wav, st_s, en_s, target_samples, is_pre)))
    return out_pairs


def extract_all(out_dir: Path, batch_main: int = 32, batch_voc: int = 24, decode_workers: int = 12) -> None:
    t_all = time.perf_counter()
    manifest_path = out_dir / "crop_manifest.json"
    emb_npz_path = out_dir / "gemini_embeddings_1536.npz"
    cache_dir = out_dir / "distill_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    gem_npz = np.load(emb_npz_path)
    valid_keys = sorted(k for k in manifest.keys() if k in gem_npz.files)
    N = len(valid_keys)
    key_to_idx = {k: i for i, k in enumerate(valid_keys)}
    print(f"Extracting MERT-v2-FullSong + MuQ-MuLan/Conformer for {N} clips (decode_workers={decode_workers})...", flush=True)

    # Group clips by source file path so each 45s main MP3 is decoded ONLY ONCE for both crop0 and crop1!
    main_groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    voc_groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for k in valid_keys:
        meta = manifest[k]
        if k.endswith("::vocal"):
            voc_groups.setdefault(meta["path"], []).append((k, meta))
        else:
            main_groups.setdefault(meta["path"], []).append((k, meta))

    # Allocate output arrays in RAM (total ~1.35 GB fp16 — fits trivially in 91 GB RAM!)
    mert_means = np.zeros((N, 24, 1024), dtype=np.float16)
    mert_stds = np.zeros((N, 4, 1024), dtype=np.float16)
    mulan_emb = np.zeros((N, 512), dtype=np.float16)
    muq_means = np.zeros((N, 13, 1024), dtype=np.float16)
    muq_stds = np.zeros((N, 3, 1024), dtype=np.float16)
    valid_mask = np.zeros(N, dtype=np.bool_)

    device = "cuda"
    from muq import MuQMuLan
    print("  Loading MERT-v2-FullSong (632M) + MuQ-MuLan-large on RTX 5090...", flush=True)
    mert = _load_mert2(device)
    mulan = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").to(device).eval()
    _patch_muq_conformer(mulan)
    muq_audio_mod = mulan.mulan_module.audio

    mert_std_layers = (5, 11, 17, 23)
    muq_std_layers = (4, 8, 12)

    def _run_group(group_name: str, file_groups: dict[str, list[tuple[str, dict[str, Any]]]], target_sec: float, batch_size: int) -> None:
        target_samples = int(round(target_sec * SR))
        proc_jobs = [
            (fpath, [(key_to_idx[k], float(m["start_s"]), float(m["end_s"]), bool(m["is_preencoded"])) for k, m in specs], target_samples)
            for fpath, specs in file_groups.items()
        ]
        n_expected = sum(len(v) for v in file_groups.values())
        print(f"\n  [{group_name}] {len(proc_jobs)} files -> {n_expected} clips @ {target_sec:.0f}s (batch={batch_size}, GIL-free ProcessPool={decode_workers})...", flush=True)
        t0 = time.perf_counter()

        # GIL-free ProcessPoolExecutor(forkserver) -> bounded batch queue so RTX 5090 stays saturated!
        q: queue.Queue[Any] = queue.Queue(maxsize=8)
        _STOP = object()
        ex = ProcessPoolExecutor(max_workers=decode_workers, mp_context=mp.get_context("forkserver"))

        def _producer() -> None:
            buf_idxs: list[int] = []
            buf_wavs: list[np.ndarray] = []
            try:
                for res in ex.map(_decode_one_file_proc, proc_jobs, chunksize=8):
                    for gi, seg in res:
                        buf_idxs.append(gi)
                        buf_wavs.append(seg)
                        if len(buf_idxs) >= batch_size:
                            q.put((buf_idxs, np.stack(buf_wavs, axis=0)))
                            buf_idxs, buf_wavs = [], []
                if buf_idxs:
                    q.put((buf_idxs, np.stack(buf_wavs, axis=0)))
            finally:
                ex.shutdown(wait=True)
                q.put(_STOP)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()

        done = 0
        while True:
            item = q.get()
            if item is _STOP:
                break
            idxs, wav_np = item
            x = torch.from_numpy(wav_np).to(device, non_blocking=True)  # [B, T]

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. MERT-v2-FullSong (24 Conformer layers)
                m_out = mert(x, output_hidden_states=True)
                m_means_b = torch.stack([h.float().mean(dim=1) for h in m_out.hidden_states], dim=1)  # [B, 24, 1024]
                m_stds_b = torch.stack([m_out.hidden_states[li].float().std(dim=1) for li in mert_std_layers], dim=1)  # [B, 4, 1024]
                del m_out

                # 2. Single-pass MuQ-large-msd-iter Conformer -> BOTH 13-layer states AND 512-D MuLan latent!
                muq_hs = muq_audio_mod._forward_pretrained_model(x)  # 13 tensors [B, T, 1024]
                q_means_b = torch.stack([h.float().mean(dim=1) for h in muq_hs], dim=1)  # [B, 13, 1024]
                q_stds_b = torch.stack([muq_hs[li].float().std(dim=1) for li in muq_std_layers], dim=1)  # [B, 3, 1024]

                # Compute exact MuLan 512-D projection directly from muq_hs (zero redundant Conformer forward!)
                lh = muq_hs[muq_audio_mod.use_layer_idx]
                ml_proj = muq_audio_mod.proj(lh)
                ml_tr, _ = muq_audio_mod.transformer(ml_proj, return_all_layers=True)
                ml_lat = mulan.mulan_module.audio_to_latents(ml_tr.mean(dim=-2))
                ml_emb_b = mulan.mulan_module._norm_latents(ml_lat).float()
                del muq_hs, lh, ml_proj, ml_tr, ml_lat

            idx_arr = np.asarray(idxs, dtype=np.int64)
            mert_means[idx_arr] = m_means_b.cpu().numpy().astype(np.float16)
            mert_stds[idx_arr] = m_stds_b.cpu().numpy().astype(np.float16)
            muq_means[idx_arr] = q_means_b.cpu().numpy().astype(np.float16)
            muq_stds[idx_arr] = q_stds_b.cpu().numpy().astype(np.float16)
            mulan_emb[idx_arr] = ml_emb_b.cpu().numpy().astype(np.float16)
            valid_mask[idx_arr] = True

            done += len(idxs)
            if done % 1000 < batch_size or done == n_expected:
                dt = time.perf_counter() - t0
                print(f"    [{group_name}] {done:5d}/{n_expected} ({done/max(dt,1e-3):.1f} clips/s, {dt:.1f}s)", flush=True)

        th.join()

    _run_group("MAIN_15S", main_groups, 15.0, batch_main)
    _run_group("VOCAL_20S", voc_groups, 20.0, batch_voc)

    # Save aligned teacher targets in exact same row order [N, 1536] fp16!
    gemini_targets = np.stack([gem_npz[k].astype(np.float16) for k in valid_keys], axis=0)

    print(f"\nSaving feature cache ({int(valid_mask.sum())}/{N} valid) -> {cache_dir}...", flush=True)
    (cache_dir / "keys.json").write_text(json.dumps(valid_keys))
    np.save(cache_dir / "valid_mask.npy", valid_mask)
    np.save(cache_dir / "gemini_targets.npy", gemini_targets)
    np.save(cache_dir / "mert_means.npy", mert_means)
    np.save(cache_dir / "mert_stds.npy", mert_stds)
    np.save(cache_dir / "muq_means.npy", muq_means)
    np.save(cache_dir / "muq_stds.npy", muq_stds)
    np.save(cache_dir / "mulan_emb.npy", mulan_emb)
    print(f"DONE in {time.perf_counter() - t_all:.1f}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-main", type=int, default=32)
    ap.add_argument("--batch-voc", type=int, default=24)
    ap.add_argument("--decode-workers", type=int, default=12)
    args = ap.parse_args()
    extract_all(args.out_dir, batch_main=args.batch_main, batch_voc=args.batch_voc, decode_workers=args.decode_workers)


if __name__ == "__main__":
    main()
