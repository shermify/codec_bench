"""Phase 2 — Step 2: Fit full-corpus CoDiCodec PCA-256 and 5 Hz MERT-v2 K-Means (K=4096) discrete tokenizer.

Strictly fits PCA and K-means on the train split only (zero val/eval leakage).
Produces:
  - codi_pca_full.npz          (exact reversible Split on ~150k train chunks)
  - c256_train.npy / val.npy   (whitened coarse targets [N_chunks, 256] float16)
  - kmeans_4096.npz            (L2-normalized MERT-v2 centroids [4096, 1024] float32)
  - sem_train.npy / val.npy    (discrete 5 Hz token IDs [N_sem] int16 -> 60 bps)
  - Updates eval_clips.pt with c_256 and sem_ids for the 6 held-out 30.72 s anchors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal")))
import codicodec_split as cs  # noqa: E402

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality")
CACHE_DIR = RUN_DIR / "cache"
PREP_DIR = RUN_DIR / "prep"

K_COARSE = 256
K_SEM = 4096


@torch.no_grad()
def fit_spherical_kmeans_gpu(
    x_np: np.ndarray,
    k: int = K_SEM,
    n_iters: int = 40,
    batch_size: int = 32768,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Fast GPU spherical (cosine) k-means with dead-cluster reseeding on [N, D] float16/float32."""
    torch.manual_seed(seed)
    n, d = x_np.shape
    # Keep normalized float16 features on GPU (~1.1 GB on RTX 5090 -> blazing fast!)
    x = torch.from_numpy(x_np).to(device=device, dtype=torch.float16)
    # Normalize in chunks to avoid peak fp32 spike
    for i in range(0, n, batch_size):
        xi = x[i : i + batch_size].float()
        x[i : i + batch_size] = F.normalize(xi, dim=-1).to(torch.float16)

    # Initialize centroids from random subset of data points
    init_idx = torch.randperm(n, device=device)[:k]
    centroids = x[init_idx].float().clone()  # [K, D]
    centroids = F.normalize(centroids, dim=-1)

    for it in range(1, n_iters + 1):
        c_t = centroids.to(torch.float16).T  # [D, K]
        sums = torch.zeros((k, d), device=device, dtype=torch.float32)
        counts = torch.zeros(k, device=device, dtype=torch.long)
        sim_total = 0.0

        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size]  # [B, D] f16
            sims = xb @ c_t             # [B, K] f16
            best_sim, ids = sims.max(dim=-1)
            sim_total += float(best_sim.float().sum().item())
            counts.scatter_add_(0, ids, torch.ones_like(ids))
            sums.index_add_(0, ids, xb.float())

        dead = counts == 0
        alive = ~dead
        centroids[alive] = F.normalize(sums[alive], dim=-1)
        if dead.any():
            # Reseed any empty clusters from random training points
            n_dead = int(dead.sum().item())
            reseed_idx = torch.randint(0, n, (n_dead,), device=device)
            centroids[dead] = x[reseed_idx].float()

        if it in (1, 10, 20, 30, n_iters):
            mean_sim = sim_total / n
            print(f"  [K-Means K={k}] iter {it:2d}/{n_iters} | mean_cos={mean_sim:.4f} | active={int(alive.sum())}/{k}")

    return centroids.cpu().numpy().astype(np.float32), float(sim_total / n)


@torch.no_grad()
def assign_tokens_gpu(x_np: np.ndarray, centroids_np: np.ndarray, batch_size: int = 32768, device: str = "cuda") -> tuple[np.ndarray, float]:
    c_t = torch.from_numpy(centroids_np).to(device=device, dtype=torch.float16).T  # [D, K]
    n = len(x_np)
    out_ids = np.empty(n, dtype=np.int16)
    sim_sum = 0.0
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(x_np[i : i + batch_size]).to(device=device, dtype=torch.float32)
        xb = F.normalize(xb, dim=-1).to(torch.float16)
        sims = xb @ c_t
        best_sim, ids = sims.max(dim=-1)
        sim_sum += float(best_sim.float().sum().item())
        out_ids[i : i + batch_size] = ids.cpu().numpy().astype(np.int16)
    return out_ids, float(sim_sum / n)


def main() -> None:
    t0 = time.time()
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading cached full-corpus CoDiCodec & MERT-v2 arrays...")
    codi_tr = np.load(CACHE_DIR / "codi_train.npy")  # [N_c_tr, 512] f16
    codi_va = np.load(CACHE_DIR / "codi_val.npy")
    mert_tr = np.load(CACHE_DIR / "mert_train.npy")  # [N_m_tr, 1024] f16
    mert_va = np.load(CACHE_DIR / "mert_val.npy")
    print(f"Loaded: codi_tr={codi_tr.shape}, codi_va={codi_va.shape}, mert_tr={mert_tr.shape}, mert_va={mert_va.shape}")

    # 1. Fit full-corpus exact reversible CoDiCodec PCA
    print("\nFitting full-corpus CoDiCodec PCA...")
    def _chunk_shards(arr: np.ndarray, step: int = 20000):
        for i in range(0, len(arr), step):
            yield arr[i : i + step].astype(np.float32).reshape(-1, 8, 64)

    basis = cs.fit(_chunk_shards(codi_tr), floor=1e-6)
    basis.save(PREP_DIR / "codi_pca_full.npz")

    # Project train/val to whitened c_256
    def _project_c256(arr: np.ndarray, step: int = 20000) -> np.ndarray:
        out = np.empty((len(arr), K_COARSE), dtype=np.float16)
        for i in range(0, len(arr), step):
            c, _ = basis.split(arr[i : i + step].astype(np.float32).reshape(-1, 8, 64), k=K_COARSE)
            out[i : i + step] = c.astype(np.float16)
        return out

    c_tr = _project_c256(codi_tr)
    c_va = _project_c256(codi_va)
    np.save(PREP_DIR / "c256_train.npy", c_tr)
    np.save(PREP_DIR / "c256_val.npy", c_va)

    tr_std = float(np.std(c_tr.astype(np.float32)))
    va_std = float(np.std(c_va.astype(np.float32)))
    print(f"CoDiCodec PCA-{K_COARSE}: train_std={tr_std:.4f}, val_std={va_std:.4f}")

    # 2. Fit spherical K-Means (K=4096) on 5 Hz MERT-v2 train embeddings
    print(f"\nFitting GPU spherical K-Means (K={K_SEM}) on {len(mert_tr)} 5 Hz MERT-v2 frames...")
    centroids, tr_cos = fit_spherical_kmeans_gpu(mert_tr, k=K_SEM, n_iters=40, device=device)
    np.savez(PREP_DIR / "kmeans_4096.npz", centroids=centroids)

    sem_tr, tr_cos_check = assign_tokens_gpu(mert_tr, centroids, device=device)
    sem_va, va_cos = assign_tokens_gpu(mert_va, centroids, device=device)
    np.save(PREP_DIR / "sem_train.npy", sem_tr)
    np.save(PREP_DIR / "sem_val.npy", sem_va)

    # Entropy & utilization diagnostics
    vals_tr, cnts_tr = np.unique(sem_tr, return_counts=True)
    p_tr = cnts_tr / cnts_tr.sum()
    ent_tr = float(-np.sum(p_tr * np.log2(p_tr + 1e-15)))
    vals_va, cnts_va = np.unique(sem_va, return_counts=True)
    p_va = cnts_va / cnts_va.sum()
    ent_va = float(-np.sum(p_va * np.log2(p_va + 1e-15)))
    max_bits = math.log2(K_SEM)
    print(
        f"5 Hz Semantic Tokenizer (K={K_SEM}):\n"
        f"  Train: active={len(vals_tr)}/{K_SEM} ({100*len(vals_tr)/K_SEM:.1f}%), cos={tr_cos_check:.4f}, "
        f"entropy={ent_tr:.2f}/{max_bits:.1f} bits ({ent_tr*5:.1f} bps)\n"
        f"  Val:   active={len(vals_va)}/{K_SEM} ({100*len(vals_va)/K_SEM:.1f}%), cos={va_cos:.4f}, "
        f"entropy={ent_va:.2f}/{max_bits:.1f} bits ({ent_va*5:.1f} bps)"
    )

    # 3. Update eval_clips.pt with exact PCA-256 and discrete 5 Hz token IDs
    eval_clips = torch.load(CACHE_DIR / "eval_clips.pt", map_location="cpu", weights_only=False)
    for name, item in eval_clips.items():
        c_ev, f_ev = basis.split(item["codi_512"].reshape(-1, 8, 64), k=K_COARSE)
        sem_ev, cos_ev = assign_tokens_gpu(item["mert_5hz"], centroids, device=device)
        item["c_256"] = c_ev.astype(np.float32)
        item["f_256"] = f_ev.astype(np.float32)
        item["sem_ids"] = sem_ev.astype(np.int64)
        print(f"  eval {name:25s}: c_256={item['c_256'].shape} (std={item['c_256'].std():.3f}), sem_ids={sem_ev.shape} (cos={cos_ev:.4f})")
    torch.save(eval_clips, PREP_DIR / "eval_clips_prepped.pt")

    summary = {
        "k_coarse": K_COARSE,
        "k_sem": K_SEM,
        "c256_train_std": tr_std,
        "c256_val_std": va_std,
        "sem_train_active": int(len(vals_tr)),
        "sem_val_active": int(len(vals_va)),
        "sem_train_cos": tr_cos_check,
        "sem_val_cos": va_cos,
        "sem_train_bits": round(ent_tr, 3),
        "sem_val_bits": round(ent_va, 3),
        "sem_train_bps": round(ent_tr * 5.0, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (PREP_DIR / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s! Saved prepared targets to {PREP_DIR}")


if __name__ == "__main__":
    main()
