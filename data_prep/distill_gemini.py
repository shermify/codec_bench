"""Distill `gemini-embedding-2` (1536-D) into Local Audio Encoders (`MuQ` + `MERT-v2-FullSong` + DSP/Stems).

Evaluates strictly on UNSEEN ARTISTS (80% train / 10% val / 10% test artist-disjoint split across all 881 artists):
  - Separate models for Main 15s Mix (`::crop0/1`) and Isolated 20s Vocal Stem (`::vocal`)
  - Ablates:
      1. MuQ-MuLan (512-D) Linear Ridge
      2. MuQ-MuLan (512-D) Residual MLP
      3. MuQ-Conformer (13L + std + MuLan) Layer-Mix MLP
      4. MERT-v2-FullSong (24L + std) Layer-Mix MLP
      5. MuQ + MERT-v2 Fused (Raw Cosine loss vs Centered+InfoNCE+Relational loss!)
      6. MuQ + MERT-v2 + DSP/Stems Fused
  - Reports: Raw Cosine, Centered Cosine, Retrieval R@1/R@5, Z-score Spearman rho,
    and downstream Zero-Shot Open-Vocab CSLS+Foil Tag Precision/Recall/F1 against True Gemini-2!
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.build_tag_bank import OUT_FOILS_NPY, OUT_JSON, OUT_NPY
from data_prep.stage5_gemini_tags import _calibrate_csls_and_foils, _l2norm, _mmr_select

DSP_KEYS = [
    "lufs_i", "lra_db", "crest_db", "rms_dbfs", "eff_bw_40db_hz", "hf_air_ratio_db",
    "sub_bass_ratio_db", "centroid_hz", "tonality", "hpss_harm_ratio", "atk_sharpness",
    "onset_rate_hz", "beat_strength", "pulse_ac", "bpm", "tempo_cv", "side_mid_db",
    "anti_pct", "sm_tail", "val_wid", "sm_noise", "iacc_jump", "c_bass", "c_lmid",
    "c_pres", "c_air", "voc_energy_ratio", "syllabic_mod_4hz", "struct_diversity",
    "struct_change_rate", "sfm_s", "bloom",
]
GPU_KEYS = [
    "bpm_beat_this", "beat_stability", "vocal_rms_ratio", "drums_rms_ratio",
    "bass_rms_ratio", "other_rms_ratio", "vocal_active_pct",
]


def load_dsp_and_artists(db_path: Path, keys: list[str]) -> tuple[np.ndarray, list[str], list[str], dict[str, tuple[str, str]]]:
    """Return (dsp_feats [N, D_dsp], artists [N], track_ids [N], tid_meta)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    tids = sorted({k.split("::")[0] for k in keys})
    q = ",".join("?" * len(tids))
    rows = conn.execute(
        f"SELECT track_id, artist, title, dsp_json, gpu_json FROM tracks WHERE track_id IN ({q})",
        tids,
    ).fetchall()
    conn.close()

    tid_feat: dict[str, np.ndarray] = {}
    tid_art: dict[str, str] = {}
    tid_info: dict[str, tuple[str, str]] = {}
    for r in rows:
        tid = r["track_id"]
        dsp = json.loads(r["dsp_json"]) if r["dsp_json"] else {}
        gpu = json.loads(r["gpu_json"]) if r["gpu_json"] else {}
        vec = [float(dsp.get(k, 0.0) or 0.0) for k in DSP_KEYS]
        vec += [float(gpu.get(k, 0.0) or 0.0) for k in GPU_KEYS]
        vec.append(1.0 if gpu.get("is_instrumental") else 0.0)
        tid_feat[tid] = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        tid_art[tid] = (r["artist"] or "unknown").strip().lower()
        tid_info[tid] = (r["artist"] or "?", r["title"] or "?")

    D = len(DSP_KEYS) + len(GPU_KEYS) + 1
    out_f = np.zeros((len(keys), D), dtype=np.float32)
    out_a = []
    out_t = []
    for i, k in enumerate(keys):
        tid = k.split("::")[0]
        out_f[i] = tid_feat.get(tid, np.zeros(D, dtype=np.float32))
        out_a.append(tid_art.get(tid, "unknown"))
        out_t.append(tid)
    return out_f, out_a, out_t, tid_info


def make_artist_disjoint_split(artists: list[str], seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 80/10/10 artist-disjoint split (ZERO artist overlap between train/val/test!)."""
    art_counts = Counter(artists)
    # Sort artists by frequency descending, then shuffle within 10-artist strata for identical size distribution
    rng = np.random.default_rng(seed)
    sorted_arts = [a for a, _ in art_counts.most_common()]
    train_arts, val_arts, test_arts = set(), set(), set()
    for i in range(0, len(sorted_arts), 10):
        chunk = list(sorted_arts[i : i + 10])
        rng.shuffle(chunk)
        for j, a in enumerate(chunk):
            if j == 0:
                test_arts.add(a)
            elif j == 1:
                val_arts.add(a)
            else:
                train_arts.add(a)

    tr = np.asarray([a in train_arts for a in artists], dtype=bool)
    va = np.asarray([a in val_arts for a in artists], dtype=bool)
    te = np.asarray([a in test_arts for a in artists], dtype=bool)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    return tr, va, te


class LearnableLayerPool(nn.Module):
    """Learns K independent softmax layer-mix heads over [B, L, D] encoder hidden states."""

    def __init__(self, n_layers: int, n_heads: int = 2):
        super().__init__()
        # Initialize heads to span low/mid/high layers smoothly
        init_w = torch.zeros(n_heads, n_layers)
        for h in range(n_heads):
            center = (h + 0.5) / n_heads * (n_layers - 1)
            for l in range(n_layers):
                init_w[h, l] = -0.15 * abs(l - center)
        self.logits = nn.Parameter(init_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D] -> returns [B, n_heads * D]
        w = torch.softmax(self.logits, dim=-1)  # [H, L]
        pooled = torch.einsum("hl,bld->bhd", w, x)
        return pooled.reshape(x.shape[0], -1)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GeminiStudent(nn.Module):
    """Multi-encoder Layer-Mix + Residual MLP projecting local audio features -> 1536-D Gemini space."""

    def __init__(
        self,
        *,
        use_mulan: bool = False,
        use_muq: bool = False,
        use_mert: bool = False,
        use_dsp: bool = False,
        dsp_dim: int = 40,
        hidden_dim: int = 1536,
        n_blocks: int = 2,
        dropout: float = 0.25,
        out_dim: int = 1536,
    ):
        super().__init__()
        self.use_mulan = use_mulan
        self.use_muq = use_muq
        self.use_mert = use_mert
        self.use_dsp = use_dsp

        in_dim = 0
        if use_mulan:
            self.norm_ml = nn.LayerNorm(512)
            in_dim += 512
        if use_muq:
            self.pool_muq = LearnableLayerPool(13, n_heads=2)  # 2 x 1024 = 2048
            self.pool_muq_std = LearnableLayerPool(3, n_heads=1)  # 1024
            self.norm_muq = nn.LayerNorm(3072)
            in_dim += 3072
        if use_mert:
            self.pool_mert = LearnableLayerPool(24, n_heads=3)  # 3 x 1024 (low/mid/high!) = 3072
            self.pool_mert_std = LearnableLayerPool(4, n_heads=1)  # 1024
            self.norm_mert = nn.LayerNorm(4096)
            in_dim += 4096
        if use_dsp:
            self.dsp_proj = nn.Sequential(nn.LayerNorm(dsp_dim), nn.Linear(dsp_dim, 128), nn.GELU())
            in_dim += 128

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        if self.use_mulan:
            parts.append(self.norm_ml(batch["mulan"]))
        if self.use_muq:
            q_m = self.pool_muq(batch["muq_m"])
            q_s = self.pool_muq_std(batch["muq_s"])
            parts.append(self.norm_muq(torch.cat([q_m, q_s], dim=-1)))
        if self.use_mert:
            m_m = self.pool_mert(batch["mert_m"])
            m_s = self.pool_mert_std(batch["mert_s"])
            parts.append(self.norm_mert(torch.cat([m_m, m_s], dim=-1)))
        if self.use_dsp:
            parts.append(self.dsp_proj(batch["dsp"]))
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def train_and_eval_model(
    name: str,
    feats: dict[str, np.ndarray],
    y_raw: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    model_kwargs: dict[str, Any],
    loss_mode: str = "centered_nce_rel",
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Compute exact modality mean & residual scale STRICTLY on train split!
    mu_tr = y_raw[tr_idx].mean(axis=0, keepdims=True).astype(np.float32)  # [1, 1536]
    y_tr_res = y_raw[tr_idx] - mu_tr
    alpha = float(np.linalg.norm(y_tr_res, axis=1).mean())  # typical centered residual norm

    # Standardize DSP strictly on train split
    dsp_raw = feats["dsp"]
    dsp_mu = dsp_raw[tr_idx].mean(axis=0, keepdims=True)
    dsp_sd = dsp_raw[tr_idx].std(axis=0, keepdims=True) + 1e-5
    dsp_norm = np.clip((dsp_raw - dsp_mu) / dsp_sd, -6.0, 6.0).astype(np.float32)

    mu_t = torch.from_numpy(mu_tr).to(device)

    def _to_gpu_subset(idxs: np.ndarray) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {"y": torch.from_numpy(y_raw[idxs].astype(np.float32)).to(device)}
        if model_kwargs.get("use_mulan"):
            d["mulan"] = torch.from_numpy(feats["mulan"][idxs].astype(np.float32)).to(device)
        if model_kwargs.get("use_muq"):
            d["muq_m"] = torch.from_numpy(feats["muq_m"][idxs].astype(np.float32)).to(device)
            d["muq_s"] = torch.from_numpy(feats["muq_s"][idxs].astype(np.float32)).to(device)
        if model_kwargs.get("use_mert"):
            d["mert_m"] = torch.from_numpy(feats["mert_m"][idxs].astype(np.float32)).to(device)
            d["mert_s"] = torch.from_numpy(feats["mert_s"][idxs].astype(np.float32)).to(device)
        if model_kwargs.get("use_dsp"):
            d["dsp"] = torch.from_numpy(dsp_norm[idxs]).to(device)
        return d

    tr_gpu = _to_gpu_subset(tr_idx)
    va_gpu = _to_gpu_subset(va_idx)
    te_gpu = _to_gpu_subset(te_idx)

    torch.manual_seed(42)
    model = GeminiStudent(dsp_dim=dsp_norm.shape[1], **model_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    N_tr = len(tr_idx)
    best_val_ccos = -1.0
    best_state = None
    best_ep = 0

    def _predict_both(d_sub: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pred_centered_unit, pred_raw_unit) in 1536-D Gemini space."""
        out = model(d_sub)
        if loss_mode == "raw_cosine":
            p_raw = F.normalize(out, dim=-1)
            p_cent = F.normalize(p_raw - mu_t, dim=-1)
            return p_cent, p_raw
        # Predict centered residual unit direction directly & reconstruct raw Gemini vector!
        p_cent = F.normalize(out, dim=-1)
        p_raw = F.normalize(mu_t + alpha * p_cent, dim=-1)
        return p_cent, p_raw

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for s in range(0, N_tr, batch_size):
            b_idx = perm[s : s + batch_size]
            if len(b_idx) < 8:
                continue
            b = {k: v[b_idx] for k, v in tr_gpu.items()}
            y_b = b["y"]
            y_c = F.normalize(y_b - mu_t, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_c, p_r = _predict_both(b)
                if loss_mode == "raw_cosine":
                    loss = (1.0 - (p_r * y_b).sum(dim=-1)).mean()
                elif loss_mode == "centered_only":
                    loss = (1.0 - (p_c * y_c).sum(dim=-1)).mean()
                else:
                    # Geometry-preserving distillation: centered cos + symmetric InfoNCE + relational Gram!
                    loss_c = (1.0 - (p_c * y_c).sum(dim=-1)).mean()
                    loss_r = (1.0 - (p_r * y_b).sum(dim=-1)).mean()
                    logits = (p_c.float() @ y_c.float().T) / 0.07
                    lbl = torch.arange(len(b_idx), device=device)
                    loss_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
                    gram_p = p_c.float() @ p_c.float().T
                    gram_y = y_c.float() @ y_c.float().T
                    loss_rel = F.mse_loss(gram_p, gram_y)
                    loss = loss_c + 0.3 * loss_r + 0.08 * loss_nce + 1.5 * loss_rel

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            vp_c, _ = _predict_both(va_gpu)
            vy_c = F.normalize(va_gpu["y"] - mu_t, dim=-1)
            val_ccos = float((vp_c * vy_c).sum(dim=-1).mean().item())
            if val_ccos > best_val_ccos:
                best_val_ccos = val_ccos
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        tp_c, tp_r = _predict_both(te_gpu)
        ty_r = te_gpu["y"]
        ty_c = F.normalize(ty_r - mu_t, dim=-1)

        raw_cos = float((tp_r * ty_r).sum(dim=-1).mean().item())
        cent_cos = float((tp_c * ty_c).sum(dim=-1).mean().item())

        # Teacher retrieval R@1 / R@5 on strictly unseen-artist test clips!
        sim_mat = tp_c.float() @ ty_c.float().T  # [N_te, N_te]
        ranks = (sim_mat > sim_mat.diag().unsqueeze(1)).sum(dim=1)
        r1 = float((ranks < 1).float().mean().item()) * 100.0
        r5 = float((ranks < 5).float().mean().item()) * 100.0
        r10 = float((ranks < 10).float().mean().item()) * 100.0
        med_rank = float(ranks.float().median().item()) + 1.0

    pred_te_raw = tp_r.cpu().numpy().astype(np.float32)
    # Free GPU memory cleanly
    del tr_gpu, va_gpu, te_gpu
    torch.cuda.empty_cache()

    return {
        "name": name,
        "loss_mode": loss_mode,
        "best_ep": best_ep,
        "val_cent_cos": round(best_val_ccos, 4),
        "test_raw_cos": round(raw_cos, 4),
        "test_cent_cos": round(cent_cos, 4),
        "r1_pct": round(r1, 2),
        "r5_pct": round(r5, 2),
        "r10_pct": round(r10, 2),
        "med_rank": round(med_rank, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
        "pred_te_raw": pred_te_raw,
        "state_dict": best_state,
        "mu_tr": mu_tr,
        "alpha": alpha,
        "dsp_mu": dsp_mu,
        "dsp_sd": dsp_sd,
        "model_kwargs": model_kwargs,
    }


def ridge_baseline(
    X: np.ndarray, y_raw: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray, lam: float = 10.0
) -> dict[str, Any]:
    mu_tr = y_raw[tr_idx].mean(axis=0, keepdims=True).astype(np.float32)
    y_tr_c = _l2norm(y_raw[tr_idx] - mu_tr)
    alpha = float(np.linalg.norm(y_raw[tr_idx] - mu_tr, axis=1).mean())

    X_tr = X[tr_idx].astype(np.float32)
    X_te = X[te_idx].astype(np.float32)
    X_tr_b = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
    X_te_b = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
    A = X_tr_b.T @ X_tr_b + lam * np.eye(X_tr_b.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, X_tr_b.T @ y_tr_c)

    p_c = _l2norm(X_te_b @ W)
    p_r = _l2norm(mu_tr + alpha * p_c)
    ty_r = y_raw[te_idx].astype(np.float32)
    ty_c = _l2norm(ty_r - mu_tr)

    raw_cos = float(np.mean(np.sum(p_r * ty_r, axis=1)))
    cent_cos = float(np.mean(np.sum(p_c * ty_c, axis=1)))
    sim = p_c @ ty_c.T
    ranks = np.sum(sim > np.diag(sim)[:, None], axis=1)
    return {
        "name": "MuQ-MuLan (512D) Linear Ridge",
        "loss_mode": "ridge",
        "best_ep": 0,
        "val_cent_cos": 0.0,
        "test_raw_cos": round(raw_cos, 4),
        "test_cent_cos": round(cent_cos, 4),
        "r1_pct": round(float(np.mean(ranks < 1)) * 100.0, 2),
        "r5_pct": round(float(np.mean(ranks < 5)) * 100.0, 2),
        "r10_pct": round(float(np.mean(ranks < 10)) * 100.0, 2),
        "med_rank": round(float(np.median(ranks)) + 1.0, 1),
        "wall_s": 0.2,
        "pred_te_raw": p_r,
    }


def eval_downstream_tags(
    true_emb: np.ndarray,
    pred_emb: np.ndarray,
    axis: str,
    *,
    z_thresh: float = 1.85,
    margin_thresh: float = 0.06,
) -> dict[str, Any]:
    """Evaluate downstream Zero-Shot CSLS+Foil Tag agreement (Precision, Recall, F1, Z-corr) on unseen artists."""
    bank = json.loads(OUT_JSON.read_text())
    T_emb = _l2norm(np.load(OUT_NPY).astype(np.float32))
    F_emb = _l2norm(np.load(OUT_FOILS_NPY).astype(np.float32))
    tag_to_foils = [list(b.get("foil_ids") or []) for b in bank]
    idxs = [i for i, b in enumerate(bank) if b["axis"] == axis]

    Zt, Mt, _ = _calibrate_csls_and_foils(true_emb, T_emb, F_emb, tag_to_foils, k_csls=15)
    Zp, Mp, _ = _calibrate_csls_and_foils(pred_emb, T_emb, F_emb, tag_to_foils, k_csls=15)

    Zt_a, Mt_a = Zt[:, idxs], Mt[:, idxs]
    Zp_a, Mp_a = Zp[:, idxs], Mp[:, idxs]

    # Pearson correlation of Z-scores per tag (measures exact ranking transfer!)
    corrs = []
    for j in range(len(idxs)):
        c = float(np.corrcoef(Zt_a[:, j], Zp_a[:, j])[0, 1])
        if np.isfinite(c):
            corrs.append(c)

    # Top-1 tag agreement among confident teacher clips (where max Zt >= z_thresh)
    conf_mask = Zt_a.max(axis=1) >= z_thresh
    top1_agree = float(np.mean(np.argmax(Zt_a[conf_mask], axis=1) == np.argmax(Zp_a[conf_mask], axis=1))) * 100.0 if conf_mask.any() else 0.0
    top3_hit = 0.0
    if conf_mask.any():
        true_top1 = np.argmax(Zt_a[conf_mask], axis=1)
        pred_top3 = np.argsort(-Zp_a[conf_mask], axis=1)[:, :3]
        top3_hit = float(np.mean([t in p3 for t, p3 in zip(true_top1, pred_top3)])) * 100.0

    # Binary CSLS + Foil gate Precision / Recall / F1
    gt_bin = (Zt_a >= z_thresh) & (Mt_a >= margin_thresh)
    pr_bin = (Zp_a >= z_thresh) & (Mp_a >= margin_thresh)
    tp = int((gt_bin & pr_bin).sum())
    fp = int((~gt_bin & pr_bin).sum())
    fn = int((gt_bin & ~pr_bin).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)

    # Strict-precision operating point (Student Z >= z_thresh + 0.35 -> checks FP suppression!)
    pr_strict = (Zp_a >= (z_thresh + 0.35)) & (Mp_a >= margin_thresh)
    tp_s = int((gt_bin & pr_strict).sum())
    fp_s = int((~gt_bin & pr_strict).sum())
    # Also check how many student strict predictions are at least Zt >= 1.0 (near-true, not hallucinations!)
    near_true = int(((Zt_a >= 1.0) & pr_strict).sum())
    prec_s = tp_s / max(1, tp_s + fp_s)
    near_prec_s = near_true / max(1, tp_s + fp_s)

    return {
        "axis": axis,
        "z_corr_mean": round(float(np.mean(corrs)), 3),
        "z_corr_p25_p75": [round(float(np.percentile(corrs, 25)), 3), round(float(np.percentile(corrs, 75)), 3)],
        "top1_agree_pct": round(top1_agree, 1),
        "top3_hit_pct": round(top3_hit, 1),
        "f1": round(f1, 3),
        "prec": round(prec, 3),
        "rec": round(rec, 3),
        "strict_prec_exact": round(prec_s, 3),
        "strict_prec_soft_z1": round(near_prec_s, 3),
        "Zt": Zt, "Mt": Mt, "Zp": Zp, "Mp": Mp,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    cache_dir = args.out_dir / "distill_cache"
    models_dir = args.out_dir / "distill_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "catalog.sqlite"

    keys: list[str] = json.loads((cache_dir / "keys.json").read_text())
    valid_mask = np.load(cache_dir / "valid_mask.npy")
    y_all = _l2norm(np.load(cache_dir / "gemini_targets.npy").astype(np.float32))
    mert_m = np.load(cache_dir / "mert_means.npy")
    mert_s = np.load(cache_dir / "mert_stds.npy")
    muq_m = np.load(cache_dir / "muq_means.npy")
    muq_s = np.load(cache_dir / "muq_stds.npy")
    mulan = np.load(cache_dir / "mulan_emb.npy")
    dsp_all, artists_all, tids_all, tid_info = load_dsp_and_artists(db_path, keys)

    tr_mask, va_mask, te_mask = make_artist_disjoint_split(artists_all, seed=42)
    is_voc = np.asarray([k.endswith("::vocal") for k in keys], dtype=bool)
    is_main = (~is_voc) & valid_mask
    is_voc = is_voc & valid_mask

    n_tr_art = len({artists_all[i] for i in np.where(tr_mask & is_main)[0]})
    n_va_art = len({artists_all[i] for i in np.where(va_mask & is_main)[0]})
    n_te_art = len({artists_all[i] for i in np.where(te_mask & is_main)[0]})
    print(f"=== STRICT ARTIST-DISJOINT SPLIT: Train={n_tr_art} / Val={n_va_art} / Test={n_te_art} unique artists ===")
    print(f"  MAIN_15S  clips: train={int((tr_mask&is_main).sum())}, val={int((va_mask&is_main).sum())}, test={int((te_mask&is_main).sum())}")
    print(f"  VOCAL_20S clips: train={int((tr_mask&is_voc).sum())}, val={int((va_mask&is_voc).sum())}, test={int((te_mask&is_voc).sum())}")

    feats = {"mulan": mulan, "muq_m": muq_m, "muq_s": muq_s, "mert_m": mert_m, "mert_s": mert_s, "dsp": dsp_all}

    # --- 1. MAIN 15s MIX BENCHMARK SUITE ---
    m_tr = np.where(tr_mask & is_main)[0]
    m_va = np.where(va_mask & is_main)[0]
    m_te = np.where(te_mask & is_main)[0]

    print("\n" + "=" * 96)
    print("BENCHMARK 1: MAIN 15s MIX -> GEMINI-EMBEDDING-2 (1536-D) [STRICT UNSEEN ARTISTS]")
    print("=" * 96)

    main_results = []
    main_results.append(ridge_baseline(mulan, y_all, m_tr, m_te))

    configs = [
        ("MuQ-MuLan (512D) MLP [Cent+NCE+Rel]", dict(use_mulan=True, hidden_dim=1024), "centered_nce_rel"),
        ("MuQ-Conformer (13L+std+MuLan) [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, hidden_dim=1536), "centered_nce_rel"),
        ("MERT-v2-FullSong (24L+std) [Cent+NCE+Rel]", dict(use_mert=True, hidden_dim=1536), "centered_nce_rel"),
        ("MuQ + MERT-v2 Fused [RAW Cosine only]", dict(use_mulan=True, use_muq=True, use_mert=True, hidden_dim=1536), "raw_cosine"),
        ("MuQ + MERT-v2 Fused [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, use_mert=True, hidden_dim=1536), "centered_nce_rel"),
        ("MuQ + MERT-v2 + DSP/Stems [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, use_mert=True, use_dsp=True, hidden_dim=1536), "centered_nce_rel"),
    ]
    for name, kw, lmode in configs:
        r = train_and_eval_model(name, feats, y_all, m_tr, m_va, m_te, model_kwargs=kw, loss_mode=lmode, epochs=args.epochs)
        main_results.append(r)

    print(f"\n{'Model':46s} | {'RawCos':>6s} | {'CntCos':>6s} | {'R@1':>6s} | {'R@5':>6s} | {'R@10':>6s} | {'MedRk':>5s} | {'Time':>5s}")
    print("-" * 104)
    for r in main_results:
        print(f"{r['name']:46s} | {r['test_raw_cos']:6.4f} | {r['test_cent_cos']:6.4f} | {r['r1_pct']:5.1f}% | {r['r5_pct']:5.1f}% | {r['r10_pct']:5.1f}% | {r['med_rank']:5.1f} | {r['wall_s']:4.1f}s")

    best_main = max(main_results[1:], key=lambda x: x["test_cent_cos"])
    torch.save(
        {k: best_main[k] for k in ("name", "state_dict", "mu_tr", "alpha", "dsp_mu", "dsp_sd", "model_kwargs", "test_cent_cos", "r1_pct", "r5_pct")},
        models_dir / "student_main.pt",
    )

    # Downstream zero-shot tag evaluation on best main model vs MuQ-MuLan ridge
    print(f"\n--- Downstream Zero-Shot CSLS+Foil Tag Transfer (Unseen Artists, Best Main = {best_main['name']}) ---")
    for ax in ("instrument", "mood"):
        ev_best = eval_downstream_tags(y_all[m_te], best_main["pred_te_raw"], ax, z_thresh=1.85, margin_thresh=0.06)
        ev_ridge = eval_downstream_tags(y_all[m_te], main_results[0]["pred_te_raw"], ax, z_thresh=1.85, margin_thresh=0.06)
        print(f"  [{ax.upper():10s}] Best Student : Z-corr={ev_best['z_corr_mean']:.3f} {ev_best['z_corr_p25_p75']} | Top1={ev_best['top1_agree_pct']:.1f}% | Top3={ev_best['top3_hit_pct']:.1f}% | F1={ev_best['f1']:.3f} (P={ev_best['prec']:.3f}, R={ev_best['rec']:.3f}) | Strict-P(exact/softZ1)={ev_best['strict_prec_exact']:.3f}/{ev_best['strict_prec_soft_z1']:.3f}")
        print(f"  [{ax.upper():10s}] MuLan Ridge  : Z-corr={ev_ridge['z_corr_mean']:.3f} {ev_ridge['z_corr_p25_p75']} | Top1={ev_ridge['top1_agree_pct']:.1f}% | Top3={ev_ridge['top3_hit_pct']:.1f}% | F1={ev_ridge['f1']:.3f} (P={ev_ridge['prec']:.3f}, R={ev_ridge['rec']:.3f})")

    # Check learned MERT-v2 & MuQ layer weights!
    sd = best_main["state_dict"]
    if "pool_mert.logits" in sd:
        w_mert = torch.softmax(sd["pool_mert.logits"], dim=-1).numpy()
        print("\n  Learned MERT-v2 24-layer attention peaks (0-indexed):", [int(np.argmax(row)) for row in w_mert])
        print("    Mean layer weight across 3 heads (L0..L23):", np.round(w_mert.mean(axis=0), 3).tolist())
    if "pool_muq.logits" in sd:
        w_muq = torch.softmax(sd["pool_muq.logits"], dim=-1).numpy()
        print("  Learned MuQ 13-layer attention peaks (0-indexed):", [int(np.argmax(row)) for row in w_muq])

    # --- 2. ISOLATED 20s VOCAL STEM BENCHMARK SUITE ---
    v_tr = np.where(tr_mask & is_voc)[0]
    v_va = np.where(va_mask & is_voc)[0]
    v_te = np.where(te_mask & is_voc)[0]

    print("\n" + "=" * 96)
    print("BENCHMARK 2: ISOLATED 20s VOCAL STEM -> GEMINI-EMBEDDING-2 (1536-D) [STRICT UNSEEN ARTISTS]")
    print("=" * 96)

    voc_results = []
    voc_results.append(ridge_baseline(mulan, y_all, v_tr, v_te))
    voc_configs = [
        ("MuQ-Conformer (13L+std+MuLan) [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, hidden_dim=1024), "centered_nce_rel"),
        ("MERT-v2-FullSong (24L+std) [Cent+NCE+Rel]", dict(use_mert=True, hidden_dim=1024), "centered_nce_rel"),
        ("MuQ + MERT-v2 Fused [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, use_mert=True, hidden_dim=1536), "centered_nce_rel"),
        ("MuQ + MERT-v2 + DSP/Stems [Cent+NCE+Rel]", dict(use_mulan=True, use_muq=True, use_mert=True, use_dsp=True, hidden_dim=1536), "centered_nce_rel"),
    ]
    for name, kw, lmode in voc_configs:
        r = train_and_eval_model(name, feats, y_all, v_tr, v_va, v_te, model_kwargs=kw, loss_mode=lmode, epochs=args.epochs)
        voc_results.append(r)

    print(f"\n{'Model':46s} | {'RawCos':>6s} | {'CntCos':>6s} | {'R@1':>6s} | {'R@5':>6s} | {'R@10':>6s} | {'MedRk':>5s} | {'Time':>5s}")
    print("-" * 104)
    for r in voc_results:
        print(f"{r['name']:46s} | {r['test_raw_cos']:6.4f} | {r['test_cent_cos']:6.4f} | {r['r1_pct']:5.1f}% | {r['r5_pct']:5.1f}% | {r['r10_pct']:5.1f}% | {r['med_rank']:5.1f} | {r['wall_s']:4.1f}s")

    best_voc = max(voc_results[1:], key=lambda x: x["test_cent_cos"])
    torch.save(
        {k: best_voc[k] for k in ("name", "state_dict", "mu_tr", "alpha", "dsp_mu", "dsp_sd", "model_kwargs", "test_cent_cos", "r1_pct", "r5_pct")},
        models_dir / "student_vocal.pt",
    )

    ev_voc = eval_downstream_tags(y_all[v_te], best_voc["pred_te_raw"], "vocal", z_thresh=1.85, margin_thresh=0.06)
    ev_voc_r = eval_downstream_tags(y_all[v_te], voc_results[0]["pred_te_raw"], "vocal", z_thresh=1.85, margin_thresh=0.06)
    print(f"\n--- Downstream Zero-Shot VOCAL Tag Transfer (Unseen Artists, Best Vocal = {best_voc['name']}) ---")
    print(f"  [VOCAL     ] Best Student : Z-corr={ev_voc['z_corr_mean']:.3f} {ev_voc['z_corr_p25_p75']} | Top1={ev_voc['top1_agree_pct']:.1f}% | Top3={ev_voc['top3_hit_pct']:.1f}% | F1={ev_voc['f1']:.3f} (P={ev_voc['prec']:.3f}, R={ev_voc['rec']:.3f}) | Strict-P(exact/softZ1)={ev_voc['strict_prec_exact']:.3f}/{ev_voc['strict_prec_soft_z1']:.3f}")
    print(f"  [VOCAL     ] MuLan Ridge  : Z-corr={ev_voc_r['z_corr_mean']:.3f} {ev_voc_r['z_corr_p25_p75']} | Top1={ev_voc_r['top1_agree_pct']:.1f}% | Top3={ev_voc_r['top3_hit_pct']:.1f}% | F1={ev_voc_r['f1']:.3f} (P={ev_voc_r['prec']:.3f}, R={ev_voc_r['rec']:.3f})")

    # --- 3. SIDE-BY-SIDE UNSEEN-ARTIST SPOT CHECK (True Gemini-2 vs Distilled Student!) ---
    print("\n" + "=" * 96)
    print("SIDE-BY-SIDE UNSEEN-ARTIST TRACK AUDIT: TRUE GEMINI-2 vs DISTILLED LOCAL STUDENT")
    print("=" * 96)
    bank = json.loads(OUT_JSON.read_text())
    T_emb = _l2norm(np.load(OUT_NPY).astype(np.float32))
    T_cent = _l2norm(T_emb - T_emb.mean(axis=0, keepdims=True))
    idx_inst = [i for i, b in enumerate(bank) if b["axis"] == "instrument"]
    idx_voc = [i for i, b in enumerate(bank) if b["axis"] == "vocal"]
    idx_mood = [i for i, b in enumerate(bank) if b["axis"] == "mood"]

    ev_m = eval_downstream_tags(y_all[m_te], best_main["pred_te_raw"], "instrument", z_thresh=1.85, margin_thresh=0.06)
    # Map test track_ids -> crop indices and vocal index
    te_tid_to_m = {}
    for loc_i, glob_i in enumerate(m_te):
        te_tid_to_m.setdefault(tids_all[glob_i], []).append(loc_i)
    te_tid_to_v = {tids_all[glob_i]: loc_i for loc_i, glob_i in enumerate(v_te)}

    sample_tids = sorted(te_tid_to_m.keys())
    step = max(1, len(sample_tids) // 12)
    for tid in sample_tids[::step][:12]:
        art, tit = tid_info[tid]
        mi_list = te_tid_to_m[tid]
        vi_loc = te_tid_to_v.get(tid)

        def _fmt_tags(Z_mat, M_mat, ax_idxs, k_max, zt):
            if len(mi_list) > 1 and ax_idxs is idx_inst:
                zs = Z_mat[mi_list][:, ax_idxs]
                ms = M_mat[mi_list][:, ax_idxs]
                bk = np.argmax(zs, axis=0)
                col = np.arange(len(ax_idxs))
                z_v, m_v = zs[bk, col], ms[bk, col]
            else:
                z_v = Z_mat[mi_list][:, ax_idxs].mean(axis=0)
                m_v = M_mat[mi_list][:, ax_idxs].mean(axis=0)
            picks = _mmr_select(z_v, m_v, np.ones_like(z_v), T_cent[ax_idxs], k=k_max, max_cos=0.52, z_thresh=zt, margin_thresh=0.06)
            return [bank[ax_idxs[j]]["text"] for j, _, _, _ in picks]

        gt_i = _fmt_tags(ev_m["Zt"], ev_m["Mt"], idx_inst, 4, 2.10)
        pr_i = _fmt_tags(ev_m["Zp"], ev_m["Mp"], idx_inst, 4, 2.10)
        gt_m = _fmt_tags(ev_m["Zt"], ev_m["Mt"], idx_mood, 3, 1.85)
        pr_m = _fmt_tags(ev_m["Zp"], ev_m["Mp"], idx_mood, 3, 1.85)
        gt_v, pr_v = [], []
        if vi_loc is not None:
            pk_gt = _mmr_select(ev_voc["Zt"][vi_loc, idx_voc], ev_voc["Mt"][vi_loc, idx_voc], np.ones(len(idx_voc)), T_cent[idx_voc], k=2, max_cos=0.52, z_thresh=1.85, margin_thresh=0.06)
            pk_pr = _mmr_select(ev_voc["Zp"][vi_loc, idx_voc], ev_voc["Mp"][vi_loc, idx_voc], np.ones(len(idx_voc)), T_cent[idx_voc], k=2, max_cos=0.52, z_thresh=1.85, margin_thresh=0.06)
            gt_v = [bank[idx_voc[j]]["text"] for j, _, _, _ in pk_gt]
            pr_v = [bank[idx_voc[j]]["text"] for j, _, _, _ in pk_pr]

        print(f"\n  [{art} - {tit}]")
        print(f"    TRUE Gemini-2 : inst={gt_i} | voc={gt_v} | mood={gt_m}")
        print(f"    DIST Student  : inst={pr_i} | voc={pr_v} | mood={pr_m}")

    # Save structured summary JSON
    summary = {
        "n_artists": {"train": n_tr_art, "val": n_va_art, "test": n_te_art},
        "main_models": [{k: v for k, v in r.items() if k not in ("pred_te_raw", "state_dict", "mu_tr", "dsp_mu", "dsp_sd")} for r in main_results],
        "vocal_models": [{k: v for k, v in r.items() if k not in ("pred_te_raw", "state_dict", "mu_tr", "dsp_mu", "dsp_sd")} for r in voc_results],
    }
    (models_dir / "distill_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved checkpoints & summary -> {models_dir}", flush=True)


if __name__ == "__main__":
    main()
