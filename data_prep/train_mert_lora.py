"""LoRA Fine-Tuning of `MERT-v2-FullSong` Top 8 Conformer Layers (L16..L23) + Attentive Temporal Pooling.

Fast cached-prefix training:
  1. Runs frozen `MERT2MelFrontend + ConvNext + layers[0..15]` ONCE (~35s on RTX 5090), caching `h15`
     frame sequences `[N, T, 1024]` fp16 in host RAM (~7.7 GB for 10k main, ~4.8 GB for 4.6k vocal).
  2. Attaches LoRA adapters (r=16, alpha=32) to all 8 linear projections (`q/k/v/out` + `ffn1/ffn2`)
     in Conformer blocks `16..23`, plus 4-Head Attentive Temporal Pooling + Lower-Layer Skip (`L0..L15`).
  3. Trains with `B=128` (strong InfoNCE negatives!), temporal SpecAugment frame-masking, and
     geometry-preserving `Centered Cosine + Symmetric InfoNCE + Relational Gram` loss on the EXACT
     same strict artist-disjoint `704 / 88 / 89` split for apples-to-apples comparison vs Frozen MERT-v2!
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_prep.distill_gemini import (
    LearnableLayerPool,
    ResBlock,
    eval_downstream_tags,
    load_dsp_and_artists,
    make_artist_disjoint_split,
)
from data_prep.extract_distill_features import SR, _decode_one_file_proc
from data_prep.stage5_gemini_tags import _l2norm

SPLIT_LAYER = 16  # Freeze L0..L15, LoRA-adapt L16..L23 (8 Conformer layers!)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.15):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


class MultiHeadTemporalAttnPool(nn.Module):
    """4-head attentive temporal pooling over [B, T, D] frame representations -> [B, H * D]."""

    def __init__(self, dim: int = 1024, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, n_heads),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        logits = self.score(self.norm(x))  # [B, T, H]
        w = torch.softmax(logits, dim=1)   # [B, T, H]
        pooled = torch.einsum("bth,btd->bhd", w, x)
        return pooled.reshape(x.shape[0], -1)


class MERT2LoRATail(nn.Module):
    """LoRA-adapted top Conformer blocks (L16..L23) + Attentive Temporal Pool + Lower-Layer Skip."""

    def __init__(
        self,
        top_layers: nn.ModuleList,
        embed_positions: nn.Module,
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.15,
        n_low_layers: int = SPLIT_LAYER,
        hidden_dim: int = 1536,
        dropout: float = 0.30,
        out_dim: int = 1536,
    ):
        super().__init__()
        self.layers = copy.deepcopy(top_layers)
        self.embed_positions = copy.deepcopy(embed_positions)
        # Freeze all base weights in top_layers, then inject LoRA on attn + FFN linears!
        for p in self.layers.parameters():
            p.requires_grad = False
        for blk in self.layers:
            for attr in ("query_proj", "key_proj", "value_proj", "out_proj"):
                setattr(blk.attn, attr, LoRALinear(getattr(blk.attn, attr), r=r, alpha=lora_alpha, dropout=lora_dropout))
            for ffn_name in ("ffn1", "ffn2"):
                ffn = getattr(blk, ffn_name)
                ffn.w_1 = LoRALinear(ffn.w_1, r=r, alpha=lora_alpha, dropout=lora_dropout)
                ffn.w_2 = LoRALinear(ffn.w_2, r=r, alpha=lora_alpha, dropout=lora_dropout)

        # Fuse: 4-head attentive pool (4096) + temporal mean (1024) + temporal std (1024) + 2-head lower-layer pool (2048)
        self.attn_pool = MultiHeadTemporalAttnPool(1024, n_heads=4)
        self.low_pool = LearnableLayerPool(n_low_layers, n_heads=2)
        self.top_mid_pool = LearnableLayerPool(len(self.layers), n_heads=1)
        self.norm_top = nn.LayerNorm(1024 * 7)  # attn(4) + mean(1) + std(1) + top_mid(1)
        self.norm_low = nn.LayerNorm(1024 * 2)

        self.in_proj = nn.Sequential(
            nn.Linear(1024 * 9, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout), ResBlock(hidden_dim, dropout=dropout)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim))

    def lora_and_head_state_dict(self) -> dict[str, torch.Tensor]:
        """Save ONLY trainable LoRA + pooling + head weights (~25 MB instead of 600 MB!)."""
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in trainable_names}

    def forward(self, h_in: torch.Tensor, h_low_means: torch.Tensor, *, time_mask_p: float = 0.0) -> torch.Tensor:
        # h_in: [B, T, 1024], h_low_means: [B, 16, 1024]
        h = h_in
        if self.training and time_mask_p > 0.0:
            B, T, _ = h.shape
            h = h.clone()
            # Two light SpecAugment contiguous time masks (each 4-10% of frames)
            for _ in range(2):
                w = max(4, int(T * np.random.uniform(0.04, 0.10)))
                t0 = int(np.random.randint(0, max(1, T - w)))
                mask_b = torch.rand(B, device=h.device) < time_mask_p
                if mask_b.any():
                    h[mask_b, t0 : t0 + w, :] = 0.0
            h = h + torch.randn_like(h) * 0.02

        positions = self.embed_positions(h)
        layer_means = []
        for blk in self.layers:
            if self.training:
                h = grad_ckpt(blk, h, positions, use_reentrant=False)
            else:
                h = blk(h, positions)
            layer_means.append(h.mean(dim=1))

        # Pool adapted top representations
        h_f = h.float()
        att_p = self.attn_pool(h_f)                               # [B, 4096]
        mean_p = h_f.mean(dim=1)                                  # [B, 1024]
        std_p = h_f.std(dim=1)                                    # [B, 1024]
        mid_p = self.top_mid_pool(torch.stack(layer_means, dim=1).float())  # [B, 1024]
        top_cat = self.norm_top(torch.cat([att_p, mean_p, std_p, mid_p], dim=-1))

        low_cat = self.norm_low(self.low_pool(h_low_means.float()))
        z = self.in_proj(torch.cat([top_cat, low_cat], dim=-1))
        for blk in self.blocks:
            z = blk(z)
        return self.head(z)


def load_mert2_base(device: str) -> Any:
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--m-a-p--MERT-v2-FullSong/snapshots/*")))
    src = snaps[-1] if snaps else "m-a-p/MERT-v2-FullSong"
    return AutoModel.from_pretrained(src, trust_remote_code=True, attn_implementation="sdpa").to(device).eval()


def extract_prefix_h15(
    mert: Any,
    manifest: dict[str, Any],
    keys: list[str],
    *,
    target_sec: float,
    batch_size: int = 48,
    decode_workers: int = 12,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen MERT-v2 layers[0..15] ONCE -> returns (h15 [N, T, 1024] fp16, h_low [N, 16, 1024] fp16)."""
    target_samples = int(round(target_sec * SR))
    T_frames = target_samples // 960
    N = len(keys)
    key_to_i = {k: i for i, k in enumerate(keys)}

    # Group by file path so each 45s MP3 is decoded only ONCE for crop0 & crop1
    by_path: dict[str, list[tuple[int, float, float, bool]]] = {}
    for k in keys:
        m = manifest[k]
        by_path.setdefault(m["path"], []).append((key_to_i[k], float(m["start_s"]), float(m["end_s"]), bool(m["is_preencoded"])))
    proc_jobs = [(fp, specs, target_samples) for fp, specs in by_path.items()]

    h15_arr = np.zeros((N, T_frames, 1024), dtype=np.float16)
    hlow_arr = np.zeros((N, SPLIT_LAYER, 1024), dtype=np.float16)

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
            mel = mert.feature_extractor(x)
            in_dt = mert.subsampling_module[0].convnext_layers[0].depthwise_block[1].weight.dtype
            h = mert.subsampling_module(mel.to(dtype=in_dt))
            pos = mert.embed_positions(h)
            low_m = []
            for li in range(SPLIT_LAYER):
                h = mert.layers[li](h, pos)
                low_m.append(h.float().mean(dim=1))
            low_st = torch.stack(low_m, dim=1)  # [B, 16, 1024]
            T_cur = min(T_frames, h.shape[1])
            h15_b = h[:, :T_cur, :].cpu().numpy().astype(np.float16)
            low_b = low_st.cpu().numpy().astype(np.float16)
        ia = np.asarray(idxs, dtype=np.int64)
        h15_arr[ia, :T_cur, :] = h15_b
        hlow_arr[ia] = low_b
        done += len(idxs)
        if done % 2000 < batch_size or done == N:
            dt = time.perf_counter() - t0
            print(f"    prefix L0..15: {done:5d}/{N} ({done/max(dt,1e-3):.1f} clips/s, {dt:.1f}s)", flush=True)
    th.join()
    return h15_arr, hlow_arr


def train_lora_head(
    tag: str,
    mert: Any,
    h15: np.ndarray,
    hlow: np.ndarray,
    y_raw: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    r: int = 16,
    epochs: int = 16,
    batch_size: int = 128,
    lr_lora: float = 3e-4,
    lr_head: float = 8e-4,
    weight_decay: float = 0.05,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mu_tr = y_raw[tr_idx].mean(axis=0, keepdims=True).astype(np.float32)
    alpha = float(np.linalg.norm(y_raw[tr_idx] - mu_tr, axis=1).mean())
    mu_t = torch.from_numpy(mu_tr).to(device)

    torch.manual_seed(42)
    model = MERT2LoRATail(
        mert.layers[SPLIT_LAYER:], mert.embed_positions, r=r, lora_alpha=2.0 * r, lora_dropout=0.15
    ).to(device)

    lora_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in n:
            lora_params.append(p)
        else:
            head_params.append(p)
    n_lora = sum(p.numel() for p in lora_params)
    n_head = sum(p.numel() for p in head_params)
    print(f"  [{tag}] Trainable params: LoRA={n_lora/1e6:.2f}M (r={r}, L{SPLIT_LAYER}..23) + Pool/Head={n_head/1e6:.2f}M | batch={batch_size}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]
    )
    n_steps_ep = max(1, len(tr_idx) // batch_size)
    total_steps = epochs * n_steps_ep
    warmup_steps = max(10, n_steps_ep)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def _eval_split(idxs: np.ndarray) -> tuple[np.ndarray, float, float, float, float, float]:
        model.eval()
        preds_c, preds_r = [], []
        with torch.inference_mode():
            for s in range(0, len(idxs), batch_size):
                bi = idxs[s : s + batch_size]
                hx = torch.from_numpy(h15[bi]).to(device, dtype=torch.bfloat16, non_blocking=True)
                hl = torch.from_numpy(hlow[bi]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(hx, hl, time_mask_p=0.0)
                pc = F.normalize(out.float(), dim=-1)
                pr = F.normalize(mu_t + alpha * pc, dim=-1)
                preds_c.append(pc.cpu().numpy())
                preds_r.append(pr.cpu().numpy())
        p_c = np.concatenate(preds_c, axis=0)
        p_r = np.concatenate(preds_r, axis=0)
        ty_r = y_raw[idxs].astype(np.float32)
        ty_c = _l2norm(ty_r - mu_tr)
        rcos = float(np.mean(np.sum(p_r * ty_r, axis=1)))
        ccos = float(np.mean(np.sum(p_c * ty_c, axis=1)))
        sim = p_c @ ty_c.T
        ranks = np.sum(sim > np.diag(sim)[:, None], axis=1)
        r1 = float(np.mean(ranks < 1)) * 100.0
        r5 = float(np.mean(ranks < 5)) * 100.0
        mr = float(np.median(ranks)) + 1.0
        return p_r, rcos, ccos, r1, r5, mr

    best_val_ccos = -1.0
    best_ep = 0
    best_ckpt = None
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        ep_loss = 0.0
        nb = 0
        for s in range(0, len(perm), batch_size):
            bi = perm[s : s + batch_size]
            if len(bi) < 16:
                continue
            hx = torch.from_numpy(h15[bi]).to(device, dtype=torch.bfloat16, non_blocking=True)
            hl = torch.from_numpy(hlow[bi]).to(device, dtype=torch.float32, non_blocking=True)
            yb = torch.from_numpy(y_raw[bi].astype(np.float32)).to(device, non_blocking=True)
            yc = F.normalize(yb - mu_t, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(hx, hl, time_mask_p=0.5)
                pc = F.normalize(out.float(), dim=-1)
                pr = F.normalize(mu_t + alpha * pc, dim=-1)
                loss_c = (1.0 - (pc * yc).sum(dim=-1)).mean()
                loss_r = (1.0 - (pr * yb).sum(dim=-1)).mean()
                logits = (pc @ yc.T) / 0.07
                lbl = torch.arange(len(bi), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
                loss_rel = F.mse_loss(pc @ pc.T, yc @ yc.T)
                loss = loss_c + 0.3 * loss_r + 0.08 * loss_nce + 1.5 * loss_rel

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            nb += 1

        _, _, v_ccos, v_r1, v_r5, _ = _eval_split(va_idx)
        mark = ""
        if v_ccos > best_val_ccos:
            best_val_ccos = v_ccos
            best_ep = ep
            best_ckpt = model.lora_and_head_state_dict()
            mark = " *BEST*"
        if ep in (1, 3, 6, 9, 12, epochs) or mark:
            print(f"    [{tag}] ep {ep:2d}/{epochs} | loss={ep_loss/max(1,nb):.4f} | val CntCos={v_ccos:.4f} R@1={v_r1:5.1f}% R@5={v_r5:5.1f}%{mark}", flush=True)

    assert best_ckpt is not None
    # Load best weights back and evaluate strictly held-out unseen-artist TEST set!
    cur_sd = model.state_dict()
    cur_sd.update({k: v.to(device) for k, v in best_ckpt.items()})
    model.load_state_dict(cur_sd)
    pred_te, te_rcos, te_ccos, te_r1, te_r5, te_mr = _eval_split(te_idx)
    p_c = _l2norm(pred_te - mu_tr)
    ty_c = _l2norm(y_raw[te_idx].astype(np.float32) - mu_tr)
    sim = p_c @ ty_c.T
    ranks = np.sum(sim > np.diag(sim)[:, None], axis=1)
    te_r10 = float(np.mean(ranks < 10)) * 100.0

    print(
        f"  ==> [{tag}] TEST (best ep={best_ep}, {time.perf_counter()-t0:.1f}s): "
        f"RawCos={te_rcos:.4f} | CntCos={te_ccos:.4f} | R@1={te_r1:.1f}% | R@5={te_r5:.1f}% | R@10={te_r10:.1f}% | MedRk={te_mr:.1f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return {
        "tag": tag,
        "best_ep": best_ep,
        "val_cent_cos": round(best_val_ccos, 4),
        "test_raw_cos": round(te_rcos, 4),
        "test_cent_cos": round(te_ccos, 4),
        "r1_pct": round(te_r1, 2),
        "r5_pct": round(te_r5, 2),
        "r10_pct": round(te_r10, 2),
        "med_rank": round(te_mr, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
        "pred_te_raw": pred_te,
        "trainable_state": best_ckpt,
        "mu_tr": mu_tr,
        "alpha": alpha,
        "split_layer": SPLIT_LAYER,
        "lora_r": r,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()

    cache_dir = args.out_dir / "distill_cache"
    models_dir = args.out_dir / "distill_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.out_dir / "crop_manifest.json").read_text())
    keys: list[str] = json.loads((cache_dir / "keys.json").read_text())
    valid_mask = np.load(cache_dir / "valid_mask.npy")
    y_all = _l2norm(np.load(cache_dir / "gemini_targets.npy").astype(np.float32))
    _, artists_all, _, _ = load_dsp_and_artists(args.out_dir / "catalog.sqlite", keys)

    tr_mask, va_mask, te_mask = make_artist_disjoint_split(artists_all, seed=42)
    is_voc = np.asarray([k.endswith("::vocal") for k in keys], dtype=bool)
    is_main = (~is_voc) & valid_mask
    is_voc = is_voc & valid_mask

    device = "cuda"
    print("Loading base MERT-v2-FullSong (632M)...", flush=True)
    mert = load_mert2_base(device)

    # --- 1. MAIN 15s LoRA ---
    print("\n=== 1. MAIN 15s MERT-v2 LoRA (L16..L23 + 4-Head Attentive Pool) ===", flush=True)
    main_g_idx = np.where(is_main)[0]
    main_keys = [keys[i] for i in main_g_idx]
    h15_m, hlow_m = extract_prefix_h15(mert, manifest, main_keys, target_sec=15.0, batch_size=48, device=device)
    m_tr = np.where(tr_mask[main_g_idx])[0]
    m_va = np.where(va_mask[main_g_idx])[0]
    m_te = np.where(te_mask[main_g_idx])[0]
    y_m = y_all[main_g_idx]

    res_main = train_lora_head("MAIN_LORA", mert, h15_m, hlow_m, y_m, m_tr, m_va, m_te, r=args.lora_r, epochs=args.epochs, batch_size=128)
    for ax in ("instrument", "mood"):
        ev = eval_downstream_tags(y_m[m_te], res_main["pred_te_raw"], ax, z_thresh=1.85, margin_thresh=0.06)
        print(f"    MAIN_LORA [{ax.upper():10s}]: Z-corr={ev['z_corr_mean']:.3f} {ev['z_corr_p25_p75']} | Top1={ev['top1_agree_pct']:.1f}% | Top3={ev['top3_hit_pct']:.1f}% | F1={ev['f1']:.3f} (P={ev['prec']:.3f}, R={ev['rec']:.3f}) | Strict-P(exact/softZ1)={ev['strict_prec_exact']:.3f}/{ev['strict_prec_soft_z1']:.3f}", flush=True)

    torch.save({k: res_main[k] for k in ("tag","trainable_state","mu_tr","alpha","split_layer","lora_r","test_cent_cos","r1_pct","r5_pct")}, models_dir / "mert_lora_main.pt")
    del h15_m, hlow_m

    # --- 2. VOCAL 20s LoRA ---
    print("\n=== 2. VOCAL 20s MERT-v2 LoRA (L16..L23 + 4-Head Attentive Pool) ===", flush=True)
    voc_g_idx = np.where(is_voc)[0]
    voc_keys = [keys[i] for i in voc_g_idx]
    h15_v, hlow_v = extract_prefix_h15(mert, manifest, voc_keys, target_sec=20.0, batch_size=36, device=device)
    v_tr = np.where(tr_mask[voc_g_idx])[0]
    v_va = np.where(va_mask[voc_g_idx])[0]
    v_te = np.where(te_mask[voc_g_idx])[0]
    y_v = y_all[voc_g_idx]

    res_voc = train_lora_head("VOCAL_LORA", mert, h15_v, hlow_v, y_v, v_tr, v_va, v_te, r=args.lora_r, epochs=args.epochs, batch_size=96)
    ev_v = eval_downstream_tags(y_v[v_te], res_voc["pred_te_raw"], "vocal", z_thresh=1.85, margin_thresh=0.06)
    print(f"    VOCAL_LORA [VOCAL     ]: Z-corr={ev_v['z_corr_mean']:.3f} {ev_v['z_corr_p25_p75']} | Top1={ev_v['top1_agree_pct']:.1f}% | Top3={ev_v['top3_hit_pct']:.1f}% | F1={ev_v['f1']:.3f} (P={ev_v['prec']:.3f}, R={ev_v['rec']:.3f}) | Strict-P(exact/softZ1)={ev_v['strict_prec_exact']:.3f}/{ev_v['strict_prec_soft_z1']:.3f}", flush=True)

    torch.save({k: res_voc[k] for k in ("tag","trainable_state","mu_tr","alpha","split_layer","lora_r","test_cent_cos","r1_pct","r5_pct")}, models_dir / "mert_lora_vocal.pt")
    del h15_v, hlow_v

    summary = {
        "main_lora": {k: v for k, v in res_main.items() if k not in ("pred_te_raw", "trainable_state", "mu_tr")},
        "vocal_lora": {k: v for k, v in res_voc.items() if k not in ("pred_te_raw", "trainable_state", "mu_tr")},
    }
    (models_dir / "mert_lora_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved LoRA checkpoints & summary -> {models_dir}", flush=True)


if __name__ == "__main__":
    main()
