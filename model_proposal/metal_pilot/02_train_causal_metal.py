"""Experiment #1 — Model B: 640 ms Two-Stream Block-Causal AR Flow-DiT (~99.5M params)
on the exact same Narrow-Domain Metal/Hard-Rock 25 Hz ACE-Step 1.5 VAE split (34.2 hrs train, 5.3 hrs val).

Matched 1-to-1 to Model A (AceStepBidirMetalDiT) on backbone width/depth/heads/FFN, LMMSE skip,
high-t schedule, batch size (48), learning rate (3e-4), warmup (500), and steps (12,000).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_common import (
    A_DIM,
    CACHE_DIR,
    PATCH_DIM,
    PREFIX_EVAL_BLKS,
    TOKENS_PER_BLK,
    WIN_BLKS,
    DiTBlock,
    MetalLatentPool,
    RMSNorm,
    RefEncoder,
    SinusoidalTimeEmbed,
    build_optimizer_param_groups,
    build_token_rope,
    lmmse_velocity_skip,
    sample_t_v3,
    update_ema,
)

OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/metal_pilot/causal_12k")


def make_teacher_blk_mask(
    W: int, S: int, device: torch.device, drop_hist: torch.Tensor | None = None
) -> torch.Tensor:
    c_idx = torch.arange(W, device=device)
    q_c = c_idx.unsqueeze(1)
    k_c = c_idx.unsqueeze(0)
    cc_mask = k_c <= q_c
    nc_mask = k_c < q_c
    nn_mask = k_c == q_c
    zeros = torch.zeros((W, W), device=device, dtype=torch.bool)
    top = torch.cat([cc_mask, zeros], dim=1)
    bot = torch.cat([nc_mask, nn_mask], dim=1)
    blk_base = torch.cat([top, bot], dim=0)
    tok_base = blk_base.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1)
    if drop_hist is None or not bool(drop_hist.any()):
        return tok_base.unsqueeze(0).unsqueeze(0)
    bot_drop = torch.cat([zeros, nn_mask], dim=1)
    blk_drop = torch.cat([top, bot_drop], dim=0)
    tok_drop = blk_drop.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1)
    return torch.where(drop_hist[:, None, None], tok_drop.unsqueeze(0), tok_base.unsqueeze(0)).unsqueeze(1)


def make_infer_blk_mask(T_blk: int, S: int, device: torch.device, drop_hist: bool = False) -> torch.Tensor:
    c = torch.arange(T_blk, device=device)
    blk_m = (c.unsqueeze(0) == c.unsqueeze(1)) if drop_hist else (c.unsqueeze(0) <= c.unsqueeze(1))
    return blk_m.repeat_interleave(S, dim=0).repeat_interleave(S, dim=1).unsqueeze(0).unsqueeze(0)


class AceStepCausalMetalDiT(nn.Module):
    """~99.5M Two-Stream Teacher-Forced Block-Causal Flow-DiT on narrow metal 25 Hz latents."""

    def __init__(
        self,
        patch_dim: int = PATCH_DIM,
        tok_per_blk: int = TOKENS_PER_BLK,
        d_model: int = 640,
        n_layers: int = 12,
        n_heads: int = 10,
        ffn_dim: int = 1728,
        dropout: float = 0.06,
        xattn_layers: tuple[int, ...] = (2, 5, 8, 11),
        use_lmmse_skip: bool = True,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.tok_per_blk = tok_per_blk
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.use_lmmse_skip = use_lmmse_skip

        self.in_proj = nn.Linear(patch_dim, d_model)
        self.t_embed = SinusoidalTimeEmbed(d_model)
        self.a_embed = nn.Sequential(nn.Linear(A_DIM, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_a = nn.Parameter(torch.zeros(1, d_model))
        self.ref_enc = RefEncoder(patch_dim, d_model, n_heads=8, n_out=4, d_bot=128)

        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, ffn_dim, dropout, has_xattn=(i in xattn_layers)) for i in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, patch_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_ref(self, z_ref: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
        return self.ref_enc(z_ref, ref_mask)

    def _run_backbone(
        self,
        x_seq: torch.Tensor,
        t_blk: torch.Tensor,
        token_positions: torch.Tensor,
        attn_mask: torch.Tensor,
        ref_ctx: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T_blk, S, D = x_seq.shape
        L = T_blk * S
        h = self.in_proj(x_seq.reshape(B, L, D))

        t_e = self.t_embed(t_blk)
        a_e = self.a_embed(a_target)
        am = a_mask.view(B, 1).to(a_e.dtype)
        g_cond = am * a_e + (1.0 - am) * self.null_a.to(a_e.dtype)
        cond = (t_e + g_cond.unsqueeze(1)).unsqueeze(2).expand(B, T_blk, S, -1).reshape(B, L, -1)

        cos, sin = build_token_rope(token_positions, self.head_dim)
        for blk in self.blocks:
            h = blk(h, cond, cos, sin, attn_mask, ref_ctx=ref_ctx)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        delta = self.out_proj(h).reshape(B, T_blk, S, D)
        if self.use_lmmse_skip:
            return lmmse_velocity_skip(x_seq, t_blk).to(delta.dtype) + delta
        return delta

    def forward_teacher(
        self,
        x_hist: torch.Tensor,
        t_hist: torch.Tensor,
        x_noisy: torch.Tensor,
        t_noisy: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        drop_hist: torch.Tensor | None = None,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        W = x_noisy.shape[1]
        L = W * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        x_both = torch.cat([x_hist, x_noisy], dim=1)
        t_both = torch.cat([t_hist, t_noisy], dim=1)
        pos = torch.cat([torch.arange(L, device=x_noisy.device), torch.arange(L, device=x_noisy.device)], dim=0)
        mask = make_teacher_blk_mask(W, self.tok_per_blk, x_noisy.device, drop_hist=drop_hist)
        return self._run_backbone(x_both, t_both, pos, mask, ref_ctx, a_target, a_mask)[:, W:]

    def forward_infer(
        self,
        x_seq: torch.Tensor,
        t_blk: torch.Tensor,
        z_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        drop_hist: bool = False,
        ref_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_blk = x_seq.shape[1]
        L = T_blk * self.tok_per_blk
        if ref_ctx is None:
            ref_ctx = self.encode_ref(z_ref, ref_mask)
        pos = torch.arange(L, device=x_seq.device)
        mask = make_infer_blk_mask(T_blk, self.tok_per_blk, x_seq.device, drop_hist=drop_hist)
        return self._run_backbone(x_seq, t_blk, pos, mask, ref_ctx, a_target, a_mask)


@torch.no_grad()
def evaluate_val_causal(
    model: AceStepCausalMetalDiT,
    val_zw: torch.Tensor,
    val_zr: torch.Tensor,
    val_a: torch.Tensor,
    val_rv: torch.Tensor,
    val_is_band: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    N = val_zw.shape[0]
    bs = 33
    quantiles = (0.15, 0.40, 0.65, 0.90)
    sums = {
        "val_ar_clean": 0.0,
        "val_ar_ref": 0.0,
        "val_cold_ref": 0.0,
        "val_uncond": 0.0,
        **{f"t{int(q*100):02d}": 0.0 for q in quantiles},
    }
    n_tot = 0
    alb_sum, alb_n, bnd_sum, bnd_n = 0.0, 0, 0.0, 0
    P = PREFIX_EVAL_BLKS

    for i0 in range(0, N, bs):
        zw = val_zw[i0 : i0 + bs].to(device)
        zr = val_zr[i0 : i0 + bs].to(device)
        aa = val_a[i0 : i0 + bs].to(device)
        rv = val_rv[i0 : i0 + bs].to(device).float()
        is_bnd = val_is_band[i0 : i0 + bs].to(device)
        B, W, S, D = zw.shape

        t_clean = torch.ones((B, W), device=device)
        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)
        drop_f = torch.zeros(B, device=device, dtype=torch.bool)
        drop_t = torch.ones(B, device=device, dtype=torch.bool)

        for q in quantiles:
            eps = torch.randn(zw.shape, generator=gen, device=device, dtype=torch.float32)
            tn = torch.full((B, W), q, device=device)
            xn = (1.0 - q) * eps + q * zw
            v_star = zw - eps

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v1 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, drop_hist=drop_f).float()
                v2 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, drop_hist=drop_f).float()
                v3 = model.forward_teacher(zw, t_clean, xn, tn, zr, rv, aa, ones, drop_hist=drop_t).float()
                v4 = model.forward_teacher(zw, t_clean, xn, tn, zr, zeros, aa, zeros, drop_hist=drop_t).float()

            per_b_m1 = ((v1[:, P:] - v_star[:, P:]) ** 2).mean(dim=(1, 2, 3))
            m1 = float(per_b_m1.mean().item())
            m2 = float(F.mse_loss(v2[:, P:], v_star[:, P:]).item())
            m3 = float(F.mse_loss(v3, v_star).item())
            m4 = float(F.mse_loss(v4, v_star).item())

            if is_bnd.any():
                bnd_sum += float(per_b_m1[is_bnd].sum().item()) / len(quantiles)
                bnd_n += int(is_bnd.sum().item())
            if (~is_bnd).any():
                alb_sum += float(per_b_m1[~is_bnd].sum().item()) / len(quantiles)
                alb_n += int((~is_bnd).sum().item())

            sums["val_ar_clean"] += m1 * B / len(quantiles)
            sums["val_ar_ref"] += m2 * B / len(quantiles)
            sums["val_cold_ref"] += m3 * B / len(quantiles)
            sums["val_uncond"] += m4 * B / len(quantiles)
            sums[f"t{int(q*100):02d}"] += m1 * B
        n_tot += B

    model.train(was_training)
    out = {k: v / max(1, n_tot) for k, v in sums.items()}
    out["val_album"] = alb_sum / max(1, alb_n // len(quantiles))
    out["val_band"] = bnd_sum / max(1, bnd_n // len(quantiles))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--ffn-dim", type=int, default=1728)
    ap.add_argument("--dropout", type=float, default=0.06)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    device = torch.device("cuda")

    stats = json.loads((CACHE_DIR / "cache_stats.json").read_text())
    z_mean_ch = np.array(stats["z_mean_ch"], dtype=np.float32)
    z_std_ch = np.array(stats["z_std_ch"], dtype=np.float32)
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    train_pool = MetalLatentPool("train", z_mean_ch, z_std_ch, a_mean, a_std, device=device)
    val_pool = MetalLatentPool("val", z_mean_ch, z_std_ch, a_mean, a_std, device=None)
    val_zw, val_zr, val_a, val_rv, val_is_band = val_pool.build_fixed_val_set()
    print(
        f"Loaded Narrow-Metal pools: train={len(train_pool.tracks)} tracks in VRAM ({train_pool.latents_gpu.nbytes/1e6:.1f} MB), "
        f"val={len(val_zw)} windows (album={int((~val_is_band).sum())}, band={int(val_is_band.sum())}, all_ref_valid={bool(val_rv.all())})",
        flush=True,
    )

    model_cfg = {
        "patch_dim": PATCH_DIM,
        "tok_per_blk": TOKENS_PER_BLK,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "ffn_dim": args.ffn_dim,
        "dropout": args.dropout,
        "xattn_layers": (2, 5, 8, 11),
        "use_lmmse_skip": True,
    }
    raw_model = AceStepCausalMetalDiT(**model_cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    n_params = sum(p.numel() for p in raw_model.parameters())
    param_groups, wd_info = build_optimizer_param_groups(raw_model, weight_decay=0.04)
    print(
        f"AceStepCausalMetalDiT: {n_params/1e6:.2f}M params | "
        f"decay={wd_info['decay_tensors']} ({wd_info['decay_params']/1e6:.2f}M), "
        f"nodecay={wd_info['nodecay_tensors']} ({wd_info['nodecay_params']/1e6:.2f}M)",
        flush=True,
    )

    m0 = evaluate_val_causal(ema_model, val_zw, val_zr, val_a, val_rv, val_is_band, device)
    print(
        f"  [EVAL step     0] ar={m0['val_ar_clean']:.4f} (alb={m0['val_album']:.4f} bnd={m0['val_band']:.4f}) | "
        f"t15={m0['t15']:.3f} t40={m0['t40']:.3f} t65={m0['t65']:.3f} t90={m0['t90']:.3f} (LMMSE floor)",
        flush=True,
    )

    train_fn = torch.compile(raw_model.forward_teacher) if args.compile else raw_model.forward_teacher
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-8)

    rng = np.random.default_rng(42)
    best_val = float("inf")
    history = []
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0

    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        zw, zr, aa, rv = train_pool.sample_batch_gpu(args.batch_size, rng)
        B, W, S, D = zw.shape

        t_noisy = sample_t_v3((B, W), device)
        eps = torch.randn_like(zw)
        x_noisy = (1.0 - t_noisy[:, :, None, None]) * eps + t_noisy[:, :, None, None] * zw
        v_star = zw - eps

        t_hist = torch.ones((B, W), device=device)
        jit_sigma = torch.where(
            torch.rand(B, device=device) < 0.50,
            torch.rand(B, device=device) * 0.08,
            torch.zeros(B, device=device),
        )
        x_hist = zw + jit_sigma[:, None, None, None] * torch.randn_like(zw)

        drop_hist = torch.rand(B, device=device) < 0.12
        zr_in = zr + 0.10 * torch.randn_like(zr)
        u_all = torch.rand(B, device=device) < 0.25
        ref_mask = ((torch.rand(B, device=device) >= 0.50) & (~u_all) & rv).float()
        a_mask = ((torch.rand(B, device=device) >= 0.30) & (~u_all)).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = train_fn(x_hist, t_hist, x_noisy, t_noisy, zr_in, ref_mask, aa, a_mask, drop_hist)
            loss = F.mse_loss(v_pred.float(), v_star)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        opt.step()

        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, decay=ema_decay)

        running_loss += float(loss.item())
        running_n += 1

        if step % 400 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | loss={running_loss/max(1,running_n):.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {dt:.1f}s ({step/dt:.1f} it/s)",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val_causal(ema_model, val_zw, val_zr, val_a, val_rv, val_is_band, device)
            score = 0.65 * val_m["val_ar_clean"] + 0.35 * val_m["val_ar_ref"]
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **val_m, "score": score}
            history.append(rec)
            is_best = score < best_val
            if is_best:
                best_val = score
            print(
                f"  [EVAL step {step:5d}] ar={val_m['val_ar_clean']:.4f} (alb={val_m['val_album']:.4f} bnd={val_m['val_band']:.4f}) | "
                f"ar_ref={val_m['val_ar_ref']:.4f} | cold={val_m['val_cold_ref']:.4f} | unc={val_m['val_uncond']:.4f} | "
                f"t15={val_m['t15']:.3f} t40={val_m['t40']:.3f} t65={val_m['t65']:.3f} t90={val_m['t90']:.3f}"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            ckpt = {
                "step": step,
                "arch": "causal",
                "model_cfg": model_cfg,
                "ema_state_dict": ema_model.state_dict(),
                "model_state_dict": raw_model.state_dict(),
                "stats": stats,
                "val_metrics": val_m,
            }
            torch.save(ckpt, OUT_DIR / "last.pt")
            if is_best:
                torch.save(ckpt, OUT_DIR / "best.pt")
            (OUT_DIR / "train_history.json").write_text(json.dumps(history, indent=2))

    print(f"\nCausal Metal DiT complete! Best score={best_val:.4f} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
