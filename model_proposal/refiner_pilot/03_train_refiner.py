"""Step 3 of CoDiCodec Refiner Pilot: Train an Identity-Preserving Bidirectional Full-Space
CoDiCodec Flow Refiner DiT (~48M params) conditioned on (z_in, a_target).

Key architectural choices:
  1. Operates directly on FULL untruncated CoDiCodec latents [B, T_chunks, 8, 64] (zero PCA split).
  2. Learned slot embedding (8 summary slots) + chunk-indexed 1D RoPE (length-generalizable).
  3. Direct z_in conditioning + 15% clean-identity pairs (prevents neutral-basin edge dulling).
  4. Independent acoustic-profile dropout (p=0.25) enabling profile-only CFG without losing z_in lock.
  5. EMA weights + logit-normal timestep sampling + bf16 SDPA on RTX 5090.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/checkpoints")


# =============================================================================
# Model Building Blocks
# =============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_chunk_rope(n_chunks: int, n_slots: int, head_dim: int, device: torch.device, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-indexed 1D RoPE: all 8 slots within chunk c share chunk position c."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(n_chunks, device=device, dtype=torch.float32).repeat_interleave(n_slots)  # (T*8,)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, L, half)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class DiTRefinerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cond: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        B, L, D = h.shape
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = x + gate_msa * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.ffn(h2)
        return x


class CoDiCodecRefinerDiT(nn.Module):
    """Bidirectional full-space CoDiCodec Flow Refiner DiT."""

    def __init__(
        self,
        latent_dim: int = 64,
        n_slots: int = 8,
        acoustic_dim: int = 9,
        d_model: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        ffn_dim: int = 1536,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_slots = n_slots
        self.acoustic_dim = acoustic_dim
        self.d_model = d_model
        self.head_dim = d_model // n_heads

        # Input: [x_t (64), z_in (64), z_in_mask (1)] -> d_model
        self.in_proj = nn.Linear(latent_dim * 2 + 1, d_model)
        self.slot_emb = nn.Embedding(n_slots, d_model)
        self.t_embed = TimestepEmbedder(d_model)
        # Acoustic profile conditioning: [a_target (9), a_mask (1)] -> d_model
        self.a_embed = nn.Sequential(
            nn.Linear(acoustic_dim + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([DiTRefinerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        z_in: torch.Tensor,
        t: torch.Tensor,
        a_target: torch.Tensor,
        a_mask: torch.Tensor,
        z_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x_t:      (B, T, 8, 64) normalized noisy latent
        z_in:     (B, T, 8, 64) normalized input latent (degraded or clean)
        t:        (B,) in [0, 1]
        a_target: (B, 9) normalized target acoustic profile
        a_mask:   (B,) float in {0, 1} (1 = use a_target, 0 = profile-free natural mode)
        z_mask:   (B,) float in {0, 1} (1 = use z_in, 0 = unconditional dropout)
        """
        B, T, S, D = x_t.shape
        assert S == self.n_slots and D == self.latent_dim
        if z_mask is None:
            z_mask = torch.ones(B, device=x_t.device, dtype=x_t.dtype)

        zm = z_mask.view(B, 1, 1, 1)
        z_masked = z_in * zm
        z_flag = zm.expand(B, T, S, 1)

        inp = torch.cat([x_t, z_masked, z_flag], dim=-1).reshape(B, T * S, D * 2 + 1)
        h = self.in_proj(inp)

        slot_ids = torch.arange(S, device=x_t.device).repeat(T)
        h = h + self.slot_emb(slot_ids).unsqueeze(0)

        am = a_mask.view(B, 1).to(x_t.dtype)
        a_in = torch.cat([a_target.to(x_t.dtype) * am, am], dim=-1)
        cond = self.t_embed(t) + self.a_embed(a_in)

        cos, sin = build_chunk_rope(T, S, self.head_dim, x_t.device)
        for blk in self.blocks:
            h = blk(h, cond, cos, sin)

        shift, scale = self.final_ada(cond).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        out = self.out_proj(h).reshape(B, T, S, D)
        return out


# =============================================================================
# Training Loop
# =============================================================================


def sample_logit_normal(bsz: int, device: torch.device, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    u = torch.randn(bsz, device=device) * std + mean
    return torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val(
    model: CoDiCodecRefinerDiT,
    val_zc: torch.Tensor,
    val_zd: torch.Tensor,
    val_ac: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device=device).manual_seed(2026)
    N = val_zc.shape[0]
    bs = 27
    loss_deg_prof = 0.0
    loss_deg_noprof = 0.0
    loss_clean_id = 0.0
    n_tot = 0

    for i0 in range(0, N, bs):
        zc = val_zc[i0 : i0 + bs].to(device, dtype=torch.float32)
        zd = val_zd[i0 : i0 + bs].to(device, dtype=torch.float32)
        ac = val_ac[i0 : i0 + bs].to(device, dtype=torch.float32)
        B = zc.shape[0]
        # Fixed stratified timesteps for low-variance validation tracking
        t = torch.linspace(0.1, 0.9, B, device=device)
        eps = torch.randn(zc.shape, generator=g, device=device, dtype=torch.float32)
        x_t = (1.0 - t.view(B, 1, 1, 1)) * eps + t.view(B, 1, 1, 1) * zc
        v_star = zc - eps
        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_dp = model(x_t, zd, t, ac, ones, ones)
            v_dn = model(x_t, zd, t, ac, zeros, ones)
            v_id = model(x_t, zc, t, ac, ones, ones)

        loss_deg_prof += float(F.mse_loss(v_dp.float(), v_star, reduction="sum").item())
        loss_deg_noprof += float(F.mse_loss(v_dn.float(), v_star, reduction="sum").item())
        loss_clean_id += float(F.mse_loss(v_id.float(), v_star, reduction="sum").item())
        n_tot += zc.numel()

    model.train()
    return {
        "val_deg_prof_mse": loss_deg_prof / n_tot,
        "val_deg_noprof_mse": loss_deg_noprof / n_tot,
        "val_clean_id_mse": loss_clean_id / n_tot,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    np.random.seed(42)

    stats = json.loads((CACHE_DIR / "cache_stats.json").read_text())
    z_mean = float(stats["z_mean"])
    z_std = float(stats["z_std"])
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    print("Loading cached CoDiCodec latent pairs into RAM...")
    tr_zc = torch.from_numpy((np.load(CACHE_DIR / "train_z_clean.npy").astype(np.float32) - z_mean) / z_std)
    tr_zd = torch.from_numpy((np.load(CACHE_DIR / "train_z_deg.npy").astype(np.float32) - z_mean) / z_std)
    tr_ac = torch.from_numpy((np.load(CACHE_DIR / "train_a_clean.npy").astype(np.float32) - a_mean) / a_std)

    va_zc = torch.from_numpy((np.load(CACHE_DIR / "val_z_clean.npy").astype(np.float32) - z_mean) / z_std)
    va_zd = torch.from_numpy((np.load(CACHE_DIR / "val_z_deg.npy").astype(np.float32) - z_mean) / z_std)
    va_ac = torch.from_numpy((np.load(CACHE_DIR / "val_a_clean.npy").astype(np.float32) - a_mean) / a_std)

    N_tr, T_full, S, D = tr_zc.shape
    print(f"Loaded train: {tr_zc.shape} ({tr_zc.nbytes/1e6:.1f} MB), val: {va_zc.shape}")

    device = torch.device("cuda")
    cfg = dict(latent_dim=64, n_slots=8, acoustic_dim=9, d_model=512, n_layers=12, n_heads=8, ffn_dim=1536, dropout=0.05)
    model = CoDiCodecRefinerDiT(**cfg).to(device)
    ema = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"CoDiCodecRefinerDiT: {n_params:.2f}M params")

    total_steps = 8000
    batch_size = 32
    crop_chunks = 24  # random 24-chunk sub-window inside 30-chunk clips -> generalizes to 30+ chunks
    base_lr = 3e-4
    warmup_steps = 400

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    best_val = float("inf")
    t0 = time.perf_counter()
    running_loss = 0.0
    model.train()

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,))
        s0 = int(torch.randint(0, T_full - crop_chunks + 1, (1,)).item())
        zc = tr_zc[idx, s0 : s0 + crop_chunks].to(device, non_blocking=True)
        zd = tr_zd[idx, s0 : s0 + crop_chunks].to(device, non_blocking=True)
        ac = tr_ac[idx].to(device, non_blocking=True)

        # 15% clean identity pairs (prevents neutral-basin edge dulling!)
        id_mask = (torch.rand(batch_size, device=device) < 0.15).view(batch_size, 1, 1, 1)
        z_in = torch.where(id_mask, zc, zd)

        # 15% mild latent-noise augmentation on z_in (simulates Base-DiT / OOD rollout mismatch)
        lat_noise_mask = (torch.rand(batch_size, device=device) < 0.15).view(batch_size, 1, 1, 1)
        sigma = (0.03 + 0.12 * torch.rand(batch_size, device=device)).view(batch_size, 1, 1, 1)
        z_in = torch.where(lat_noise_mask, z_in + sigma * torch.randn_like(z_in), z_in)

        # Conditioning dropout: 8% full unconditional (z_mask=0, a_mask=0), 25% profile-only dropout (z_mask=1, a_mask=0)
        u_drop = torch.rand(batch_size, device=device)
        z_mask = (u_drop >= 0.08).float()
        a_mask = (u_drop >= 0.33).float()

        t = sample_logit_normal(batch_size, device, mean=0.0, std=1.0)
        eps = torch.randn_like(zc)
        t4 = t.view(batch_size, 1, 1, 1)
        x_t = (1.0 - t4) * eps + t4 * zc
        v_star = zc - eps

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = model(x_t, z_in, t, ac, a_mask, z_mask)
            loss = F.mse_loss(v_pred.float(), v_star)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=0.995 if step > 500 else 0.98)

        running_loss += float(loss.item())

        if step % 500 == 0 or step == 1:
            avg_tr = running_loss / (500 if step > 1 else 1)
            running_loss = 0.0
            val_m = evaluate_val(ema, va_zc, va_zd, va_ac, device)
            dt = time.perf_counter() - t0
            lr_now = sched.get_last_lr()[0]
            rec = {"step": step, "elapsed_s": round(dt, 1), "lr": lr_now, "train_mse": avg_tr, **val_m}
            history.append(rec)
            print(
                f"step {step:5d}/{total_steps} ({dt:5.1f}s) | lr={lr_now:.2e} | tr={avg_tr:.4f} | "
                f"val_deg(prof)={val_m['val_deg_prof_mse']:.4f} | val_deg(nat)={val_m['val_deg_noprof_mse']:.4f} | "
                f"val_clean_id={val_m['val_clean_id_mse']:.4f}"
            )
            if val_m["val_deg_prof_mse"] < best_val:
                best_val = val_m["val_deg_prof_mse"]
                torch.save(
                    {"step": step, "cfg": cfg, "stats": stats, "ema_state": ema.state_dict(), "val_metrics": val_m},
                    OUT_DIR / "refiner_best.pt",
                )

    torch.save(
        {"step": total_steps, "cfg": cfg, "stats": stats, "ema_state": ema.state_dict(), "model_state": model.state_dict()},
        OUT_DIR / "refiner_final.pt",
    )
    (OUT_DIR / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"Training complete in {time.perf_counter()-t0:.1f}s. Best val_deg(prof) MSE = {best_val:.4f}")


if __name__ == "__main__":
    main()
