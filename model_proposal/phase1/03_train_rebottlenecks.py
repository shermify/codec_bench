"""Phase 1 — Step 3: Train Nonlinear Nested-Dropout & FSQ-Quantized Re-Bottlenecks on GPU.

Models trained on cached train/val arrays (zero waveform decoding during training -> ~2-3 min total on RTX 5090):
  1. ACE-Step 25 Hz Continuous Nested-Dropout Re-Bottleneck (framewise ResMLP, k in {4,8,12,16,24,32,48,64})
  2. ACE-Step 25 Hz FSQ-Quantized Coarse Bottlenecks:
       - fsq_4d_0.30kbps  (levels=[8,8,8,8],       12.00 bits/frame -> 0.30 kbps)
       - fsq_8d_0.56kbps  (levels=[7]*8,           22.46 bits/frame -> 0.56 kbps)
       - fsq_16d_0.93kbps (levels=[5]*16,          37.15 bits/frame -> 0.93 kbps)
  3. CoDiCodec 512D Continuous Nested-Dropout Re-Bottleneck (k in {32,64,96,128,192,256,384,512})
  4. CoDiCodec 512D DSP-Guided Nested-Dropout Re-Bottleneck (same + auxiliary DSP head on h[:, :128])
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
CACHE_DIR = RUN_DIR / "cache"
OUT_DIR = RUN_DIR / "models"


class ResMLPBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden * 2)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(a) * b  # SwiGLU
        h = self.drop(self.fc2(h))
        return x + h


class NestedReBottleneck(nn.Module):
    """Frame/chunk-wise nonlinear autoencoder with nested-dropout ordered continuous latent."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        n_blocks: int = 4,
        dropout: float = 0.0,
        aux_dsp_dim: int = 0,
        aux_k: int = 128,
        linear_skip: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.aux_k = aux_k
        self.linear_skip = linear_skip
        self.register_buffer("in_mean", torch.zeros(dim))
        self.register_buffer("in_std", torch.ones(dim))

        self.enc_in = nn.Linear(dim, hidden)
        self.enc_blocks = nn.ModuleList([ResMLPBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.enc_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))

        self.dec_in = nn.Linear(dim, hidden)
        self.dec_blocks = nn.ModuleList([ResMLPBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.dec_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))

        if linear_skip:
            self.enc_skip = nn.Linear(dim, dim, bias=False)
            self.dec_skip = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.enc_out[1].weight)
            nn.init.zeros_(self.enc_out[1].bias)
            nn.init.zeros_(self.dec_out[1].weight)
            nn.init.zeros_(self.dec_out[1].bias)
        else:
            self.enc_skip = None
            self.dec_skip = None

        self.aux_head = nn.Linear(aux_k, aux_dsp_dim) if aux_dsp_dim > 0 else None

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.in_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.in_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)))

    def init_pca_skip(self, x_tr_np: np.ndarray) -> None:
        """Initialize linear skip to exact whitened PCA on standardized input space."""
        assert self.enc_skip is not None and self.dec_skip is not None
        mean = self.in_mean.cpu().numpy().astype(np.float64)
        std = self.in_std.cpu().numpy().astype(np.float64)
        xn = (x_tr_np.astype(np.float64) - mean) / std
        cov = (xn.T @ xn) / len(xn)
        eig, vec = np.linalg.eigh((cov + cov.T) * 0.5)
        eig, vec = eig[::-1], vec[:, ::-1]
        scale = np.sqrt(np.maximum(eig, 1e-3 * eig[0]))
        a = (vec / scale).astype(np.float32)          # [D, D]: xn @ a = h_pca
        b = (scale[:, None] * vec.T).astype(np.float32)  # [D, D]: h_pca @ b = xn
        with torch.no_grad():
            self.enc_skip.weight.copy_(torch.from_numpy(a.T))
            self.dec_skip.weight.copy_(torch.from_numpy(b.T))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.in_mean) / self.in_std
        h = self.enc_in(xn)
        for blk in self.enc_blocks:
            h = blk(h)
        out = self.enc_out(h)
        if self.enc_skip is not None:
            out = out + self.enc_skip(xn)
        return out

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        y = self.dec_in(h)
        for blk in self.dec_blocks:
            y = blk(y)
        yn = self.dec_out(y)
        if self.dec_skip is not None:
            yn = yn + self.dec_skip(h)
        return yn * self.in_std + self.in_mean

    def reconstruct_k(self, x: torch.Tensor, k: int) -> torch.Tensor:
        h = self.encode(x)
        if k < self.dim:
            mask = torch.zeros_like(h)
            mask[..., :k] = 1.0
            h = h * mask
        return self.decode(h)


class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al. / CoDiCodec style) with straight-through estimator."""

    def __init__(self, levels: list[int], eps: float = 1e-3) -> None:
        super().__init__()
        self.levels = list(levels)
        self.register_buffer("_levels", torch.tensor(levels, dtype=torch.float32))
        self.eps = eps

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Bound smoothly to [-(L-1)/2, +(L-1)/2] (handles even and odd L symmetrically)
        half_l = (self._levels - 1.0) * (1.0 - self.eps) / 2.0
        offset = torch.where((self._levels % 2) == 1, 0.0, 0.5)
        shift = torch.atanh(offset / half_l.clamp_min(1e-4))
        bounded = torch.tanh(z + shift) * half_l - offset
        rounded = torch.round(bounded)
        z_q = bounded + (rounded - bounded).detach()
        # Normalize back to approx [-1, 1]
        half_w = torch.floor(self._levels / 2.0).clamp_min(1.0)
        codes = z_q / half_w
        # Integer bucket index per dim in [0, L-1]
        ints = torch.round(rounded + torch.floor(self._levels / 2.0)).long()
        ints = torch.clamp(ints, min=0)
        return codes, ints


class FSQReBottleneck(nn.Module):
    """Framewise FSQ-quantized coarse bottleneck autoencoder."""

    def __init__(self, dim: int, levels: list[int], hidden: int = 512, n_blocks: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.levels = list(levels)
        self.code_dim = len(levels)
        self.register_buffer("in_mean", torch.zeros(dim))
        self.register_buffer("in_std", torch.ones(dim))

        self.enc_in = nn.Linear(dim, hidden)
        self.enc_blocks = nn.ModuleList([ResMLPBlock(hidden) for _ in range(n_blocks)])
        self.enc_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, self.code_dim))

        self.fsq = FSQ(levels)

        self.dec_in = nn.Linear(self.code_dim, hidden)
        self.dec_blocks = nn.ModuleList([ResMLPBlock(hidden) for _ in range(n_blocks)])
        self.dec_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.in_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.in_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x - self.in_mean) / self.in_std
        h = self.enc_in(xn)
        for blk in self.enc_blocks:
            h = blk(h)
        z_pre = self.enc_out(h)
        codes, ints = self.fsq(z_pre)
        y = self.dec_in(codes)
        for blk in self.dec_blocks:
            y = blk(y)
        yn = self.dec_out(y)
        return yn * self.in_std + self.in_mean, codes, ints


@torch.no_grad()
def eval_nested(model: NestedReBottleneck, x_va: torch.Tensor, ks: list[int]) -> dict[str, dict[str, float]]:
    model.eval()
    va_mean = x_va.mean(dim=0, keepdim=True)
    va_var = ((x_va - va_mean) ** 2).sum(dim=-1).mean().item()
    h_all = []
    for i in range(0, len(x_va), 4096):
        h_all.append(model.encode(x_va[i : i + 4096]))
    h_all_t = torch.cat(h_all, dim=0)
    h_std = h_all_t.std(dim=0)

    out = {
        "latent_stats": {
            "mean_abs_channel_mean": float(h_all_t.mean(dim=0).abs().mean().item()),
            "median_channel_std": float(h_std.median().item()),
            "min_channel_std": float(h_std.min().item()),
            "max_channel_std": float(h_std.max().item()),
        },
        "by_k": {},
    }
    for k in ks:
        se_sum = 0.0
        cos_sum = 0.0
        sq_vec_sum = 0.0
        for i in range(0, len(x_va), 4096):
            xb = x_va[i : i + 4096]
            hb = h_all_t[i : i + 4096].clone()
            if k < model.dim:
                hb[:, k:] = 0.0
            rec = model.decode(hb)
            diff = xb - rec
            se_sum += diff.pow(2).sum().item()
            sq_vec_sum += diff.pow(2).sum(dim=-1).sum().item()
            cos_sum += F.cosine_similarity(xb, rec, dim=-1).sum().item()
        mse = se_sum / (len(x_va) * model.dim)
        nmse = (sq_vec_sum / len(x_va)) / va_var
        out["by_k"][str(k)] = {
            "val_mse": float(mse),
            "val_r2_latent": float(1.0 - nmse),
            "val_cos": float(cos_sum / len(x_va)),
        }
    return out


def train_nested(
    name: str,
    x_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    ks: list[int],
    hidden: int,
    n_blocks: int,
    epochs: int,
    batch_size: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
    input_noise: float = 0.0,
    y_tr_np: np.ndarray | None = None,
    aux_k: int = 128,
    aux_weight: float = 0.15,
    linear_skip: bool = False,
    early_stop_val: bool = False,
    device: str = "cuda",
) -> tuple[NestedReBottleneck, dict]:
    t0 = time.time()
    dim = x_tr_np.shape[-1]
    aux_dim = y_tr_np.shape[-1] if y_tr_np is not None else 0
    model = NestedReBottleneck(
        dim=dim,
        hidden=hidden,
        n_blocks=n_blocks,
        dropout=dropout,
        aux_dsp_dim=aux_dim,
        aux_k=aux_k,
        linear_skip=linear_skip,
    ).to(device)
    mean = x_tr_np.mean(axis=0)
    std = x_tr_np.std(axis=0)
    model.set_stats(mean, std)
    if linear_skip:
        model.init_pca_skip(x_tr_np)

    x_tr = torch.from_numpy(x_tr_np).to(device=device, dtype=torch.float32)
    x_va = torch.from_numpy(x_va_np).to(device=device, dtype=torch.float32)
    y_tr = None
    if y_tr_np is not None:
        ym = y_tr_np.mean(axis=0, keepdims=True)
        ys = np.where(y_tr_np.std(axis=0, keepdims=True) < 1e-6, 1.0, y_tr_np.std(axis=0, keepdims=True))
        y_tr = torch.from_numpy(((y_tr_np - ym) / ys).astype(np.float32)).to(device)

    n = len(x_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    prefix_ks = [k for k in ks if k < dim]
    k_tensor = torch.tensor(prefix_ks, device=device)
    arange_d = torch.arange(dim, device=device).unsqueeze(0)  # [1, D]

    best_score = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx]
            xb_in = xb + torch.randn_like(xb) * (input_noise * model.in_std) if input_noise > 0 else xb

            h = model.encode(xb_in)
            # Per-sample random prefix k for low-variance nested dropout gradients
            chosen_k = k_tensor[torch.randint(0, len(k_tensor), (len(xb),), device=device)].unsqueeze(1)
            mask = (arange_d < chosen_k).float()
            rec_nest = model.decode(h * mask)
            rec_full = model.decode(h)

            loss_nest = F.mse_loss(rec_nest, xb)
            loss_full = F.mse_loss(rec_full, xb)
            reg_stat = h.mean(dim=0).pow(2).mean() + (h.std(dim=0, unbiased=False) - 1.0).pow(2).mean()
            loss = loss_nest + 0.5 * loss_full + 2e-3 * reg_stat

            if model.aux_head is not None and y_tr is not None:
                pred_y = model.aux_head(h[:, :aux_k])
                loss = loss + aux_weight * F.mse_loss(pred_y, y_tr[idx])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if early_stop_val and ((ep + 1) % 5 == 0 or ep == epochs - 1):
            ev = eval_nested(model, x_va, [k for k in (64, 128, 256) if k < dim] + [dim])
            score = sum(ev["by_k"][str(k)]["val_mse"] for k in (64, 128, 256) if k < dim)
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    metrics = eval_nested(model, x_va, ks)
    metrics["train_sec"] = round(time.time() - t0, 1)
    metrics["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    print(f"\n[{name}] trained in {metrics['train_sec']}s ({metrics['params_m']}M params)")
    for k in ks:
        r = metrics["by_k"][str(k)]
        print(f"  k={k:3d}: val_R2={r['val_r2_latent']:.4f}, val_MSE={r['val_mse']:.4f}, cos={r['val_cos']:.4f}")
    return model, metrics


def train_fsq(
    name: str,
    levels: list[int],
    x_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    epochs: int = 80,
    batch_size: int = 2048,
    device: str = "cuda",
) -> tuple[FSQReBottleneck, dict]:
    t0 = time.time()
    dim = x_tr_np.shape[-1]
    model = FSQReBottleneck(dim=dim, levels=levels, hidden=512, n_blocks=4).to(device)
    model.set_stats(x_tr_np.mean(axis=0), x_tr_np.std(axis=0))

    x_tr = torch.from_numpy(x_tr_np).to(device=device, dtype=torch.float32)
    x_va = torch.from_numpy(x_va_np).to(device=device, dtype=torch.float32)
    n = len(x_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            xb = x_tr[perm[i : i + batch_size]]
            rec, _, _ = model(xb)
            loss = F.mse_loss(rec, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Evaluate on val
    model.eval()
    with torch.no_grad():
        va_mean = x_va.mean(dim=0, keepdim=True)
        va_var = ((x_va - va_mean) ** 2).sum(dim=-1).mean().item()
        se_sum, sq_vec_sum, cos_sum = 0.0, 0.0, 0.0
        ints_all = []
        for i in range(0, len(x_va), 4096):
            xb = x_va[i : i + 4096]
            rec, _, ints = model(xb)
            diff = xb - rec
            se_sum += diff.pow(2).sum().item()
            sq_vec_sum += diff.pow(2).sum(dim=-1).sum().item()
            cos_sum += F.cosine_similarity(xb, rec, dim=-1).sum().item()
            ints_all.append(ints.cpu().numpy())
        ints_np = np.concatenate(ints_all, axis=0)  # [N_val, D_code]

    # Per-channel Shannon entropy -> empirical bitrate
    emp_bits = 0.0
    max_bits = sum(math.log2(lv) for lv in levels)
    for d_i, lv in enumerate(levels):
        _, counts = np.unique(ints_np[:, d_i], return_counts=True)
        p = counts / counts.sum()
        emp_bits += float(-np.sum(p * np.log2(p + 1e-15)))

    mse = se_sum / (len(x_va) * dim)
    nmse = (sq_vec_sum / len(x_va)) / va_var
    metrics = {
        "levels": levels,
        "code_dim": len(levels),
        "nominal_bits_per_frame": round(max_bits, 2),
        "nominal_kbps_25hz": round(max_bits * 25.0 / 1000.0, 3),
        "empirical_bits_per_frame": round(emp_bits, 2),
        "empirical_kbps_25hz": round(emp_bits * 25.0 / 1000.0, 3),
        "entropy_efficiency_pct": round(100.0 * emp_bits / max_bits, 1),
        "val_mse": float(mse),
        "val_r2_latent": float(1.0 - nmse),
        "val_cos": float(cos_sum / len(x_va)),
        "train_sec": round(time.time() - t0, 1),
    }
    print(
        f"\n[{name}] {metrics['nominal_kbps_25hz']:.2f} kbps (emp {metrics['empirical_kbps_25hz']:.2f} kbps, "
        f"{metrics['entropy_efficiency_pct']}% eff) | val_R2={metrics['val_r2_latent']:.4f}, "
        f"val_MSE={metrics['val_mse']:.4f}, cos={metrics['val_cos']:.4f} ({metrics['train_sec']}s)"
    )
    return model, metrics


def main() -> None:
    import sys

    codi_only = "--codicodec-only" in sys.argv
    torch.manual_seed(42)
    np.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ace_tr = np.load(CACHE_DIR / "acestep_train.npy").reshape(-1, 64)
    ace_va = np.load(CACHE_DIR / "acestep_val.npy").reshape(-1, 64)
    codi_tr = np.load(CACHE_DIR / "codicodec_train.npy").reshape(-1, 512)
    codi_va = np.load(CACHE_DIR / "codicodec_val.npy").reshape(-1, 512)
    dsp_tr = np.load(CACHE_DIR / "dsp_train.npy").reshape(-1, 320)

    summary_path = OUT_DIR / "rebottleneck_summary.json"
    results = json.loads(summary_path.read_text()) if (codi_only and summary_path.exists()) else {}

    if not codi_only:
        # 1. ACE-Step 25 Hz Continuous Nested-Dropout Re-Bottleneck
        ace_ks = [4, 8, 12, 16, 24, 32, 48, 64]
        ace_model, ace_metrics = train_nested(
            "acestep_rebottleneck_cont",
            ace_tr,
            ace_va,
            ks=ace_ks,
            hidden=512,
            n_blocks=4,
            epochs=90,
            batch_size=2048,
            lr=1e-3,
            weight_decay=1e-4,
            device=device,
        )
        torch.save({"state_dict": ace_model.state_dict(), "config": {"dim": 64, "hidden": 512, "n_blocks": 4}}, OUT_DIR / "acestep_rebottleneck_cont.pt")
        results["acestep_rebottleneck_cont"] = ace_metrics

        # 2. ACE-Step 25 Hz FSQ-Quantized Coarse Bottlenecks
        fsq_specs = [
            ("acestep_fsq_4d_0.30kbps", [8, 8, 8, 8]),
            ("acestep_fsq_8d_0.56kbps", [7] * 8),
            ("acestep_fsq_16d_0.93kbps", [5] * 16),
        ]
        results["acestep_fsq"] = {}
        for fname, levels in fsq_specs:
            fmodel, fmetrics = train_fsq(fname, levels, ace_tr, ace_va, epochs=75, batch_size=2048, device=device)
            torch.save({"state_dict": fmodel.state_dict(), "config": {"dim": 64, "levels": levels, "hidden": 512, "n_blocks": 4}}, OUT_DIR / f"{fname}.pt")
            results["acestep_fsq"][fname] = fmetrics

    # 3. CoDiCodec 512D Continuous Nested-Dropout Re-Bottleneck (PCA-initialized residual skip + regularization)
    codi_ks = [32, 64, 96, 128, 192, 256, 384, 512]
    codi_model, codi_metrics = train_nested(
        "codicodec_rebottleneck_cont",
        codi_tr,
        codi_va,
        ks=codi_ks,
        hidden=512,
        n_blocks=2,
        epochs=80,
        batch_size=512,
        lr=5e-4,
        weight_decay=2e-2,
        dropout=0.25,
        input_noise=0.05,
        linear_skip=True,
        early_stop_val=True,
        device=device,
    )
    torch.save(
        {
            "state_dict": codi_model.state_dict(),
            "config": {"dim": 512, "hidden": 512, "n_blocks": 2, "dropout": 0.25, "linear_skip": True},
        },
        OUT_DIR / "codicodec_rebottleneck_cont.pt",
    )
    results["codicodec_rebottleneck_cont"] = codi_metrics

    # 4. CoDiCodec 512D DSP-Guided Nested-Dropout Re-Bottleneck (PCA-residual + DSP loss on h[:128])
    codi_dsp_model, codi_dsp_metrics = train_nested(
        "codicodec_rebottleneck_dsp",
        codi_tr,
        codi_va,
        ks=codi_ks,
        hidden=512,
        n_blocks=2,
        epochs=80,
        batch_size=512,
        lr=5e-4,
        weight_decay=2e-2,
        dropout=0.25,
        input_noise=0.05,
        y_tr_np=dsp_tr,
        aux_k=128,
        aux_weight=0.15,
        linear_skip=True,
        early_stop_val=True,
        device=device,
    )
    torch.save(
        {
            "state_dict": codi_dsp_model.state_dict(),
            "config": {"dim": 512, "hidden": 512, "n_blocks": 2, "dropout": 0.25, "aux_dsp_dim": 320, "aux_k": 128, "linear_skip": True},
        },
        OUT_DIR / "codicodec_rebottleneck_dsp.pt",
    )
    results["codicodec_rebottleneck_dsp"] = codi_dsp_metrics

    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Re-Bottleneck summary to {summary_path}")


if __name__ == "__main__":
    main()
