"""Step 3b (Refiner V2): Train the Shortcut-Proof Identity-Preserving Bidirectional CoDiCodec Flow Refiner.

Differences vs V1 (strictly controlled):
  1. Uses V2 shortcut-proof degraded inputs (45% pure-mono / mono-HF, 45% poisoned-Side noise+phase smear, 10% stereo-intact).
  2. Slightly stronger regularization (`dropout=0.10`, `weight_decay=0.03`, `25%` latent jitter) to prevent V1's step>4k overfit.
  3. Tracks `val_mono_mse`, `val_poison_mse`, and `val_clean_id_mse` separately every 500 steps.
"""

from __future__ import annotations

from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/refiner_pilot")))
_m3 = importlib.import_module("03_train_refiner")
CoDiCodecRefinerDiT = _m3.CoDiCodecRefinerDiT
sample_logit_normal = _m3.sample_logit_normal
update_ema = _m3.update_ema

V1_CACHE = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")
V2_CACHE = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache_v2")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/checkpoints_v2")


@torch.no_grad()
def evaluate_val_v2(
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
    # Even indices = pure_mono_dry, Odd indices = flash_poison
    sums = {"mono": 0.0, "poison": 0.0, "noprof": 0.0, "clean_id": 0.0}
    cnts = {"mono": 0, "poison": 0, "noprof": 0, "clean_id": 0}

    for i0 in range(0, N, bs):
        zc = val_zc[i0 : i0 + bs].to(device, dtype=torch.float32)
        zd = val_zd[i0 : i0 + bs].to(device, dtype=torch.float32)
        ac = val_ac[i0 : i0 + bs].to(device, dtype=torch.float32)
        B = zc.shape[0]
        t = torch.linspace(0.1, 0.9, B, device=device)
        eps = torch.randn(zc.shape, generator=g, device=device, dtype=torch.float32)
        x_t = (1.0 - t.view(B, 1, 1, 1)) * eps + t.view(B, 1, 1, 1) * zc
        v_star = zc - eps
        ones = torch.ones(B, device=device)
        zeros = torch.zeros(B, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_dp = model(x_t, zd, t, ac, ones, ones).float()
            v_dn = model(x_t, zd, t, ac, zeros, ones).float()
            v_id = model(x_t, zc, t, ac, ones, ones).float()

        per_item = (v_dp - v_star).pow(2).mean(dim=(1, 2, 3))
        for j in range(B):
            gidx = i0 + j
            key = "mono" if (gidx % 2 == 0) else "poison"
            sums[key] += float(per_item[j].item())
            cnts[key] += 1
        sums["noprof"] += float(F.mse_loss(v_dn, v_star, reduction="sum").item())
        cnts["noprof"] += zc.numel()
        sums["clean_id"] += float(F.mse_loss(v_id, v_star, reduction="sum").item())
        cnts["clean_id"] += zc.numel()

    model.train()
    mono_mse = sums["mono"] / max(1, cnts["mono"])
    pois_mse = sums["poison"] / max(1, cnts["poison"])
    return {
        "val_mono_mse": mono_mse,
        "val_poison_mse": pois_mse,
        "val_deg_avg_mse": 0.5 * (mono_mse + pois_mse),
        "val_deg_noprof_mse": sums["noprof"] / max(1, cnts["noprof"]),
        "val_clean_id_mse": sums["clean_id"] / max(1, cnts["clean_id"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    np.random.seed(42)

    stats = json.loads((V1_CACHE / "cache_stats.json").read_text())
    z_mean = float(stats["z_mean"])
    z_std = float(stats["z_std"])
    a_mean = np.array(stats["a_mean"], dtype=np.float32)
    a_std = np.array(stats["a_std"], dtype=np.float32)

    print("Loading V1 clean + V2 shortcut-proof degraded latents...")
    tr_zc = torch.from_numpy((np.load(V1_CACHE / "train_z_clean.npy").astype(np.float32) - z_mean) / z_std)
    tr_zd = torch.from_numpy((np.load(V2_CACHE / "train_z_deg.npy").astype(np.float32) - z_mean) / z_std)
    tr_ac = torch.from_numpy((np.load(V1_CACHE / "train_a_clean.npy").astype(np.float32) - a_mean) / a_std)

    va_zc = torch.from_numpy((np.load(V1_CACHE / "val_z_clean.npy").astype(np.float32) - z_mean) / z_std)
    va_zd = torch.from_numpy((np.load(V2_CACHE / "val_z_deg.npy").astype(np.float32) - z_mean) / z_std)
    va_ac = torch.from_numpy((np.load(V1_CACHE / "val_a_clean.npy").astype(np.float32) - a_mean) / a_std)

    N_tr, T_full, S, D = tr_zc.shape
    device = torch.device("cuda")
    cfg = dict(latent_dim=64, n_slots=8, acoustic_dim=9, d_model=512, n_layers=12, n_heads=8, ffn_dim=1536, dropout=0.10)
    model = CoDiCodecRefinerDiT(**cfg).to(device)
    ema = deepcopy(model).eval()
    print(f"CoDiCodecRefinerDiT V2: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    total_steps = 6000
    batch_size = 32
    crop_chunks = 24
    base_lr = 3e-4
    warmup_steps = 400

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.03)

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

        # 15% clean identity pairs
        id_mask = (torch.rand(batch_size, device=device) < 0.15).view(batch_size, 1, 1, 1)
        z_in = torch.where(id_mask, zc, zd)

        # 25% mild latent-noise jitter on z_in (robustness to OOD Flash/Suno latents)
        jn_mask = (torch.rand(batch_size, device=device) < 0.25).view(batch_size, 1, 1, 1)
        sigma = (0.02 + 0.12 * torch.rand(batch_size, device=device)).view(batch_size, 1, 1, 1)
        z_in = torch.where(jn_mask, z_in + sigma * torch.randn_like(z_in), z_in)

        # Conditioning dropout: 8% full uncond, 25% profile-only dropout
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
            vm = evaluate_val_v2(ema, va_zc, va_zd, va_ac, device)
            dt = time.perf_counter() - t0
            lr_now = sched.get_last_lr()[0]
            rec = {"step": step, "elapsed_s": round(dt, 1), "lr": lr_now, "train_mse": avg_tr, **vm}
            history.append(rec)
            print(
                f"step {step:5d}/{total_steps} ({dt:5.1f}s) | tr={avg_tr:.4f} | "
                f"mono={vm['val_mono_mse']:.4f} | poison={vm['val_poison_mse']:.4f} | "
                f"noprof={vm['val_deg_noprof_mse']:.4f} | clean_id={vm['val_clean_id_mse']:.4f}"
            )
            if vm["val_deg_avg_mse"] < best_val:
                best_val = vm["val_deg_avg_mse"]
                torch.save(
                    {"step": step, "cfg": cfg, "stats": stats, "ema_state": ema.state_dict(), "val_metrics": vm},
                    OUT_DIR / "refiner_v2_best.pt",
                )

    torch.save(
        {"step": total_steps, "cfg": cfg, "stats": stats, "ema_state": ema.state_dict()},
        OUT_DIR / "refiner_v2_final.pt",
    )
    (OUT_DIR / "train_history_v2.json").write_text(json.dumps(history, indent=2))
    print(f"V2 training complete in {time.perf_counter()-t0:.1f}s. Best val_deg_avg_mse = {best_val:.4f}")


if __name__ == "__main__":
    main()
