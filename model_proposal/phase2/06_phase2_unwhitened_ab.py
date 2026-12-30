"""Phase 2 Clean A/B: Unwhitened Orthogonal PCA-256 (d_model=512, zero rank bottleneck, zero whitening blowup)
conditioned on Continuous 5 Hz MERT-v2-FullSong — Bidirectional vs. Block-Causal (683 ms).

Fixes all three issues found in earlier diagnostics:
  1. Unwhitened orthogonal PCA-256 (exact Phase 1 winner subspace, globally scalar-scaled so high-energy musical
     axes naturally dominate flow-matching MSE instead of being drowned by 15x-amplified noisy axes).
  2. d_model=512 (2x expansion on 256D -> zero rank bottleneck).
  3. GPU-side MERT normalization + noise augmentation (~3x faster training on RTX 5090).

Evaluates on all 6 held-out 30.72 s anchors + 2 held-out in-distribution val tracks (Metal + 2000s Pop/R&B)
across RK4 ODE (CFG 1.5 & 2.5) and marginal-preserving SDE (CFG 2.0).
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codec_bench.audio import load_audio, save_audio
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter
from codec_bench.types import AudioSignal

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal")))
sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase1")))
sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase2")))

import codicodec_split as cs  # noqa: E402
_p2 = import_module("03_train_phase2_dit")
DiTBlock = _p2.DiTBlock
SemanticEncoderBlock = _p2.SemanticEncoderBlock
TimestepEmbedder = _p2.TimestepEmbedder
RMSNorm = _p2.RMSNorm
make_teacher_mask = _p2.make_teacher_mask
sample_logit_normal = _p2.sample_logit_normal
CHUNK_SEC = _p2.CHUNK_SEC
SEM_SEC = _p2.SEM_SEC
CODI_HOP = _p2.CODI_HOP
SEM_HOP = _p2.SEM_HOP
SR = 48000

_e2 = import_module("04_sample_and_eval_phase2")
expressiveness_and_drift_metrics = _e2.expressiveness_and_drift_metrics

K_COARSE = 256
CROP_CHUNKS = 30  # 20.48 s training crops -> generalizes to 30.72 s via continuous-time RoPE
MAX_SEM_LEN = math.ceil(CROP_CHUNKS * CODI_HOP / SEM_HOP) + 1  # 104

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality")
CACHE_DIR = RUN_DIR / "cache"
PREP_DIR = RUN_DIR / "prep"
OUT_DIR = RUN_DIR / "unwhitened_ab"


class UnwhitenedFlowDiT(nn.Module):
    """45M-param Flow DiT (d_model=512, 10 layers) for Unwhitened Orthogonal PCA-256 + Continuous 5 Hz MERT-v2."""

    def __init__(
        self,
        latent_dim: int = K_COARSE,
        sem_dim: int = 1024,
        d_model: int = 512,
        n_layers: int = 10,
        n_heads: int = 8,
        ffn_hidden: int = 1536,
        n_sem_layers: int = 2,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.null_sem = nn.Parameter(torch.zeros(1, 1, sem_dim))
        self.sem_in = nn.Sequential(
            nn.LayerNorm(sem_dim),
            nn.Linear(sem_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.sem_blocks = nn.ModuleList([
            SemanticEncoderBlock(d_model, n_heads, ffn_hidden, dropout=dropout) for _ in range(n_sem_layers)
        ])
        self.t_embed = TimestepEmbedder(d_model)
        self.x_in = nn.Linear(latent_dim, d_model)
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, ffn_hidden, dropout=dropout) for _ in range(n_layers)
        ])
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.final_norm = RMSNorm(d_model)
        self.x_out = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def encode_sem(self, sem_vec: torch.Tensor, sem_pos: torch.Tensor, sem_valid: torch.Tensor | None = None) -> torch.Tensor:
        h = self.sem_in(sem_vec)
        for blk in self.sem_blocks:
            h = blk(h, sem_pos, key_valid=sem_valid)
        return h

    def forward_with_sem(
        self,
        x_ac: torch.Tensor,
        t_ac: torch.Tensor,
        ac_pos: torch.Tensor,
        sem_h: torch.Tensor,
        sem_pos: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        sem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.x_in(x_ac)
        t_emb = self.t_embed(t_ac)
        for blk in self.blocks:
            h = blk(h, t_emb, ac_pos, sem_h, sem_pos, self_mask=self_mask, sem_valid=sem_valid)
        shift, scale = self.final_ada(t_emb).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.x_out(h)


def compute_orthogonal_pca256(codi_tr_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit exact orthogonal (UNWHITENED) PCA-256 on full training chunks.

    Returns (mean [512], U_256 [512, 256], scalar_gstd, eigvals [512]).
    Projection:  c = ((z - mean) @ U_256) / scalar_gstd
    Inverse:     z = (c * scalar_gstd) @ U_256.T + mean
    """
    n = len(codi_tr_f16)
    sx = np.zeros(512, dtype=np.float64)
    xx = np.zeros((512, 512), dtype=np.float64)
    for i in range(0, n, 20000):
        xb = codi_tr_f16[i : i + 20000].astype(np.float64)
        sx += xb.sum(axis=0)
        xx += xb.T @ xb
    mean = sx / n
    cov = xx / n - np.outer(mean, mean)
    eig, vec = np.linalg.eigh((cov + cov.T) * 0.5)
    eig, vec = eig[::-1], vec[:, ::-1]
    u256 = vec[:, :K_COARSE].astype(np.float32)
    # Exact RMS across the 256 orthogonal coordinates = sqrt(mean(eig[:256]))
    gstd = float(np.sqrt(np.mean(np.maximum(eig[:K_COARSE], 0.0))))
    return mean.astype(np.float32), u256, gstd, eig.astype(np.float32)


def project_orth256(codi_f16: np.ndarray, mean: np.ndarray, u256: np.ndarray, gstd: float) -> np.ndarray:
    out = np.empty((len(codi_f16), K_COARSE), dtype=np.float16)
    for i in range(0, len(codi_f16), 20000):
        xb = codi_f16[i : i + 20000].astype(np.float32)
        out[i : i + 20000] = (((xb - mean) @ u256) / gstd).astype(np.float16)
    return out


class FastGPUSampler:
    """Fast GPU-accelerated batch sampler (transfers raw float16 slices and normalizes/jitters on GPU)."""

    def __init__(self, c_orth_f16: np.ndarray, mert_f16: np.ndarray, tracks: list[dict], crop_chunks: int = CROP_CHUNKS) -> None:
        self.c = c_orth_f16
        self.mert = mert_f16
        self.tracks = [t for t in tracks if t["n_chunks"] >= crop_chunks]
        self.crop_chunks = crop_chunks
        weights = np.array([t["n_chunks"] - crop_chunks + 1 for t in self.tracks], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.ac_pos_base = (np.arange(crop_chunks, dtype=np.float32) + 0.5) * CHUNK_SEC

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device, cfg_drop: float = 0.10, sem_noise: float = 0.06):
        t_idxs = rng.choice(len(self.tracks), size=batch_size, p=self.probs)
        c_np = np.empty((batch_size, self.crop_chunks, K_COARSE), dtype=np.float16)
        m_np = np.zeros((batch_size, MAX_SEM_LEN, 1024), dtype=np.float16)
        s_pos = np.zeros((batch_size, MAX_SEM_LEN), dtype=np.float32)
        s_val = np.zeros((batch_size, MAX_SEM_LEN), dtype=bool)
        uncond = rng.random(batch_size) < cfg_drop

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            c_rel = int(rng.integers(0, tr["n_chunks"] - self.crop_chunks + 1))
            c_abs = tr["chunk_start"] + c_rel
            c_np[b] = self.c[c_abs : c_abs + self.crop_chunks]

            start_samp = c_rel * int(CODI_HOP)
            end_samp = (c_rel + self.crop_chunks) * int(CODI_HOP)
            sem_first = start_samp // int(SEM_HOP)
            sem_end = min(tr["n_sem"], math.ceil(end_samp / SEM_HOP))
            m = min(MAX_SEM_LEN, sem_end - sem_first)

            if not uncond[b]:
                s_abs = tr["sem_start"] + sem_first
                m_np[b, :m] = self.mert[s_abs : s_abs + m]
            s_pos[b, :m] = ((sem_first + np.arange(m, dtype=np.float32) + 0.5) * SEM_HOP - start_samp) / SR
            s_val[b, :m] = True

        # Transfer compact float16 to GPU and normalize + add jitter on GPU (0.05 ms!)
        c_t = torch.from_numpy(c_np).to(device=device, dtype=torch.float32, non_blocking=True)
        m_t = torch.from_numpy(m_np).to(device=device, dtype=torch.float32, non_blocking=True)
        m_t = F.normalize(m_t, dim=-1) * math.sqrt(1024.0)
        if sem_noise > 0.0:
            m_t = m_t + torch.randn_like(m_t) * sem_noise

        ac_p = torch.from_numpy(np.broadcast_to(self.ac_pos_base[None, :], (batch_size, self.crop_chunks)).copy()).to(device, non_blocking=True)
        sp_t = torch.from_numpy(s_pos).to(device, non_blocking=True)
        sv_t = torch.from_numpy(s_val).to(device, non_blocking=True)
        un_t = torch.from_numpy(uncond).to(device, non_blocking=True)
        return c_t, ac_p, m_t, sp_t, sv_t, un_t


def compute_loss(model: UnwhitenedFlowDiT, mode: str, c0, ac_p, sv, sp, sval, uncond, t_mask, det_eval=False):
    b, n_c, _ = c0.shape
    if uncond.any():
        sv = sv.clone()
        sv[uncond] = model.null_sem.to(sv.dtype).expand(int(uncond.sum()), sv.shape[1], -1)
    sem_h = model.encode_sem(sv, sp, sem_valid=sval)
    eps = torch.randn_like(c0)

    if mode == "bidir":
        t = sample_logit_normal((b, 1), c0.device).expand(b, n_c)
        x_t = (1.0 - t.unsqueeze(-1)) * c0 + t.unsqueeze(-1) * eps
        v_pred = model.forward_with_sem(x_t, t, ac_p, sem_h, sp, self_mask=None, sem_valid=sval)
        return F.mse_loss(v_pred, eps - c0)
    else:
        t_noisy = sample_logit_normal((b, n_c), c0.device)
        x_noisy = (1.0 - t_noisy.unsqueeze(-1)) * c0 + t_noisy.unsqueeze(-1) * eps
        if det_eval:
            t_clean = torch.zeros((b, n_c), device=c0.device)
            x_clean = c0
        else:
            use_n = (torch.rand((b, 1), device=c0.device) < 0.75).float()
            t_clean = torch.rand((b, n_c), device=c0.device) * 0.08 * use_n
            x_clean = (1.0 - t_clean.unsqueeze(-1)) * c0 + t_clean.unsqueeze(-1) * torch.randn_like(c0)
        x_in = torch.cat([x_clean, x_noisy], dim=1)
        t_in = torch.cat([t_clean, t_noisy], dim=1)
        pos_in = torch.cat([ac_p, ac_p], dim=1)
        v_all = model.forward_with_sem(x_in, t_in, pos_in, sem_h, sp, self_mask=t_mask, sem_valid=sval)
        return F.mse_loss(v_all[:, n_c:], eps - c0)


@torch.inference_mode()
def sample_model(
    model: UnwhitenedFlowDiT,
    mode: str,
    mert_5hz: np.ndarray,
    n_chunks: int,
    cfg: float = 2.0,
    sde_eta: float = 0.0,
    nfe: int = 32,
    t_hist: float = 0.02,
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    gen = torch.Generator(device=device).manual_seed(seed)
    sv = torch.from_numpy(mert_5hz.astype(np.float32)).unsqueeze(0).to(device)
    sv = F.normalize(sv, dim=-1) * math.sqrt(1024.0)
    l_sem = sv.shape[1]
    ac_pos_all = ((torch.arange(n_chunks, device=device, dtype=torch.float32) + 0.5) * CHUNK_SEC).unsqueeze(0)
    sem_pos = ((torch.arange(l_sem, device=device, dtype=torch.float32) + 0.5) * SEM_SEC).unsqueeze(0)
    sem_valid = torch.ones((1, l_sem), dtype=torch.bool, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sem_h_c = model.encode_sem(sv, sem_pos, sem_valid=sem_valid)
        sem_h_u = model.encode_sem(model.null_sem.expand(1, l_sem, -1), sem_pos, sem_valid=sem_valid) if cfg != 1.0 else None

    if mode == "bidir":
        def _vel(x_in, t_val):
            tv = torch.full((1, n_chunks), t_val, device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vc = model.forward_with_sem(x_in, tv, ac_pos_all, sem_h_c, sem_pos, self_mask=None, sem_valid=sem_valid).float()
                if cfg != 1.0 and sem_h_u is not None:
                    vu = model.forward_with_sem(x_in, tv, ac_pos_all, sem_h_u, sem_pos, self_mask=None, sem_valid=sem_valid).float()
                    return vu + cfg * (vc - vu)
                return vc

        x = torch.randn((1, n_chunks, K_COARSE), device=device, generator=gen, dtype=torch.float32)
        if sde_eta == 0.0:
            rk_steps = max(1, nfe // 4)
            ts = torch.linspace(1.0, 0.0, rk_steps + 1, device=device)
            for s in range(rk_steps):
                t0, t1 = float(ts[s]), float(ts[s + 1])
                h, tm = t0 - t1, t0 - 0.5 * (t0 - t1)
                k1 = _vel(x, t0)
                k2 = _vel(x - 0.5 * h * k1, tm)
                k3 = _vel(x - 0.5 * h * k2, tm)
                k4 = _vel(x - h * k3, t1)
                x = x - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            ts = torch.linspace(1.0, 0.0, nfe + 1, device=device)
            for s in range(nfe):
                t0, t1 = float(ts[s]), float(ts[s + 1])
                h = t0 - t1
                v = _vel(x, t0)
                if t1 > 0.0:
                    eps_hat = x + (1.0 - t0) * v
                    drift = v + 0.5 * (sde_eta**2) * (1.0 - t0) * eps_hat
                    z = torch.randn(x.shape, device=device, generator=gen, dtype=torch.float32)
                    x = x - h * drift + sde_eta * math.sqrt(max(t0 * (1.0 - t0) * h, 0.0)) * z
                else:
                    x = x - h * v
        return x[0].cpu().numpy()
    else:
        committed = []
        for i in range(n_chunks):
            idx = torch.arange(i + 1, device=device)
            c_mask = idx[None, :] <= idx[:, None]
            ac_pos = ac_pos_all[:, : i + 1]
            past = torch.cat(committed, dim=1) if committed else None

            def _vel_i(x_cur, t_val):
                if past is not None:
                    xs = torch.cat([past, x_cur], dim=1)
                    tv = torch.cat([torch.full((1, i), t_hist, device=device), torch.full((1, 1), t_val, device=device)], dim=1)
                else:
                    xs = x_cur
                    tv = torch.full((1, 1), t_val, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vc = model.forward_with_sem(xs, tv, ac_pos, sem_h_c, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                    if cfg != 1.0 and sem_h_u is not None:
                        vu = model.forward_with_sem(xs, tv, ac_pos, sem_h_u, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                        return vu + cfg * (vc - vu)
                    return vc

            xi = torch.randn((1, 1, K_COARSE), device=device, generator=gen, dtype=torch.float32)
            if sde_eta == 0.0:
                rk_steps = max(1, nfe // 4)
                ts = torch.linspace(1.0, 0.0, rk_steps + 1, device=device)
                for s in range(rk_steps):
                    t0, t1 = float(ts[s]), float(ts[s + 1])
                    h, tm = t0 - t1, t0 - 0.5 * (t0 - t1)
                    k1 = _vel_i(xi, t0)
                    k2 = _vel_i(xi - 0.5 * h * k1, tm)
                    k3 = _vel_i(xi - 0.5 * h * k2, tm)
                    k4 = _vel_i(xi - h * k3, t1)
                    xi = xi - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                ts = torch.linspace(1.0, 0.0, nfe + 1, device=device)
                for s in range(nfe):
                    t0, t1 = float(ts[s]), float(ts[s + 1])
                    h = t0 - t1
                    v = _vel_i(xi, t0)
                    if t1 > 0.0:
                        eps_hat = xi + (1.0 - t0) * v
                        drift = v + 0.5 * (sde_eta**2) * (1.0 - t0) * eps_hat
                        z = torch.randn(xi.shape, device=device, generator=gen, dtype=torch.float32)
                        xi = xi - h * drift + sde_eta * math.sqrt(max(t0 * (1.0 - t0) * h, 0.0)) * z
                    else:
                        xi = xi - h * v
            committed.append(xi)
        return torch.cat(committed, dim=1)[0].cpu().numpy()


@torch.inference_mode()
def decode_orth256(codi: CoDiCodecAdapter, c_orth: np.ndarray, mean: np.ndarray, u256: np.ndarray, gstd: float, device: str = "cuda", seed: int = 42) -> np.ndarray:
    z_512 = (c_orth.astype(np.float32) * gstd) @ u256.T + mean
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lat = torch.from_numpy(z_512.reshape(-1, 8, 64).astype(np.float32)).to(device)
    dec = codi._encdec.decode(lat, mode="parallel", denoising_steps=5)
    wav = dec.detach().cpu().float().numpy() if isinstance(dec, torch.Tensor) else np.asarray(dec, dtype=np.float32)
    wav = np.squeeze(wav)
    if wav.ndim == 2 and wav.shape[1] == 2 and wav.shape[0] > 2:
        wav = wav.T
    return np.ascontiguousarray(wav, dtype=np.float32)


def train_model(mode: str, tr_samp: FastGPUSampler, va_samp: FastGPUSampler, steps: int = 12000, batch_size: int = 64, lr: float = 3e-4, device: torch.device = torch.device("cuda")) -> tuple[UnwhitenedFlowDiT, dict]:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = {
        "latent_dim": K_COARSE,
        "sem_dim": 1024,
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "ffn_hidden": 1536,
        "n_sem_layers": 2,
        "dropout": 0.10,
    }
    model = UnwhitenedFlowDiT(**cfg).to(device)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n================ Training Unwhitened PCA-256 DiT [{mode.upper()}] ({n_p:.2f}M params, max {steps} steps, B={batch_size}) ================", flush=True)

    t_mask = make_teacher_mask(CROP_CHUNKS, device) if mode == "causal" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2, betas=(0.9, 0.95))
    warmup = 400
    def _lrs(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lrs)
    rng = np.random.default_rng(42)

    best_val, best_step, no_imp = float("inf"), 0, 0
    best_state = None
    history = []
    tr_ema = 0.0

    for step in range(1, steps + 1):
        model.train()
        c0, ac_p, sv, sp, sval, uncond = tr_samp.sample_batch(batch_size, rng, device, cfg_drop=0.10, sem_noise=0.06)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_loss(model, mode, c0, ac_p, sv, sp, sval, uncond, t_mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = min(0.9985, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1.0 - decay)

        lv = float(loss.item())
        tr_ema = lv if step == 1 else 0.98 * tr_ema + 0.02 * lv

        if step % 500 == 0 or step == steps:
            ema.eval()
            vrng = np.random.default_rng(12345)
            torch.manual_seed(12345)
            vls = []
            with torch.no_grad():
                for _ in range(16):
                    vc0, vac, vsv, vsp, vsval, vun = va_samp.sample_batch(32, vrng, device, cfg_drop=0.0, sem_noise=0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        vl = compute_loss(ema, mode, vc0, vac, vsv, vsp, vsval, vun, t_mask, det_eval=True)
                    vls.append(float(vl.item()))
            vl_mean = float(np.mean(vls))
            elapsed = time.time() - t0
            history.append({"step": step, "train_loss": round(tr_ema, 5), "val_loss": round(vl_mean, 5), "elapsed_sec": round(elapsed, 1)})
            flag = ""
            if vl_mean < best_val - 4e-4:
                best_val, best_step, no_imp = vl_mean, step, 0
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                flag = " *BEST*"
            else:
                no_imp += 1
            print(f"  [{mode:6s}] step {step:5d}/{steps} ({elapsed:5.1f}s) | tr={tr_ema:.4f} | val_ema={vl_mean:.4f} | lr={sched.get_last_lr()[0]:.2e}{flag}", flush=True)
            if no_imp >= 6 and step >= 3000:
                print(f"  [{mode:6s}] Early stopping at step {step} (best {best_val:.5f} @ {best_step}).", flush=True)
                break

    ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"mode": mode, "config": cfg, "best_val": best_val, "best_step": best_step, "ema_state_dict": best_state}, ckpt_dir / f"dit_{mode}_best.pt")
    summary = {"mode": mode, "params_m": round(n_p, 2), "best_val_loss": round(best_val, 5), "best_step": best_step, "elapsed_sec": round(time.time() - t0, 1), "history": history}
    return ema, summary


def pick_val_eval_clips(manifest: dict, codi_va: np.ndarray, mert_va: np.ndarray, mean: np.ndarray, u256: np.ndarray, gstd: float) -> dict:
    """Pick 2 clean held-out IN-DISTRIBUTION val tracks (1 Metal/Hard Rock + 1 2000s Pop/R&B) for 30.72 s eval."""
    chosen = {}
    targets = [
        ("val_metal_id", "2010s Metal & Hard Rock"),
        ("val_pop2000s_id", "Remember... the 2000s"),
    ]
    for label, substr in targets:
        for tr in manifest["val"]:
            if substr in tr["collection"] and tr["n_chunks"] >= 90:
                c_rel = 30  # start at ~20.5 s into track (past intro)
                n_c = 45    # 30.72 s
                c_abs = tr["chunk_start"] + c_rel
                z_512 = codi_va[c_abs : c_abs + n_c].astype(np.float32)
                c_orth = (((z_512 - mean) @ u256) / gstd).astype(np.float32)

                start_samp = c_rel * int(CODI_HOP)
                end_samp = (c_rel + n_c) * int(CODI_HOP)
                sem_first = start_samp // int(SEM_HOP)
                sem_end = min(tr["n_sem"], math.ceil(end_samp / SEM_HOP))
                s_abs = tr["sem_start"] + sem_first
                mert_slice = mert_va[s_abs : s_abs + (sem_end - sem_first)].astype(np.float32)

                sig = load_audio(tr["path"], target_sr=SR, offset_sec=start_samp / SR, max_duration_sec=(n_c * CODI_HOP) / SR + 0.1, force_stereo=True)
                wav_core = sig.waveform[:, : n_c * int(CODI_HOP)]
                chosen[label] = {
                    "path": tr["path"],
                    "title": Path(tr["path"]).stem,
                    "wav_core": wav_core,
                    "codi_512": z_512,
                    "c_orth": c_orth,
                    "mert_5hz": mert_slice,
                }
                print(f"  Added held-out in-distribution val clip [{label}]: {Path(tr['path']).name}")
                break
    return chosen


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    codi_tr = np.load(CACHE_DIR / "codi_train.npy")
    codi_va = np.load(CACHE_DIR / "codi_val.npy")
    mert_tr = np.load(CACHE_DIR / "mert_train.npy")
    mert_va = np.load(CACHE_DIR / "mert_val.npy")

    print("Computing exact UNWHITENED orthogonal PCA-256 basis...")
    mean, u256, gstd, eig = compute_orthogonal_pca256(codi_tr)
    np.savez(OUT_DIR / "orth_pca256.npz", mean=mean, u256=u256, gstd=np.array([gstd], dtype=np.float32), eigvals=eig)
    print(f"Orthogonal PCA-256: gstd={gstd:.4f}, eig[0]/eig[255]={eig[0]/eig[255]:.1f}x (preserved naturally!)")

    c_tr = project_orth256(codi_tr, mean, u256, gstd)
    c_va = project_orth256(codi_va, mean, u256, gstd)
    tr_samp = FastGPUSampler(c_tr, mert_tr, manifest["train"], crop_chunks=CROP_CHUNKS)
    va_samp = FastGPUSampler(c_va, mert_va, manifest["val"], crop_chunks=CROP_CHUNKS)

    ema_bidir, sum_bidir = train_model("bidir", tr_samp, va_samp, steps=12000, batch_size=64, lr=3e-4, device=device)
    ema_causal, sum_causal = train_model("causal", tr_samp, va_samp, steps=12000, batch_size=64, lr=3e-4, device=device)

    # Assemble 6 held-out anchors + 2 held-out in-distribution val clips
    eval_raw = torch.load(PREP_DIR / "eval_clips_prepped.pt", map_location="cpu", weights_only=False)
    eval_suite = {}
    for name, item in eval_raw.items():
        z_512 = item["codi_512"].astype(np.float32)
        eval_suite[name] = {
            "path": item["path"],
            "title": name,
            "wav_core": item["wav_core"],
            "codi_512": z_512,
            "c_orth": (((z_512 - mean) @ u256) / gstd).astype(np.float32),
            "mert_5hz": item["mert_5hz"].astype(np.float32),
        }
    eval_suite.update(pick_val_eval_clips(manifest, codi_va, mert_va, mean, u256, gstd))

    print("\nLoading frozen CoDiCodec decoder for A/B audio synthesis...")
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device="cuda")
    codi.load()

    cond_specs = [
        ("02_bidir_rk4_cfg1.5", "bidir", 1.5, 0.0),
        ("03_bidir_rk4_cfg2.5", "bidir", 2.5, 0.0),
        ("04_bidir_sde_cfg2.0", "bidir", 2.0, 0.7),
        ("05_causal_rk4_cfg1.5", "causal", 1.5, 0.0),
        ("06_causal_rk4_cfg2.5", "causal", 2.5, 0.0),
        ("07_causal_sde_cfg2.0", "causal", 2.0, 0.7),
    ]

    audio_root = OUT_DIR / "audio"
    all_metrics = {}
    for clip_name, item in eval_suite.items():
        print(f"\n=== Sampling & Evaluating: {clip_name} ({item['title']}, 30.72 s) ===", flush=True)
        cdir = audio_root / clip_name
        cdir.mkdir(parents=True, exist_ok=True)
        wav_orig = item["wav_core"]
        c_real = item["c_orth"]
        n_c = len(c_real)

        save_audio(AudioSignal(waveform=wav_orig, sample_rate=SR, name=clip_name), cdir / "00_original.wav")
        wav_or = decode_orth256(codi, c_real, mean, u256, gstd, "cuda", seed=42)
        save_audio(AudioSignal(waveform=wav_or, sample_rate=SR, name="oracle"), cdir / "01_oracle_pca256.wav")

        clip_m = {}
        m_or = expressiveness_and_drift_metrics(wav_orig, wav_or, c_real, c_real, SR)
        clip_m["01_oracle_pca256"] = m_or
        print(
            f"  {'01_oracle_pca256':22s} | MR={m_or['mr_stft']:.3f} Mel={m_or['mel_l1_db']:.2f} "
            f"Chr={m_or['chroma_cos']:.3f} Ons={m_or['onset_corr']:.3f} RMS={m_or['rms_env_corr']:.3f} | "
            f"Dyn={m_or['dyn_std_ratio']:.2f} Punch={m_or['onset_peak_ratio']:.2f}"
        )

        for cname, mode, cfg_w, eta in cond_specs:
            ema = ema_bidir if mode == "bidir" else ema_causal
            c_gen = sample_model(ema, mode, item["mert_5hz"], n_c, cfg=cfg_w, sde_eta=eta, nfe=32, t_hist=0.02, seed=101, device=device)
            wav_gen = decode_orth256(codi, c_gen, mean, u256, gstd, "cuda", seed=42)
            save_audio(AudioSignal(waveform=wav_gen, sample_rate=SR, name=cname), cdir / f"{cname}.wav")

            m = expressiveness_and_drift_metrics(wav_orig, wav_gen, c_real, c_gen, SR)
            # Add per-band PCA correlations on unwhitened coords
            m["r_0_16"] = float(np.corrcoef(c_real[:, :16].ravel(), c_gen[:, :16].ravel())[0, 1])
            m["r_16_32"] = float(np.corrcoef(c_real[:, 16:32].ravel(), c_gen[:, 16:32].ravel())[0, 1])
            m["r_32_64"] = float(np.corrcoef(c_real[:, 32:64].ravel(), c_gen[:, 32:64].ravel())[0, 1])
            m["r_64_256"] = float(np.corrcoef(c_real[:, 64:].ravel(), c_gen[:, 64:].ravel())[0, 1])
            clip_m[cname] = m
            print(
                f"  {cname:22s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} "
                f"Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} RMS={m['rms_env_corr']:.3f} | "
                f"Dyn={m['dyn_std_ratio']:.2f} Punch={m['onset_peak_ratio']:.2f} | "
                f"r[0:16]={m['r_0_16']:.3f} [16:32]={m['r_16_32']:.3f} Drift={m['lat_drift_ratio']:.2f}"
            )
        all_metrics[clip_name] = clip_m

    cnames = list(next(iter(all_metrics.values())).keys())
    mkeys = list(next(iter(next(iter(all_metrics.values())).values())).keys())
    agg_all = {
        c: {mk: float(np.mean([all_metrics[cl][c][mk] for cl in all_metrics if mk in all_metrics[cl][c]])) for mk in mkeys if mk in all_metrics[next(iter(all_metrics))][c]}
        for c in cnames
    }

    print("\n================ UNWHITENED PCA-256 A/B AGGREGATE (ALL 8 HELD-OUT 30.72 s CLIPS) ================")
    for c in cnames:
        m = agg_all[c]
        r_str = f"r[0:16]={m['r_0_16']:.3f} [16:32]={m['r_16_32']:.3f}" if "r_0_16" in m else "oracle             "
        print(
            f"{c:22s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} | "
            f"Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} RMS={m['rms_env_corr']:.3f} | "
            f"Dyn={m['dyn_std_ratio']:.2f} Punch={m['onset_peak_ratio']:.2f} | {r_str} | Drift={m['lat_drift_ratio']:.2f}"
        )

    # Save diagnostic plot
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    ax = axes[0]
    ax.plot([h["step"] for h in sum_bidir["history"]], [h["val_loss"] for h in sum_bidir["history"]], "o-", lw=2.2, label="Bidir Val EMA")
    ax.plot([h["step"] for h in sum_causal["history"]], [h["val_loss"] for h in sum_causal["history"]], "s-", lw=2.2, label="Causal 683ms Val EMA")
    ax.plot([h["step"] for h in sum_bidir["history"]], [h["train_loss"] for h in sum_bidir["history"]], "--", alpha=0.5, label="Bidir Train")
    ax.plot([h["step"] for h in sum_causal["history"]], [h["train_loss"] for h in sum_causal["history"]], ":", alpha=0.5, label="Causal Train")
    ax.set_xlabel("Step"); ax.set_ylabel("Unwhitened PCA-256 Velocity MSE ↓")
    ax.set_title("Unwhitened PCA-256 Training (45M DiT)"); ax.legend(fontsize=8)

    ax = axes[1]
    cs_plot = ["01_oracle_pca256", "02_bidir_rk4_cfg1.5", "03_bidir_rk4_cfg2.5", "04_bidir_sde_cfg2.0", "05_causal_rk4_cfg1.5", "06_causal_rk4_cfg2.5", "07_causal_sde_cfg2.0"]
    lbls = ["Oracle", "B-1.5", "B-2.5", "B-SDE", "C-1.5", "C-2.5", "C-SDE"]
    x = np.arange(len(cs_plot)); w = 0.25
    ax.bar(x - w, [agg_all[c]["chroma_cos"] for c in cs_plot], w, label="Chroma ↑")
    ax.bar(x, [agg_all[c]["onset_corr"] for c in cs_plot], w, label="Onset ↑")
    ax.bar(x + w, [agg_all[c]["rms_env_corr"] for c in cs_plot], w, label="RMS Env ↑")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("Score vs Original ↑"); ax.set_title("Adherence (8 Held-Out 30.7s Tracks)"); ax.legend(fontsize=8)

    ax = axes[2]
    cs_g = cs_plot[1:]; lbls_g = lbls[1:]; xg = np.arange(len(cs_g))
    ax.axhline(1.0, color="black", ls="--", lw=1.2, label="Real music (1.0)")
    ax.bar(xg - 0.25, [agg_all[c]["dyn_std_ratio"] for c in cs_g], 0.25, label="Dynamic Range Ratio")
    ax.bar(xg, [agg_all[c]["onset_peak_ratio"] for c in cs_g], 0.25, label="Onset Punch Ratio")
    ax.bar(xg + 0.25, [agg_all[c]["r_0_16"] for c in cs_g], 0.25, label="Top-16 PCA Corr r")
    ax.set_xticks(xg); ax.set_xticklabels(lbls_g, fontsize=8.5)
    ax.set_ylabel("Ratio / Correlation"); ax.set_title("Expressiveness & Top-16 PCA Lock"); ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "unwhitened_ab_comparison.png")
    plt.close(fig)

    out = {
        "train_bidir": sum_bidir,
        "train_causal": sum_causal,
        "aggregate_all_8": agg_all,
        "per_clip": all_metrics,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "unwhitened_ab_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL DONE in {time.time() - t_all:.1f}s! WAVs saved to {audio_root}")


if __name__ == "__main__":
    main()
