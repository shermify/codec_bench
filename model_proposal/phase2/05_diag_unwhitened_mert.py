"""Phase 2 Diagnostic: Unwhitened raw CoDiCodec [512] + Continuous 5 Hz MERT-v2 (removes BOTH whitening noise blowup & K-means loss).

Trains a 24.7M Bidirectional Flow DiT in ~2.5 min on our already-cached 32-hour corpus, measures exact
per-PCA-band Pearson r vs the earlier whitened+KMeans run, and decodes held-out eval + in-distribution val clips.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codec_bench.audio import save_audio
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

_m4 = import_module("04_eval_and_decode")
phrasing_and_acoustic_metrics = _m4.phrasing_and_acoustic_metrics

CROP_CHUNKS = 30
MAX_SEM_LEN = math.ceil(CROP_CHUNKS * CODI_HOP / SEM_HOP) + 1

RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality")
CACHE_DIR = RUN_DIR / "cache"
PREP_DIR = RUN_DIR / "prep"
DIAG_DIR = RUN_DIR / "diag_unwhitened"


class ContinuousCondFlowDiT(nn.Module):
    """Flow DiT operating on raw unwhitened 512D CoDiCodec (globally scalar-scaled) conditioned on continuous 5 Hz MERT-v2."""

    def __init__(
        self,
        latent_dim: int = 512,
        sem_dim: int = 1024,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        ffn_hidden: int = 1024,
        n_sem_layers: int = 1,
        dropout: float = 0.15,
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


class RawContSampler:
    def __init__(self, codi: np.ndarray, mert: np.ndarray, tracks: list[dict], z_mean: np.ndarray, z_gstd: float, crop_chunks: int = CROP_CHUNKS) -> None:
        self.codi = codi
        self.mert = mert
        self.tracks = [t for t in tracks if t["n_chunks"] >= crop_chunks]
        self.z_mean = z_mean.astype(np.float32)
        self.z_gstd = float(z_gstd)
        self.crop_chunks = crop_chunks
        weights = np.array([t["n_chunks"] - crop_chunks + 1 for t in self.tracks], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.ac_pos_base = (np.arange(crop_chunks, dtype=np.float32) + 0.5) * CHUNK_SEC

    def sample_batch(self, batch_size: int, rng: np.random.Generator, cfg_drop: float = 0.10, sem_noise: float = 0.08):
        t_idxs = rng.choice(len(self.tracks), size=batch_size, p=self.probs)
        z_batch = np.empty((batch_size, self.crop_chunks, 512), dtype=np.float32)
        s_vec = np.zeros((batch_size, MAX_SEM_LEN, 1024), dtype=np.float32)
        s_pos = np.zeros((batch_size, MAX_SEM_LEN), dtype=np.float32)
        s_val = np.zeros((batch_size, MAX_SEM_LEN), dtype=bool)
        is_uncond = np.zeros(batch_size, dtype=bool)

        for b, ti in enumerate(t_idxs):
            tr = self.tracks[ti]
            c_rel = int(rng.integers(0, tr["n_chunks"] - self.crop_chunks + 1))
            c_abs = tr["chunk_start"] + c_rel
            z_raw = self.codi[c_abs : c_abs + self.crop_chunks].astype(np.float32)
            # Scalar global standardization ONLY -> preserves exact natural PCA eigenvalue weighting!
            z_batch[b] = (z_raw - self.z_mean) / self.z_gstd

            start_samp = c_rel * int(CODI_HOP)
            end_samp = (c_rel + self.crop_chunks) * int(CODI_HOP)
            sem_first = start_samp // int(SEM_HOP)
            sem_end = min(tr["n_sem"], math.ceil(end_samp / SEM_HOP))
            m = min(MAX_SEM_LEN, sem_end - sem_first)

            s_abs = tr["sem_start"] + sem_first
            if rng.random() < cfg_drop:
                is_uncond[b] = True
            else:
                v = self.mert[s_abs : s_abs + m].astype(np.float32)
                v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6) * math.sqrt(1024.0)
                if sem_noise > 0.0:
                    v = v + rng.normal(0.0, sem_noise, size=v.shape).astype(np.float32)
                s_vec[b, :m] = v
            s_pos[b, :m] = ((sem_first + np.arange(m, dtype=np.float32) + 0.5) * SEM_HOP - start_samp) / SR
            s_val[b, :m] = True

        ac_pos = np.broadcast_to(self.ac_pos_base[None, :], (batch_size, self.crop_chunks)).copy()
        return z_batch, ac_pos, s_vec, s_pos, s_val, is_uncond


def step_loss(model: ContinuousCondFlowDiT, mode: str, z0, ac_pos, s_vec, s_pos, s_val, is_uncond, t_mask, det_eval=False):
    b, n_c, _ = z0.shape
    if is_uncond.any():
        s_vec = s_vec.clone()
        s_vec[is_uncond] = model.null_sem.to(s_vec.dtype).expand(int(is_uncond.sum()), s_vec.shape[1], -1)
    sem_h = model.encode_sem(s_vec, s_pos, sem_valid=s_val)
    eps = torch.randn_like(z0)
    if mode == "bidir":
        t = sample_logit_normal((b, 1), z0.device).expand(b, n_c)
        x_t = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * eps
        v_pred = model.forward_with_sem(x_t, t, ac_pos, sem_h, s_pos, self_mask=None, sem_valid=s_val)
        return F.mse_loss(v_pred, eps - z0)
    else:
        t_noisy = sample_logit_normal((b, n_c), z0.device)
        x_noisy = (1.0 - t_noisy.unsqueeze(-1)) * z0 + t_noisy.unsqueeze(-1) * eps
        if det_eval:
            t_clean = torch.zeros((b, n_c), device=z0.device)
            x_clean = z0
        else:
            use_n = (torch.rand((b, 1), device=z0.device) < 0.75).float()
            t_clean = torch.rand((b, n_c), device=z0.device) * 0.08 * use_n
            x_clean = (1.0 - t_clean.unsqueeze(-1)) * z0 + t_clean.unsqueeze(-1) * torch.randn_like(z0)
        x_in = torch.cat([x_clean, x_noisy], dim=1)
        t_in = torch.cat([t_clean, t_noisy], dim=1)
        pos_in = torch.cat([ac_pos, ac_pos], dim=1)
        v_all = model.forward_with_sem(x_in, t_in, pos_in, sem_h, s_pos, self_mask=t_mask, sem_valid=s_val)
        return F.mse_loss(v_all[:, n_c:], eps - z0)


@torch.inference_mode()
def sample_rk4(model: ContinuousCondFlowDiT, mode: str, mert_5hz: np.ndarray, n_chunks: int, cfg: float = 1.5, nfe: int = 32, seed: int = 101, device="cuda") -> np.ndarray:
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    v_np = mert_5hz.astype(np.float32)
    v_np = v_np / (np.linalg.norm(v_np, axis=-1, keepdims=True) + 1e-6) * math.sqrt(1024.0)
    s_vec = torch.from_numpy(v_np).unsqueeze(0).to(dev)
    l_sem = s_vec.shape[1]
    ac_pos_all = ((torch.arange(n_chunks, device=dev, dtype=torch.float32) + 0.5) * CHUNK_SEC).unsqueeze(0)
    sem_pos = ((torch.arange(l_sem, device=dev, dtype=torch.float32) + 0.5) * SEM_SEC).unsqueeze(0)
    sem_valid = torch.ones((1, l_sem), dtype=torch.bool, device=dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sem_h_c = model.encode_sem(s_vec, sem_pos, sem_valid=sem_valid)
        sem_h_u = model.encode_sem(model.null_sem.expand(1, l_sem, -1), sem_pos, sem_valid=sem_valid) if cfg != 1.0 else None

    rk_steps = max(1, nfe // 4)
    ts = torch.linspace(1.0, 0.0, rk_steps + 1, device=dev)

    if mode == "bidir":
        def _vel(x_in, t_val):
            tv = torch.full((1, n_chunks), t_val, device=dev, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vc = model.forward_with_sem(x_in, tv, ac_pos_all, sem_h_c, sem_pos, self_mask=None, sem_valid=sem_valid).float()
                if cfg != 1.0 and sem_h_u is not None:
                    vu = model.forward_with_sem(x_in, tv, ac_pos_all, sem_h_u, sem_pos, self_mask=None, sem_valid=sem_valid).float()
                    return vu + cfg * (vc - vu)
                return vc
        x = torch.randn((1, n_chunks, 512), device=dev, generator=gen, dtype=torch.float32)
        for s in range(rk_steps):
            t0, t1 = float(ts[s]), float(ts[s + 1])
            h, tm = t0 - t1, t0 - 0.5 * (t0 - t1)
            k1 = _vel(x, t0)
            k2 = _vel(x - 0.5 * h * k1, tm)
            k3 = _vel(x - 0.5 * h * k2, tm)
            k4 = _vel(x - h * k3, t1)
            x = x - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x[0].cpu().numpy()
    else:
        committed = []
        for i in range(n_chunks):
            idx = torch.arange(i + 1, device=dev)
            c_mask = idx[None, :] <= idx[:, None]
            ac_pos = ac_pos_all[:, : i + 1]
            past = torch.cat(committed, dim=1) if committed else None
            def _vel_i(x_cur, t_val):
                if past is not None:
                    xs = torch.cat([past, x_cur], dim=1)
                    tv = torch.cat([torch.full((1, i), 0.02, device=dev), torch.full((1, 1), t_val, device=dev)], dim=1)
                else:
                    xs = x_cur
                    tv = torch.full((1, 1), t_val, device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vc = model.forward_with_sem(xs, tv, ac_pos, sem_h_c, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                    if cfg != 1.0 and sem_h_u is not None:
                        vu = model.forward_with_sem(xs, tv, ac_pos, sem_h_u, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                        return vu + cfg * (vc - vu)
                    return vc
            xi = torch.randn((1, 1, 512), device=dev, generator=gen, dtype=torch.float32)
            for s in range(rk_steps):
                t0, t1 = float(ts[s]), float(ts[s + 1])
                h, tm = t0 - t1, t0 - 0.5 * (t0 - t1)
                k1 = _vel_i(xi, t0)
                k2 = _vel_i(xi - 0.5 * h * k1, tm)
                k3 = _vel_i(xi - 0.5 * h * k2, tm)
                k4 = _vel_i(xi - h * k3, t1)
                xi = xi - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            committed.append(xi)
        return torch.cat(committed, dim=1)[0].cpu().numpy()


@torch.inference_mode()
def decode_raw(codi: CoDiCodecAdapter, z_512: np.ndarray, device: str = "cuda", seed: int = 42) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lat = torch.from_numpy(z_512.reshape(-1, 8, 64).astype(np.float32)).to(device)
    dec = codi._encdec.decode(lat, mode="parallel", denoising_steps=5)
    wav = dec.detach().cpu().float().numpy() if isinstance(dec, torch.Tensor) else np.asarray(dec, dtype=np.float32)
    wav = np.squeeze(wav)
    if wav.ndim == 2 and wav.shape[1] == 2 and wav.shape[0] > 2:
        wav = wav.T
    return np.ascontiguousarray(wav, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bidir", "causal", "both"], default="bidir")
    parser.add_argument("--steps", type=int, default=6000)
    args = parser.parse_args()

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    codi_tr = np.load(CACHE_DIR / "codi_train.npy")
    codi_va = np.load(CACHE_DIR / "codi_val.npy")
    mert_tr = np.load(CACHE_DIR / "mert_train.npy")
    mert_va = np.load(CACHE_DIR / "mert_val.npy")

    # Compute exact scalar global std (NO per-axis whitening!)
    z_mean = codi_tr.astype(np.float64).mean(axis=0).astype(np.float32)
    z_gstd = float(np.sqrt(np.mean((codi_tr.astype(np.float32) - z_mean) ** 2)))
    print(f"Unwhitened CoDiCodec 512D: global_std={z_gstd:.4f} (preserving natural PCA energy weighting!)")

    tr_samp = RawContSampler(codi_tr, mert_tr, manifest["train"], z_mean, z_gstd)
    va_samp = RawContSampler(codi_va, mert_va, manifest["val"], z_mean, z_gstd)
    basis = cs.Split.load(PREP_DIR / "codi_pca_full.npz")
    eval_clips = torch.load(PREP_DIR / "eval_clips_prepped.pt", map_location="cpu", weights_only=False)

    modes = ["bidir", "causal"] if args.mode == "both" else [args.mode]
    trained_emas = {}

    for mode in modes:
        t0 = time.time()
        model = ContinuousCondFlowDiT(latent_dim=512, sem_dim=1024, d_model=384, n_layers=8, n_heads=6, ffn_hidden=1024, n_sem_layers=1, dropout=0.15).to(device)
        ema = deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        n_p = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"\n=== Training Unwhitened+ContMERT [{mode.upper()}] ({n_p:.2f}M params, max {args.steps} steps) ===", flush=True)

        t_mask = make_teacher_mask(CROP_CHUNKS, device) if mode == "causal" else None
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)
        rng = np.random.default_rng(42)

        best_val, best_step, no_imp = float("inf"), 0, 0
        best_state = None
        tr_ema = 0.0

        for step in range(1, args.steps + 1):
            model.train()
            z0, ac_p, sv, sp, sval, uncond = tr_samp.sample_batch(64, rng, cfg_drop=0.10, sem_noise=0.08)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = step_loss(
                    model, mode,
                    torch.from_numpy(z0).to(device),
                    torch.from_numpy(ac_p).to(device),
                    torch.from_numpy(sv).to(device),
                    torch.from_numpy(sp).to(device),
                    torch.from_numpy(sval).to(device),
                    torch.from_numpy(uncond).to(device),
                    t_mask,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            decay = min(0.998, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1.0 - decay)

            lv = float(loss.item())
            tr_ema = lv if step == 1 else 0.98 * tr_ema + 0.02 * lv

            if step % 250 == 0 or step == args.steps:
                ema.eval()
                vrng = np.random.default_rng(12345)
                torch.manual_seed(12345)
                vlosses = []
                with torch.no_grad():
                    for _ in range(16):
                        vz0, vac, vsv, vsp, vsval, vun = va_samp.sample_batch(32, vrng, cfg_drop=0.0, sem_noise=0.0)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vl = step_loss(
                                ema, mode,
                                torch.from_numpy(vz0).to(device),
                                torch.from_numpy(vac).to(device),
                                torch.from_numpy(vsv).to(device),
                                torch.from_numpy(vsp).to(device),
                                torch.from_numpy(vsval).to(device),
                                torch.from_numpy(vun).to(device),
                                t_mask, det_eval=True,
                            )
                        vlosses.append(float(vl.item()))
                vl_mean = float(np.mean(vlosses))
                flag = ""
                if vl_mean < best_val - 5e-4:
                    best_val, best_step, no_imp = vl_mean, step, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                    flag = " *BEST*"
                else:
                    no_imp += 1
                print(f"  [{mode:6s}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | tr={tr_ema:.4f} | val_ema={vl_mean:.4f}{flag}", flush=True)
                if no_imp >= 6 and step >= 1500:
                    print(f"  [{mode:6s}] Early stopping at step {step} (best {best_val:.4f} @ {best_step}).", flush=True)
                    break

        ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save({"mode": mode, "best_val": best_val, "best_step": best_step, "ema_state_dict": best_state, "z_mean": z_mean, "z_gstd": z_gstd}, DIAG_DIR / f"unwhitened_{mode}_best.pt")
        trained_emas[mode] = ema

    # Decode & diagnose per-PCA-band r on 4 key eval clips + 2 held-out in-distribution val clips!
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device="cuda")
    codi.load()

    test_clips = ["killswitch_intro", "ghost_chorus", "amy_winehouse_rehab", "alicia_keys_fallin"]
    out_audio = DIAG_DIR / "audio"
    out_audio.mkdir(parents=True, exist_ok=True)

    for mode, ema in trained_emas.items():
        print(f"\n=== Diagnostic Eval [{mode.upper()}] (Unwhitened 512D + Continuous 5 Hz MERT-v2) ===")
        for cname in test_clips:
            item = eval_clips[cname]
            z_real = item["codi_512"]  # [45, 512]
            z_norm_gen = sample_rk4(ema, mode, item["mert_5hz"], len(z_real), cfg=1.5, nfe=32, seed=101)
            z_gen = z_norm_gen * z_gstd + z_mean

            # Project BOTH into the same whitened PCA basis to compare per-band Pearson r apples-to-apples!
            h_real = (z_real.astype(np.float64) - basis.mean) @ basis.analysis
            h_gen = (z_gen.astype(np.float64) - basis.mean) @ basis.analysis
            band_rs = []
            for lo, hi in [(0, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]:
                r = float(np.corrcoef(h_real[:, lo:hi].ravel(), h_gen[:, lo:hi].ravel())[0, 1])
                band_rs.append(f"[{lo}:{hi}]={r:.3f}")

            wav_gen = decode_raw(codi, z_gen, "cuda", seed=42)
            save_audio(AudioSignal(waveform=wav_gen, sample_rate=SR, name=f"{cname}_{mode}"), out_audio / f"{cname}_{mode}_unwhitened.wav")
            m = phrasing_and_acoustic_metrics(item["wav_core"], wav_gen, SR)
            print(
                f"  {cname:22s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} "
                f"Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} RMS={m['rms_env_corr']:.3f} | "
                f"PCA r: {' '.join(band_rs)}"
            )


if __name__ == "__main__":
    main()
