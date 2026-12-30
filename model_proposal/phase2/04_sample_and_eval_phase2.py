"""Phase 2 — Step 4: Sample ODE & SDE audio from Bidirectional vs. Block-Causal (683 ms) Flow DiTs and evaluate A/B.

Samples on all 6 held-out 30.72 s real music anchors + 3 held-out val tracks under identical 5 Hz semantic tokens:
  - 00_original.wav               (ground-truth real master)
  - 01_oracle_pca256.wav          (ground-truth codi_pca_k256 ceiling with f=0)
  - 02_bidir_ode_cfg1.5.wav       (Model A, 32-step ODE)
  - 03_bidir_sde_cfg1.5.wav       (Model A, 32-step marginal-preserving SDE -> separates stochasticity from causality!)
  - 04_causal_ode_cfg1.5.wav      (Model B, 683 ms sequential causal rollout, 32-step ODE)
  - 05_causal_sde_cfg1.5.wav      (Model B, 683 ms sequential causal rollout, 32-step SDE)
  - 06_bidir_ode_cfg1.0.wav       (Model A, no CFG -> separates CFG flattening!)
  - 07_causal_ode_cfg1.0.wav      (Model B, no CFG)
Plus 3 independent random seeds on amy_winehouse_rehab and killswitch_intro to inspect performance diversity & commitment.
"""

from __future__ import annotations

from importlib import import_module
import json
import math
from pathlib import Path
import sys
import time

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from codec_bench.audio import match_length, save_audio
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter
from codec_bench.types import AudioSignal

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal")))
sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase1")))
sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase2")))

import codicodec_split as cs  # noqa: E402
_m4 = import_module("04_eval_and_decode")
phrasing_and_acoustic_metrics = _m4.phrasing_and_acoustic_metrics
_p2 = import_module("03_train_phase2_dit")
Phase2FlowDiT = _p2.Phase2FlowDiT
CHUNK_SEC = _p2.CHUNK_SEC
SEM_SEC = _p2.SEM_SEC
K_COARSE = _p2.K_COARSE
NULL_SEM_ID = _p2.NULL_SEM_ID

SR = 48000
RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase2_causality")
PREP_DIR = RUN_DIR / "prep"
CKPT_DIR = RUN_DIR / "checkpoints"
OUT_AUDIO = RUN_DIR / "audio"
OUT_PLOTS = RUN_DIR / "plots"


def expressiveness_and_drift_metrics(wav_orig: np.ndarray, wav_gen: np.ndarray, c_real: np.ndarray, c_gen: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Combine phrasing adherence + expressiveness/aliveness distribution stats + 1st-half vs 2nd-half drift."""
    base = phrasing_and_acoustic_metrics(wav_orig, wav_gen, sr)
    ref, gen = match_length(wav_orig, wav_gen)
    ref_m = 0.5 * (ref[0] + ref[1])
    gen_m = 0.5 * (gen[0] + gen[1])

    # 1. Expressive dynamic range (short-term 100 ms RMS dB std & crest factor)
    rms_r = librosa.feature.rms(y=ref_m, frame_length=4800, hop_length=2400)[0]
    rms_g = librosa.feature.rms(y=gen_m, frame_length=4800, hop_length=2400)[0]
    db_r = 20.0 * np.log10(np.maximum(rms_r, 1e-5))
    db_g = 20.0 * np.log10(np.maximum(rms_g, 1e-5))
    dyn_std_ref = float(np.std(db_r))
    dyn_std_gen = float(np.std(db_g))
    crest_ref = float(20.0 * np.log10((np.max(np.abs(ref_m)) + 1e-8) / (np.sqrt(np.mean(ref_m**2)) + 1e-8)))
    crest_gen = float(20.0 * np.log10((np.max(np.abs(gen_m)) + 1e-8) / (np.sqrt(np.mean(gen_m**2)) + 1e-8)))

    # 2. Onset peakiness / transient punch (95th percentile / median onset strength)
    o_r = librosa.onset.onset_strength(y=ref_m, sr=sr, hop_length=512)
    o_g = librosa.onset.onset_strength(y=gen_m, sr=sr, hop_length=512)
    onset_peak_ref = float(np.percentile(o_r, 95) / (np.median(o_r) + 1e-6))
    onset_peak_gen = float(np.percentile(o_g, 95) / (np.median(o_g) + 1e-6))

    # 3. Articulation / spectral movement (mean frame-to-frame Mel delta magnitude)
    mel_r = librosa.power_to_db(librosa.feature.melspectrogram(y=ref_m, sr=sr, n_fft=2048, hop_length=1024, n_mels=64) + 1e-10)
    mel_g = librosa.power_to_db(librosa.feature.melspectrogram(y=gen_m, sr=sr, n_fft=2048, hop_length=1024, n_mels=64) + 1e-10)
    flux_ref = float(np.mean(np.abs(np.diff(mel_r, axis=1))))
    flux_gen = float(np.mean(np.abs(np.diff(mel_g, axis=1))))

    # 4. Latent-space norm & accuracy + temporal drift (first half vs second half MSE)
    lat_mse_1st = float(np.mean((c_gen[: len(c_gen) // 2] - c_real[: len(c_real) // 2]) ** 2))
    lat_mse_2nd = float(np.mean((c_gen[len(c_gen) // 2 :] - c_real[len(c_real) // 2 :]) ** 2))
    lat_std_ratio = float(np.std(c_gen) / (np.std(c_real) + 1e-8))
    lat_cos = float(
        np.mean(
            np.sum(c_gen * c_real, axis=-1)
            / (np.linalg.norm(c_gen, axis=-1) * np.linalg.norm(c_real, axis=-1) + 1e-8)
        )
    )

    base.update({
        "dyn_std_ratio": dyn_std_gen / max(dyn_std_ref, 1e-6),
        "crest_delta_db": crest_gen - crest_ref,
        "onset_peak_ratio": onset_peak_gen / max(onset_peak_ref, 1e-6),
        "mel_flux_ratio": flux_gen / max(flux_ref, 1e-6),
        "lat_std_ratio": lat_std_ratio,
        "lat_cos": lat_cos,
        "lat_mse_1st": lat_mse_1st,
        "lat_mse_2nd": lat_mse_2nd,
        "lat_drift_ratio": lat_mse_2nd / max(lat_mse_1st, 1e-8),
    })
    return base


@torch.inference_mode()
def sample_bidir(
    model: Phase2FlowDiT,
    sem_ids: torch.Tensor,
    n_chunks: int,
    n_steps: int = 32,
    cfg: float = 1.5,
    sde_eta: float = 0.0,
    solver: str = "rk4",
    seed: int = 42,
) -> np.ndarray:
    """Sample complete [n_chunks, 256] sequence bidirectionally via RK4 ODE (8 steps=32 NFE), Euler ODE, or SDE."""
    device = sem_ids.device
    gen = torch.Generator(device=device).manual_seed(seed)
    l_sem = sem_ids.shape[1]
    ac_pos = ((torch.arange(n_chunks, device=device, dtype=torch.float32) + 0.5) * CHUNK_SEC).unsqueeze(0)
    sem_pos = ((torch.arange(l_sem, device=device, dtype=torch.float32) + 0.5) * SEM_SEC).unsqueeze(0)
    sem_valid = torch.ones((1, l_sem), dtype=torch.bool, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sem_h_cond = model.encode_semantics(sem_ids, sem_pos, sem_valid=sem_valid)
        sem_h_uncond = model.encode_semantics(torch.full_like(sem_ids, NULL_SEM_ID), sem_pos, sem_valid=sem_valid) if cfg != 1.0 else None

    def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((1, n_chunks), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_c = model.forward_with_sem(x_in, t_vec, ac_pos, sem_h_cond, sem_pos, self_mask=None, sem_valid=sem_valid).float()
            if cfg != 1.0 and sem_h_uncond is not None:
                v_u = model.forward_with_sem(x_in, t_vec, ac_pos, sem_h_uncond, sem_pos, self_mask=None, sem_valid=sem_valid).float()
                return v_u + cfg * (v_c - v_u)
            return v_c

    x = torch.randn((1, n_chunks, K_COARSE), device=device, generator=gen, dtype=torch.float32)

    if sde_eta == 0.0 and solver == "rk4":
        rk_steps = max(1, n_steps // 4)  # 32 NFE = 8 RK4 steps
        ts = torch.linspace(1.0, 0.0, rk_steps + 1, device=device)
        for step in range(rk_steps):
            t0 = float(ts[step].item())
            t1 = float(ts[step + 1].item())
            h = t0 - t1
            tm = t0 - 0.5 * h
            k1 = _vel(x, t0)
            k2 = _vel(x - 0.5 * h * k1, tm)
            k3 = _vel(x - 0.5 * h * k2, tm)
            k4 = _vel(x - h * k3, t1)
            x = x - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x[0].cpu().numpy()

    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
    for step in range(n_steps):
        t_curr = float(ts[step].item())
        t_next = float(ts[step + 1].item())
        h = t_curr - t_next
        v = _vel(x, t_curr)

        if sde_eta > 0.0 and t_next > 0.0:
            eps_hat = x + (1.0 - t_curr) * v
            drift = v + 0.5 * (sde_eta**2) * (1.0 - t_curr) * eps_hat
            noise_scale = sde_eta * math.sqrt(max(t_curr * (1.0 - t_curr) * h, 0.0))
            z = torch.randn(x.shape, device=device, generator=gen, dtype=torch.float32)
            x = x - h * drift + noise_scale * z
        else:
            x = x - h * v

    return x[0].cpu().numpy()


@torch.inference_mode()
def sample_causal(
    model: Phase2FlowDiT,
    sem_ids: torch.Tensor,
    n_chunks: int,
    n_steps: int = 32,
    cfg: float = 1.5,
    sde_eta: float = 0.0,
    solver: str = "rk4",
    t_hist: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    """Sequential chunk-by-chunk (683 ms) causal rollout via RK4 ODE (32 NFE), Euler ODE, or SDE."""
    device = sem_ids.device
    gen = torch.Generator(device=device).manual_seed(seed)
    l_sem = sem_ids.shape[1]
    ac_pos_all = ((torch.arange(n_chunks, device=device, dtype=torch.float32) + 0.5) * CHUNK_SEC).unsqueeze(0)
    sem_pos = ((torch.arange(l_sem, device=device, dtype=torch.float32) + 0.5) * SEM_SEC).unsqueeze(0)
    sem_valid = torch.ones((1, l_sem), dtype=torch.bool, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sem_h_cond = model.encode_semantics(sem_ids, sem_pos, sem_valid=sem_valid)
        sem_h_uncond = model.encode_semantics(torch.full_like(sem_ids, NULL_SEM_ID), sem_pos, sem_valid=sem_valid) if cfg != 1.0 else None

    committed: list[torch.Tensor] = []

    for i in range(n_chunks):
        idx = torch.arange(i + 1, device=device)
        c_mask = idx[None, :] <= idx[:, None]
        ac_pos = ac_pos_all[:, : i + 1]
        past = torch.cat(committed, dim=1) if committed else None

        def _vel_i(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
            if past is not None:
                x_seq = torch.cat([past, x_cur], dim=1)
                t_vec = torch.cat([
                    torch.full((1, i), t_hist, device=device, dtype=torch.float32),
                    torch.full((1, 1), t_val, device=device, dtype=torch.float32),
                ], dim=1)
            else:
                x_seq = x_cur
                t_vec = torch.full((1, 1), t_val, device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_c = model.forward_with_sem(x_seq, t_vec, ac_pos, sem_h_cond, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                if cfg != 1.0 and sem_h_uncond is not None:
                    v_u = model.forward_with_sem(x_seq, t_vec, ac_pos, sem_h_uncond, sem_pos, self_mask=c_mask, sem_valid=sem_valid)[:, -1:].float()
                    return v_u + cfg * (v_c - v_u)
                return v_c

        x_i = torch.randn((1, 1, K_COARSE), device=device, generator=gen, dtype=torch.float32)
        if sde_eta == 0.0 and solver == "rk4":
            rk_steps = max(1, n_steps // 4)  # 32 NFE = 8 RK4 steps
            ts = torch.linspace(1.0, 0.0, rk_steps + 1, device=device)
            for step in range(rk_steps):
                t0 = float(ts[step].item())
                t1 = float(ts[step + 1].item())
                h = t0 - t1
                tm = t0 - 0.5 * h
                k1 = _vel_i(x_i, t0)
                k2 = _vel_i(x_i - 0.5 * h * k1, tm)
                k3 = _vel_i(x_i - 0.5 * h * k2, tm)
                k4 = _vel_i(x_i - h * k3, t1)
                x_i = x_i - (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
            for step in range(n_steps):
                t_curr = float(ts[step].item())
                t_next = float(ts[step + 1].item())
                h = t_curr - t_next
                v = _vel_i(x_i, t_curr)
                if sde_eta > 0.0 and t_next > 0.0:
                    eps_hat = x_i + (1.0 - t_curr) * v
                    drift = v + 0.5 * (sde_eta**2) * (1.0 - t_curr) * eps_hat
                    noise_scale = sde_eta * math.sqrt(max(t_curr * (1.0 - t_curr) * h, 0.0))
                    z = torch.randn(x_i.shape, device=device, generator=gen, dtype=torch.float32)
                    x_i = x_i - h * drift + noise_scale * z
                else:
                    x_i = x_i - h * v

        committed.append(x_i)

    return torch.cat(committed, dim=1)[0].cpu().numpy()


@torch.inference_mode()
def decode_c256(codi: CoDiCodecAdapter, basis: cs.Split, c256: np.ndarray, device: str = "cuda", seed: int = 42) -> np.ndarray:
    z = basis.join(c256, np.zeros_like(c256))  # [n_chunks, 8, 64]
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    lat = torch.from_numpy(z.astype(np.float32)).to(device)
    dec = codi._encdec.decode(lat, mode="parallel", denoising_steps=5)
    wav = dec.detach().cpu().float().numpy() if isinstance(dec, torch.Tensor) else np.asarray(dec, dtype=np.float32)
    wav = np.squeeze(wav)
    if wav.ndim == 2 and wav.shape[1] == 2 and wav.shape[0] > 2:
        wav = wav.T
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_dit(ckpt_path: Path, centroids: np.ndarray, device: torch.device) -> Phase2FlowDiT:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    m = Phase2FlowDiT(centroids_np=centroids, **ckpt["config"]).to(device)
    m.load_state_dict(ckpt["ema_state_dict"])
    m.eval()
    print(f"Loaded {ckpt_path.name} (step={ckpt['step']}, val_loss={ckpt['val_loss']:.5f})")
    return m


def make_plots(agg: dict, train_b: dict, train_c: dict) -> None:
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # 1. Training & Val loss curves
    ax = axes[0]
    ax.plot([h["step"] for h in train_b["history"]], [h["val_loss"] for h in train_b["history"]], "o-", lw=2.2, label="Bidirectional (Val EMA)")
    ax.plot([h["step"] for h in train_c["history"]], [h["val_loss"] for h in train_c["history"]], "s-", lw=2.2, label="Block-Causal 683ms (Val EMA)")
    ax.plot([h["step"] for h in train_b["history"]], [h["train_loss"] for h in train_b["history"]], "--", alpha=0.55, label="Bidir Train")
    ax.plot([h["step"] for h in train_c["history"]], [h["train_loss"] for h in train_c["history"]], ":", alpha=0.55, label="Causal Train")
    ax.set_xlabel("Step")
    ax.set_ylabel("Flow-Matching Velocity MSE ↓")
    ax.set_title("Phase 2 Training & Held-Out Val Curves")
    ax.legend(fontsize=8)

    # 2. Phrasing & Semantic Adherence across samplers
    ax = axes[1]
    conds = ["01_oracle_pca256", "02_bidir_ode_cfg1.5", "03_bidir_sde_cfg1.5", "04_causal_ode_cfg1.5", "05_causal_sde_cfg1.5"]
    lbls = ["Oracle\nPCA256", "Bidir\nODE", "Bidir\nSDE", "Causal\nODE", "Causal\nSDE"]
    x = np.arange(len(conds))
    w = 0.25
    ax.bar(x - w, [agg[c]["chroma_cos"] for c in conds], w, label="Chroma ↑")
    ax.bar(x, [agg[c]["onset_corr"] for c in conds], w, label="Onset ↑")
    ax.bar(x + w, [agg[c]["rms_env_corr"] for c in conds], w, label="RMS Env ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Correlation / Cosine vs Original ↑")
    ax.set_title("Semantic & Phrasing Adherence (6 Held-Out Clips)")
    ax.legend(fontsize=8)

    # 3. Expressiveness / Aliveness distribution ratios vs Original (1.0 = matches real music!)
    ax = axes[2]
    conds_g = ["02_bidir_ode_cfg1.5", "03_bidir_sde_cfg1.5", "04_causal_ode_cfg1.5", "05_causal_sde_cfg1.5"]
    lbls_g = ["Bidir\nODE", "Bidir\nSDE", "Causal\nODE", "Causal\nSDE"]
    xg = np.arange(len(conds_g))
    ax.axhline(1.0, color="black", ls="--", lw=1.2, label="Real music target (1.0)")
    ax.bar(xg - 0.25, [agg[c]["dyn_std_ratio"] for c in conds_g], 0.25, label="Dynamic Range Ratio")
    ax.bar(xg, [agg[c]["onset_peak_ratio"] for c in conds_g], 0.25, label="Onset Punch Ratio")
    ax.bar(xg + 0.25, [agg[c]["mel_flux_ratio"] for c in conds_g], 0.25, label="Mel Articulation Ratio")
    ax.set_xticks(xg)
    ax.set_xticklabels(lbls_g)
    ax.set_ylabel("Generated / Original Ratio (1.0 = Ideal)")
    ax.set_title("Expressiveness & Aliveness vs. Real Audio")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "phase2_ab_comparison.png")
    plt.close(fig)
    print(f"Saved plot to {OUT_PLOTS / 'phase2_ab_comparison.png'}")


def main() -> None:
    t0 = time.time()
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    centroids = np.load(PREP_DIR / "kmeans_4096.npz")["centroids"]
    basis = cs.Split.load(PREP_DIR / "codi_pca_full.npz")
    eval_clips = torch.load(PREP_DIR / "eval_clips_prepped.pt", map_location="cpu", weights_only=False)

    m_bidir = load_dit(CKPT_DIR / "dit_bidir_best.pt", centroids, device)
    m_causal = load_dit(CKPT_DIR / "dit_causal_best.pt", centroids, device)

    print("Loading frozen CoDiCodec decoder...")
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device=str(device))
    codi.load()

    cond_specs = [
        ("02_bidir_ode_cfg1.5", "bidir", 1.5, 0.0),
        ("03_bidir_sde_cfg1.5", "bidir", 1.5, 0.7),
        ("04_causal_ode_cfg1.5", "causal", 1.5, 0.0),
        ("05_causal_sde_cfg1.5", "causal", 1.5, 0.7),
        ("06_bidir_ode_cfg1.0", "bidir", 1.0, 0.0),
        ("07_causal_ode_cfg1.0", "causal", 1.0, 0.0),
    ]

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}

    for clip_name, item in eval_clips.items():
        print(f"\n=== Sampling & Evaluating: {clip_name} (30.72 s) ===", flush=True)
        clip_dir = OUT_AUDIO / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)

        wav_orig = item["wav_core"]
        c_real = item["c_256"]
        n_chunks = len(c_real)
        sem_ids = torch.from_numpy(item["sem_ids"]).unsqueeze(0).to(device=device, dtype=torch.long)

        save_audio(AudioSignal(waveform=wav_orig, sample_rate=SR, name=clip_name), clip_dir / "00_original.wav")
        wav_oracle = decode_c256(codi, basis, c_real, str(device), seed=42)
        save_audio(AudioSignal(waveform=wav_oracle, sample_rate=SR, name="oracle"), clip_dir / "01_oracle_pca256.wav")

        clip_m = {}
        m_or = expressiveness_and_drift_metrics(wav_orig, wav_oracle, c_real, c_real, SR)
        clip_m["01_oracle_pca256"] = m_or
        print(
            f"  {'01_oracle_pca256':22s} | MR={m_or['mr_stft']:.3f} Phr={m_or['phrasing_score']:.3f} "
            f"[Chr={m_or['chroma_cos']:.3f} Ons={m_or['onset_corr']:.3f} RMS={m_or['rms_env_corr']:.3f}] | "
            f"Dyn={m_or['dyn_std_ratio']:.2f} Punch={m_or['onset_peak_ratio']:.2f} Flux={m_or['mel_flux_ratio']:.2f}"
        )

        for cname, mode, cfg, eta in cond_specs:
            if mode == "bidir":
                c_gen = sample_bidir(m_bidir, sem_ids, n_chunks, n_steps=32, cfg=cfg, sde_eta=eta, seed=101)
            else:
                c_gen = sample_causal(m_causal, sem_ids, n_chunks, n_steps=32, cfg=cfg, sde_eta=eta, t_hist=0.02, seed=101)

            wav_gen = decode_c256(codi, basis, c_gen, str(device), seed=42)
            save_audio(AudioSignal(waveform=wav_gen, sample_rate=SR, name=cname), clip_dir / f"{cname}.wav")
            m = expressiveness_and_drift_metrics(wav_orig, wav_gen, c_real, c_gen, SR)
            clip_m[cname] = m
            print(
                f"  {cname:22s} | MR={m['mr_stft']:.3f} Phr={m['phrasing_score']:.3f} "
                f"[Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} RMS={m['rms_env_corr']:.3f}] | "
                f"Dyn={m['dyn_std_ratio']:.2f} Punch={m['onset_peak_ratio']:.2f} Flux={m['mel_flux_ratio']:.2f} | "
                f"LatCos={m['lat_cos']:.3f} StdR={m['lat_std_ratio']:.2f} Drift={m['lat_drift_ratio']:.2f}"
            )

        # Save 2 extra seeds for diversity check on Amy Winehouse & Killswitch
        if clip_name in ("amy_winehouse_rehab", "killswitch_intro"):
            for s in (202, 303):
                cb = sample_bidir(m_bidir, sem_ids, n_chunks, n_steps=32, cfg=1.5, sde_eta=0.7, seed=s)
                cc = sample_causal(m_causal, sem_ids, n_chunks, n_steps=32, cfg=1.5, sde_eta=0.7, t_hist=0.02, seed=s)
                save_audio(AudioSignal(waveform=decode_c256(codi, basis, cb, str(device), seed=42), sample_rate=SR, name=f"bidir_s{s}"), clip_dir / f"div_bidir_sde_seed{s}.wav")
                save_audio(AudioSignal(waveform=decode_c256(codi, basis, cc, str(device), seed=42), sample_rate=SR, name=f"causal_s{s}"), clip_dir / f"div_causal_sde_seed{s}.wav")

        all_metrics[clip_name] = clip_m

    vocal_clips = ["amy_winehouse_rehab", "alicia_keys_fallin", "childish_gambino_redbone"]
    cnames = list(next(iter(all_metrics.values())).keys())
    mkeys = list(next(iter(next(iter(all_metrics.values())).values())).keys())
    agg_all = {c: {mk: float(np.mean([all_metrics[cl][c][mk] for cl in all_metrics])) for mk in mkeys} for c in cnames}
    agg_voc = {c: {mk: float(np.mean([all_metrics[cl][c][mk] for cl in vocal_clips])) for mk in mkeys} for c in cnames}

    print("\n================ PHASE 2 A/B AGGREGATE (ALL 6 HELD-OUT 30.72 s CLIPS) ================")
    for c in cnames:
        m, mv = agg_all[c], agg_voc[c]
        print(
            f"{c:22s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} | "
            f"Phr={m['phrasing_score']:.3f} (Voc={mv['phrasing_score']:.3f}) "
            f"[Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} RMS={m['rms_env_corr']:.3f}] | "
            f"Dyn={m['dyn_std_ratio']:.2f} Punch={m['onset_peak_ratio']:.2f} Flux={m['mel_flux_ratio']:.2f} | "
            f"LatCos={m['lat_cos']:.3f} Drift={m['lat_drift_ratio']:.2f}"
        )

    train_b = json.loads((CKPT_DIR / "train_bidir_summary.json").read_text())
    train_c = json.loads((CKPT_DIR / "train_causal_summary.json").read_text())
    make_plots(agg_all, train_b, train_c)

    out = {
        "aggregate_all_6": agg_all,
        "aggregate_vocal_3": agg_voc,
        "per_clip": all_metrics,
        "train_bidir": train_b,
        "train_causal": train_c,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RUN_DIR / "phase2_eval_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s! WAVs under {OUT_AUDIO}")


if __name__ == "__main__":
    main()
