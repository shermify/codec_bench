"""Phase 1 — Step 4: Decode all bottleneck variants on 6 held-out listening clips and compute phrasing + acoustic metrics.

Outputs:
  - runs/phase1_bottleneck/audio/<clip_name>/*.wav  (24-bit 48 kHz listening comparisons)
  - runs/phase1_bottleneck/eval_metrics.json        (MR-STFT, Mel-L1, Chroma, Onset, RMS env, Mid prosody, HF texture)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import librosa
import numpy as np
import torch

from codec_bench.audio import match_length, save_audio
from codec_bench.codecs.acestep_vae import ACEStepVAEAdapter
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter
from codec_bench.metrics.spectral import mr_stft_metrics
from codec_bench.types import AudioSignal

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal")))
sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase1")))
import codicodec_split as cs  # noqa: E402
from importlib import import_module

_m3 = import_module("03_train_rebottlenecks")
NestedReBottleneck = _m3.NestedReBottleneck
FSQReBottleneck = _m3.FSQReBottleneck

SR = 48000
RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
CACHE_DIR = RUN_DIR / "cache"
LIN_DIR = RUN_DIR / "linear_audit"
MOD_DIR = RUN_DIR / "models"
AUDIO_DIR = RUN_DIR / "audio"


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def phrasing_and_acoustic_metrics(ref: np.ndarray, est: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Compute acoustic fidelity (MR-STFT, Mel-L1) + musical phrasing metrics (chroma, onset, dynamics, mid vs HF)."""
    ref, est = match_length(ref, est)
    spec = mr_stft_metrics(ref, est, sr)

    ref_m = 0.5 * (ref[0] + ref[1])
    est_m = 0.5 * (est[0] + est[1])

    # 1. Chroma cosine similarity (melodic/harmonic contour)
    hop = 1024  # ~21.3 ms
    c_ref = librosa.feature.chroma_stft(y=ref_m, sr=sr, n_fft=4096, hop_length=hop)
    c_est = librosa.feature.chroma_stft(y=est_m, sr=sr, n_fft=4096, hop_length=hop)
    t = min(c_ref.shape[1], c_est.shape[1])
    c_ref, c_est = c_ref[:, :t], c_est[:, :t]
    nr = np.linalg.norm(c_ref, axis=0)
    ne = np.linalg.norm(c_est, axis=0)
    active = nr > 1e-4
    chroma_cos = float(np.mean(np.sum(c_ref[:, active] * c_est[:, active], axis=0) / (nr[active] * ne[active] + 1e-8))) if np.any(active) else 0.0

    # 2. Onset-strength envelope correlation (pick attacks, groove, rhythmic phrasing)
    o_ref = librosa.onset.onset_strength(y=ref_m, sr=sr, hop_length=512)
    o_est = librosa.onset.onset_strength(y=est_m, sr=sr, hop_length=512)
    onset_corr = _pearson(o_ref, o_est)

    # 3. Short-term RMS envelope correlation (phrase dynamics & swells, ~42 ms frames)
    rms_ref = librosa.feature.rms(y=ref_m, frame_length=2048, hop_length=1024)[0]
    rms_est = librosa.feature.rms(y=est_m, frame_length=2048, hop_length=1024)[0]
    rms_db_ref = 20.0 * np.log10(np.maximum(rms_ref, 1e-5))
    rms_db_est = 20.0 * np.log10(np.maximum(rms_est, 1e-5))
    rms_env_corr = _pearson(rms_db_ref, rms_db_est)

    # 4. Band-separated log-Mel correlation:
    #    - Mid/Vocal Prosody band (250 Hz - 3.5 kHz)
    #    - High-frequency Texture/Air band (4 kHz - 16 kHz)
    m_ref = librosa.feature.melspectrogram(y=ref_m, sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=20.0, fmax=20000.0)
    m_est = librosa.feature.melspectrogram(y=est_m, sr=sr, n_fft=2048, hop_length=512, n_mels=128, fmin=20.0, fmax=20000.0)
    mel_freqs = librosa.mel_frequencies(n_mels=128, fmin=20.0, fmax=20000.0)
    db_r = 10.0 * np.log10(np.maximum(m_ref, 1e-10))
    db_e = 10.0 * np.log10(np.maximum(m_est, 1e-10))

    mid_mask = (mel_freqs >= 250.0) & (mel_freqs <= 3500.0)
    hf_mask = (mel_freqs >= 4000.0) & (mel_freqs <= 16000.0)

    mid_prosody_corr = _pearson(db_r[mid_mask], db_e[mid_mask])
    hf_texture_corr = _pearson(db_r[hf_mask], db_e[hf_mask])
    mid_mel_l1 = float(np.mean(np.abs(db_r[mid_mask] - db_e[mid_mask])))
    hf_mel_l1 = float(np.mean(np.abs(db_r[hf_mask] - db_e[hf_mask])))

    # 5. Stereo width preservation (mid/side energy diff)
    ref_s = 0.5 * (ref[0] - ref[1])
    est_s = 0.5 * (est[0] - est[1])
    sm_ref = 10.0 * np.log10((np.mean(ref_s**2) + 1e-12) / (np.mean(ref_m**2) + 1e-12))
    sm_est = 10.0 * np.log10((np.mean(est_s**2) + 1e-12) / (np.mean(est_m**2) + 1e-12))

    # Composite phrasing score (mean of chroma, onset, rms_env, mid_prosody)
    phrasing_score = float(np.mean([chroma_cos, onset_corr, rms_env_corr, mid_prosody_corr]))

    return {
        "mr_stft": float(spec["mr_stft_combined"]),
        "mel_l1_db": float(spec["mel_l1_db"]),
        "chroma_cos": chroma_cos,
        "onset_corr": onset_corr,
        "rms_env_corr": rms_env_corr,
        "mid_prosody_corr": mid_prosody_corr,
        "hf_texture_corr": hf_texture_corr,
        "mid_mel_l1_db": mid_mel_l1,
        "hf_mel_l1_db": hf_mel_l1,
        "stereo_sm_delta_db": float(sm_est - sm_ref),
        "phrasing_score": phrasing_score,
    }


@torch.inference_mode()
def decode_acestep(vae: ACEStepVAEAdapter, z_t64: np.ndarray, device: str = "cuda") -> np.ndarray:
    """z_t64: [T, 64] -> stereo wav [2, T*1920]."""
    z = torch.from_numpy(z_t64.T).unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 64, T]
    wav = vae._vae.decode(z, return_dict=True).sample[0].detach().cpu().float().numpy()
    return wav


@torch.inference_mode()
def decode_codicodec(codi: CoDiCodecAdapter, z_c864: np.ndarray, device: str = "cuda", seed: int = 42) -> np.ndarray:
    """z_c864: [n_chunks, 8, 64] -> stereo wav [2, T]. Fixed seed across all variants for clean comparison."""
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    lat = torch.from_numpy(z_c864.astype(np.float32)).to(device)
    dec = codi._encdec.decode(lat, mode="parallel", denoising_steps=5)
    wav = dec.detach().cpu().float().numpy() if isinstance(dec, torch.Tensor) else np.asarray(dec, dtype=np.float32)
    wav = np.squeeze(wav)
    if wav.ndim == 2 and wav.shape[1] == 2 and wav.shape[0] > 2:
        wav = wav.T
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_nested(path: Path, device: str) -> NestedReBottleneck:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    m = NestedReBottleneck(**ckpt["config"]).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def load_fsq(path: Path, device: str) -> FSQReBottleneck:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    m = FSQReBottleneck(**ckpt["config"]).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    eval_clips = torch.load(CACHE_DIR / "eval_clips.pt", map_location="cpu", weights_only=False)

    # Load frozen codecs
    print("Loading ACE-Step 1.5 VAE and CoDiCodec...")
    acestep = ACEStepVAEAdapter(device=device)
    acestep.load()
    codi = CoDiCodecAdapter(discrete=False, mode="parallel", device=device)
    codi.load()

    # Load linear bases
    ace_pca = np.load(LIN_DIR / "acestep_pca.npz")
    ace_pca_mean, ace_pca_vec = ace_pca["mean"], ace_pca["eigvecs"]

    codi_pca = cs.Split.load(LIN_DIR / "codicodec_pca_floor1e-6.npz")
    codi_rrr_1e6 = cs.Split.load(LIN_DIR / "codicodec_rrr_floor1e-6.npz")
    codi_rrr_1e2 = cs.Split.load(LIN_DIR / "codicodec_rrr_floor1e-2.npz")

    # Load trained Re-Bottlenecks & FSQ models
    ace_rb = load_nested(MOD_DIR / "acestep_rebottleneck_cont.pt", device)
    ace_fsqs = {
        "ace_fsq_0.30kbps_4d": load_fsq(MOD_DIR / "acestep_fsq_4d_0.30kbps.pt", device),
        "ace_fsq_0.56kbps_8d": load_fsq(MOD_DIR / "acestep_fsq_8d_0.56kbps.pt", device),
        "ace_fsq_0.93kbps_16d": load_fsq(MOD_DIR / "acestep_fsq_16d_0.93kbps.pt", device),
    }
    codi_rb = load_nested(MOD_DIR / "codicodec_rebottleneck_cont.pt", device)
    codi_rb_dsp = load_nested(MOD_DIR / "codicodec_rebottleneck_dsp.pt", device)

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}

    for clip_name, item in eval_clips.items():
        print(f"\n=== Evaluating & decoding: {clip_name} ===")
        clip_dir = AUDIO_DIR / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)
        wav_orig = item["wav_core"]  # [2, 983040]
        save_audio(AudioSignal(waveform=wav_orig, sample_rate=SR, name=clip_name), clip_dir / "00_original.wav")

        z_ace = item["acestep"]      # [512, 64]
        z_codi = item["codicodec"]   # [30, 8, 64]
        z_ace_t = torch.from_numpy(z_ace).to(device=device, dtype=torch.float32)
        z_codi_flat_t = torch.from_numpy(z_codi.reshape(-1, 512)).to(device=device, dtype=torch.float32)

        variants: list[tuple[str, np.ndarray]] = []

        # --- ACE-Step VAE variants ---
        variants.append(("ace_00_full_64d", decode_acestep(acestep, z_ace, device)))
        z_ace_c = z_ace.astype(np.float64) - ace_pca_mean
        proj = z_ace_c @ ace_pca_vec
        for k in (8, 16, 32):
            rec = (proj[:, :k] @ ace_pca_vec[:, :k].T + ace_pca_mean).astype(np.float32)
            variants.append((f"ace_pca_k{k:02d}", decode_acestep(acestep, rec, device)))
        with torch.inference_mode():
            for k in (4, 8, 12, 16, 24, 32, 64):
                rec = ace_rb.reconstruct_k(z_ace_t, k).cpu().numpy()
                variants.append((f"ace_rebottleneck_k{k:02d}", decode_acestep(acestep, rec, device)))
            for fname, fmod in ace_fsqs.items():
                rec, _, _ = fmod(z_ace_t)
                variants.append((fname, decode_acestep(acestep, rec.cpu().numpy(), device)))

        # --- CoDiCodec variants ---
        variants.append(("codi_00_full_512d", decode_codicodec(codi, z_codi, device)))
        for k in (64, 128, 256):
            c, f = codi_pca.split(z_codi, k=k)
            rec = codi_pca.join(c, f * 0.0)
            variants.append((f"codi_pca_k{k:03d}", decode_codicodec(codi, rec, device)))
        for k in (64, 128, 256):
            c, f = codi_rrr_1e6.split(z_codi, k=k)
            rec = codi_rrr_1e6.join(c, f * 0.0)
            variants.append((f"codi_rrr_1e-6_k{k:03d}", decode_codicodec(codi, rec, device)))
        c, f = codi_rrr_1e2.split(z_codi, k=128)
        variants.append(("codi_rrr_1e-2_k128", decode_codicodec(codi, codi_rrr_1e2.join(c, f * 0.0), device)))
        with torch.inference_mode():
            for k in (64, 128, 256, 512):
                rec = codi_rb.reconstruct_k(z_codi_flat_t, k).cpu().numpy().reshape(-1, 8, 64)
                variants.append((f"codi_rebottleneck_k{k:03d}", decode_codicodec(codi, rec, device)))
            rec_dsp = codi_rb_dsp.reconstruct_k(z_codi_flat_t, 128).cpu().numpy().reshape(-1, 8, 64)
            variants.append(("codi_rebottleneck_dsp_k128", decode_codicodec(codi, rec_dsp, device)))

        clip_metrics = {}
        for vname, wav_est in variants:
            save_audio(AudioSignal(waveform=wav_est, sample_rate=SR, name=vname), clip_dir / f"{vname}.wav")
            m = phrasing_and_acoustic_metrics(wav_orig, wav_est, SR)
            clip_metrics[vname] = m
            print(
                f"  {vname:27s} | MR-STFT={m['mr_stft']:.3f} MelL1={m['mel_l1_db']:.2f} | "
                f"Phrasing={m['phrasing_score']:.3f} (Chroma={m['chroma_cos']:.3f} Onset={m['onset_corr']:.3f} "
                f"RMS={m['rms_env_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}) | HF={m['hf_texture_corr']:.3f}"
            )
        all_metrics[clip_name] = clip_metrics

    # Aggregate mean across all 6 clips + mean across the 3 vocal clips
    vocal_clips = ["amy_winehouse_rehab", "alicia_keys_fallin", "childish_gambino_redbone"]
    variant_names = list(next(iter(all_metrics.values())).keys())
    metric_keys = list(next(iter(next(iter(all_metrics.values())).values())).keys())

    agg_all = {}
    agg_vocal = {}
    for vname in variant_names:
        agg_all[vname] = {mk: float(np.mean([all_metrics[c][vname][mk] for c in all_metrics])) for mk in metric_keys}
        agg_vocal[vname] = {mk: float(np.mean([all_metrics[c][vname][mk] for c in vocal_clips])) for mk in metric_keys}

    out = {
        "clips": list(all_metrics.keys()),
        "vocal_clips": vocal_clips,
        "aggregate_all_6": agg_all,
        "aggregate_vocal_3": agg_vocal,
        "per_clip": all_metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RUN_DIR / "eval_metrics.json").write_text(json.dumps(out, indent=2))

    print("\n================ AGGREGATE ACROSS ALL 6 HELD-OUT CLIPS ================")
    for vname in variant_names:
        m = agg_all[vname]
        mv = agg_vocal[vname]
        print(
            f"{vname:27s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} | "
            f"Phr={m['phrasing_score']:.3f} (Voc={mv['phrasing_score']:.3f}) "
            f"[Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}] | "
            f"HF={m['hf_texture_corr']:.3f} (Gap={m['mid_prosody_corr']-m['hf_texture_corr']:+.3f})"
        )
    print(f"\nDone in {time.time() - t0:.1f}s! WAVs saved under {AUDIO_DIR}")


if __name__ == "__main__":
    main()
