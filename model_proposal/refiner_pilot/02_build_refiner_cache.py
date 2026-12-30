"""Step 2 of CoDiCodec Refiner Pilot: Extract artist-balanced 20.48 s (30-chunk) studio crops,
synthesize physically matched open-model acoustic degradations, compute 9D acoustic profiles,
and encode paired (z_clean, z_deg) latents with frozen CoDiCodec on GPU.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

from codicodec import EncoderDecoder

MANIFEST_PATH = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/dataset_manifest.json")
OUT_DIR = Path("/home/daniel/Projects/codec_bench/runs/refiner_pilot/cache")

SR = 48000
CHUNK_SAMPLES = 32768
N_CHUNKS = 30
CROP_SAMPLES = N_CHUNKS * CHUNK_SAMPLES  # 983,040 samples = 20.48 s
ACOUSTIC_KEYS = ["sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air"]


def load_crop_48k(path: Path, start_sec: float, n_samples: int = CROP_SAMPLES) -> np.ndarray | None:
    """Load exact [2, n_samples] float32 stereo 48 kHz crop."""
    dur_sec = n_samples / float(SR)
    try:
        info = sf.info(str(path))
        sr = info.samplerate
        start = min(int(start_sec * sr), max(0, info.frames - int((dur_sec + 0.5) * sr)))
        need = int(np.ceil((dur_sec + 0.25) * sr))
        y, sr = sf.read(str(path), start=start, frames=need, dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if sr != SR:
            if sr == 44100:
                y = np.stack([sig.resample_poly(y[:, 0], 160, 147), sig.resample_poly(y[:, 1], 160, 147)], axis=1)
            else:
                g = int(np.gcd(SR, sr))
                y = np.stack(
                    [sig.resample_poly(y[:, 0], SR // g, sr // g), sig.resample_poly(y[:, 1], SR // g, sr // g)],
                    axis=1,
                )
        if len(y) < n_samples:
            return None
        return y[:n_samples].T.astype(np.float32, copy=True)  # (2, T)
    except Exception:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{start_sec:.2f}",
                "-t",
                f"{dur_sec + 0.5:.2f}",
                "-i",
                str(path),
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                str(SR),
                "pipe:1",
            ]
        )
        y = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        if len(y) < n_samples:
            return None
        return y[:n_samples].T.astype(np.float32, copy=True)


def _bp(x: np.ndarray, flo: float, fhi: float, sr: int = SR) -> np.ndarray:
    sos = sig.butter(4, [flo, min(fhi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x)


def compute_9d_acoustics(wav: np.ndarray) -> np.ndarray:
    """Compute 9D studio acoustic descriptor vector on [2, T] 48 kHz stereo waveform."""
    L, R = wav[0], wav[1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    rms_mid = float(np.sqrt(np.mean(mid**2) + 1e-12))
    crest_db = float(20.0 * np.log10((float(np.max(np.abs(wav))) + 1e-12) / rms_mid))
    Ln, Rn, mn, sn = L / rms_mid, R / rms_mid, mid / rms_mid, side / rms_mid

    hop = SR // 200  # 5 ms
    mid_bp = _bp(mn, 500, 8000)
    side_bp = _bp(sn, 500, 8000)
    n_f = len(mid_bp) // hop
    m_env = np.sqrt(np.mean(mid_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    s_env = np.sqrt(np.mean(side_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    dm = np.maximum(0.0, np.diff(np.log(m_env + 1e-6), prepend=np.log(m_env[0] + 1e-6)))
    pks, _ = sig.find_peaks(dm, distance=50, prominence=np.percentile(dm, 80))
    pks = pks[(pks >= 6) & (pks + 60 < n_f)]
    if len(pks) > 40:
        pks = pks[np.argsort(dm[pks])[-40:]]
    win = np.arange(-4, 60)
    if len(pks) >= 3:
        m_st = np.array([m_env[p + win] for p in pks])
        s_st = np.array([s_env[p + win] for p in pks])
        mpk = np.max(m_st[:, 4:8], axis=1, keepdims=True) + 1e-9
        mdb = 20.0 * np.log10(np.median(m_st / mpk, axis=0) + 1e-9)
        sdb = 20.0 * np.log10(np.median(s_st / mpk, axis=0) + 1e-9)
        sm = sdb - mdb
        sm_tail = float(np.mean(sm[24:54]))
        bloom = float(np.mean(sm[24:54]) - np.mean(sm[4:8]))
    else:
        sm_tail = float(10.0 * np.log10((np.mean(side_bp**2) + 1e-12) / (np.mean(mid_bp**2) + 1e-12)))
        bloom = 0.0

    mods = []
    for flo, fhi in [(1000, 4000), (4000, 12000)]:
        xb = _bp(mn, flo, fhi)
        eb = np.sqrt(np.mean(xb[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        en = (eb - np.mean(eb)) / (np.mean(eb) + 1e-9)
        fm, Pm = sig.welch(en, fs=200.0, nperseg=min(1024, len(en)))
        mods.append(float(np.sqrt(np.trapezoid(Pm[(fm >= 1.0) & (fm <= 20.0)], fm[(fm >= 1.0) & (fm <= 20.0)]))))

    _, _, Z = sig.stft(mn, fs=SR, nperseg=2048, noverlap=1024)
    fz = np.fft.rfftfreq(2048, 1.0 / SR)
    mz = (fz >= 250) & (fz <= 8000)
    Z_db = 20.0 * np.log10(np.abs(Z[mz]) + 1e-9)
    fill_pct = float(100.0 * np.mean(Z_db > (np.percentile(Z_db, 95) - 25.0)))

    corrs = []
    for flo, fhi in [(1000, 4000), (4000, 10000), (10000, 15200)]:
        Lb = _bp(Ln, flo, fhi)
        Rb = _bp(Rn, flo, fhi)
        corrs.append(float(np.sum(Lb * Rb) / (np.sqrt(np.sum(Lb**2) * np.sum(Rb**2)) + 1e-12)))

    return np.array(
        [
            np.clip(sm_tail, -25.0, 6.0),
            np.clip(bloom, -6.0, 12.0),
            np.clip(mods[0], 0.05, 1.5),
            np.clip(mods[1], 0.05, 1.5),
            np.clip(fill_pct, 10.0, 100.0),
            np.clip(crest_db, 4.0, 28.0),
            np.clip(corrs[0], -0.5, 1.0),
            np.clip(corrs[1], -0.5, 1.0),
            np.clip(corrs[2], -0.5, 1.0),
        ],
        dtype=np.float32,
    )


def degrade_waveform(wav: np.ndarray, rng: np.random.Generator, preset: str | None = None) -> np.ndarray:
    """Apply physically grounded open-model acoustic degradations to [2, T] 48 kHz audio."""
    L = wav[0].astype(np.float64, copy=True)
    R = wav[1].astype(np.float64, copy=True)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    orig_rms = float(np.sqrt(np.mean(mid**2) + 1e-12))

    if preset == "flash_like":
        # Exact measured ACE-Step Flash metal defect profile
        # 1. Global + HF stereo narrowing (mono Air collapse)
        sos_hi = sig.butter(4, 3500, btype="highpass", fs=SR, output="sos")
        sos_lo = sig.butter(4, 3500, btype="lowpass", fs=SR, output="sos")
        side = 0.50 * sig.sosfiltfilt(sos_lo, side) + 0.22 * sig.sosfiltfilt(sos_hi, side)
        # 2. Dry valley gating (MTF chopping + ValWid suppression)
        hop = 960  # 20 ms
        n_b = len(mid) // hop
        env = np.sqrt(np.mean(mid[: n_b * hop].reshape(n_b, hop) ** 2, axis=1) + 1e-12)
        thr = np.percentile(env, 65) + 1e-9
        ratio = np.clip(env / thr, 0.0, 1.0)
        g_m = 0.42 + 0.58 * (ratio**1.6)
        g_s = 0.22 + 0.78 * (ratio**2.0)
        g_m_full = np.interp(np.arange(len(mid)), np.arange(n_b) * hop + hop // 2, g_m)
        g_s_full = np.interp(np.arange(len(mid)), np.arange(n_b) * hop + hop // 2, g_s)
        mid = mid * g_m_full
        side = side * g_s_full
        # 3. Mild crest expansion (ungluing)
        env_fast = np.sqrt(sig.sosfiltfilt(sig.butter(2, 18.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
        env_slow = np.sqrt(sig.sosfiltfilt(sig.butter(2, 2.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
        punch = np.clip((env_fast / (env_slow + 1e-6)) ** 0.35, 0.65, 1.65)
        mid = mid * punch
        # 4. 14.5 kHz soft roll-off
        sos_lp = sig.butter(4, 14500, btype="lowpass", fs=SR, output="sos")
        mid = sig.sosfiltfilt(sos_lp, mid)
        side = sig.sosfiltfilt(sos_lp, side)
    elif preset == "muddy_narrow":
        # Narrow stereo + low-mid mud + presence scoop + 12 kHz LPF + faint HF fizz
        side = side * 0.38
        mud = _bp(mid, 220, 620)
        pres = _bp(mid, 2000, 5000)
        mid = mid + 0.45 * mud - 0.30 * pres
        sos_lp = sig.butter(4, 12000, btype="lowpass", fs=SR, output="sos")
        mid = sig.sosfiltfilt(sos_lp, mid)
        side = sig.sosfiltfilt(sos_lp, side)
        fizz = _bp(rng.standard_normal(len(mid)), 7000, 17500)
        fizz = fizz / (np.sqrt(np.mean(fizz**2)) + 1e-12) * (orig_rms * 0.035)
        mid = mid + fizz
    else:
        # Randomized realistic open-model degradation chain (guaranteed at least 1 transform active)
        did_any = False

        # T1: Global & HF stereo narrowing (p=0.85)
        if rng.random() < 0.85:
            did_any = True
            g_lo = float(rng.uniform(0.20, 0.78))
            if rng.random() < 0.70:
                fc = float(rng.uniform(2200, 6500))
                g_hi = float(rng.uniform(0.05, min(0.55, g_lo)))
                sos_hi = sig.butter(4, fc, btype="highpass", fs=SR, output="sos")
                sos_lo = sig.butter(4, fc, btype="lowpass", fs=SR, output="sos")
                side = g_lo * sig.sosfiltfilt(sos_lo, side) + g_hi * sig.sosfiltfilt(sos_hi, side)
            else:
                side = side * g_lo

        # T2: Dry vacuum gating / MTF chopping (p=0.75)
        if rng.random() < 0.75:
            did_any = True
            hop = 960
            n_b = len(mid) // hop
            env = np.sqrt(np.mean(mid[: n_b * hop].reshape(n_b, hop) ** 2, axis=1) + 1e-12)
            thr = np.percentile(env, float(rng.uniform(55, 80))) + 1e-9
            ratio = np.clip(env / thr, 0.0, 1.0)
            floor_m = float(rng.uniform(0.25, 0.72))
            floor_s = float(rng.uniform(0.10, floor_m))
            exp_p = float(rng.uniform(1.2, 2.4))
            g_m = floor_m + (1.0 - floor_m) * (ratio**exp_p)
            g_s = floor_s + (1.0 - floor_s) * (ratio ** (exp_p + 0.4))
            g_m_full = np.interp(np.arange(len(mid)), np.arange(n_b) * hop + hop // 2, g_m)
            g_s_full = np.interp(np.arange(len(mid)), np.arange(n_b) * hop + hop // 2, g_s)
            mid = mid * g_m_full
            side = side * g_s_full

        # T3: Spiky crest / ungluing (p=0.45)
        if rng.random() < 0.45:
            did_any = True
            alpha = float(rng.uniform(0.18, 0.45))
            env_fast = np.sqrt(sig.sosfiltfilt(sig.butter(2, 16.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
            env_slow = np.sqrt(sig.sosfiltfilt(sig.butter(2, 2.0, btype="lowpass", fs=SR, output="sos"), mid**2).clip(1e-12))
            punch = np.clip((env_fast / (env_slow + 1e-6)) ** alpha, 0.60, 1.75)
            mid = mid * punch

        # T4: Bandwidth roll-off, mud, presence scoop, or HF fizz (p=0.65)
        if rng.random() < 0.65 or not did_any:
            if rng.random() < 0.70:
                fc_lp = float(rng.uniform(9000, 16500))
                sos_lp = sig.butter(4, fc_lp, btype="lowpass", fs=SR, output="sos")
                mid = sig.sosfiltfilt(sos_lp, mid)
                side = sig.sosfiltfilt(sos_lp, side)
            if rng.random() < 0.55:
                mud_g = float(rng.uniform(0.20, 0.55))
                mid = mid + mud_g * _bp(mid, 220, 650)
            if rng.random() < 0.45:
                scoop_g = float(rng.uniform(0.15, 0.35))
                mid = mid - scoop_g * _bp(mid, 1800, 5000)
            if rng.random() < 0.30:
                fizz_lvl = float(rng.uniform(0.012, 0.045))
                fizz = _bp(rng.standard_normal(len(mid)), 7500, 18000)
                fizz = fizz / (np.sqrt(np.mean(fizz**2)) + 1e-12) * (orig_rms * fizz_lvl)
                mid = mid + fizz

    # Re-match Mid RMS so degradation doesn't introduce arbitrary loudness shifts
    new_rms = float(np.sqrt(np.mean(mid**2) + 1e-12))
    scale = orig_rms / new_rms
    mid = mid * scale
    side = side * scale
    out = np.stack([mid + side, mid - side], axis=0)
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def prepare_crop_job(job: tuple[str, float, int, list[str | None]]) -> dict[str, Any] | None:
    """CPU worker: load clean 20.48 s crop, compute clean 9D acoustics, and generate degraded waveforms."""
    path_str, start_sec, seed, presets = job
    wav_clean = load_crop_48k(Path(path_str), start_sec, CROP_SAMPLES)
    if wav_clean is None:
        return None
    rms = float(np.sqrt(np.mean(wav_clean**2) + 1e-12))
    if rms < 1e-3:
        return None
    a_clean = compute_9d_acoustics(wav_clean)
    rng = np.random.default_rng(seed)
    degs = []
    a_degs = []
    for p in presets:
        wd = degrade_waveform(wav_clean, rng, preset=p)
        degs.append(wd)
        a_degs.append(compute_9d_acoustics(wd))
    return {"wav_clean": wav_clean, "a_clean": a_clean, "wav_degs": degs, "a_degs": a_degs}


def build_crop_schedule(tracks: list[dict[str, Any]], is_train: bool) -> list[dict[str, Any]]:
    """Build artist-balanced crop schedule."""
    rng = np.random.default_rng(42 if is_train else 99)
    if is_train:
        by_artist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in tracks:
            by_artist[t["artist"]].append(t)
        schedule = []
        max_crops_per_artist = 24
        for artist in sorted(by_artist.keys()):
            atracks = list(by_artist[artist])
            rng.shuffle(atracks)
            n_t = len(atracks)
            # Allocate crops evenly across artist's tracks up to cap
            crops_per_t = max(1, min(4, max_crops_per_artist // n_t))
            added = 0
            for t in atracks:
                dur = float(t["duration_sec"])
                usable_start = max(6.0, dur * 0.10)
                usable_end = min(dur - 22.0, dur * 0.88 - 20.5)
                if usable_end <= usable_start + 1.0:
                    starts = [max(2.0, (dur - 21.0) * 0.5)]
                else:
                    n_c = min(crops_per_t, max(1, int((usable_end - usable_start) // 22.0) + 1))
                    starts = list(np.linspace(usable_start, usable_end, n_c))
                for st in starts:
                    if added >= max_crops_per_artist:
                        break
                    schedule.append({"path": t["path"], "rel": t["rel"], "artist": artist, "collection": t["collection"], "start_sec": float(st), "is_anchor": False})
                    added += 1
                if added >= max_crops_per_artist:
                    break
        rng.shuffle(schedule)
        return schedule
    else:
        schedule = []
        for t in tracks:
            dur = float(t["duration_sec"])
            if t["is_anchor"]:
                # Single canonical rich interior crop for each anchor (15 s for killswitch/ghost/rehab/fallin/redbone, 30 s for violin)
                low = t["rel"].lower()
                if "killswitch" in low:
                    st = 0.0  # includes high-gain intro AND full band entry!
                elif "violin" in low:
                    st = min(35.0, max(5.0, dur * 0.25))
                else:
                    st = min(30.0, max(12.0, dur * 0.25))
                schedule.append({"path": t["path"], "rel": t["rel"], "artist": t["artist"], "collection": t["collection"], "start_sec": float(st), "is_anchor": True})
            else:
                st = max(10.0, (dur - 21.0) * 0.40)
                schedule.append({"path": t["path"], "rel": t["rel"], "artist": t["artist"], "collection": t["collection"], "start_sec": float(st), "is_anchor": False})
        return schedule


@torch.inference_mode()
def encode_split(
    ed: EncoderDecoder,
    schedule: list[dict[str, Any]],
    presets: list[str | None],
    use_fsq_prob: float,
    split_name: str,
    save_anchor_wavs: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    z_clean_list = []
    z_deg_list = []
    a_clean_list = []
    a_deg_list = []
    meta_list = []

    anchor_wav_dir = OUT_DIR / "val_anchor_wavs"
    if save_anchor_wavs:
        anchor_wav_dir.mkdir(parents=True, exist_ok=True)

    rng_gpu = np.random.default_rng(1234 if split_name == "train" else 5678)
    batch_cpu = 24
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i0 in range(0, len(schedule), batch_cpu):
            sub = schedule[i0 : i0 + batch_cpu]
            jobs = [(item["path"], item["start_sec"], 100000 + i0 + j, presets) for j, item in enumerate(sub)]
            res_list = list(ex.map(prepare_crop_job, jobs))
            for item, res in zip(sub, res_list):
                if res is None:
                    continue
                zc = ed.encode(res["wav_clean"], max_batch_size=32, discrete=False).detach().cpu().to(torch.float16).numpy()
                if zc.shape != (N_CHUNKS, 8, 64):
                    continue
                if save_anchor_wavs and item["is_anchor"]:
                    slug = Path(item["rel"]).stem.replace(" ", "_").replace("'", "")[:36]
                    sf.write(anchor_wav_dir / f"{slug}_clean.wav", res["wav_clean"].T, SR)
                    for pidx, p in enumerate(presets):
                        sf.write(anchor_wav_dir / f"{slug}_{p or pidx}.wav", res["wav_degs"][pidx].T, SR)
                for pidx, wd in enumerate(res["wav_degs"]):
                    use_fsq = (use_fsq_prob > 0.0 and rng_gpu.random() < use_fsq_prob) or (presets[pidx] == "muddy_narrow")
                    if use_fsq:
                        idx_q = ed.encode(wd, max_batch_size=32, discrete=True)
                        lat_q = ed.gen.fsq.indexes_to_codes(idx_q)
                        import codicodec.inference as _ci
                        out_q = ed.latents2dim(lat_q, desired_channels=64)
                        out_q = torch.atanh(out_q.clamp(-0.9995, 0.9995)) / _ci.sigma_rescale
                        zd = out_q.detach().cpu().to(torch.float16).numpy()
                    else:
                        zd = ed.encode(wd, max_batch_size=32, discrete=False).detach().cpu().to(torch.float16).numpy()
                    if zd.shape != (N_CHUNKS, 8, 64):
                        continue
                    z_clean_list.append(zc)
                    z_deg_list.append(zd)
                    a_clean_list.append(res["a_clean"])
                    a_deg_list.append(res["a_degs"][pidx])
                    meta_list.append({**item, "preset": presets[pidx] or f"rand_{pidx}", "used_fsq": bool(use_fsq)})

            if (i0 // batch_cpu) % 5 == 0 or (i0 + batch_cpu) >= len(schedule):
                dt = time.perf_counter() - t0
                print(f"  [{split_name}] {min(i0 + batch_cpu, len(schedule))}/{len(schedule)} clean crops -> {len(z_clean_list)} pairs ({dt:.1f}s)")

    zc_arr = np.stack(z_clean_list, axis=0)  # (N, 30, 8, 64) fp16
    zd_arr = np.stack(z_deg_list, axis=0)
    ac_arr = np.stack(a_clean_list, axis=0)  # (N, 9) fp32
    ad_arr = np.stack(a_deg_list, axis=0)

    np.save(OUT_DIR / f"{split_name}_z_clean.npy", zc_arr)
    np.save(OUT_DIR / f"{split_name}_z_deg.npy", zd_arr)
    np.save(OUT_DIR / f"{split_name}_a_clean.npy", ac_arr)
    np.save(OUT_DIR / f"{split_name}_a_deg.npy", ad_arr)
    (OUT_DIR / f"{split_name}_meta.json").write_text(json.dumps(meta_list, indent=2))
    print(f"Saved {split_name}: z_clean={zc_arr.shape} ({zc_arr.nbytes/1e6:.1f} MB), elapsed={time.perf_counter()-t0:.1f}s")
    return {"n_pairs": len(meta_list), "a_clean_mean": ac_arr.mean(0).tolist(), "a_clean_std": ac_arr.std(0).tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    train_sched = build_crop_schedule(manifest["train_tracks"], is_train=True)
    val_sched = build_crop_schedule(manifest["val_tracks"], is_train=False)
    print(f"Schedule: {len(train_sched)} clean train crops (x2 deg = {2*len(train_sched)} pairs), {len(val_sched)} clean val crops (x2 presets = {2*len(val_sched)} pairs)")

    ed = EncoderDecoder(device="cuda")
    ed.gen.eval()

    val_stats = encode_split(ed, val_sched, presets=["flash_like", "muddy_narrow"], use_fsq_prob=0.0, split_name="val", save_anchor_wavs=True)
    train_stats = encode_split(ed, train_sched, presets=[None, None], use_fsq_prob=0.25, split_name="train", save_anchor_wavs=False)

    # Save normalization statistics from train split
    zc_tr = np.load(OUT_DIR / "train_z_clean.npy", mmap_mode="r")
    sample_z = zc_tr[:: max(1, len(zc_tr) // 400)].astype(np.float32)
    z_mean = float(sample_z.mean())
    z_std = float(sample_z.std())
    stats = {
        "acoustic_keys": ACOUSTIC_KEYS,
        "z_mean": z_mean,
        "z_std": z_std,
        "a_mean": train_stats["a_clean_mean"],
        "a_std": [max(s, 1e-4) for s in train_stats["a_clean_std"]],
        "train_pairs": train_stats["n_pairs"],
        "val_pairs": val_stats["n_pairs"],
    }
    (OUT_DIR / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print("Cache stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
