"""Acoustic Continuity, Reverb Bloom, Stereo Stage & Mix-Glue Forensic Probe.

Supports two modes:
  --commercial    Run multi-genre commercial studio calibration + local ACE-Step Flash + local Suno WAV/M4A files.
  --suno-corpus   Run full Suno archive audit (v5 vs v5.5 by genre, paired Remaster before/after,
                  and branched-vs-unbranched twin preference pairs) from suno.duckdb + plushie objects.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats
import scipy.signal as sig
import soundfile as sf

CODEC_BENCH = Path("/home/daniel/Projects/codec_bench")
SUNO_DUCKDB = Path("/home/daniel/Projects/suno-data/data/suno.duckdb")
PLUSHIE_ROOT = Path("/run/media/daniel/music/root/plushie")
OUT_DIR = CODEC_BENCH / "runs/acoustics_audit"


def load_stereo_48k(path: Path, max_sec: float = 120.0, skip_sec: float = 5.0) -> np.ndarray:
    """Decode audio to float32 stereo 48 kHz, skipping intro fade-in and capping length."""
    try:
        info = sf.info(str(path))
        sr = info.samplerate
        total_frames = info.frames
        start = min(int(skip_sec * sr), max(0, total_frames // 8))
        n_frames = min(int(max_sec * sr), max(0, total_frames - start))
        if n_frames < sr * 10:
            start = 0
            n_frames = min(int(max_sec * sr), total_frames)
        y, sr = sf.read(str(path), start=start, frames=n_frames, dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if sr != 48000:
            y = np.stack(
                [librosa.resample(y[:, 0], orig_sr=sr, target_sr=48000), librosa.resample(y[:, 1], orig_sr=sr, target_sr=48000)],
                axis=1,
            )
        return y.astype(np.float32)
    except Exception:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(skip_sec),
            "-t",
            str(max_sec),
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            "48000",
            "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
        if len(raw) < 48000 * 2 * 4 * 8:
            # Short clip fallback without -ss
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-t",
                str(max_sec),
                "-i",
                str(path),
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "pipe:1",
            ]
            raw = subprocess.check_output(cmd)
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def _bp(x: np.ndarray, sr: int, flo: float, fhi: float) -> np.ndarray:
    sos = sig.butter(4, [flo, min(fhi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x)


def measure_acoustics(path_str: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    """Compute the full acoustic continuity, reverb bloom, stereo stage & mix-glue battery."""
    path = Path(path_str)
    try:
        y = load_stereo_48k(path, max_sec=110.0, skip_sec=8.0)
    except Exception as e:
        return {"error": str(e), **meta}
    sr = 48000
    if len(y) < sr * 12:
        return {"error": "too_short", **meta}

    L = y[:, 0]
    R = y[:, 1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)

    rms_mid = float(np.sqrt(np.mean(mid**2) + 1e-12))
    if rms_mid < 1e-5:
        return {"error": "silent", **meta}

    peak = float(np.max(np.abs(y)))
    crest_db = float(20.0 * np.log10((peak + 1e-12) / rms_mid))

    # 1s RMS dynamic range P95 - P10 (active frames > -45 dBFS rel peak)
    n_sec = len(mid) // sr
    sec_rms = np.array(
        [20.0 * np.log10(np.sqrt(np.mean(mid[i * sr : (i + 1) * sr] ** 2) + 1e-12)) for i in range(n_sec)]
    )
    active_s = sec_rms[sec_rms > (np.max(sec_rms) - 35.0)]
    dyn_p95_p10 = float(np.percentile(active_s, 95) - np.percentile(active_s, 10)) if len(active_s) >= 5 else float("nan")

    # Normalize mid RMS to 1 for scale-invariant acoustic metrics
    L = L / rms_mid
    R = R / rms_mid
    mid = mid / rms_mid
    side = side / rms_mid

    # 1. Transient-locked decay & stereo room bloom (500-8000 Hz, 5 ms hop)
    mid_bp = _bp(mid, sr, 500, 8000)
    side_bp = _bp(side, sr, 500, 8000)
    hop = sr // 200  # 240 samples = 5 ms
    n_f = len(mid_bp) // hop
    m_env = np.sqrt(np.mean(mid_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    s_env = np.sqrt(np.mean(side_bp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)

    dm = np.maximum(0.0, np.diff(np.log(m_env + 1e-6), prepend=np.log(m_env[0] + 1e-6)))
    pks, _ = sig.find_peaks(dm, distance=50, prominence=np.percentile(dm, 85))
    pks = pks[(pks >= 6) & (pks + 60 < n_f)]
    if len(pks) > 80:
        pks = pks[np.argsort(dm[pks])[-80:]]
    win = np.arange(-4, 60)
    if len(pks) >= 5:
        m_stack = np.array([m_env[p + win] for p in pks])
        s_stack = np.array([s_env[p + win] for p in pks])
        m_pk = np.max(m_stack[:, 4:8], axis=1, keepdims=True) + 1e-9
        m_db = 20.0 * np.log10(np.median(m_stack / m_pk, axis=0) + 1e-9)
        s_db = 20.0 * np.log10(np.median(s_stack / m_pk, axis=0) + 1e-9)
        sm = s_db - m_db
        drop50 = float(m_db[4] - m_db[14])
        tail150 = float(np.mean(m_db[24:54]))
        sm_atk = float(np.mean(sm[4:8]))
        sm_tail = float(np.mean(sm[24:54]))
        bloom = float(sm_tail - sm_atk)
    else:
        drop50 = tail150 = sm_atk = sm_tail = bloom = float("nan")

    # 2. Envelope Modulation Index (MTF 1-20 Hz) in Vocal (1-4k) and Air (4-12k)
    mods: dict[str, float] = {}
    for bname, flo, fhi in [("voc", 1000, 4000), ("air", 4000, 12000)]:
        xb = _bp(mid, sr, flo, fhi)
        eb = np.sqrt(np.mean(xb[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        eb_norm = (eb - np.mean(eb)) / (np.mean(eb) + 1e-9)
        fm, Pm = sig.welch(eb_norm, fs=200.0, nperseg=min(1024, len(eb_norm)))
        mods[bname] = float(np.sqrt(np.trapezoid(Pm[(fm >= 1.0) & (fm <= 20.0)], fm[(fm >= 1.0) & (fm <= 20.0)])))

    # 3. Instrumentation Density (TF Fill % and Spectral Entropy)
    y22 = librosa.resample(mid, orig_sr=sr, target_sr=22050)
    S = np.abs(librosa.stft(y22, n_fft=2048, hop_length=512))
    mel = librosa.feature.melspectrogram(S=S**2, sr=22050, n_mels=128)
    mel_db = 10.0 * np.log10(mel + 1e-12)
    p_freq = mel / (np.sum(mel, axis=0, keepdims=True) + 1e-12)
    sent = float(np.mean(-np.sum(p_freq * np.log(p_freq + 1e-12), axis=0) / np.log(mel.shape[0])))
    mf = librosa.mel_frequencies(n_mels=128, fmax=11025)
    m_mid = (mf >= 250) & (mf <= 8000)
    fill_pct = float(100.0 * np.mean(mel_db[m_mid] > (np.percentile(mel_db[m_mid], 95) - 25.0)))
    hole_db = float(np.mean(np.percentile(mel_db[m_mid], 90, axis=1) - np.percentile(mel_db[m_mid], 10, axis=1)))

    # 4. Bandwise L/R Correlation & Side/Mid
    band_corr: dict[str, float] = {}
    band_sm: dict[str, float] = {}
    for bname, flo, fhi in [
        ("bass", 80, 250),
        ("lmid", 250, 1000),
        ("pres", 1000, 4000),
        ("bril", 4000, 10000),
        ("air", 10000, 15200),  # stay below 15.6 kHz Opus CELT band-20 cliff for fair Suno vs FLAC comparison!
    ]:
        Lb = _bp(L, sr, flo, fhi)
        Rb = _bp(R, sr, flo, fhi)
        mb = 0.5 * (Lb + Rb)
        sb = 0.5 * (Lb - Rb)
        band_corr[bname] = float(np.sum(Lb * Rb) / (np.sqrt(np.sum(Lb**2) * np.sum(Rb**2)) + 1e-12))
        band_sm[bname] = float(10.0 * np.log10((np.mean(sb**2) + 1e-12) / (np.mean(mb**2) + 1e-12)))

    # 5. Valley Stereo Widening (ValWid) & Spatial Continuity (IACC_jump @ 160 ms, 300-4000 Hz)
    f160 = int(sr * 0.16)
    n160 = len(L) // f160
    L3 = _bp(L, sr, 300, 4000)[: n160 * f160].reshape(n160, f160)
    R3 = _bp(R, sr, 300, 4000)[: n160 * f160].reshape(n160, f160)
    M3 = 0.5 * (L3 + R3)
    S3 = 0.5 * (L3 - R3)
    em = np.mean(M3**2, axis=1) + 1e-12
    es = np.mean(S3**2, axis=1) + 1e-12
    sm160 = 10.0 * np.log10(es / em)
    etot = em + es
    p80, p40, p15 = np.percentile(etot, [80, 40, 15])
    val_mask = (etot >= p15) & (etot <= p40)
    pk_mask = etot >= p80
    val_wid = float(np.median(sm160[val_mask]) - np.median(sm160[pk_mask])) if (val_mask.any() and pk_mask.any()) else float("nan")

    # Max |cross-correlation| within +/-1 ms (48 samples) -> IACC per 160 ms frame
    max_lag = 48
    iaccs = []
    for i in range(n160):
        if etot[i] < p15:
            continue
        li, ri = L3[i], R3[i]
        denom = float(np.sqrt(np.sum(li**2) * np.sum(ri**2)) + 1e-12)
        # Fast FFT cross-corr
        nfft = 1 << int(np.ceil(np.log2(2 * f160)))
        cc = np.fft.irfft(np.fft.rfft(li, nfft) * np.conj(np.fft.rfft(ri, nfft)), nfft)
        lags = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
        iaccs.append(float(np.max(np.abs(lags)) / denom))
    if len(iaccs) >= 4:
        iacc_arr = np.array(iaccs)
        iacc_med = float(np.median(iacc_arr))
        iacc_jump = float(np.median(np.abs(np.diff(iacc_arr))))
    else:
        iacc_med = iacc_jump = float("nan")

    return {
        **meta,
        "crest_db": crest_db,
        "dyn_p95_p10": dyn_p95_p10,
        "drop50": drop50,
        "tail150": tail150,
        "sm_atk": sm_atk,
        "sm_tail": sm_tail,
        "bloom": bloom,
        "mod_voc": mods["voc"],
        "mod_air": mods["air"],
        "fill_pct": fill_pct,
        "sent": sent,
        "hole_db": hole_db,
        "c_bass": band_corr["bass"],
        "c_lmid": band_corr["lmid"],
        "c_pres": band_corr["pres"],
        "c_bril": band_corr["bril"],
        "c_air": band_corr["air"],
        "sm_pres": band_sm["pres"],
        "sm_bril": band_sm["bril"],
        "sm_air": band_sm["air"],
        "air_wid": float(band_corr["pres"] - band_corr["air"]),
        "val_wid": val_wid,
        "iacc_med": iacc_med,
        "iacc_jump": iacc_jump,
    }


def run_batch(jobs: list[tuple[str, dict[str, Any]]], max_workers: int = 12) -> list[dict[str, Any]]:
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(measure_acoustics, p, m) for p, m in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None and "error" not in r:
                results.append(r)
    return results


def summarize_group(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    keys = [
        "tail150",
        "sm_tail",
        "bloom",
        "mod_voc",
        "mod_air",
        "fill_pct",
        "sent",
        "crest_db",
        "dyn_p95_p10",
        "c_bass",
        "c_lmid",
        "c_pres",
        "c_bril",
        "c_air",
        "air_wid",
        "val_wid",
        "iacc_med",
        "iacc_jump",
    ]
    out: dict[str, Any] = {"group": label, "n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        out[k] = float(np.median(vals)) if vals else float("nan")
        out[f"{k}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) >= 4 else float("nan")
    return out


def print_summary_table(summaries: list[dict[str, Any]], title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Group':26s} {'N':>3s} | {'Tail':>5s} {'SMtl':>5s} {'Blm':>5s} | "
        f"{'ModV':>5s} {'ModA':>5s} | {'Fill%':>5s} {'SEnt':>5s} | "
        f"{'Crst':>4s} {'Dyn':>4s} | {'cPrs':>4s} {'cBrl':>4s} {'cAir':>4s} | {'ValW':>5s} {'IACCj':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        print(
            f"{s['group']:26s} {s['n']:3d} | "
            f"{s['tail150']:5.1f} {s['sm_tail']:5.1f} {s['bloom']:+5.2f} | "
            f"{s['mod_voc']:5.2f} {s['mod_air']:5.2f} | "
            f"{s['fill_pct']:5.1f} {s['sent']:5.3f} | "
            f"{s['crest_db']:4.1f} {s['dyn_p95_p10']:4.1f} | "
            f"{s['c_pres']:4.2f} {s['c_bril']:4.2f} {s['c_air']:4.2f} | "
            f"{s['val_wid']:+5.2f} {s['iacc_jump']:5.3f}"
        )


def run_commercial_calibration() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    collections = [
        ("Comm: Metal (Narrow)", CODEC_BENCH / "music/metal_narrow", 20),
        ("Comm: 2010s Metal/Rock", CODEC_BENCH / "music/various/2010s Metal & Hard Rock [e6e0294a-498d-4833-af05-6696c9f452e4]", 20),
        ("Comm: Prog Metal", CODEC_BENCH / "music/various/Periphery", 9),
        ("Comm: TOOL (10k Days)", CODEC_BENCH / "music/various/TOOL", 11),
        ("Comm: 80s Pop/Rock", CODEC_BENCH / "music/various/V.A. - Flashback anni 80 (2026 Pop Rock) [FLAC 16-44]", 20),
        ("Comm: 2000s Pop/R&B", CODEC_BENCH / "music/various/V.A. - Remember... the 2000s (2026 Various) [Flac 16-44]", 20),
        ("Comm: 2016 Pop/HipHop", CODEC_BENCH / "music/various/2016! Songs of the Year [79dc3ab6-7287-4f98-bcb3-30095b463f20]", 20),
        ("Comm: 90s Rock (Pearl Jam)", CODEC_BENCH / "music/various/Pearl Jam", 15),
    ]

    jobs: list[tuple[str, dict[str, Any]]] = []
    for grp, root, limit in collections:
        if not root.exists():
            continue
        files = sorted([p for p in root.rglob("*") if p.suffix.lower() in {".flac", ".m4a", ".wav"}])
        if len(files) > limit:
            idx = rng.choice(len(files), size=limit, replace=False)
            files = [files[i] for i in sorted(idx)]
        for f in files:
            jobs.append((str(f), {"group": grp, "name": f.name}))

    # Add ACE-Step Flash & local Suno tracks
    flash_dir = Path("/home/daniel/Projects/ACE-Music-V1-Flash/runs/spin_test")
    if flash_dir.exists():
        for f in sorted(flash_dir.glob("0*.wav")):
            grp = "ACE-Step Flash (Metal)" if "metal" in f.name else "ACE-Step Flash (Country)"
            jobs.append((str(f), {"group": grp, "name": f.name}))
        for f in sorted(flash_dir.glob("The Final Hour*.wav")):
            jobs.append((str(f), {"group": "Suno v6 (Local WAV)", "name": f.name}))

    suno_local = CODEC_BENCH / "music/various/suno"
    for fname in ["unedited.wav", "full-original.wav", "new2-studio.wav", "original.m4a", "cover.m4a", "new.m4a", "new_wild.m4a"]:
        p = suno_local / fname
        if p.exists():
            jobs.append((str(p), {"group": "Suno Local (v5.5/Studio)", "name": fname}))

    print(f"Running commercial + local calibration across {len(jobs)} tracks...")
    rows = run_batch(jobs, max_workers=12)

    groups_order = [
        "Comm: Metal (Narrow)",
        "Comm: 2010s Metal/Rock",
        "Comm: Prog Metal",
        "Comm: TOOL (10k Days)",
        "Comm: 90s Rock (Pearl Jam)",
        "Comm: 80s Pop/Rock",
        "Comm: 2000s Pop/R&B",
        "Comm: 2016 Pop/HipHop",
        "Suno v6 (Local WAV)",
        "Suno Local (v5.5/Studio)",
        "ACE-Step Flash (Metal)",
        "ACE-Step Flash (Country)",
    ]
    summaries = []
    for g in groups_order:
        sub = [r for r in rows if r["group"] == g]
        if sub:
            summaries.append(summarize_group(sub, g))
    print_summary_table(summaries, "MULTI-GENRE COMMERCIAL STUDIO CALIBRATION vs SUNO & ACE-STEP FLASH")

    (OUT_DIR / "commercial_calibration.json").write_text(json.dumps({"summaries": summaries, "rows": rows}, indent=2))
    print(f"Saved: {OUT_DIR / 'commercial_calibration.json'}")


def _copy_plushie_sqlite() -> Path:
    src = PLUSHIE_ROOT / "state.sqlite3"
    if not src.exists():
        raise FileNotFoundError(f"Plushie archive not mounted or missing: {src}")
    tmp_dir = Path(tempfile.mkdtemp(prefix="plushie_db_"))
    dst = tmp_dir / "state.sqlite3"
    shutil.copyfile(src, dst)
    for ext in ("-wal", "-shm"):
        s_extra = Path(str(src) + ext)
        if s_extra.exists() and s_extra.stat().st_size > 0:
            shutil.copyfile(s_extra, Path(str(dst) + ext))
    return dst


def _paired_stats(pairs: list[tuple[str, str, str]], by_id: dict[str, dict[str, Any]], group_val: str, metrics_k: list[str]) -> dict[str, Any]:
    deltas: dict[str, list[float]] = {k: [] for k in metrics_k}
    for id_a, id_b, g in pairs:
        if g != group_val or id_a not in by_id or id_b not in by_id:
            continue
        ra, rb = by_id[id_a], by_id[id_b]
        for k in metrics_k:
            if np.isfinite(ra[k]) and np.isfinite(rb[k]):
                deltas[k].append(float(rb[k] - ra[k]))
    n_p = len(deltas["mod_voc"])
    out: dict[str, Any] = {"n": n_p, "metrics": {}}
    for k in metrics_k:
        arr = np.array(deltas[k], dtype=np.float64)
        if len(arr) < 5:
            continue
        med = float(np.median(arr))
        mean = float(np.mean(arr))
        pos_pct = float(100.0 * np.mean(arr > 0))
        try:
            pval = float(sp_stats.wilcoxon(arr).pvalue)
        except Exception:
            pval = float("nan")
        out["metrics"][k] = {"median": med, "mean": mean, "pos_pct": pos_pct, "p": pval}
    return out


def _plot_suno_vs_commercial(
    comm_summaries: list[dict[str, Any]],
    gm_summaries: list[dict[str, Any]],
    rem_pairs: list[tuple[str, str, str]],
    by_id: dict[str, dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel 1: ModV vs ModA (Acoustic Continuity / Glue)
    ax = axes[0, 0]
    for s in comm_summaries:
        g = s["group"]
        if g.startswith("Comm:"):
            ax.scatter(s["mod_voc"], s["mod_air"], c="#2ca02c", s=110, marker="s", edgecolors="k", zorder=3)
            ax.annotate(g.replace("Comm: ", ""), (s["mod_voc"], s["mod_air"]), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#1a6e1a")
        elif "Flash" in g:
            ax.scatter(s["mod_voc"], s["mod_air"], c="#1f77b4", s=130, marker="^", edgecolors="k", zorder=4)
            ax.annotate(g, (s["mod_voc"], s["mod_air"]), xytext=(5, -10), textcoords="offset points", fontsize=8, color="#104e8b")
        elif "Suno v6" in g:
            ax.scatter(s["mod_voc"], s["mod_air"], c="#d62728", s=150, marker="*", edgecolors="k", zorder=5)
            ax.annotate("Suno v6 (WAV)", (s["mod_voc"], s["mod_air"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#b22222")
    for s in gm_summaries:
        g = s["group"]
        if "(ALL)" in g:
            continue
        is_v55 = g.startswith("chirp-fenix")
        col = "#ff7f0e" if is_v55 else "#9467bd"
        mk = "o" if is_v55 else "D"
        ax.scatter(s["mod_voc"], s["mod_air"], c=col, s=90, marker=mk, edgecolors="k", alpha=0.9, zorder=4)
        lbl = ("v5.5:" if is_v55 else "v5:") + g.split(":")[1]
        ax.annotate(lbl, (s["mod_voc"], s["mod_air"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=col)
    ax.set_xlabel("Vocal Band (1–4 kHz) MTF Index (higher = drier/choppier)")
    ax.set_ylabel("Air Band (4–12 kHz) MTF Index")
    ax.set_title("Acoustic Continuity / Mix Glue (Genre-Stratified)\nGreen=Commercial | Purple=Suno v5 | Orange=Suno v5.5 | Blue=Flash")
    ax.grid(alpha=0.3)

    # Panel 2: Stereo Room Tail (SM_tail) vs Stereo Room Bloom
    ax = axes[0, 1]
    for s in comm_summaries:
        g = s["group"]
        if g.startswith("Comm:"):
            ax.scatter(s["sm_tail"], s["bloom"], c="#2ca02c", s=110, marker="s", edgecolors="k", zorder=3)
            ax.annotate(g.replace("Comm: ", ""), (s["sm_tail"], s["bloom"]), xytext=(5, 4), textcoords="offset points", fontsize=8, color="#1a6e1a")
        elif "Flash" in g:
            ax.scatter(s["sm_tail"], s["bloom"], c="#1f77b4", s=130, marker="^", edgecolors="k", zorder=4)
            ax.annotate(g, (s["sm_tail"], s["bloom"]), xytext=(5, -10), textcoords="offset points", fontsize=8, color="#104e8b")
        elif "Suno v6" in g:
            ax.scatter(s["sm_tail"], s["bloom"], c="#d62728", s=150, marker="*", edgecolors="k", zorder=5)
            ax.annotate("Suno v6", (s["sm_tail"], s["bloom"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#b22222")
    for s in gm_summaries:
        g = s["group"]
        if "(ALL)" in g:
            continue
        is_v55 = g.startswith("chirp-fenix")
        col = "#ff7f0e" if is_v55 else "#9467bd"
        mk = "o" if is_v55 else "D"
        ax.scatter(s["sm_tail"], s["bloom"], c=col, s=90, marker=mk, edgecolors="k", alpha=0.9, zorder=4)
        lbl = ("v5.5:" if is_v55 else "v5:") + g.split(":")[1]
        ax.annotate(lbl, (s["sm_tail"], s["bloom"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=col)
    ax.set_xlabel("Post-Transient Stereo Width (Side − Mid dB @ 100–250 ms; right = wider)")
    ax.set_ylabel("Post-Transient Stereo Bloom (Tail − Attack dB; up = real room bloom)")
    ax.set_title("Stereo Room Width & Reverb Bloom\n(Top-right = wide studio room; Bottom-left = narrow/flat)")
    ax.grid(alpha=0.3)

    # Panel 3: Bandwise L/R Correlation (Metal-matched comparison)
    ax = axes[1, 0]
    bands = ["c_bass", "c_lmid", "c_pres", "c_bril", "c_air"]
    blabels = ["Bass\n80-250", "LowMid\n250-1k", "Pres\n1k-4k", "Bril\n4k-10k", "Air\n10-15.2k"]
    x = np.arange(len(bands))
    def _find(lst, name):
        for r in lst:
            if r["group"] == name:
                return r
        return None
    series = [
        ("Comm: 2010s Metal", _find(comm_summaries, "Comm: 2010s Metal/Rock"), "#2ca02c", "--", 2.4),
        ("Comm: Prog Metal", _find(comm_summaries, "Comm: Prog Metal"), "#006d2c", ":", 2.0),
        ("Suno v5 Metal", _find(gm_summaries, "chirp-crow:metal"), "#9467bd", "-", 2.2),
        ("Suno v5.5 Metal", _find(gm_summaries, "chirp-fenix:metal"), "#ff7f0e", "-", 2.2),
        ("Suno v6 (WAV)", _find(comm_summaries, "Suno v6 (Local WAV)"), "#d62728", "-.", 2.2),
        ("ACE-Step Flash Metal", _find(comm_summaries, "ACE-Step Flash (Metal)"), "#1f77b4", "-", 2.4),
    ]
    for lbl, row, col, ls, lw in series:
        if row:
            ax.plot(x, [row[b] for b in bands], marker="o", label=lbl, color=col, ls=ls, lw=lw)
    ax.set_xticks(x)
    ax.set_xticklabels(blabels)
    ax.set_ylabel("L/R Correlation (1 = Mono, 0 = Wide)")
    ax.set_title("Matched-Genre Stereo Field Architecture (Metal)\nLower = Wider Stereo Field (stays below 15.6 kHz Opus cliff)")
    ax.set_ylim(0.25, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Paired Suno Remaster Effect (source -> remaster)
    ax = axes[1, 1]
    rem_metrics = ["sm_tail", "bloom", "tail150", "crest_db", "mod_voc", "mod_air", "c_bril", "c_air", "iacc_jump"]
    rem_labels = ["SM_tail\n(dB)", "Bloom\n(dB)", "Tail150\n(dB)", "Crest\n(dB)", "ModV\n(×10)", "ModA\n(×10)", "cBril\n(×10)", "cAir\n(×10)", "IACCj\n(×100)"]
    scales = [1, 1, 1, 1, 10, 10, 10, 10, 100]
    w = 0.36
    x2 = np.arange(len(rem_metrics))
    for idx_m, (dmod, col, lbl) in enumerate([("chirp-carp", "#9467bd", "v5 Remaster (carp)"), ("chirp-flounder", "#ff7f0e", "v5.5 Remaster (flounder)")]):
        vals = []
        for k, sc in zip(rem_metrics, scales):
            ds = [by_id[did][k] - by_id[sid][k] for sid, did, m in rem_pairs if m == dmod and sid in by_id and did in by_id and np.isfinite(by_id[sid][k]) and np.isfinite(by_id[did][k])]
            vals.append(float(np.median(ds)) * sc if ds else 0.0)
        ax.bar(x2 + (idx_m - 0.5) * w, vals, width=w, color=col, edgecolor="k", alpha=0.85, label=lbl)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x2)
    ax.set_xticklabels(rem_labels, fontsize=8)
    ax.set_ylabel("Median Paired Delta (Remaster − Source)")
    ax.set_title("What a Production Refiner Actually Changes\n(Paired Suno Remaster: carp v5 vs flounder v5.5)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_png = OUT_DIR / "suno_vs_commercial_acoustics.png"
    plt.savefig(out_png, dpi=150)
    print(f"Saved plot: {out_png}")


def _query_suno_duckdb(sql: str, params: list[Any] | None = None) -> list[Any]:
    """Run a read-only SQL query against suno.duckdb via suno-data's venv (has duckdb installed)."""
    suno_py = "/home/daniel/Projects/suno-data/.venv/bin/python"
    payload = json.dumps({"db": str(SUNO_DUCKDB), "sql": sql, "params": params or []})
    code = (
        "import json, sys, duckdb; "
        "p = json.loads(sys.stdin.read()); "
        "con = duckdb.connect(p['db'], read_only=True); "
        "rows = con.execute(p['sql'], p['params']).fetchall(); "
        "print(json.dumps(rows, default=str))"
    )
    out = subprocess.check_output([suno_py, "-c", code], input=payload.encode("utf-8"))
    return json.loads(out.decode("utf-8"))


def run_suno_corpus_audit(per_bucket: int = 25, n_remaster: int = 50, n_twins: int = 80) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_local = _copy_plushie_sqlite()
    scon = sqlite3.connect(f"file:{db_local}?mode=ro", uri=True)
    audio_map: dict[str, Path] = {}
    for clip_id, sha in scon.execute(
        "SELECT clip_id, object_sha256 FROM assets WHERE kind='audio' AND object_sha256 IS NOT NULL"
    ).fetchall():
        p = PLUSHIE_ROOT / "objects" / sha[:2] / sha
        audio_map[clip_id] = p
    scon.close()
    print(f"Loaded {len(audio_map)} audio object mappings from local SQLite copy.")

    # 1. Stratified genre x model (v5 chirp-crow vs v5.5 chirp-fenix)
    genre_rows = _query_suno_duckdb(
        """
        WITH tagged AS (
            SELECT track_id, model_name, operation, weirdness, duration_seconds,
                CASE
                    WHEN lower(tags) LIKE '%metal%' THEN 'metal'
                    WHEN lower(tags) LIKE '%rock%' THEN 'rock'
                    WHEN lower(tags) LIKE '%pop%' THEN 'pop'
                    WHEN lower(tags) LIKE '%electronic%' OR lower(tags) LIKE '%edm%' OR lower(tags) LIKE '%synth%' THEN 'electronic'
                    WHEN lower(tags) LIKE '%acoustic%' OR lower(tags) LIKE '%folk%' OR lower(tags) LIKE '%country%' THEN 'acoustic/country'
                    WHEN lower(tags) LIKE '%jazz%' OR lower(tags) LIKE '%soul%' OR lower(tags) LIKE '%r&b%' THEN 'jazz/soul/rnb'
                    WHEN lower(tags) LIKE '%orchestr%' OR lower(tags) LIKE '%classical%' OR lower(tags) LIKE '%cinematic%' THEN 'orchestral'
                    ELSE NULL
                END AS genre
            FROM tracks
            WHERE model_name IN ('chirp-crow', 'chirp-fenix')
              AND operation IN ('generate', 'cover')
              AND duration_seconds BETWEEN 100 AND 320
        ),
        ranked AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY model_name, genre ORDER BY hash(track_id)) AS rn
            FROM tagged
            WHERE genre IS NOT NULL
        )
        SELECT track_id, model_name, genre, operation, weirdness FROM ranked WHERE rn <= ?
        """,
        [per_bucket],
    )

    jobs: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for tid, model, genre, op, weird in genre_rows:
        p = audio_map.get(tid)
        if p and p.exists():
            jobs.append((str(p), {"study": "genre_model", "track_id": tid, "model": model, "genre": genre, "weirdness": weird}))
            seen_ids.add(tid)

    # 2. Paired Remaster (source -> chirp-carp v5, source -> chirp-flounder v5.5)
    rem_rows = _query_suno_duckdb(
        """
        WITH pairs AS (
            SELECT s.track_id AS src_id, c.track_id AS dst_id,
                   s.model_name AS src_model, c.model_name AS dst_model,
                   ROW_NUMBER() OVER (PARTITION BY c.model_name ORDER BY hash(c.track_id)) AS rn
            FROM operation_edges e
            JOIN tracks s ON e.source_id = s.track_id
            JOIN tracks c ON e.child_id = c.track_id
            WHERE c.operation = 'remaster'
              AND ((s.model_name = 'chirp-crow' AND c.model_name = 'chirp-carp')
                OR (s.model_name = 'chirp-fenix' AND c.model_name = 'chirp-flounder'))
              AND s.duration_seconds BETWEEN 100 AND 320
              AND c.duration_seconds BETWEEN 100 AND 320
        )
        SELECT src_id, dst_id, src_model, dst_model FROM pairs WHERE rn <= ?
        """,
        [n_remaster],
    )

    rem_pairs: list[tuple[str, str, str]] = []
    for sid, did, smod, dmod in rem_rows:
        ps, pd = audio_map.get(sid), audio_map.get(did)
        if ps and pd and ps.exists() and pd.exists():
            rem_pairs.append((sid, did, dmod))
            for tid, p in [(sid, ps), (did, pd)]:
                if tid not in seen_ids:
                    jobs.append((str(p), {"study": "remaster_pool", "track_id": tid}))
                    seen_ids.add(tid)

    # 3. Twin preference pairs (same created_at second + model + prompt + tags + operation, one branched & one unbranched)
    twin_rows = _query_suno_duckdb(
        """
        WITH branched AS (SELECT DISTINCT source_id AS track_id FROM operation_edges),
        cand AS (
            SELECT t.track_id, t.model_name, date_trunc('second', t.created_at) AS ts,
                   t.tags, t.operation, t.batch_index,
                   (b.track_id IS NOT NULL) AS is_branched
            FROM tracks t
            LEFT JOIN branched b ON t.track_id = b.track_id
            WHERE t.model_name IN ('chirp-crow', 'chirp-fenix')
              AND t.operation IN ('generate', 'cover', 'sample')
              AND t.duration_seconds BETWEEN 100 AND 320
              AND t.batch_index IN (0, 1)
        ),
        paired AS (
            SELECT a.track_id AS win_id, b.track_id AS lose_id, a.model_name,
                   ROW_NUMBER() OVER (PARTITION BY a.model_name ORDER BY hash(a.track_id)) AS rn
            FROM cand a
            JOIN cand b ON abs(epoch(a.ts) - epoch(b.ts)) <= 3
                       AND a.model_name = b.model_name
                       AND a.operation = b.operation
                       AND coalesce(a.tags, '') = coalesce(b.tags, '')
                       AND a.batch_index <> b.batch_index
            WHERE a.is_branched AND NOT b.is_branched
        )
        SELECT win_id, lose_id, model_name FROM paired WHERE rn <= ?
        """,
        [n_twins],
    )

    twin_pairs: list[tuple[str, str, str]] = []
    for wid, lid, mod in twin_rows:
        pw, pl = audio_map.get(wid), audio_map.get(lid)
        if pw and pl and pw.exists() and pl.exists():
            twin_pairs.append((wid, lid, mod))
            for tid, p in [(wid, pw), (lid, pl)]:
                if tid not in seen_ids:
                    jobs.append((str(p), {"study": "twin_pool", "track_id": tid}))
                    seen_ids.add(tid)

    print(f"Processing {len(jobs)} unique Suno archive audio files ({len(rem_pairs)} remaster pairs, {len(twin_pairs)} twin pairs)...")
    rows = run_batch(jobs, max_workers=12)
    by_id = {r["track_id"]: r for r in rows}

    # Summarize Study 1: Model x Genre
    gm_rows = [r for r in rows if r.get("study") == "genre_model"]
    gm_summaries = []
    for mod in ["chirp-crow", "chirp-fenix"]:
        sub_all = [r for r in gm_rows if r["model"] == mod]
        gm_summaries.append(summarize_group(sub_all, f"{mod} (ALL)"))
        for g in ["metal", "rock", "pop", "electronic", "acoustic/country", "jazz/soul/rnb", "orchestral"]:
            sub = [r for r in sub_all if r["genre"] == g]
            if sub:
                gm_summaries.append(summarize_group(sub, f"{mod}:{g}"))
    print_summary_table(gm_summaries, "SUNO CORPUS ACOUSTICS BY MODEL & GENRE")

    # Summarize Study 2: Paired Remaster deltas (dst - src) with Wilcoxon p-values
    metrics_k = ["tail150", "sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "sent", "crest_db", "dyn_p95_p10", "c_pres", "c_bril", "c_air", "val_wid", "iacc_jump"]
    rem_summary = {}
    print("\n=== PAIRED SUNO REMASTER DELTAS (remaster - source) ===")
    for dmod in ["chirp-carp", "chirp-flounder"]:
        st = _paired_stats(rem_pairs, by_id, dmod, metrics_k)
        rem_summary[dmod] = st
        print(f"\n  {dmod} (n={st['n']} paired tracks):")
        for k, v in st["metrics"].items():
            sig_star = "***" if v["p"] < 0.001 else ("**" if v["p"] < 0.01 else ("*" if v["p"] < 0.05 else ""))
            print(f"    {k:12s}: med={v['median']:+7.3f}  mean={v['mean']:+7.3f}  pos={v['pos_pct']:5.1f}%  p={v['p']:.2e} {sig_star}")

    # Summarize Study 3: Twin preference (branched - unbranched) with Wilcoxon p-values
    twin_summary = {}
    print("\n=== TWIN PREFERENCE DELTAS (branched/selected - unbranched twin) ===")
    # Flip pair order to (lose_id, win_id, mod) so delta = win - lose
    twin_pairs_wl = [(lid, wid, mod) for wid, lid, mod in twin_pairs]
    for mod in ["chirp-crow", "chirp-fenix"]:
        st = _paired_stats(twin_pairs_wl, by_id, mod, metrics_k)
        twin_summary[mod] = st
        print(f"\n  {mod} (n={st['n']} twin pairs):")
        for k, v in st["metrics"].items():
            sig_star = "***" if v["p"] < 0.001 else ("**" if v["p"] < 0.01 else ("*" if v["p"] < 0.05 else ""))
            print(f"    {k:12s}: med={v['median']:+7.3f}  mean={v['mean']:+7.3f}  pos={v['pos_pct']:5.1f}%  p={v['p']:.2e} {sig_star}")

    # Also check weirdness correlation inside genre_model rows!
    weird_corr = {}
    print("\n=== WEIRDNESS CORRELATION (Spearman r across sampled tracks) ===")
    for mod in ["chirp-crow", "chirp-fenix"]:
        sub = [r for r in gm_rows if r["model"] == mod and r.get("weirdness") is not None]
        w_vals = np.array([float(r["weirdness"]) for r in sub])
        weird_corr[mod] = {"n": len(sub), "metrics": {}}
        if len(sub) >= 20 and np.std(w_vals) > 1e-6:
            print(f"  {mod} (n={len(sub)}):")
            for k in ["sm_tail", "bloom", "mod_voc", "mod_air", "fill_pct", "crest_db", "c_pres", "c_bril", "c_air", "iacc_jump"]:
                y_vals = np.array([float(r[k]) for r in sub])
                m = np.isfinite(y_vals)
                if m.sum() >= 20:
                    rho, pv = sp_stats.spearmanr(w_vals[m], y_vals[m])
                    weird_corr[mod]["metrics"][k] = {"rho": float(rho), "p": float(pv)}
                    if pv < 0.05:
                        print(f"    {k:12s}: rho={rho:+.3f} (p={pv:.2e})")

    out_path = OUT_DIR / "suno_corpus_acoustics.json"
    out_path.write_text(
        json.dumps(
            {
                "genre_model_summaries": gm_summaries,
                "remaster_deltas": rem_summary,
                "twin_deltas": twin_summary,
                "weirdness_spearman": weird_corr,
                "n_tracks": len(rows),
            },
            indent=2,
        )
    )
    print(f"Saved: {out_path}")

    # Load commercial summaries if available and plot
    comm_path = OUT_DIR / "commercial_calibration.json"
    if comm_path.exists():
        comm_summaries = json.loads(comm_path.read_text())["summaries"]
        _plot_suno_vs_commercial(comm_summaries, gm_summaries, rem_pairs, by_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commercial", action="store_true")
    ap.add_argument("--suno-corpus", action="store_true")
    ap.add_argument("--per-bucket", type=int, default=25)
    ap.add_argument("--n-remaster", type=int, default=50)
    ap.add_argument("--n-twins", type=int, default=80)
    args = ap.parse_args()
    if args.commercial:
        run_commercial_calibration()
    if args.suno_corpus:
        run_suno_corpus_audit(per_bucket=args.per_bucket, n_remaster=args.n_remaster, n_twins=args.n_twins)
    if not args.commercial and not args.suno_corpus:
        ap.print_help()


if __name__ == "__main__":
    main()
