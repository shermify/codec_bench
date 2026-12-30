"""Transparent, Deterministic Rule-Based Audio Curation & Quality Tiering Gates.

Assigns every analyzed track:
  - `tier`: GOLD | SILVER | BRONZE | REJECT
  - `flags`: explicit machine-readable failure/warning tags (zero black-box VLM scoring!)

Calibrated physically for training high-fidelity stereo generative music models:
  - GOLD   : Studio-ready stereo music (true >=17.5 kHz bandwidth, no sharp low-bitrate brickwall
             <=16.5 kHz, clean dynamics & headroom, intact stereo/phase, active music not speech/drone)
  - SILVER : Usable high-bitrate stereo music (e.g. clean 192-320k MP3 >=15.5 kHz or mildly slammed
             masters with minor warnings; fine for base pretraining / style diversity)
  - BRONZE : Borderline / degraded (audible MP3 cutoff 13-15.5 kHz, heavy clipping, narrow stereo,
             or weak dynamics — usable only for auxiliary tagging or ablations, NOT clean audio pretraining)
  - REJECT : Unusable for generative audio training (decode failure, <25s, mono/fake-stereo,
             <13 kHz deep-fried cutoff, severe spectral holes/swirl, severe anti-phase, dead-air gaps,
             spoken word / podcast / pure noise / static drone)
"""

from __future__ import annotations

from typing import Any


def classify_track(rec: dict[str, Any]) -> dict[str, Any]:
    """Return {'tier', 'hard_rejects', 'warnings', 'quality_score'} from deterministic DSP features."""
    hard: list[str] = []
    warn: list[str] = []

    if not rec.get("decode_ok", False):
        return {"tier": "REJECT", "hard_rejects": ["DECODE_FAIL"], "warnings": [], "quality_score": 0.0}

    dur = float(rec.get("decoded_dur_s", 0.0))
    nat_ch = int(rec.get("native_channels", 2))
    nat_sr = int(rec.get("native_sr", 44100))
    bit_rate = float(rec.get("bit_rate_kbps", 0.0))
    codec_name = str(rec.get("codec_name", "")).lower()
    bw40 = float(rec.get("eff_bw_40db_hz", 0.0))
    cliff = float(rec.get("brickwall_cliff_hz", 0.0))
    holes = float(rec.get("spectral_hole_pct", 0.0))
    hf_air = float(rec.get("hf_air_ratio_db", -40.0))
    sub_r = float(rec.get("sub_bass_ratio_db", -20.0))
    lufs = float(rec.get("lufs_i", -70.0))
    crest = float(rec.get("crest_db", 0.0))
    clip_pct = float(rec.get("clip_pct", 0.0))
    clip_runs = float(rec.get("clip_runs_per_min", 0.0))
    act_r = float(rec.get("active_ratio", 0.0))
    mid_sil = float(rec.get("max_mid_silence_s", 0.0))
    sm_db = float(rec.get("side_mid_db", -40.0))
    anti = float(rec.get("anti_pct", 0.0))
    sm_noise = float(rec.get("sm_noise", 1.0))
    lr_bal = abs(float(rec.get("lr_bal_db", 0.0)))
    pulse = float(rec.get("pulse_ac", 0.0))
    tonal = float(rec.get("tonality", 0.0))
    hpss_harm = float(rec.get("hpss_harm_ratio", 0.0))
    centroid = float(rec.get("centroid_hz", 2000.0))
    voc_r = float(rec.get("voc_energy_ratio", 0.0))
    syll4 = float(rec.get("syllabic_mod_4hz", 0.0))
    s_div = float(rec.get("struct_diversity", 0.0))
    c_bass = float(rec.get("c_bass", 1.0))

    # Natural soft acoustic roll-off (e.g., solo piano, nylon guitar, cello, harp):
    # Lossless or >=192 kbps with NO sharp codec brickwall cliff, strongly harmonic/tonal,
    # and warm low centroid. Exempt from narrow-bandwidth / spectral-hole deep-fry rejects.
    is_lossless = codec_name in {"flac", "pcm_s16le", "pcm_s24le", "pcm_f32le", "alac", "wavpack"}
    is_soft_acoustic = (
        cliff == 0.0
        and (is_lossless or bit_rate >= 192.0)
        and tonal >= 0.95
        and hpss_harm >= 0.90
        and centroid < 750.0
    )

    # --- 1. Duration & Activity ---
    if dur < 25.0:
        hard.append("TOO_SHORT_<25S")
    if act_r < 0.55 or lufs < -38.0:
        hard.append("SILENT_OR_MOSTLY_DEAD")
    elif mid_sil >= 12.0:
        hard.append("LONG_MID_DEAD_GAP")
    elif mid_sil >= 6.0:
        warn.append("MID_SILENCE_GAP")

    # --- 2. Sample Rate & Stereo Integrity ---
    if nat_sr > 0 and nat_sr < 32000:
        hard.append(f"LOW_SR_{nat_sr}")
    if nat_ch < 2 or sm_db < -34.0:
        hard.append("MONO_OR_FAKE_STEREO")
    elif sm_db < -22.0:
        warn.append("VERY_NARROW_STEREO")
    if anti > 20.0 or sm_db > 4.0:
        hard.append("SEVERE_ANTIPHASE")
    elif anti > 8.0:
        warn.append("MILD_ANTIPHASE")
    if lr_bal > 4.5:
        hard.append("SEVERE_LR_IMBALANCE")
    elif lr_bal > 2.5:
        warn.append("LR_IMBALANCE")
    if c_bass < 0.25 and sm_db > -20.0:
        warn.append("OUT_OF_PHASE_STEREO_BASS")

    # --- 3. True Bandwidth & Lossy "Deep-Fry" Detection ---
    if is_soft_acoustic and bw40 < 15500.0:
        warn.append("SOFT_ACOUSTIC_ROLLOFF")
    else:
        if bw40 < 12000.0:
            hard.append("SEVERE_BANDWIDTH_<12K")
        elif bw40 < 15500.0:
            warn.append("LOW_BANDWIDTH_<15.5K")
        elif bw40 < 17500.0:
            warn.append("MOD_BANDWIDTH_<17.5K")

    if 0.0 < cliff <= 14500.0:
        hard.append("DEEP_FRIED_BRICKWALL_<=14.5K")
    elif 0.0 < cliff <= 16500.0:
        warn.append("MP3_128K_BRICKWALL_<=16.5K")
    elif 0.0 < cliff <= 19000.0:
        warn.append("MP3_192K_BRICKWALL_<=19K")

    if not is_soft_acoustic:
        if holes > 28.0:
            hard.append("SEVERE_SPECTRAL_HOLES")
        elif holes > 15.0:
            warn.append("LOSSY_SPECTRAL_HOLES")

        if hf_air < -42.0 and bw40 < 15000.0:
            warn.append("DULL_MUFFLED_TOP")

    # High-frequency stereo collapse (MP3 intensity stereo / low-bitrate M/S collapse)
    # 0% false positives on studio FLAC & MUSDB18-HQ; catches 68% of 96k JamendoMaxCaps!
    # Empirical 16.2k corpus calibration: lossless FLAC sm_noise p99=3.57 (wide-panned cymbals/guitars
    # hit 1.5-2.8 legitimately), whereas lossy MP3 stereo swirl shoots to p90=5.25 / p95=9.02.
    if sm_noise < 0.18 and sm_db > -26.0 and hf_air > -40.0:
        warn.append("HF_STEREO_COLLAPSE")
    elif sm_noise > (4.0 if is_lossless else 3.2) and hf_air > -40.0:
        warn.append("HARSH_SIDE_NOISE_SWIRL")

    # --- 4. Clipping & Mastering Damage ---
    if clip_pct > 2.0 or clip_runs > 1500.0:
        hard.append("SEVERE_DIGITAL_CLIPPING")
    elif clip_pct > 0.35 or clip_runs > 350.0:
        warn.append("HEAVY_CLIPPING")
    if crest < 4.5:
        hard.append("BRICKWALL_SQUASHED_<4.5DB")
    elif crest < 6.5:
        warn.append("OVER_LIMITED_CREST_<6.5DB")

    # --- 5. Non-Music / Speech / Static Noise / Drone Contamination ---
    if tonal < 0.25 and pulse < 0.10:
        hard.append("NONMUSIC_NOISE")
    elif voc_r > 0.78 and sub_r < -18.0 and pulse < 0.14 and syll4 > 0.24:
        hard.append("LIKELY_SPEECH_OR_PODCAST")
    elif s_div < 0.015 and pulse < 0.12:
        hard.append("STATIC_DRONE_OR_TEST_TONE")
    elif pulse < 0.08 and s_div < 0.04:
        warn.append("WEAK_RHYTHM_OR_AMBIENT")

    # --- Tier Assignment ---
    severe_warn_keys = {
        "MP3_128K_BRICKWALL_<=16.5K",
        "LOW_BANDWIDTH_<15.5K",
        "HEAVY_CLIPPING",
        "LOSSY_SPECTRAL_HOLES",
        "HF_STEREO_COLLAPSE",
    }
    n_severe_warn = sum(1 for w in warn if w in severe_warn_keys)

    if len(hard) > 0:
        tier = "REJECT"
    elif n_severe_warn >= 2:
        tier = "BRONZE"
    elif n_severe_warn == 1 or len(warn) >= 3:
        tier = "SILVER" if (bw40 >= 15500.0 or is_soft_acoustic) and "LOW_BANDWIDTH_<15.5K" not in warn else "BRONZE"
    elif len(warn) == 0 and bw40 >= 17500.0 and (cliff == 0.0 or cliff >= 19500.0):
        tier = "GOLD"
    else:
        tier = "SILVER"

    # Transparent 0-100 composite diagnostic score (for ranking best/median/worst tracks within a dataset)
    score = 100.0
    score -= 25.0 * len(hard)
    score -= 8.0 * n_severe_warn
    score -= 3.5 * (len(warn) - n_severe_warn)
    if not is_soft_acoustic:
        score -= max(0.0, (18500.0 - bw40) / 350.0)
        score -= min(15.0, holes * 0.5)
    score -= min(12.0, anti * 0.5)
    score = float(max(0.0, min(100.0, score)))

    return {
        "tier": tier,
        "hard_rejects": hard,
        "warnings": warn,
        "quality_score": round(score, 1),
    }
