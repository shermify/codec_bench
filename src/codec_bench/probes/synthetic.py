"""Diagnostic synthetic audio probes designed to expose hidden neural codec artifacts."""

from __future__ import annotations

import numpy as np
from scipy import signal

from codec_bench.types import AudioSignal


def _fade_edges(wav: np.ndarray, sr: int, fade_ms: float = 5.0) -> np.ndarray:
    n_fade = min(int(sr * fade_ms / 1000.0), wav.shape[-1] // 4)
    if n_fade <= 1:
        return wav
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))
    out = wav.copy()
    out[..., :n_fade] *= ramp
    out[..., -n_fade:] *= ramp[::-1]
    return out


def make_impulse_train(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Crisp bandlimited impulses & double-clicks placed at varied frame/patch alignments.

    Exposes: pre-ringing/acausal leakage, transient smearing, stride/patch-grid sensitivity,
    and stereo transient phase alignment.
    """
    n = int(round(sr * duration_sec))
    wav = np.zeros((2, n), dtype=np.float32)

    # Create a clean minimum-phase-ish narrow sinc/Gaussian micro-impulse (width ~0.12 ms)
    half_w = 24
    idx = np.arange(-half_w, half_w + 1, dtype=np.float64)
    # 18 kHz windowed sinc pulse so it is bandlimited cleanly below Nyquist
    fc = min(18000.0, 0.42 * sr) / sr
    kernel = np.sinc(2.0 * fc * idx) * np.hanning(len(idx))
    kernel = (kernel / np.max(np.abs(kernel)) * 0.85).astype(np.float32)

    def place_pulse(sample_pos: int, amp_l: float, amp_r: float) -> None:
        s0 = sample_pos - half_w
        s1 = sample_pos + half_w + 1
        if s0 >= 0 and s1 <= n:
            wav[0, s0:s1] += amp_l * kernel
            wav[1, s0:s1] += amp_r * kernel

    # Deliberately place impulses at diverse alignments relative to 256, 320, and 4096 grids
    impulse_positions: list[int] = []
    # Single center impulses at ~0.5s, 1.2s, 1.9s, 2.6s with prime offsets
    base_times = [0.5, 1.15, 1.85, 2.55]
    offsets = [0, 128, 160, 2048]  # on-grid, half-256-patch, half-320-hop, half-4096-frame
    for t_sec, off in zip(base_times, offsets):
        pos = (int(t_sec * sr) // 4096) * 4096 + off
        place_pulse(pos, 1.0, 1.0)
        impulse_positions.append(pos)

    # Hard-panned L and R impulses (tests stereo transient crosstalk)
    p_l = int(3.2 * sr)
    p_r = int(3.7 * sr)
    place_pulse(p_l, 1.0, 0.0)
    place_pulse(p_r, 0.0, 1.0)
    impulse_positions.extend([p_l, p_r])

    # Double-click pairs at 3ms, 8ms, 20ms spacing (tests temporal resolution / masking)
    for t_sec, gap_ms in [(4.3, 3.0), (4.85, 8.0), (5.4, 20.0)]:
        p1 = int(t_sec * sr)
        p2 = p1 + int(sr * gap_ms / 1000.0)
        place_pulse(p1, 0.9, 0.9)
        place_pulse(p2, 0.7, -0.7)  # second click inverted on R!
        impulse_positions.append(p1)

    return AudioSignal(
        waveform=np.clip(wav, -1.0, 1.0),
        sample_rate=sr,
        name="01_impulse_transients",
        category="synthetic",
        probe_type="impulse_train",
        metadata={
            "description": "Bandlimited Dirac-like impulses, grid-shifted hits, hard-panned transients, and micro-spaced double clicks.",
            "impulse_positions": impulse_positions[:4],  # clean isolated center impulses for pre-ringing measurement
        },
    )


def make_log_chirp_sweep(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """20 Hz -> 20 kHz logarithmic sine sweep + stepped high-frequency probes.

    Exposes: exact bandwidth cutoff (-3/-6/-12 dB), aliasing/mirror foldover,
    frequency-dependent phase & gain ripple.
    """
    n = int(round(sr * duration_sec))
    sweep_n = int(round(sr * 4.5))
    t = np.arange(sweep_n, dtype=np.float64) / sr
    f0 = 20.0
    f1 = min(20000.0, 0.46 * sr)
    # Logarithmic chirp
    sweep = 0.55 * signal.chirp(t, f0=f0, f1=f1, t1=t[-1], method="logarithmic")
    sweep = _fade_edges(sweep.astype(np.float32), sr, fade_ms=20.0)

    wav = np.zeros((2, n), dtype=np.float32)
    wav[0, :sweep_n] = sweep
    # Slight 90-degree phase shift or tiny delay on R? Keep identical on sweep so aliasing analysis is clean,
    # and add subtle harmonic-free stepped HF tones in the last 1.5s
    wav[1, :sweep_n] = sweep

    # Last 1.5s: stepped pure tones at 10k, 14k, 16k, 18k, 19.5k Hz (0.25s each)
    hf_freqs = [10000.0, 14000.0, 16000.0, 18000.0, min(19500.0, 0.45 * sr)]
    seg_len = int(0.25 * sr)
    cursor = sweep_n + int(0.15 * sr)
    step_segments = []
    for f in hf_freqs:
        if cursor + seg_len > n:
            break
        ts = np.arange(seg_len, dtype=np.float64) / sr
        tone = (0.4 * np.sin(2.0 * np.pi * f * ts)).astype(np.float32)
        tone = _fade_edges(tone, sr, fade_ms=10.0)
        wav[0, cursor : cursor + seg_len] = tone
        wav[1, cursor : cursor + seg_len] = tone
        step_segments.append({"freq_hz": float(f), "start": cursor, "end": cursor + seg_len})
        cursor += seg_len + int(0.03 * sr)

    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="02_log_chirp_bandwidth",
        category="synthetic",
        probe_type="log_chirp_sweep",
        metadata={
            "description": "20 Hz to 20 kHz log sine sweep followed by stepped HF pure tones (10–19.5 kHz).",
            "sweep_samples": sweep_n,
            "f0": f0,
            "f1": f1,
            "step_segments": step_segments,
        },
    )


def make_two_tone_imd(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Three precision multi-tone segments for THD+N and Intermodulation Distortion (IMD).

    Seg 1 (0-2s): SMPTE IMD — 60 Hz (-6 dBFS) + 7000 Hz (-18 dBFS) -> catches bass-modulating-treble pumping.
    Seg 2 (2-4s): CCIF HF twin-tone — 13 kHz + 14 kHz -> catches difference-tone (1 kHz) nonlinear foldover.
    Seg 3 (4-6s): Musical pure-sine fifth dyad — 440 Hz + 660 Hz -> catches phantom harmonics & inharmonicity.
    """
    n = int(round(sr * duration_sec))
    seg = n // 3
    t = np.arange(seg, dtype=np.float64) / sr

    # Seg 1: SMPTE 60 Hz + 7000 Hz (4:1 amplitude ratio)
    s1 = 0.50 * np.sin(2.0 * np.pi * 60.0 * t) + 0.125 * np.sin(2.0 * np.pi * 7000.0 * t)
    s1 = _fade_edges(s1.astype(np.float32), sr, fade_ms=25.0)

    # Seg 2: CCIF 13 kHz + 14 kHz
    s2 = 0.30 * np.sin(2.0 * np.pi * 13000.0 * t) + 0.30 * np.sin(2.0 * np.pi * 14000.0 * t)
    s2 = _fade_edges(s2.astype(np.float32), sr, fade_ms=25.0)

    # Seg 3: 440 Hz + 660 Hz dyad
    s3 = 0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.35 * np.sin(2.0 * np.pi * 660.0 * t)
    s3 = _fade_edges(s3.astype(np.float32), sr, fade_ms=25.0)

    mono = np.concatenate([s1, s2, s3])[:n]
    wav = np.stack([mono, mono], axis=0)

    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="03_two_tone_imd",
        category="synthetic",
        probe_type="two_tone_imd",
        metadata={
            "description": "SMPTE (60Hz+7kHz), CCIF (13kHz+14kHz), and harmonic dyad (440Hz+660Hz) nonlinear distortion probes.",
            "segments": [
                {"name": "smpte", "start": 0, "end": seg, "freqs": [60.0, 7000.0]},
                {"name": "ccif", "start": seg, "end": 2 * seg, "freqs": [13000.0, 14000.0]},
                {"name": "dyad", "start": 2 * seg, "end": 3 * seg, "freqs": [440.0, 660.0]},
            ],
        },
    )


def make_stereo_phase_geometry(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Four stereo geometry probes: hard-pan isolation, Haas ITD, pure Side (L=-R), and stereo rotation.

    Exposes: L/R bleed/crosstalk, ITD/IPD phase destruction, mid/side collapse, mono-sum comb filtering.
    """
    n = int(round(sr * duration_sec))
    seg = n // 4
    t = np.arange(seg, dtype=np.float64) / sr
    wav = np.zeros((2, n), dtype=np.float32)

    def harmonic_tone(f0: float, n_harm: int = 8) -> np.ndarray:
        sig = np.zeros_like(t)
        for k in range(1, n_harm + 1):
            if k * f0 < 0.42 * sr:
                sig += (1.0 / (k**1.3)) * np.sin(2.0 * np.pi * k * f0 * t)
        return (0.45 * sig / max(np.max(np.abs(sig)), 1e-6)).astype(np.float32)

    # Seg 1: Hard-panned distinct pitches (L=261.63 Hz C4, R=392.00 Hz G4) -> tests stereo separation / crosstalk
    s1_l = _fade_edges(harmonic_tone(261.63, 10), sr, 20.0)
    s1_r = _fade_edges(harmonic_tone(392.00, 10), sr, 20.0)
    wav[0, 0:seg] = s1_l
    wav[1, 0:seg] = s1_r

    # Seg 2: Haas micro-delay (0.45 ms ITD = ~20 samples) on wideband rich chord -> tests sub-ms IPD preservation
    chord = harmonic_tone(220.0, 14) + 0.7 * harmonic_tone(329.63, 12) + 0.5 * harmonic_tone(523.25, 10)
    chord = (0.45 * chord / max(np.max(np.abs(chord)), 1e-6)).astype(np.float32)
    itd_samples = int(round(0.00045 * sr))
    s2_l = _fade_edges(chord, sr, 20.0)
    s2_r = _fade_edges(np.roll(chord, itd_samples), sr, 20.0)
    wav[0, seg : 2 * seg] = s2_l
    wav[1, seg : 2 * seg] = s2_r

    # Seg 3: Pure Side signal (L = -R) -> tests out-of-phase survival & mono-sum cancellation integrity
    pad = harmonic_tone(196.0, 12) + 0.6 * harmonic_tone(293.66, 10)
    pad = _fade_edges((0.42 * pad / max(np.max(np.abs(pad)), 1e-6)).astype(np.float32), sr, 20.0)
    wav[0, 2 * seg : 3 * seg] = pad
    wav[1, 2 * seg : 3 * seg] = -pad

    # Seg 4: Smooth constant-power stereo pan sweep across L -> R -> L
    pan_tone = harmonic_tone(330.0, 16)
    pan_pos = 0.5 * (1.0 + np.sin(2.0 * np.pi * 0.65 * t))  # [0, 1]
    g_l = np.cos(0.5 * np.pi * pan_pos).astype(np.float32)
    g_r = np.sin(0.5 * np.pi * pan_pos).astype(np.float32)
    wav[0, 3 * seg : 4 * seg] = _fade_edges(pan_tone * g_l, sr, 20.0)
    wav[1, 3 * seg : 4 * seg] = _fade_edges(pan_tone * g_r, sr, 20.0)

    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="04_stereo_phase_geometry",
        category="synthetic",
        probe_type="stereo_phase_geometry",
        metadata={
            "description": "Hard-pan isolation, 0.45 ms Haas ITD delay, pure Side (L=-R) cancellation, and smooth stereo pan.",
            "seg_len": seg,
            "itd_samples": itd_samples,
        },
    )


def make_sustained_harmonic_gliss(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Lush polyphonic Cm9 sustained pad + slow microtonal pitch glissando.

    Exposes: metallic/robotic phasing, spectral flatness drift, pitch instability,
    beating/warbling modulation artifacts on sustained instruments.
    """
    n = int(round(sr * duration_sec))
    mid = n // 2
    t1 = np.arange(mid, dtype=np.float64) / sr
    t2 = np.arange(n - mid, dtype=np.float64) / sr

    # Part 1: Rich sustained Cm9 chord (C3, G3, Bb3, D4, Eb4, G4) with mild stereo detune
    notes_hz = [130.81, 196.00, 233.08, 293.66, 311.13, 392.00]
    p1_l = np.zeros_like(t1)
    p1_r = np.zeros_like(t1)
    for idx, f0 in enumerate(notes_hz):
        detune = 1.0 + (0.0012 if idx % 2 == 0 else -0.0012)
        for k in range(1, 13):
            if k * f0 < 0.42 * sr:
                amp = 1.0 / (k**1.45)
                p1_l += amp * np.sin(2.0 * np.pi * k * f0 * t1 + 0.3 * idx)
                p1_r += amp * np.sin(2.0 * np.pi * k * (f0 * detune) * t1 + 0.9 * idx)
    scale = 0.45 / max(np.max(np.abs(p1_l)), np.max(np.abs(p1_r)), 1e-6)
    p1 = _fade_edges(np.stack([p1_l * scale, p1_r * scale], axis=0).astype(np.float32), sr, 30.0)

    # Part 2: Slow microtonal glissando (A4 440 Hz -> C5 523.25 Hz) with 6 clean harmonics
    f_start, f_end = 440.0, 523.25
    # Exponential frequency trajectory -> integral of f(t) dt gives instantaneous phase
    dur2 = (n - mid) / sr
    k_rate = np.log(f_end / f_start) / dur2
    phase_base = 2.0 * np.pi * (f_start / k_rate) * (np.exp(k_rate * t2) - 1.0)
    gliss = np.zeros_like(t2)
    for h in range(1, 8):
        gliss += (1.0 / (h**1.5)) * np.sin(h * phase_base)
    gliss = (0.45 * gliss / max(np.max(np.abs(gliss)), 1e-6)).astype(np.float32)
    p2 = _fade_edges(np.stack([gliss, gliss], axis=0), sr, 30.0)

    wav = np.concatenate([p1, p2], axis=1)
    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="05_sustained_harmonic_gliss",
        category="synthetic",
        probe_type="sustained_harmonic_gliss",
        metadata={
            "description": "Sustained stereo Cm9 harmonic pad followed by slow microtonal harmonic glissando.",
            "split_sample": mid,
        },
    )


def make_reverb_tail_silence(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Crisp pluck + exponential stereo reverb decay down to -85 dBFS + digital silence + -48 dBFS quiet tone.

    Exposes: underwater 'burbles' in reverb tails, noise-gate chopping, hallucinated silence floor,
    DC offset, and low-amplitude quantization breakdown.
    """
    rng = np.random.default_rng(2026)
    n = int(round(sr * duration_sec))
    wav = np.zeros((2, n), dtype=np.float32)

    # 0.0 -> 3.6s: Pluck + dense filtered stereo decaying reverb tail (-3 dBFS -> -85 dBFS)
    tail_n = int(3.6 * sr)
    t = np.arange(tail_n, dtype=np.float64) / sr
    # Harmonic bell-like excitation + decorrelated diffuse noise tail
    bell = (
        0.5 * np.sin(2.0 * np.pi * 523.25 * t) * np.exp(-t * 3.2)
        + 0.35 * np.sin(2.0 * np.pi * 783.99 * t) * np.exp(-t * 4.0)
        + 0.25 * np.sin(2.0 * np.pi * 1567.98 * t) * np.exp(-t * 5.0)
    )
    # Diffuse stereo reverb bed (bandlimited warm noise decaying smoothly by ~25 dB/sec)
    b_lp, a_lp = signal.butter(3, 6500.0 / (0.5 * sr), btype="low")
    noise_l = signal.lfilter(b_lp, a_lp, rng.standard_normal(tail_n))
    noise_r = signal.lfilter(b_lp, a_lp, rng.standard_normal(tail_n))
    env = np.exp(-t * 2.6)  # ~22.6 dB/s decay -> -81 dB at 3.6s
    attack = np.minimum(1.0, t / 0.008)
    tail_l = (bell + 0.35 * noise_l) * env * attack
    tail_r = (bell + 0.35 * noise_r) * env * attack
    peak = max(np.max(np.abs(tail_l)), np.max(np.abs(tail_r)), 1e-6)
    wav[0, :tail_n] = (0.7 * tail_l / peak).astype(np.float32)
    wav[1, :tail_n] = (0.7 * tail_r / peak).astype(np.float32)

    # 3.6 -> 4.8s: True digital silence (0.0)
    silence_start = int(3.7 * sr)
    silence_end = int(4.8 * sr)

    # 4.8 -> 6.0s: Ultra-quiet -48 dBFS pure 1000 Hz stereo sine (tests quiet-signal gating/crushing)
    q_start = int(4.9 * sr)
    q_end = n - int(0.05 * sr)
    tq = np.arange(q_end - q_start, dtype=np.float64) / sr
    amp_m48 = 10.0 ** (-48.0 / 20.0)
    quiet_tone = _fade_edges((amp_m48 * np.sin(2.0 * np.pi * 1000.0 * tq)).astype(np.float32), sr, 15.0)
    wav[0, q_start:q_end] = quiet_tone
    wav[1, q_start:q_end] = quiet_tone

    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="06_reverb_tail_silence",
        category="synthetic",
        probe_type="reverb_tail_silence",
        metadata={
            "description": "Decaying stereo reverb tail (-3 to -85 dBFS), digital zero silence, and -48 dBFS quiet tone.",
            "tail_end": tail_n,
            "silence_start": silence_start,
            "silence_end": silence_end,
            "quiet_start": q_start,
            "quiet_end": q_end,
        },
    )


def make_dense_polyphonic_mix(sr: int = 44100, duration_sec: float = 6.0) -> AudioSignal:
    """Reproducible full-arrangement synthetic musical track (120 BPM, stereo, full bandwidth).

    Combines punchy sub-bass & kick, crisp snare & hi-hat transients, warm polyphonic keys,
    wide stereo arpeggio bells, and subtle air/reverb. Serves as a deterministic musical stress test.
    """
    rng = np.random.default_rng(42)
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / sr
    bpm = 120.0
    beat_sec = 60.0 / bpm  # 0.5s per beat, 16 beats in 8s
    mix_l = np.zeros(n, dtype=np.float64)
    mix_r = np.zeros(n, dtype=np.float64)

    # 1. Chord progression (Cm9 -> Abmaj7 -> Fm9 -> G7alt), 2s per chord
    chords = [
        [130.81, 196.00, 233.08, 293.66, 311.13],  # Cm9
        [103.83, 155.56, 207.65, 246.94, 311.13],  # Abmaj7
        [87.31, 130.81, 174.61, 207.65, 261.63],   # Fm7
        [98.00, 146.83, 185.00, 246.94, 311.13],   # G7#5
    ]
    bar_n = int(2.0 * sr)
    for b_idx, chord in enumerate(chords):
        s0 = b_idx * bar_n
        s1 = min(n, s0 + bar_n)
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        env = np.minimum(1.0, tb / 0.03) * np.exp(-tb * 0.45)
        pad_l = np.zeros_like(tb)
        pad_r = np.zeros_like(tb)
        for j, f0 in enumerate(chord):
            pan = 0.25 + 0.5 * (j / max(len(chord) - 1, 1))
            # Electric-piano-like timbre (fundamental + warm 2nd/3rd/5th + tiny bell tine)
            tone = (
                1.0 * np.sin(2.0 * np.pi * f0 * tb)
                + 0.42 * np.sin(2.0 * np.pi * 2 * f0 * tb) * np.exp(-tb * 0.9)
                + 0.18 * np.sin(2.0 * np.pi * 3 * f0 * tb) * np.exp(-tb * 1.4)
                + 0.08 * np.sin(2.0 * np.pi * 5 * f0 * tb) * np.exp(-tb * 2.5)
                + 0.04 * np.sin(2.0 * np.pi * 7 * f0 * tb) * np.exp(-tb * 5.0)
            )
            pad_l += tone * np.cos(0.5 * np.pi * pan)
            pad_r += tone * np.sin(0.5 * np.pi * pan)
        mix_l[s0:s1] += 0.14 * pad_l * env
        mix_r[s0:s1] += 0.14 * pad_r * env

        # Sub-bass following chord root (mono centered, clean 1st+2nd harmonic)
        f_bass = chord[0] * 0.5
        bass_env = np.minimum(1.0, tb / 0.015) * np.exp(-tb * 0.3)
        bass = (0.85 * np.sin(2.0 * np.pi * f_bass * tb) + 0.25 * np.sin(2.0 * np.pi * 2 * f_bass * tb)) * bass_env
        mix_l[s0:s1] += 0.22 * bass
        mix_r[s0:s1] += 0.22 * bass

    # 2. High-register stereo bell arpeggio (16th notes, alternating L/R)
    arp_notes = [523.25, 622.25, 783.99, 932.33, 1046.50, 1244.51, 1567.98, 1174.66]
    step_sec = beat_sec / 4.0  # 0.125s
    n_steps = int(duration_sec / step_sec)
    for step in range(n_steps):
        s0 = int(step * step_sec * sr)
        dur_note = min(int(0.35 * sr), n - s0)
        if dur_note <= 16:
            continue
        tn = np.arange(dur_note, dtype=np.float64) / sr
        f_arp = arp_notes[(step * 3 + (step // 8)) % len(arp_notes)]
        # FM-like glassy bell
        mod = 1.2 * np.exp(-tn * 14.0) * np.sin(2.0 * np.pi * (2.0 * f_arp) * tn)
        bell = np.sin(2.0 * np.pi * f_arp * tn + mod) * np.minimum(1.0, tn / 0.002) * np.exp(-tn * 8.5)
        pan = 0.2 if step % 2 == 0 else 0.8
        mix_l[s0 : s0 + dur_note] += 0.13 * bell * np.cos(0.5 * np.pi * pan)
        mix_r[s0 : s0 + dur_note] += 0.13 * bell * np.sin(0.5 * np.pi * pan)

    # 3. Drums: Kick (beats 0, 2), Snare (beats 1, 3), Crisp Hi-hats (every 8th/16th)
    b_hp, a_hp = signal.butter(4, 7500.0 / (0.5 * sr), btype="high")
    b_sn, a_sn = signal.butter(3, [1400.0 / (0.5 * sr), 11000.0 / (0.5 * sr)], btype="band")
    n_beats = int(duration_sec / beat_sec)
    for beat in range(n_beats):
        s0 = int(beat * beat_sec * sr)
        # Kick on beats 0, 2 (plus syncopated kick on 2.5)
        if beat % 2 == 0:
            k_len = min(int(0.28 * sr), n - s0)
            tk = np.arange(k_len, dtype=np.float64) / sr
            # Pitch-dropping sine kick (155 Hz -> 48 Hz) + micro click
            f_inst = 48.0 + 115.0 * np.exp(-tk * 38.0)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
            kick = np.sin(phase) * np.exp(-tk * 10.0) * np.minimum(1.0, tk / 0.0015)
            click = 0.35 * np.sin(2.0 * np.pi * 2400.0 * tk) * np.exp(-tk * 350.0)
            k_sig = 0.42 * (kick + click)
            mix_l[s0 : s0 + k_len] += k_sig
            mix_r[s0 : s0 + k_len] += k_sig

        # Snare on beats 1, 3
        if beat % 2 == 1:
            sn_len = min(int(0.22 * sr), n - s0)
            ts = np.arange(sn_len, dtype=np.float64) / sr
            body = np.sin(2.0 * np.pi * 195.0 * ts) * np.exp(-ts * 24.0)
            nz_l = signal.lfilter(b_sn, a_sn, rng.standard_normal(sn_len)) * np.exp(-ts * 18.0)
            nz_r = signal.lfilter(b_sn, a_sn, rng.standard_normal(sn_len)) * np.exp(-ts * 18.0)
            mix_l[s0 : s0 + sn_len] += 0.28 * body + 0.34 * nz_l
            mix_r[s0 : s0 + sn_len] += 0.28 * body + 0.34 * nz_r

        # Crisp wide hi-hats (8th notes, slightly panned right + stereo air)
        for sub in (0.0, 0.5):
            h0 = int((beat + sub) * beat_sec * sr)
            h_len = min(int(0.075 * sr), n - h0)
            if h_len <= 16:
                continue
            th = np.arange(h_len, dtype=np.float64) / sr
            decay = 55.0 if sub == 0.0 else 85.0
            hat_l = signal.lfilter(b_hp, a_hp, rng.standard_normal(h_len)) * np.exp(-th * decay)
            hat_r = signal.lfilter(b_hp, a_hp, rng.standard_normal(h_len)) * np.exp(-th * decay)
            mix_l[h0 : h0 + h_len] += 0.14 * hat_l
            mix_r[h0 : h0 + h_len] += 0.20 * hat_r

    # Gentle soft-limit normalize to -1.5 dBFS peak
    wav = np.stack([mix_l, mix_r], axis=0)
    peak = max(np.max(np.abs(wav)), 1e-6)
    wav = (0.84 * wav / peak).astype(np.float32)
    wav = _fade_edges(wav, sr, fade_ms=15.0)

    return AudioSignal(
        waveform=wav,
        sample_rate=sr,
        name="07_dense_polyphonic_mix",
        category="synthetic",
        probe_type="dense_polyphonic_mix",
        metadata={
            "description": "120 BPM full-bandwidth stereo musical arrangement (sub-bass, kick/snare/hi-hat transients, Cm9 keys, stereo FM bells).",
            "bpm": bpm,
        },
    )


def build_synthetic_suite(sr: int = 44100, selected: list[str] | None = None) -> list[AudioSignal]:
    """Generate the complete synthetic diagnostic probe suite (or a named subset)."""
    builders = {
        "impulse_train": make_impulse_train,
        "log_chirp_sweep": make_log_chirp_sweep,
        "two_tone_imd": make_two_tone_imd,
        "stereo_phase_geometry": make_stereo_phase_geometry,
        "sustained_harmonic_gliss": make_sustained_harmonic_gliss,
        "reverb_tail_silence": make_reverb_tail_silence,
        "dense_polyphonic_mix": make_dense_polyphonic_mix,
    }
    keys = selected if selected is not None else list(builders.keys())
    signals: list[AudioSignal] = []
    for k in keys:
        if k not in builders:
            raise ValueError(f"Unknown synthetic probe '{k}'. Available: {list(builders)}")
        signals.append(builders[k](sr=sr))
    return signals
