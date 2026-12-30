"""Export benchmark results to JSON, flat CSV, and an interactive HTML forensic workbench."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import jinja2

from codec_bench.types import BenchmarkSummary

# Key headline metrics with direction ("lower" or "higher" is better) and display metadata
HEADLINE_METRICS: list[tuple[str, str, str, str]] = [
    # (key, label, format, better)
    ("mr_stft_combined", "MR-STFT ↓", "{:.3f}", "lower"),
    ("mel_l1_db", "Mel L1 (dB) ↓", "{:.2f}", "lower"),
    ("clap_cosine_sim", "CLAP Sim ↑", "{:.4f}", "higher"),
    ("clap_fad", "CLAP-FAD ↓", "{:.4f}", "lower"),
    ("si_sdr_db", "SI-SDR (dB) ↑", "{:.2f}", "higher"),
    ("envelope_corr", "Env Corr ↑", "{:.4f}", "higher"),
    ("phase_resynthesis_gap", "Phase Gap", "{:.3f}", "neutral"),
    ("hf_retention_14k_20k_db", "14–20k Air (dB)", "{:+.1f}", "abs_lower"),
    ("transient_sharpness_ratio", "Transient Ratio", "{:.2f}", "near_1"),
    ("ipd_err_mid_rad", "IPD Mid (rad) ↓", "{:.3f}", "lower"),
    ("mono_collapse_ratio", "Mono Pen. ↓", "{:.2f}×", "lower"),
    ("grid_max_anomaly_db", "Grid Spike (dB) ↓", "{:.1f}", "lower"),
    ("shift_invariance_mean_mrstft", "Shift Div ↓", "{:.3f}", "lower"),
    ("perturb_sensitivity_slope", "Latent Sens ↓", "{:.2f}", "lower"),
    ("rtf", "RTF ↓", "{:.4f}×", "lower"),
]

PROBE_METRIC_LABELS: dict[str, tuple[str, str]] = {
    "probe_pre_ringing_db": ("Pre-Ringing (dB rel peak, lower=cleaner)", "{:.1f} dB"),
    "probe_impulse_peak_atten_db": ("Impulse Peak Atten (0 dB ideal)", "{:+.2f} dB"),
    "probe_impulse_smear_ratio": ("Impulse Width Smear Ratio (1.0 ideal)", "{:.2f}×"),
    "probe_impulse_crosstalk_db": ("Hard-Pan Impulse Crosstalk (lower=cleaner)", "{:.1f} dB"),
    "probe_chirp_aliasing_and_hd_db": ("Chirp Aliasing + HD (lower=cleaner)", "{:.1f} dB"),
    "probe_hf_16k_gain_db": ("16 kHz Pure Tone Gain (0 dB ideal)", "{:+.1f} dB"),
    "probe_hf_18k_gain_db": ("18 kHz Pure Tone Gain (0 dB ideal)", "{:+.1f} dB"),
    "probe_smpte_sideband_imd_db": ("SMPTE 60Hz+7kHz Sideband IMD (lower=cleaner)", "{:.1f} dB"),
    "probe_smpte_thdn_db": ("SMPTE Total Distortion+Noise (lower=cleaner)", "{:.1f} dB"),
    "probe_ccif_diff_1k_db": ("CCIF 14k–13k → 1kHz Diff Tone (lower=cleaner)", "{:.1f} dB"),
    "probe_dyad_thdn_db": ("440+660Hz Musical Dyad THD+N (lower=cleaner)", "{:.1f} dB"),
    "probe_hardpan_crosstalk_db": ("Hard-Pan L/R Crosstalk (lower=cleaner)", "{:.1f} dB"),
    "probe_haas_itd_err_samples": ("0.45ms Haas ITD Error (0 samp ideal)", "{:.1f} samp"),
    "probe_pure_side_mono_leak_db": ("Pure-Side (L=-R) Mono Leak (lower=cleaner)", "{:.1f} dB"),
    "probe_silence_floor_db": ("Digital Silence Floor (lower=cleaner)", "{:.1f} dBFS"),
    "probe_quiet_reverb_mrstft": ("Quiet Reverb Tail (-45..-75dB) MR-STFT", "{:.3f}"),
    "probe_quiet_tone_level_err_db": ("-48 dBFS Quiet Tone Level Error", "{:+.1f} dB"),
    "probe_quiet_tone_1k_snr_db": ("-48 dBFS Quiet Tone 1kHz SNR (higher=better)", "{:.1f} dB"),
}


def _fmt(val: Any, fmt_str: str) -> str:
    if val is None:
        return "—"
    try:
        return fmt_str.format(float(val))
    except Exception:
        return str(val)


def _find_best_codec(aggregates: dict[str, dict[str, Any]], key: str, mode: str) -> str | None:
    if mode == "neutral":
        return None
    candidates: list[tuple[float, str]] = []
    for cname, agg in aggregates.items():
        v = agg["overall"].get(key)
        if v is None:
            continue
        fv = float(v)
        if mode == "lower":
            score = fv
        elif mode == "higher":
            score = -fv
        elif mode == "abs_lower":
            score = abs(fv)
        elif mode == "near_1":
            score = abs(fv - 1.0)
        else:
            continue
        candidates.append((score, cname))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def export_csv(summary: BenchmarkSummary, path: Path) -> Path:
    """Export flat per-(codec, item) metrics CSV for pandas/Jupyter analysis."""
    all_keys: list[str] = sorted({k for ev in summary.evaluations for k in ev["metrics"].keys()})
    fieldnames = ["codec_name", "item_name", "category", "probe_type", "duration_sec"] + all_keys

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in summary.evaluations:
            row: dict[str, Any] = {
                "codec_name": ev["codec_name"],
                "item_name": ev["item_name"],
                "category": ev["category"],
                "probe_type": ev["probe_type"],
                "duration_sec": ev["duration_sec"],
            }
            for k in all_keys:
                row[k] = ev["metrics"].get(k)
            writer.writerow(row)
    return path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>codec-bench Forensic Report — {{ summary.run_id }}</title>
<style>
  :root {
    --bg: #020617;
    --panel: #0f172a;
    --panel2: #111c36;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pink: #f472b6;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #fb7185;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border-bottom: 1px solid var(--border);
    padding: 24px 32px;
  }
  header h1 { margin: 0 0 6px; font-size: 1.75rem; letter-spacing: -0.02em; }
  .meta-row { color: var(--muted); font-size: 0.88rem; display: flex; gap: 18px; flex-wrap: wrap; }
  .pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #1e293b;
    color: var(--accent);
  }
  main { max-width: 1480px; margin: 0 auto; padding: 24px 28px 64px; }
  section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 24px;
  }
  h2 {
    margin: 0 0 14px;
    font-size: 1.2rem;
    color: #f8fafc;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }
  h3 { margin: 14px 0 8px; font-size: 1.02rem; color: #f1f5f9; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    white-space: nowrap;
  }
  th:first-child, td:first-child { text-align: left; font-weight: 600; }
  th { color: var(--muted); font-weight: 600; background: #0b1224; position: sticky; top: 0; }
  tr:hover td { background: rgba(56, 189, 248, 0.05); }
  td.best { color: var(--green); font-weight: 700; background: rgba(52, 211, 153, 0.09); }
  .findings-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
    gap: 12px;
  }
  .finding {
    background: var(--panel2);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.87rem;
  }
  .finding.warning { border-left-color: var(--amber); }
  .finding.positive { border-left-color: var(--green); }
  .finding.insight { border-left-color: var(--accent); }
  .finding-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; gap: 8px; }
  .finding-title { font-weight: 700; color: #f8fafc; }
  .finding-codec { font-size: 0.75rem; padding: 2px 8px; border-radius: 6px; background: #1e293b; color: var(--pink); font-family: monospace; }
  .finding p { margin: 0; color: #cbd5e1; }
  .plot-img {
    width: 100%;
    height: auto;
    border-radius: 8px;
    border: 1px solid var(--border);
    margin-top: 8px;
    display: block;
  }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  .tab-btn {
    background: #1e293b;
    color: #cbd5e1;
    border: 1px solid #334155;
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.84rem;
    font-weight: 600;
    transition: all 0.15s;
  }
  .tab-btn:hover { border-color: var(--accent); color: #fff; }
  .tab-btn.active { background: var(--accent); color: #020617; border-color: var(--accent); }
  .item-panel { display: none; }
  .item-panel.active { display: block; }
  .ab-lab {
    background: #0b1224;
    border: 1px solid #26354f;
    border-radius: 10px;
    padding: 16px;
    margin: 12px 0 18px;
  }
  .ab-controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
  .play-btn {
    background: var(--green);
    color: #020617;
    border: none;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: 700;
    cursor: pointer;
    font-size: 0.9rem;
  }
  .play-btn.playing { background: var(--amber); }
  .seek-bar { flex: 1; min-width: 180px; accent-color: var(--accent); }
  .time-lbl { font-family: monospace; font-size: 0.85rem; color: var(--muted); min-width: 96px; }
  .src-grid { display: flex; gap: 8px; flex-wrap: wrap; }
  .src-btn {
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.82rem;
    cursor: pointer;
    font-family: monospace;
  }
  .src-btn.active { background: #0284c7; border-color: var(--accent); color: #fff; font-weight: 700; }
  .src-btn.residual.active { background: #be123c; border-color: var(--red); color: #fff; }
  .glossary { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 10px; font-size: 0.83rem; color: #cbd5e1; }
  .glossary div { background: var(--panel2); padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); }
  .glossary strong { color: var(--accent); display: block; margin-bottom: 3px; }
  .desc { color: var(--muted); font-size: 0.9rem; margin: 0 0 10px; }
</style>
</head>
<body>
<header>
  <h1>codec-bench · Neural Audio Codec Forensics Report</h1>
  <div class="meta-row">
    <span>Run ID: <strong>{{ summary.run_id }}</strong></span>
    <span>Timestamp: {{ summary.timestamp }}</span>
    <span>Device: <span class="pill">{{ summary.device }}</span></span>
    <span>Eval SR: {{ summary.eval_sample_rate }} Hz Stereo</span>
    <span>Codecs: {{ codec_names|length }} · Items: {{ summary.items|length }}</span>
  </div>
</header>

<main>
  <!-- 1. Architecture & Bottleneck Table -->
  <section>
    <h2>1. Codec Architecture &amp; Bottleneck Telemetry</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Codec</th>
            <th>Representation</th>
            <th>Native SR</th>
            <th>Hop / Patch</th>
            <th>Latent Hz</th>
            <th>Rate / Dim</th>
            <th>Params (M)</th>
            <th>Eff. Rank Ratio</th>
            <th>Latent Kurtosis</th>
            <th>RVQ Perplexity</th>
            <th>Emp. kbps</th>
          </tr>
        </thead>
        <tbody>
          {% for cname in codec_names %}
          {% set sp = summary.codecs[cname] %}
          {% set ov = summary.aggregates[cname]['overall'] %}
          <tr>
            <td><code>{{ cname }}</code></td>
            <td>{{ sp.representation }}</td>
            <td>{{ sp.sample_rate }} Hz ({{ sp.channels }}ch)</td>
            <td>{{ sp.hop_length }}{% if sp.patch_size %} / p{{ sp.patch_size }}{% endif %}</td>
            <td>{{ "%.2f"|format(sp.latent_rate_hz) }}</td>
            <td>
              {% if sp.nominal_kbps %}{{ sp.nominal_kbps }} kbps ({{ sp.num_codebooks }}×{{ sp.codebook_size }})
              {% elif sp.floats_per_sec %}{{ sp.latent_dim }}d · {{ "%.0f"|format(sp.floats_per_sec) }} f/s
              {% else %}—{% endif %}
            </td>
            <td>{{ "%.1f"|format(sp.param_count_m) if sp.param_count_m else "—" }}</td>
            <td>{{ fmt(ov.get('latent_rank_ratio'), '{:.1%}') if ov.get('latent_rank_ratio') is not none else "—" }}</td>
            <td>{{ fmt(ov.get('latent_excess_kurtosis'), '{:+.2f}') }}</td>
            <td>{{ fmt(ov.get('rvq_norm_perplexity'), '{:.1%}') if ov.get('rvq_norm_perplexity') is not none else "—" }}</td>
            <td>{{ fmt(ov.get('rvq_empirical_kbps'), '{:.2f}') }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>

  <!-- 2. Headline Aggregate Scorecard -->
  <section>
    <h2>2. Aggregate Reconstruction &amp; Stress-Test Scorecard</h2>
    <p class="desc">Averages across all {{ summary.items|length }} benchmark items. Green cells highlight the best codec in each metric column.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Codec</th>
            {% for key, label, fstr, mode in headline_metrics %}
            <th>{{ label }}</th>
            {% endfor %}
            {% if idem_drift_key %}
            <th>Gen-N Drift ↓</th>
            {% endif %}
          </tr>
        </thead>
        <tbody>
          {% for cname in codec_names %}
          {% set ov = summary.aggregates[cname]['overall'] %}
          <tr>
            <td><code>{{ cname }}</code></td>
            {% for key, label, fstr, mode in headline_metrics %}
            <td class="{{ 'best' if best_map.get(key) == cname else '' }}">{{ fmt(ov.get(key), fstr) }}</td>
            {% endfor %}
            {% if idem_drift_key %}
            <td class="{{ 'best' if best_map.get(idem_drift_key) == cname else '' }}">{{ fmt(ov.get(idem_drift_key), '{:.2f}×') }}</td>
            {% endif %}
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>

  <!-- 3. Automated Forensic Findings -->
  {% if summary.findings %}
  <section>
    <h2>3. Automated Forensic Findings &amp; Anomaly Alerts</h2>
    <div class="findings-grid">
      {% for f in summary.findings %}
      <div class="finding {{ f.severity }}">
        <div class="finding-head">
          <span class="finding-title">{{ f.title }}</span>
          <span class="finding-codec">{{ f.codec }}</span>
        </div>
        <p>{{ f.detail }}</p>
      </div>
      {% endfor %}
    </div>
  </section>
  {% endif %}

  <!-- 4. Macro Forensic Plots -->
  <section>
    <h2>4. Macro Spectral &amp; Stress-Test Profiles</h2>
    {% if has_bandwise %}
    <h3>Musical-Band Spectral SNR &amp; Energy Retention (20 Hz – 20 kHz)</h3>
    <img class="plot-img" src="plots/bandwise_profile.png" alt="Bandwise Profile" />
    {% endif %}
    {% if has_iterated %}
    <h3>Multi-Generation Iterated Encode-Decode Drift (Idempotence)</h3>
    <img class="plot-img" src="plots/iterated_drift.png" alt="Iterated Drift" />
    {% endif %}
    {% if has_stress %}
    <h3>Sub-Frame Time-Shift Invariance &amp; Latent Perturbation Stability</h3>
    <img class="plot-img" src="plots/stress_curves.png" alt="Stress Curves" />
    {% endif %}
  </section>

  <!-- 5. Interactive Synchronized A / B / Residual Audio & Spectrogram Lab -->
  <section>
    <h2>5. Interactive A / B / Residual Listening &amp; Spectrogram Lab</h2>
    <p class="desc">Select a probe or track below. Press Play and toggle seamlessly between Original, any Codec Reconstruction, and its +12 dB Lag-Aligned Residual (pure distortion/artifacts) at the exact same playback position.</p>

    <div class="tabs" id="item-tabs">
      {% for item in summary.items %}
      <button class="tab-btn {{ 'active' if loop.first else '' }}" onclick="selectItem('{{ item.name }}', this)">
        {{ item.name }}
      </button>
      {% endfor %}
    </div>

    {% for item in summary.items %}
    <div class="item-panel {{ 'active' if loop.first else '' }}" id="panel-{{ item.name }}">
      <h3>{{ item.name }} <span class="pill">{{ item.category }}</span></h3>
      {% if item.description %}<p class="desc">{{ item.description }}</p>{% endif %}

      {% if item.orig_wav %}
      <div class="ab-lab" data-item="{{ item.name }}">
        <div class="ab-controls">
          <button class="play-btn" onclick="togglePlay('{{ item.name }}')">▶ Play</button>
          <input class="seek-bar" type="range" min="0" max="1000" value="0" oninput="seekItem('{{ item.name }}', this.value)" />
          <span class="time-lbl" id="time-{{ item.name }}">0.00s / 0.00s</span>
        </div>
        <div class="src-grid">
          <button class="src-btn active" data-src="orig" onclick="switchSource('{{ item.name }}', 'orig', this)">ORIGINAL</button>
          {% for cname in codec_names %}
          <button class="src-btn" data-src="recon:{{ cname }}" onclick="switchSource('{{ item.name }}', 'recon:{{ cname }}', this)">{{ cname }}</button>
          <button class="src-btn residual" data-src="res:{{ cname }}" onclick="switchSource('{{ item.name }}', 'res:{{ cname }}', this)">{{ cname }} Residual (+12dB)</button>
          {% endfor %}
        </div>
        <div style="display:none" class="audio-bank">
          <audio preload="metadata" data-key="orig" src="{{ item.orig_wav }}"></audio>
          {% for cname in codec_names %}
          {% set ev = eval_lookup[(cname, item.name)] %}
          {% if ev and ev.artifacts.get('recon_wav') %}
          <audio preload="metadata" data-key="recon:{{ cname }}" src="{{ ev.artifacts['recon_wav'] }}"></audio>
          <audio preload="metadata" data-key="res:{{ cname }}" src="{{ ev.artifacts['residual_wav'] }}"></audio>
          {% endif %}
          {% endfor %}
        </div>
      </div>
      {% endif %}

      {% if item.spec_plot %}
      <img class="plot-img" src="{{ item.spec_plot }}" alt="Spectrogram {{ item.name }}" />
      {% endif %}

      <h3>Per-Codec Forensic Metrics — {{ item.name }}</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Codec</th>
              <th>MR-STFT ↓</th>
              <th>Mel L1 ↓</th>
              <th>SI-SDR ↑</th>
              <th>Env Corr ↑</th>
              <th>CLAP ↑</th>
              <th>HF 14–20k</th>
              <th>IPD Mid ↓</th>
              <th>Grid Spike ↓</th>
              <th>Shift Div ↓</th>
              <th>RTF ↓</th>
            </tr>
          </thead>
          <tbody>
            {% for cname in codec_names %}
            {% set ev = eval_lookup[(cname, item.name)] %}
            {% set m = ev.metrics %}
            <tr>
              <td><code>{{ cname }}</code></td>
              <td>{{ fmt(m.get('mr_stft_combined'), '{:.3f}') }}</td>
              <td>{{ fmt(m.get('mel_l1_db'), '{:.2f}') }}</td>
              <td>{{ fmt(m.get('si_sdr_db'), '{:.2f}') }}</td>
              <td>{{ fmt(m.get('envelope_corr'), '{:.4f}') }}</td>
              <td>{{ fmt(m.get('clap_cosine_sim'), '{:.4f}') }}</td>
              <td>{{ fmt(m.get('hf_retention_14k_20k_db'), '{:+.1f} dB') }}</td>
              <td>{{ fmt(m.get('ipd_err_mid_rad'), '{:.3f}') }}</td>
              <td>{{ fmt(m.get('grid_max_anomaly_db'), '{:.1f} dB') }}</td>
              <td>{{ fmt(m.get('shift_invariance_mean_mrstft'), '{:.3f}') }}</td>
              <td>{{ fmt(m.get('rtf'), '{:.4f}×') }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      {% set pkeys = item_probe_keys.get(item.name, []) %}
      {% if pkeys %}
      <h3>Probe-Specific Precision Forensics</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Codec</th>
              {% for pk in pkeys %}
              <th>{{ probe_metric_labels[pk][0] }}</th>
              {% endfor %}
            </tr>
          </thead>
          <tbody>
            {% for cname in codec_names %}
            {% set m = eval_lookup[(cname, item.name)].metrics %}
            <tr>
              <td><code>{{ cname }}</code></td>
              {% for pk in pkeys %}
              <td>{{ fmt(m.get(pk), probe_metric_labels[pk][1]) }}</td>
              {% endfor %}
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      {% endif %}
    </div>
    {% endfor %}
  </section>

  <!-- 6. Metric Interpretation Guide -->
  <section>
    <h2>6. Forensic Metric Glossary</h2>
    <div class="glossary">
      <div><strong>Phase Resynthesis Gap</strong>Difference between phase-blind amplitude envelope correlation and phase-sensitive waveform correlation. High gap (&gt;0.25) proves the decoder synthesizes plausible phase rather than preserving exact waveform phase.</div>
      <div><strong>Grid Spike (Modulation Spectrum)</strong>Narrowband prominence (dB) of periodic error modulation in 5–300 Hz, exposing hidden frame-boundary or patch-grid "chugging" / checkerboard buzz (e.g., 10.8 Hz / 172 Hz for SAME, 150 Hz for EnCodec).</div>
      <div><strong>Multi-Gen Drift (Idempotence)</strong>Ratio of Gen-N MR-STFT error to Gen-1 error under iterated encode→decode loops. Values near 1.0× indicate idempotence; &gt;1.8× reveals compounding spectral decay or attractor drift.</div>
      <div><strong>Sub-Frame Shift Divergence</strong>MR-STFT discrepancy when shifting input by 1..2048 samples before encoding and shifting back. Measures boundary/stride sensitivity invisible to single-pass metrics.</div>
      <div><strong>Latent Perturbation Sensitivity</strong>Slope of audio degradation when adding calibrated Gaussian noise (continuous) or random token flips (RVQ) to latents. Crucial proxy for diffusion / flow-matching / LM tolerance.</div>
      <div><strong>IPD Error &amp; Mono Collapse Penalty</strong>Energy-weighted Inter-Channel Phase Difference error (radians) and mono-sum error multiplier. Ratios &gt;1.15× warn of destructive stereo phase drift causing comb filtering in mono.</div>
      <div><strong>Pre-Ringing (dB rel peak)</strong>Energy in the 2–18 ms window *before* sharp Dirac impulses. Non-causal transformers and large conv kernels can leak audible pre-echoes into silence before drum hits.</div>
      <div><strong>CLAP Similarity &amp; CLAP-FAD</strong>Musical semantic embedding preservation using LAION-CLAP (music + general). Captures whether timbre, instrumentation, and musical vibe survive even when sample waveforms differ.</div>
    </div>
  </section>
</main>

<script>
const playerState = {};

function getBank(itemName) {
  const lab = document.querySelector(`.ab-lab[data-item="${itemName}"]`);
  if (!lab) return null;
  const audios = {};
  lab.querySelectorAll('audio').forEach(a => { audios[a.dataset.key] = a; });
  return { lab, audios };
}

function stopAllPlayers(exceptItem) {
  Object.keys(playerState).forEach(name => {
    if (name === exceptItem) return;
    const st = playerState[name];
    if (st && st.playing) togglePlay(name);
  });
}

function selectItem(itemName, btn) {
  stopAllPlayers(itemName);
  document.querySelectorAll('#item-tabs .tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.item-panel').forEach(p => p.classList.remove('active'));
  const panel = document.getElementById('panel-' + itemName);
  if (panel) panel.classList.add('active');
}

function ensureState(itemName) {
  if (!playerState[itemName]) {
    const bank = getBank(itemName);
    playerState[itemName] = { activeKey: 'orig', playing: false, bank, timer: null };
  }
  return playerState[itemName];
}

function syncAudioLevels(itemName) {
  const st = ensureState(itemName);
  Object.entries(st.bank.audios).forEach(([k, a]) => {
    a.muted = (k !== st.activeKey);
    a.loop = true;
  });
}

function updateClock(itemName) {
  const st = ensureState(itemName);
  const master = st.bank.audios['orig'];
  if (!master || !isFinite(master.duration) || master.duration <= 0) return;
  const bar = st.bank.lab.querySelector('.seek-bar');
  const lbl = document.getElementById('time-' + itemName);
  bar.value = Math.round((master.currentTime / master.duration) * 1000);
  lbl.textContent = `${master.currentTime.toFixed(2)}s / ${master.duration.toFixed(2)}s`;
}

function togglePlay(itemName) {
  stopAllPlayers(itemName);
  const st = ensureState(itemName);
  const btn = st.bank.lab.querySelector('.play-btn');
  syncAudioLevels(itemName);
  const master = st.bank.audios['orig'];
  if (!st.playing) {
    const t = master.currentTime || 0;
    Object.values(st.bank.audios).forEach(a => {
      try { a.currentTime = t; } catch(e) {}
      a.play().catch(() => {});
    });
    st.playing = true;
    btn.textContent = '⏸ Pause';
    btn.classList.add('playing');
    st.timer = setInterval(() => updateClock(itemName), 80);
  } else {
    Object.values(st.bank.audios).forEach(a => a.pause());
    st.playing = false;
    btn.textContent = '▶ Play';
    btn.classList.remove('playing');
    if (st.timer) { clearInterval(st.timer); st.timer = null; }
  }
}

function switchSource(itemName, key, btn) {
  const st = ensureState(itemName);
  st.activeKey = key;
  st.bank.lab.querySelectorAll('.src-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  // Re-align active track tightly to orig master clock before unmuting
  const master = st.bank.audios['orig'];
  const target = st.bank.audios[key];
  if (master && target && Math.abs(target.currentTime - master.currentTime) > 0.025) {
    try { target.currentTime = master.currentTime; } catch(e) {}
  }
  syncAudioLevels(itemName);
}

function seekItem(itemName, val) {
  const st = ensureState(itemName);
  const master = st.bank.audios['orig'];
  if (!master || !isFinite(master.duration) || master.duration <= 0) return;
  const t = (val / 1000.0) * master.duration;
  Object.values(st.bank.audios).forEach(a => {
    try { a.currentTime = t; } catch(e) {}
  });
  updateClock(itemName);
}
</script>
</body>
</html>
"""


def export_html_report(summary: BenchmarkSummary, out_dir: Path) -> Path:
    """Render self-contained interactive HTML forensic workbench into out_dir/report.html."""
    codec_names = list(summary.codecs.keys())
    eval_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (ev["codec_name"], ev["item_name"]): ev for ev in summary.evaluations
    }

    # Detect dynamic drift multiplier key (e.g. idem_gen10_drift_mult)
    idem_drift_key: str | None = None
    for cname in codec_names:
        for k in summary.aggregates[cname]["overall"].keys():
            if k.endswith("_drift_mult"):
                idem_drift_key = k
                break
        if idem_drift_key:
            break

    best_map: dict[str, str | None] = {}
    for key, _, _, mode in HEADLINE_METRICS:
        best_map[key] = _find_best_codec(summary.aggregates, key, mode)
    if idem_drift_key:
        best_map[idem_drift_key] = _find_best_codec(summary.aggregates, idem_drift_key, "lower")

    # Collect probe-specific keys present per item
    item_probe_keys: dict[str, list[str]] = {}
    for item in summary.items:
        iname = item["name"]
        present = []
        for pk in PROBE_METRIC_LABELS:
            if any(
                eval_lookup.get((c, iname), {}).get("metrics", {}).get(pk) is not None
                for c in codec_names
            ):
                present.append(pk)
        item_probe_keys[iname] = present

    env = jinja2.Environment(autoescape=True)
    tmpl = env.from_string(HTML_TEMPLATE)
    html = tmpl.render(
        summary=summary,
        codec_names=codec_names,
        headline_metrics=HEADLINE_METRICS,
        idem_drift_key=idem_drift_key,
        best_map=best_map,
        eval_lookup=eval_lookup,
        item_probe_keys=item_probe_keys,
        probe_metric_labels=PROBE_METRIC_LABELS,
        has_bandwise=(out_dir / "plots/bandwise_profile.png").exists(),
        has_iterated=(out_dir / "plots/iterated_drift.png").exists(),
        has_stress=(out_dir / "plots/stress_curves.png").exists(),
        fmt=_fmt,
    )
    report_path = out_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def export_reports(summary: BenchmarkSummary, out_dir: Path) -> dict[str, Path]:
    """Save metrics.json, summary.csv, and report.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    csv_path = out_dir / "summary.csv"
    summary.save_json(json_path)
    export_csv(summary, csv_path)
    html_path = export_html_report(summary, out_dir)
    return {"json": json_path, "csv": csv_path, "html": html_path}
