"""Core benchmark execution engine, aggregation, and automated forensic finding synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from codec_bench.audio import align_signals, save_audio
from codec_bench.codecs import DEFAULT_CODECS, create_codec
from codec_bench.metrics import evaluate_reconstruction
from codec_bench.metrics.perceptual import CLAPEvaluator
from codec_bench.plotting import (
    plot_bandwise_profile,
    plot_item_spectrogram_grid,
    plot_iterated_drift,
    plot_stress_curves,
)
from codec_bench.probes import build_synthetic_suite, load_audio_directory
from codec_bench.types import AudioSignal, BenchmarkSummary, ItemEvaluation

console = Console()


@dataclass
class BenchmarkConfig:
    codecs: list[str] = field(default_factory=lambda: list(DEFAULT_CODECS))
    audio_dir: Path | None = None
    audio_recursive: bool = True
    max_audio_files: int | None = None
    include_synthetic: bool = True
    synthetic_probes: list[str] | None = None
    eval_sample_rate: int = 44100
    max_duration_sec: float = 15.0
    offset_sec: float = 0.0
    auto_peak_excerpt: bool = True
    output_dir: Path = field(default_factory=lambda: Path("runs/latest"))
    device: str = "cuda"
    run_stress: bool = True
    stress_generations: int = 10
    use_clap: bool = True
    save_audio_files: bool = True
    save_plots: bool = True


def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return float(np.mean(clean))


def _make_residual_signal(ref: AudioSignal, est: AudioSignal, gain_db: float = 12.0) -> AudioSignal:
    """Create lag-aligned residual error audio boosted by +12 dB (peak-safe) for critical listening."""
    ref_al, est_al, _ = align_signals(ref.waveform, est.waveform, max_lag=256)
    res = (est_al - ref_al).astype(np.float32)
    gain = float(10.0 ** (gain_db / 20.0))
    boosted = res * gain
    peak = float(np.max(np.abs(boosted)))
    if peak > 0.98:
        boosted = boosted * (0.98 / peak)
    return AudioSignal(
        waveform=boosted,
        sample_rate=ref.sample_rate,
        name=f"{ref.name}_residual",
        category=ref.category,
        probe_type=ref.probe_type,
    )


def _aggregate_codec_metrics(
    codec_names: list[str],
    evaluations: list[dict[str, Any]],
    clap_fads: dict[str, float | None],
) -> dict[str, dict[str, Any]]:
    """Aggregate numeric metrics per codec overall, plus synthetic vs real splits."""
    aggregates: dict[str, dict[str, Any]] = {}
    for cname in codec_names:
        rows = [e for e in evaluations if e["codec_name"] == cname]
        all_keys: set[str] = set()
        for r in rows:
            all_keys.update(r["metrics"].keys())

        overall: dict[str, float | None] = {}
        for k in sorted(all_keys):
            overall[k] = _safe_mean([r["metrics"].get(k) for r in rows])

        if cname in clap_fads and clap_fads[cname] is not None:
            overall["clap_fad"] = clap_fads[cname]

        real_rows = [r for r in rows if r["category"] == "real"]
        synth_rows = [r for r in rows if r["category"] == "synthetic"]

        aggregates[cname] = {
            "overall": overall,
            "real_music": (
                {k: _safe_mean([r["metrics"].get(k) for r in real_rows]) for k in sorted(all_keys)}
                if real_rows
                else {}
            ),
            "synthetic": (
                {k: _safe_mean([r["metrics"].get(k) for r in synth_rows]) for k in sorted(all_keys)}
                if synth_rows
                else {}
            ),
        }
    return aggregates


def _synthesize_findings(
    codec_specs: dict[str, dict[str, Any]],
    aggregates: dict[str, dict[str, Any]],
    evaluations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Auto-generate critical forensic findings highlighting weird & non-obvious codec behaviors."""
    findings: list[dict[str, Any]] = []

    for cname, agg in aggregates.items():
        m = agg["overall"]
        spec = codec_specs[cname]

        # 1. Phase-Resynthesis Signature
        gap = m.get("phase_resynthesis_gap")
        env_c = m.get("envelope_corr")
        sdr = m.get("si_sdr_db")
        if gap is not None and gap > 0.25 and env_c is not None and env_c > 0.90:
            findings.append(
                {
                    "severity": "insight",
                    "codec": cname,
                    "title": "Phase-Resynthesis Decoder Behavior",
                    "detail": (
                        f"High amplitude-envelope correlation ({env_c:.3f}) paired with low phase-sensitive SI-SDR "
                        f"({sdr:.1f} dB, phase gap {gap:.2f}). This codec regenerates perceptually plausible phase "
                        f"rather than preserving sample-exact waveform phase — making waveform SNR misleading."
                    ),
                }
            )

        # 2. High-Frequency Cutoff / Muffling vs Fizzy Boost
        hf14 = m.get("hf_retention_14k_20k_db")
        cutoff = m.get("bandwidth_cutoff_m6db_hz")
        if hf14 is not None and hf14 < -6.0:
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Severe High-Frequency Roll-Off (Air Loss)",
                    "detail": (
                        f"14–20 kHz energy drops by {hf14:.1f} dB on average "
                        f"(estimated -6 dB cutoff ≈ {cutoff:.0f} Hz)." if cutoff else f"14–20 kHz drops by {hf14:.1f} dB."
                    ),
                }
            )
        elif hf14 is not None and hf14 > 3.0:
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "High-Frequency Fizz / Hallucinated Air",
                    "detail": f"14–20 kHz energy is boosted by +{hf14:.1f} dB over reference, indicating high-frequency noise/aliasing artifacts.",
                }
            )

        # 3. Multi-Generation Drift / Non-Idempotence
        drift_mult = None
        for k, v in m.items():
            if k.endswith("_drift_mult") and v is not None:
                drift_mult = v
                break
        if drift_mult is not None and drift_mult > 1.8:
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Compounding Multi-Generation Drift (Weak Idempotence)",
                    "detail": (
                        f"Repeated encode-decode loops amplify MR-STFT distortion by {drift_mult:.2f}× by the final generation. "
                        f"Risky for multi-hop editing or cascaded generative re-encoding."
                    ),
                }
            )
        elif drift_mult is not None and drift_mult < 1.25:
            findings.append(
                {
                    "severity": "positive",
                    "codec": cname,
                    "title": "Strong Multi-Generation Idempotence",
                    "detail": f"Repeated encode-decode stays remarkably stable ({drift_mult:.2f}× distortion growth over multi-gen loop).",
                }
            )

        # 4. Periodic Frame/Patch-Grid Modulation Artifact
        f_prom = m.get("grid_frame_rate_prominence_db")
        p_prom = m.get("grid_patch_rate_prominence_db")
        if (f_prom is not None and f_prom > 9.0) or (p_prom is not None and p_prom > 9.0):
            rate_str = f"frame rate ({spec['latent_rate_hz']:.1f} Hz: +{f_prom:.1f} dB)" if f_prom and f_prom > 9.0 else ""
            if p_prom and p_prom > 9.0 and spec.get("patch_size"):
                p_hz = spec["sample_rate"] / spec["patch_size"]
                rate_str += (", " if rate_str else "") + f"patch rate ({p_hz:.1f} Hz: +{p_prom:.1f} dB)"
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Periodic Stride/Patch-Grid Modulation Artifact",
                    "detail": f"Detected narrowband periodic error modulation locked to the codec's internal grid: {rate_str}.",
                }
            )

        # 5. Pre-Ringing on Sharp Transients
        pre_ring = m.get("probe_pre_ringing_db")
        if pre_ring is not None and pre_ring > -42.0:
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Audible Pre-Ringing / Acausal Leakage Before Transients",
                    "detail": f"Energy in the 2–18 ms window BEFORE sharp impulses reaches {pre_ring:.1f} dB below peak (pre-echo smear).",
                }
            )

        # 6. Silence Hallucination / Elevated Noise Floor
        sil_db = m.get("probe_silence_floor_db")
        if sil_db is not None and sil_db > -65.0:
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Elevated Silence Noise Floor / Hallucination",
                    "detail": f"During digital-zero silence, decoder outputs {sil_db:.1f} dBFS residual noise/hum.",
                }
            )

        # 7. Stereo IPD / Mono-Sum Collapse
        mono_pen = m.get("mono_collapse_ratio")
        ipd_hi = m.get("ipd_err_high_rad")
        if (mono_pen is not None and mono_pen > 1.18) or (ipd_hi is not None and ipd_hi > 1.1):
            findings.append(
                {
                    "severity": "warning",
                    "codec": cname,
                    "title": "Stereo Phase Scrambling / Mono-Sum Comb Filtering Risk",
                    "detail": (
                        f"High-band IPD error = {ipd_hi:.2f} rad"
                        + (f", mono-sum error penalty = {mono_pen:.2f}× stereo error." if mono_pen else ".")
                    ),
                }
            )

        # 8. Latent Geometry Insight
        rank_r = m.get("latent_rank_ratio")
        kurt = m.get("latent_excess_kurtosis")
        if rank_r is not None and spec["representation"] == "continuous_ae":
            findings.append(
                {
                    "severity": "insight",
                    "codec": cname,
                    "title": "Continuous Latent Space Geometry",
                    "detail": (
                        f"Effective rank utilization: {rank_r * 100:.1f}% of capacity "
                        + (f"(median excess kurtosis = {kurt:+.2f}; 0 = Gaussian prior)." if kurt is not None else ".")
                    ),
                }
            )

    return findings


def run_benchmark(config: BenchmarkConfig) -> BenchmarkSummary:
    """Execute the full codec benchmark suite and save artifacts, metrics, plots, and HTML report."""
    import torch

    device = config.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        console.print("[yellow]CUDA requested but unavailable; falling back to CPU.[/yellow]")
        device = "cpu"

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Assemble test audio items
    items: list[AudioSignal] = []
    if config.include_synthetic:
        items.extend(build_synthetic_suite(sr=config.eval_sample_rate, selected=config.synthetic_probes))
    if config.audio_dir is not None:
        real_items = load_audio_directory(
            config.audio_dir,
            target_sr=config.eval_sample_rate,
            max_duration_sec=config.max_duration_sec,
            offset_sec=config.offset_sec,
            auto_peak_excerpt=config.auto_peak_excerpt,
            recursive=config.audio_recursive,
            max_files=config.max_audio_files,
        )
        items.extend(real_items)

    if not items:
        raise ValueError("No audio items to benchmark! Enable synthetic probes or provide --audio-dir.")

    console.print(
        f"[bold cyan]codec-bench[/bold cyan] | device=[green]{device}[/green] | "
        f"codecs={len(config.codecs)} | items={len(items)} | eval_sr={config.eval_sample_rate} Hz"
    )

    # Save reference WAVs later (after reconstructions) so we can apply uniform shared
    # headroom attenuation across orig + all codecs if any codec overshoots >0 dBFS on slammed masters.
    orig_wav_rel: dict[str, str] = {}
    if config.save_audio_files:
        for sig in items:
            orig_wav_rel[sig.name] = f"audio/orig/{sig.name}.wav"

    # Pre-compute reference CLAP embeddings once
    clap: CLAPEvaluator | None = None
    ref_clap_embs: dict[str, np.ndarray] = {}
    if config.use_clap:
        console.print("[dim]Loading LAION-CLAP (laion/larger_clap_music) for perceptual embeddings...[/dim]")
        clap = CLAPEvaluator(device=device)
        clap.load()
        for sig in items:
            ref_clap_embs[sig.name] = clap.embed(sig)

    codec_specs: dict[str, dict[str, Any]] = {}
    evaluations: list[ItemEvaluation] = []
    recons_by_item: dict[str, dict[str, AudioSignal]] = {sig.name: {} for sig in items}
    clap_embs_by_codec: dict[str, list[np.ndarray]] = {}

    # 2. Evaluate each codec sequentially (clean VRAM isolation!)
    for codec_name in config.codecs:
        console.rule(f"[bold magenta]{codec_name}[/bold magenta]")
        codec = create_codec(codec_name, device=device)
        codec.ensure_loaded()
        # Warm up on the primary clip duration so JIT/Triton autotune doesn't pollute RTF
        warmup_dur = float(items[0].duration_sec)
        console.print(f"[dim]Warming up {codec_name} ({warmup_dur:.1f}s stereo)...[/dim]")
        codec.warmup(sample_rate=config.eval_sample_rate, duration_sec=warmup_dur)
        spec = codec.spec()
        codec_specs[codec_name] = spec.to_dict()
        clap_embs_by_codec[codec_name] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            task = prog.add_task(f"Benchmarking {codec_name}", total=len(items))
            for sig in items:
                prog.update(task, description=f"{codec_name} → {sig.name}")
                recon_res = codec.reconstruct(sig)
                recons_by_item[sig.name][codec_name] = recon_res.reconstructed

                # Run full metrics (run stress tests on dense mix, impulse, stereo, and all real tracks;
                # actually on RTX 5090 running stress on every item is super fast — ~0.5s/item!)
                metrics, curves, est_emb = evaluate_reconstruction(
                    codec,
                    sig,
                    recon_res,
                    run_stress=config.run_stress,
                    stress_generations=config.stress_generations,
                    clap=clap,
                    ref_clap_emb=ref_clap_embs.get(sig.name),
                )
                if est_emb is not None:
                    clap_embs_by_codec[codec_name].append(est_emb)

                artifacts: dict[str, str] = {}
                if config.save_audio_files:
                    artifacts["orig_wav"] = orig_wav_rel[sig.name]
                    artifacts["recon_wav"] = f"audio/{codec_name}/{sig.name}_recon.wav"
                    artifacts["residual_wav"] = f"audio/{codec_name}/{sig.name}_residual.wav"

                evaluations.append(
                    ItemEvaluation(
                        codec_name=codec_name,
                        item_name=sig.name,
                        category=sig.category,
                        probe_type=sig.probe_type,
                        duration_sec=sig.duration_sec,
                        sample_rate=sig.sample_rate,
                        metrics=metrics,
                        curves=curves,
                        artifacts=artifacts,
                    )
                )
                prog.advance(task)

        codec.unload()

    # 3. Compute dataset-level CLAP-FAD per codec
    clap_fads: dict[str, float | None] = {}
    if clap is not None and len(items) >= 2:
        ref_mat = np.stack([ref_clap_embs[s.name] for s in items], axis=0)
        for cname in config.codecs:
            est_list = clap_embs_by_codec.get(cname, [])
            if len(est_list) == len(items):
                est_mat = np.stack(est_list, axis=0)
                clap_fads[cname] = CLAPEvaluator.frechet_distance(ref_mat, est_mat)
            else:
                clap_fads[cname] = None
        clap.unload()

    # 3b. Save A/B listening WAVs with shared per-item headroom so slammed 0 dBFS masters never hard-clip on playback
    if config.save_audio_files:
        for sig in items:
            peaks = [float(np.max(np.abs(sig.waveform)))]
            for rec in recons_by_item[sig.name].values():
                peaks.append(float(np.max(np.abs(rec.waveform))))
            max_pk = max(peaks)
            scale = (0.98 / max_pk) if max_pk > 0.98 else 1.0

            def _scaled(s: AudioSignal) -> AudioSignal:
                if scale == 1.0:
                    return s
                return AudioSignal(
                    waveform=(s.waveform * scale).astype(np.float32),
                    sample_rate=s.sample_rate,
                    name=s.name,
                    category=s.category,
                    probe_type=s.probe_type,
                )

            save_audio(_scaled(sig), out_dir / orig_wav_rel[sig.name])
            for cname, rec in recons_by_item[sig.name].items():
                save_audio(_scaled(rec), out_dir / f"audio/{cname}/{sig.name}_recon.wav")
                save_audio(_make_residual_signal(sig, rec, gain_db=12.0), out_dir / f"audio/{cname}/{sig.name}_residual.wav")

    eval_dicts = [e.to_dict() for e in evaluations]

    # 4. Generate diagnostic plots
    item_meta_list = [
        {
            "name": s.name,
            "category": s.category,
            "probe_type": s.probe_type,
            "duration_sec": round(s.duration_sec, 3),
            "description": s.metadata.get("description", ""),
            "orig_wav": orig_wav_rel.get(s.name),
            "spec_plot": None,
        }
        for s in items
    ]
    if config.save_plots:
        console.print("[dim]Rendering diagnostic spectrograms and stress-test plots...[/dim]")
        for imeta, sig in zip(item_meta_list, items):
            rel_plot = f"plots/spec_{sig.name}.png"
            plot_item_spectrogram_grid(sig, recons_by_item[sig.name], out_dir / rel_plot)
            imeta["spec_plot"] = rel_plot

        plot_bandwise_profile(eval_dicts, config.codecs, out_dir / "plots/bandwise_profile.png")
        if config.run_stress:
            plot_iterated_drift(eval_dicts, config.codecs, out_dir / "plots/iterated_drift.png")
            plot_stress_curves(eval_dicts, config.codecs, out_dir / "plots/stress_curves.png")

    # 5. Aggregate metrics & auto-synthesize critical findings
    aggregates = _aggregate_codec_metrics(config.codecs, eval_dicts, clap_fads)
    findings = _synthesize_findings(codec_specs, aggregates, eval_dicts)

    summary = BenchmarkSummary(
        run_id=run_id,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        device=device,
        eval_sample_rate=config.eval_sample_rate,
        codecs=codec_specs,
        items=item_meta_list,
        evaluations=eval_dicts,
        aggregates=aggregates,
        findings=findings,
        output_dir=str(out_dir.resolve()),
    )

    # 6. Export JSON, CSV, and interactive HTML report
    from codec_bench.report import export_reports

    export_reports(summary, out_dir)
    return summary
