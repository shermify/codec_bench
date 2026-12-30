"""Typer + Rich command-line interface for codec-bench."""

from __future__ import annotations

import functools
import http.server
import socketserver
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from codec_bench.audio import save_audio
from codec_bench.codecs import DEFAULT_CODECS, create_codec, list_codecs
from codec_bench.probes.synthetic import build_synthetic_suite
from codec_bench.runner import BenchmarkConfig, run_benchmark

app = typer.Typer(
    name="codec-bench",
    help="Critical neural audio codec benchmark & artifact forensics suite for generative music models.",
    no_args_is_help=True,
)
console = Console()


@app.command("list-codecs")
def cmd_list_codecs() -> None:
    """List all registered codecs and their architectural specs."""
    table = Table(title="Registered Codecs", show_lines=True)
    table.add_column("Name", style="cyan bold")
    table.add_column("Family", style="magenta")
    table.add_column("Representation")
    table.add_column("Native SR")
    table.add_column("Hop / Patch")
    table.add_column("Latent Hz")
    table.add_column("Notes", style="dim")

    for name in list_codecs():
        c = create_codec(name, device="cpu")
        sp = c.spec()
        hop_str = f"{sp.hop_length}" + (f" (p{sp.patch_size})" if sp.patch_size else "")
        table.add_row(
            sp.name,
            sp.family,
            sp.representation,
            f"{sp.sample_rate} Hz ({sp.channels}ch)",
            hop_str,
            f"{sp.latent_rate_hz:.2f}",
            sp.notes,
        )
    console.print(table)


@app.command("generate-probes")
def cmd_generate_probes(
    out: Path = typer.Option(Path("probes_wav"), "--out", "-o", help="Directory to write synthetic probe WAVs."),
    sr: int = typer.Option(44100, "--sr", help="Sample rate in Hz."),
) -> None:
    """Export the built-in synthetic diagnostic audio stress-test probes as 24-bit WAV files."""
    out.mkdir(parents=True, exist_ok=True)
    probes = build_synthetic_suite(sr=sr)
    for sig in probes:
        p = save_audio(sig, out / f"{sig.name}.wav")
        console.print(f"[green]✓[/green] Wrote [bold]{p}[/bold] ({sig.duration_sec:.1f}s) — {sig.metadata.get('description', '')}")


@app.command("run")
def cmd_run(
    codecs: str = typer.Option(
        ",".join(DEFAULT_CODECS),
        "--codecs",
        "-c",
        help="Comma-separated list of codecs to evaluate (see `codec-bench list-codecs`).",
    ),
    audio_dir: Path | None = typer.Option(
        None,
        "--audio-dir",
        "-a",
        help="Optional folder (or single file) of real music WAV/FLAC/MP3 audio to include.",
    ),
    no_recursive: bool = typer.Option(False, "--no-recursive", help="Only scan top-level files in --audio-dir (skip subdirectories)."),
    max_files: int | None = typer.Option(None, "--max-files", help="Optional cap on number of real audio files loaded from --audio-dir."),
    no_synthetic: bool = typer.Option(False, "--no-synthetic", help="Skip built-in synthetic diagnostic probes."),
    probes: str | None = typer.Option(
        None,
        "--probes",
        help="Optional comma-separated subset of synthetic probes (e.g. impulse_train,dense_polyphonic_mix).",
    ),
    out: Path = typer.Option(Path("runs/latest"), "--out", "-o", help="Output directory for report, audio, plots, and JSON/CSV."),
    sr: int = typer.Option(44100, "--sr", help="Common evaluation sample rate in Hz."),
    max_duration: float = typer.Option(15.0, "--max-duration", help="Max duration (sec) for loaded real audio excerpts."),
    offset: float = typer.Option(0.0, "--offset", help="Start offset (sec) for real audio files (disables auto peak excerpt when > 0)."),
    no_auto_excerpt: bool = typer.Option(False, "--no-auto-excerpt", help="Start at 0:00 instead of auto-selecting peak-activity excerpt."),
    device: str = typer.Option("cuda", "--device", help="Torch device (cuda or cpu)."),
    no_stress: bool = typer.Option(False, "--no-stress", help="Skip multi-gen idempotence, shift-invariance, and latent perturbation tests."),
    generations: int = typer.Option(10, "--generations", "-g", help="Number of encode-decode iterations for idempotence test."),
    no_clap: bool = typer.Option(False, "--no-clap", help="Skip LAION-CLAP semantic similarity & FAD."),
    no_audio: bool = typer.Option(False, "--no-audio", help="Do not write reconstructed/residual WAV files."),
    no_plots: bool = typer.Option(False, "--no-plots", help="Do not generate PNG spectrogram/chart plots."),
) -> None:
    """Run the full neural audio codec benchmark and generate interactive forensic reports."""
    codec_list = [x.strip() for x in codecs.split(",") if x.strip()]
    probe_list = [x.strip() for x in probes.split(",") if x.strip()] if probes else None

    cfg = BenchmarkConfig(
        codecs=codec_list,
        audio_dir=audio_dir,
        audio_recursive=not no_recursive,
        max_audio_files=max_files,
        include_synthetic=not no_synthetic,
        synthetic_probes=probe_list,
        eval_sample_rate=sr,
        max_duration_sec=max_duration,
        offset_sec=offset,
        auto_peak_excerpt=(not no_auto_excerpt and offset == 0.0),
        output_dir=out,
        device=device,
        run_stress=not no_stress,
        stress_generations=generations,
        use_clap=not no_clap,
        save_audio_files=not no_audio,
        save_plots=not no_plots,
    )
    summary = run_benchmark(cfg)

    # Print crisp terminal summary table
    console.print()
    table = Table(title=f"codec-bench Summary ({summary.run_id})", show_lines=True)
    table.add_column("Codec", style="cyan bold")
    table.add_column("MR-STFT ↓", justify="right")
    table.add_column("Mel L1 ↓", justify="right")
    table.add_column("CLAP ↑", justify="right")
    table.add_column("SI-SDR ↑", justify="right")
    table.add_column("Env Corr ↑", justify="right")
    table.add_column("14-20k dB", justify="right")
    table.add_column("Shift Div ↓", justify="right")
    table.add_column("Gen-N Drift", justify="right")
    table.add_column("RTF ↓", justify="right")

    drift_key = f"idem_gen{generations}_drift_mult"
    for cname in codec_list:
        ov = summary.aggregates[cname]["overall"]

        def _f(k: str, fmt: str) -> str:
            v = ov.get(k)
            return fmt.format(v) if v is not None else "—"

        table.add_row(
            cname,
            _f("mr_stft_combined", "{:.3f}"),
            _f("mel_l1_db", "{:.2f}"),
            _f("clap_cosine_sim", "{:.4f}"),
            _f("si_sdr_db", "{:.2f}"),
            _f("envelope_corr", "{:.4f}"),
            _f("hf_retention_14k_20k_db", "{:+.1f}"),
            _f("shift_invariance_mean_mrstft", "{:.3f}"),
            _f(drift_key, "{:.2f}×"),
            _f("rtf", "{:.4f}×"),
        )
    console.print(table)

    if summary.findings:
        console.print("\n[bold]Automated Forensic Findings:[/bold]")
        for f in summary.findings:
            color = {"warning": "yellow", "positive": "green", "insight": "cyan"}.get(f["severity"], "white")
            console.print(f"  [{color}]• \\[{f['codec']}] {f['title']}:[/{color}] {f['detail']}")

    out_abs = Path(summary.output_dir)
    console.print(f"\n[bold green]Done![/bold green] Report written to: [underline]{out_abs / 'report.html'}[/underline]")
    console.print(f"[dim]Tip: run `uv run codec-bench serve {out}` to browse the interactive A/B audio lab in your browser.[/dim]")


@app.command("inspect")
def cmd_inspect(
    audio_dir: Path = typer.Argument(..., help="Directory of generated tracks to inspect (e.g. music/suno)."),
    ref_files: list[Path] | None = typer.Option(
        None,
        "--ref",
        "-r",
        help="Optional reference lossless tracks to include for calibration (can pass multiple --ref).",
    ),
    out: Path = typer.Option(Path("runs/forensics"), "--out", "-o", help="Output directory for forensics report."),
    duration: float = typer.Option(30.0, "--duration", "-d", help="Auto-peak excerpt duration (sec)."),
    opus_control: bool = typer.Option(True, "--opus-control/--no-opus-control", help="Add a 128k Opus control of the first --ref track."),
) -> None:
    """Run no-reference (blind) spectral, shimmer, stereo, and modulation-grid forensics on audio files."""
    from codec_bench.audio import SUPPORTED_EXTENSIONS
    from codec_bench.forensics import run_blind_forensics

    targets: list[tuple[str, Path, str]] = []
    if audio_dir.is_file():
        targets.append((audio_dir.stem, audio_dir, "target"))
    else:
        for p in sorted(audio_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                targets.append((p.stem, p, "suno" if "suno" in str(audio_dir).lower() else "target"))

    ctrl_name: str | None = None
    if ref_files:
        for idx, rp in enumerate(ref_files):
            lbl = f"ref_{rp.stem}"
            targets.append((lbl, rp, "reference"))
            if idx == 0 and opus_control:
                ctrl_name = lbl

    payload = run_blind_forensics(
        targets,
        out,
        duration_sec=duration,
        target_sr=48000,
        add_opus128_control_for=ctrl_name,
    )

    table = Table(title="Blind Audio Forensics Summary", show_lines=True)
    table.add_column("Track", style="cyan bold")
    table.add_column("RMS", justify="right")
    table.add_column("Crest", justify="right")
    table.add_column("-30dB Edge", justify="right")
    table.add_column("8-16k Dyn", justify="right")
    table.add_column("PhaseLock", justify="right")
    table.add_column("Comb Peak", justify="right")
    table.add_column("Top HF Mod", justify="right")
    for r in payload["results"]:
        s = r["summary"]
        table.add_row(
            r["name"],
            f"{s['rms_db']:.1f}",
            f"{s['crest_factor_db']:.1f}",
            f"{s['edge_m30db_hz']:.0f} Hz",
            f"{s['shimmer_8_16k_dyn_range_db']:.1f} dB",
            f"{s['hf_phase_lock_p90']:.3f}",
            f"+{s['comb_ripple_peak_db']:.1f}dB@{s['comb_spacing_hz']:.0f}Hz",
            f"+{s['top_hf_mod_db']:.1f}dB@{s['top_hf_mod_hz']:.1f}Hz",
        )
    console.print(table)
    console.print(f"[bold green]Done![/bold green] Report: [underline]{(out / 'report.html').resolve()}[/underline]")


@app.command("serve")
def cmd_serve(
    run_dir: Path = typer.Argument(Path("runs/latest"), help="Benchmark output directory containing report.html."),
    port: int = typer.Option(8765, "--port", "-p", help="Local HTTP port."),
) -> None:
    """Serve a benchmark report directory locally so you can inspect plots and play synced A/B/Residual audio."""
    target = run_dir.resolve()
    if not (target / "report.html").exists():
        console.print(f"[red]report.html not found in {target}[/red]")
        raise typer.Exit(1)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(target))
    console.print(f"[bold green]Serving[/bold green] {target} at [underline]http://127.0.0.1:{port}/report.html[/underline] (Ctrl+C to stop)")
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            console.print("\n[dim]Stopped server.[/dim]")


if __name__ == "__main__":
    app()
