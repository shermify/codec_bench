"""codec-bench: Critical neural audio codec benchmark and artifact forensics suite."""

from codec_bench.codecs import DEFAULT_CODECS, create_codec, list_codecs, register_codec
from codec_bench.probes import build_synthetic_suite, load_audio_directory
from codec_bench.runner import BenchmarkConfig, run_benchmark
from codec_bench.types import AudioSignal, BenchmarkSummary, CodecSpec

__all__ = [
    "AudioSignal",
    "BenchmarkConfig",
    "BenchmarkSummary",
    "CodecSpec",
    "DEFAULT_CODECS",
    "build_synthetic_suite",
    "create_codec",
    "list_codecs",
    "load_audio_directory",
    "register_codec",
    "run_benchmark",
]
