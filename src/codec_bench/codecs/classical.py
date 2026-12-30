"""Classical psychoacoustic codec anchors (Opus / MP3 via ffmpeg) for reference calibration."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from codec_bench.codecs.base import BaseCodec
from codec_bench.types import AudioSignal, CodecSpec, EncodedRepresentation


class FfmpegClassicalCodec(BaseCodec):
    """Wrap ffmpeg Opus or MP3 encoding/decoding as a classical psychoacoustic anchor."""

    def __init__(
        self,
        codec_format: str = "opus",
        bitrate_kbps: int = 24,
        device: str = "cpu",
    ) -> None:
        super().__init__(device="cpu")
        self.codec_format = codec_format.lower()
        self.bitrate_kbps = int(bitrate_kbps)
        if self.codec_format not in {"opus", "mp3"}:
            raise ValueError(f"Unsupported classical codec: {codec_format}")

    def spec(self) -> CodecSpec:
        sr = 48000 if self.codec_format == "opus" else 44100
        hop = 960 if self.codec_format == "opus" else 1152
        return CodecSpec(
            name=f"{self.codec_format}-{self.bitrate_kbps}k",
            family="classical",
            representation="transform_classical",
            sample_rate=sr,
            channels=2,
            hop_length=hop,
            patch_size=None,
            latent_dim=None,
            latent_rate_hz=sr / hop,
            nominal_kbps=float(self.bitrate_kbps),
            floats_per_sec=None,
            notes=f"Classical {self.codec_format.upper()} psychoacoustic anchor via ffmpeg at {self.bitrate_kbps} kbps",
        )

    def load(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required for classical codec anchors.")

    def _encode_native(self, audio: AudioSignal) -> EncodedRepresentation:
        ext = ".ogg" if self.codec_format == "opus" else ".mp3"
        encoder = "libopus" if self.codec_format == "opus" else "libmp3lame"

        with tempfile.TemporaryDirectory() as tmp:
            in_wav = Path(tmp) / "in.wav"
            out_cmp = Path(tmp) / f"out{ext}"
            sf.write(str(in_wav), np.clip(audio.waveform, -1.0, 1.0).T, audio.sample_rate, subtype="PCM_24")

            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(in_wav),
                "-c:a",
                encoder,
            ]
            if self.codec_format == "opus":
                cmd += ["-application", "audio"]
            cmd += [
                "-b:a",
                f"{self.bitrate_kbps}k",
                str(out_cmp),
            ]
            subprocess.run(cmd, check=True)
            bitstream = out_cmp.read_bytes()

        return EncodedRepresentation(
            continuous=None,
            codes=None,
            aux={
                "bitstream": bitstream,
                "ext": ext,
                "native_sr": audio.sample_rate,
                "actual_kbps": (len(bitstream) * 8.0) / max(audio.duration_sec, 1e-6) / 1000.0,
            },
        )

    def _decode_native(self, encoded: EncodedRepresentation) -> AudioSignal:
        ext = encoded.aux["ext"]
        sr = encoded.aux["native_sr"]
        with tempfile.TemporaryDirectory() as tmp:
            in_cmp = Path(tmp) / f"in{ext}"
            out_wav = Path(tmp) / "out.wav"
            in_cmp.write_bytes(encoded.aux["bitstream"])
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(in_cmp),
                "-ar",
                str(sr),
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(out_wav),
            ]
            subprocess.run(cmd, check=True)
            data, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        return AudioSignal(waveform=data.T, sample_rate=int(out_sr))
