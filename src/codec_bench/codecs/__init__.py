"""Codec registry and factory helpers."""

from __future__ import annotations

from collections.abc import Callable

from codec_bench.codecs.acestep_vae import ACEStepVAEAdapter
from codec_bench.codecs.base import BaseCodec
from codec_bench.codecs.classical import FfmpegClassicalCodec
from codec_bench.codecs.codicodec_codec import CoDiCodecAdapter
from codec_bench.codecs.dac import DACAdapter
from codec_bench.codecs.encodec import EnCodecAdapter
from codec_bench.codecs.levo2 import LeVo2DualAdapter, LeVo2MixedAdapter, LeVo2VAEAdapter
from codec_bench.codecs.mucodec import MuCodecAdapter
from codec_bench.codecs.music2latent_codec import Music2LatentAdapter
from codec_bench.codecs.same import SAMEAdapter

CodecFactory = Callable[[str], BaseCodec]

CODEC_REGISTRY: dict[str, CodecFactory] = {
    # Meta EnCodec 48 kHz Stereo across standard bitrates
    "encodec-48k-3kbps": lambda dev: EnCodecAdapter("facebook/encodec_48khz", bandwidth_kbps=3.0, device=dev),
    "encodec-48k-6kbps": lambda dev: EnCodecAdapter("facebook/encodec_48khz", bandwidth_kbps=6.0, device=dev),
    "encodec-48k-12kbps": lambda dev: EnCodecAdapter("facebook/encodec_48khz", bandwidth_kbps=12.0, device=dev),
    "encodec-48k-24kbps": lambda dev: EnCodecAdapter("facebook/encodec_48khz", bandwidth_kbps=24.0, device=dev),
    # Meta EnCodec 24 kHz Mono
    "encodec-24k-6kbps": lambda dev: EnCodecAdapter("facebook/encodec_24khz", bandwidth_kbps=6.0, device=dev),
    # Descript Audio Codec (DAC 44.1 kHz, Snake Conv + RVQ)
    "dac-44k": lambda dev: DACAdapter("descript/dac_44khz", n_quantizers=9, device=dev),
    "dac-44k-4cb": lambda dev: DACAdapter("descript/dac_44khz", n_quantizers=4, device=dev),
    # Stability AI SAME (Semantically-Aligned Music autoEncoder)
    "same-l": lambda dev: SAMEAdapter("same-l", device=dev),
    "same-s": lambda dev: SAMEAdapter("same-s", device=dev),
    # ACE-Step 1.5 1D Oobleck VAE (48 kHz stereo, 25 Hz, 64d continuous)
    "ace-step-1.5-vae": lambda dev: ACEStepVAEAdapter(sample_posterior=False, device=dev),
    "ace-step-1.5-vae-sample": lambda dev: ACEStepVAEAdapter(sample_posterior=True, device=dev),
    # ScragVAE fine-tuned ACE-Step 1.5 decoder (end-to-end & drop-in decoder swap onto original encoder)
    "ace-step-1.5-scragvae": lambda dev: ACEStepVAEAdapter(
        repo_id="scragnog/Ace-Step-1.5-ScragVAE",
        subfolder=None,
        codec_name="ace-step-1.5-scragvae",
        sample_posterior=False,
        device=dev,
    ),
    "ace-step-1.5-scragvae-dec": lambda dev: ACEStepVAEAdapter(
        repo_id="ACE-Music/Ace-Step1.5",
        subfolder="vae",
        decoder_repo_id="scragnog/Ace-Step-1.5-ScragVAE",
        decoder_subfolder=None,
        codec_name="ace-step-1.5-scragvae-dec",
        sample_posterior=False,
        device=dev,
    ),
    # Sony CSL Paris CoDiCodec (48 kHz joint-stereo GAN-free consistency AE: continuous & 2.38 kbps FSQ discrete)
    "codicodec": lambda dev: CoDiCodecAdapter(discrete=False, mode="parallel", device=dev),
    "codicodec-discrete": lambda dev: CoDiCodecAdapter(discrete=True, mode="parallel", device=dev),
    "codicodec-ar": lambda dev: CoDiCodecAdapter(discrete=False, mode="ar", device=dev),
    # Sony CSL Paris Music2Latent (44.1 kHz stereo, 10.77 Hz, 64d/ch, GAN-free complex-STFT consistency AE)
    "music2latent": lambda dev: Music2LatentAdapter(denoising_steps=1, device=dev),
    "music2latent-4step": lambda dev: Music2LatentAdapter(denoising_steps=4, device=dev),
    # Tencent AI Lab MuCodec (0.35 kbps ultra-low-bitrate RVQ + Flow-Matching Mel-VAE + HiFi-GAN)
    "mucodec": lambda dev: MuCodecAdapter(num_steps=20, device=dev),
    "mucodec-50step": lambda dev: MuCodecAdapter(num_steps=50, device=dev),
    # Tencent AI Lab LeVo 2 / SongGeneration 2 (Stereo Oobleck VAE, Mixed 0.35 kbps, Demucs Dual-Track 0.70 kbps)
    "levo2-vae": lambda dev: LeVo2VAEAdapter(sample_posterior=False, device=dev),
    "levo2-vae-sample": lambda dev: LeVo2VAEAdapter(sample_posterior=True, device=dev),
    "levo2-mixed": lambda dev: LeVo2MixedAdapter(num_steps=20, device=dev),
    "levo2-mixed-10step": lambda dev: LeVo2MixedAdapter(num_steps=10, device=dev),
    "levo2-dual": lambda dev: LeVo2DualAdapter(num_steps=20, device=dev),
    "levo2-dual-10step": lambda dev: LeVo2DualAdapter(num_steps=10, device=dev),
    # Classical psychoacoustic anchors (ffmpeg)
    "opus-24k": lambda dev: FfmpegClassicalCodec("opus", bitrate_kbps=24, device=dev),
    "opus-64k": lambda dev: FfmpegClassicalCodec("opus", bitrate_kbps=64, device=dev),
    "mp3-128k": lambda dev: FfmpegClassicalCodec("mp3", bitrate_kbps=128, device=dev),
}

DEFAULT_CODECS = [
    "encodec-48k-6kbps",
    "encodec-48k-24kbps",
    "same-s",
    "same-l",
]


def register_codec(name: str, factory: CodecFactory) -> None:
    CODEC_REGISTRY[name.lower()] = factory


def list_codecs() -> list[str]:
    return list(CODEC_REGISTRY.keys())


def create_codec(name: str, device: str = "cuda") -> BaseCodec:
    key = name.strip().lower()
    if key not in CODEC_REGISTRY:
        raise ValueError(f"Unknown codec '{name}'. Available codecs: {', '.join(list_codecs())}")
    return CODEC_REGISTRY[key](device)
