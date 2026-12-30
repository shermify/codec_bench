"""Shared runtime loaders and inference-only neural components for LeVo 2 (SongGeneration 2).

Loads weights cleanly from HuggingFace `lglg666/SongGeneration-Runtime` without requiring
fairseq, alias_free_torch, openunmix, julius, or lameenc.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchaudio
from diffusers import AutoencoderOobleck
from safetensors.torch import load_file
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerConfig,
    Wav2Vec2ConformerEncoder,
)

from codec_bench.codecs.mucodec_vendor.muq_encoder import (
    MELSPEC_2048_MEAN,
    MELSPEC_2048_STD,
    MUQ_SAMPLE_RATE,
    Conv2dSubsampling,
    MelSTFT,
)

LEVO2_RUNTIME_REPO = "lglg666/SongGeneration-Runtime"


def get_levo2_runtime_dir() -> Path:
    """Download/resolve the cached `lglg666/SongGeneration-Runtime` snapshot with required codec files."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=LEVO2_RUNTIME_REPO,
        allow_patterns=[
            "ckpt/vae/*",
            "ckpt/model_1rvq/*",
            "ckpt/model_septoken/*",
            "third_party/demucs/*",
        ],
    )
    return Path(path)


def _map_stable_audio_oobleck_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Explicitly remap `stable_audio_tools` Oobleck VAE keys to `diffusers.AutoencoderOobleck`."""
    mapped: dict[str, torch.Tensor] = {}
    res_sub = {"0": "snake1", "1": "conv1", "2": "snake2", "3": "conv2"}

    for k, v in raw_sd.items():
        parts = k.split(".")
        if parts[0] == "encoder" and parts[1] == "layers":
            idx = int(parts[2])
            rest = parts[3:]
            if idx == 0:
                nk = "encoder.conv1." + ".".join(rest)
            elif 1 <= idx <= 5:
                b = idx - 1
                sub_idx = int(rest[1])
                if sub_idx in (0, 1, 2):
                    ru = f"res_unit{sub_idx + 1}"
                    sub_l = res_sub[rest[3]]
                    nk = f"encoder.block.{b}.{ru}.{sub_l}." + ".".join(rest[4:])
                elif sub_idx == 3:
                    nk = f"encoder.block.{b}.snake1." + ".".join(rest[2:])
                elif sub_idx == 4:
                    nk = f"encoder.block.{b}.conv1." + ".".join(rest[2:])
                else:
                    raise ValueError(f"Unexpected encoder block sub-layer key: {k}")
            elif idx == 6:
                nk = "encoder.snake1." + ".".join(rest)
            elif idx == 7:
                nk = "encoder.conv2." + ".".join(rest)
            else:
                raise ValueError(f"Unexpected encoder layer index key: {k}")
        elif parts[0] == "decoder" and parts[1] == "layers":
            idx = int(parts[2])
            rest = parts[3:]
            if idx == 0:
                nk = "decoder.conv1." + ".".join(rest)
            elif 1 <= idx <= 5:
                b = idx - 1
                sub_idx = int(rest[1])
                if sub_idx == 0:
                    nk = f"decoder.block.{b}.snake1." + ".".join(rest[2:])
                elif sub_idx == 1:
                    nk = f"decoder.block.{b}.conv_t1." + ".".join(rest[2:])
                elif sub_idx in (2, 3, 4):
                    ru = f"res_unit{sub_idx - 1}"
                    sub_l = res_sub[rest[3]]
                    nk = f"decoder.block.{b}.{ru}.{sub_l}." + ".".join(rest[4:])
                else:
                    raise ValueError(f"Unexpected decoder block sub-layer key: {k}")
            elif idx == 6:
                nk = "decoder.snake1." + ".".join(rest)
            elif idx == 7:
                nk = "decoder.conv2." + ".".join(rest)
            else:
                raise ValueError(f"Unexpected decoder layer index key: {k}")
        else:
            raise ValueError(f"Unexpected VAE state_dict key: {k}")

        if nk.endswith((".alpha", ".beta")) and v.ndim == 1:
            v = v.view(1, -1, 1)
        mapped[nk] = v

    return mapped


def load_levo2_oobleck_vae(ckpt_path: Path | str, device: str = "cuda") -> AutoencoderOobleck:
    """Load LeVo 2's 48 kHz 1920x stereo Oobleck VAE (`autoencoder_music_1320k.ckpt`) strictly."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    vae = AutoencoderOobleck(
        encoder_hidden_size=128,
        downsampling_ratios=[2, 4, 4, 6, 10],
        decoder_channels=128,
        decoder_input_channels=64,
        audio_channels=2,
        channel_multiples=[1, 2, 4, 8, 16],
    )
    mapped_sd = _map_stable_audio_oobleck_state_dict(raw_sd)
    res = vae.load_state_dict(mapped_sd, strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"LeVo 2 VAE strict load mismatch: {res}")
    return vae.eval().to(device, dtype=torch.float32)


class MusicFMBestRQEncoder(nn.Module):
    """Transformers-5.x-compatible MusicFM25Hz encoder loaded directly from `bestrq.model.*` weights."""

    def __init__(self, w2v2_config_path: Path | str | None = None) -> None:
        super().__init__()
        self.label_rate = 25
        self.preprocessor_melspec_2048 = MelSTFT(
            sample_rate=MUQ_SAMPLE_RATE, n_fft=2048, hop_length=240, n_mels=128
        )
        self.conv = Conv2dSubsampling(1, 512, 1024, strides=[2, 2], n_bands=128)

        if w2v2_config_path is None:
            w2v2_config_path = Path(__file__).parent.parent / "mucodec_vendor" / "w2v2_config.json"
        w2v2_cfg = Wav2Vec2ConformerConfig.from_pretrained(str(w2v2_config_path))
        w2v2_cfg.num_hidden_layers = 12
        w2v2_cfg.hidden_size = 1024
        w2v2_cfg._attn_implementation = "eager"
        self.conformer = Wav2Vec2ConformerEncoder(w2v2_cfg)

    def load_from_parent_state_dict(self, full_sd: dict[str, torch.Tensor], prefix: str = "bestrq.model.") -> None:
        mapped: dict[str, torch.Tensor] = {}
        for k, v in full_sd.items():
            if k.startswith(prefix):
                sub = k[len(prefix) :]
                if sub.startswith(("preprocessor_melspec_2048.", "conv.", "conformer.")):
                    mapped[sub] = v
        res = self.load_state_dict(mapped, strict=True)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"MusicFM bestrq strict load mismatch: {res}")

    def _run_conformer_with_hidden_states(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hidden_states = self.conformer.dropout(hidden_states)
        rel_pos = (
            self.conformer.embed_positions(hidden_states) if self.conformer.embed_positions is not None else None
        )
        all_hidden_states: list[torch.Tensor] = []
        for layer in self.conformer.layers:
            all_hidden_states.append(hidden_states)
            out = layer(hidden_states, attention_mask=None, relative_position_embeddings=rel_pos)
            hidden_states = out[0] if isinstance(out, tuple) else out
        hidden_states = self.conformer.layer_norm(hidden_states)
        all_hidden_states.append(hidden_states)
        return tuple(all_hidden_states)

    @torch.inference_mode()
    def forward(self, source: torch.Tensor) -> tuple[torch.Tensor, ...]:
        unit = MUQ_SAMPLE_RATE // self.label_rate  # 960
        trunc = (source.shape[-1] // unit) * unit
        source = source[..., :trunc]
        mel = self.preprocessor_melspec_2048(source.float())[..., :-1]
        mel = (mel - MELSPEC_2048_MEAN) / MELSPEC_2048_STD
        mel = mel.to(dtype=source.dtype)
        x = self.conv(mel)
        return self._run_conformer_with_hidden_states(x)


class Feature1DProcessor(nn.Module):
    """Read-only inference port of SongGeneration's 1D latent channel normalizer."""

    def __init__(self, dim: int = 64, power_std: float = 1.0) -> None:
        super().__init__()
        self.dim = dim
        self.power_std = power_std
        self.register_buffer("counts", torch.zeros(1))
        self.register_buffer("sum_x", torch.zeros(dim))
        self.register_buffer("sum_x2", torch.zeros(dim))
        self.register_buffer("sum_target_x2", torch.zeros(dim))

    @property
    def mean(self) -> torch.Tensor:
        if float(self.counts.item()) < 10.0:
            return torch.zeros_like(self.sum_x)
        return self.sum_x / self.counts

    @property
    def std(self) -> torch.Tensor:
        if float(self.counts.item()) < 10.0:
            return torch.ones_like(self.sum_x)
        return (self.sum_x2 / self.counts - self.mean**2).clamp(min=0).sqrt()

    def project_sample(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 64, T)
        rescale = (1.0 / self.std.clamp(min=1e-12)) ** self.power_std
        return (x - self.mean.view(1, -1, 1)) * rescale.view(1, -1, 1)

    def return_sample(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 64, T)
        rescale = self.std**self.power_std
        return x * rescale.view(1, -1, 1) + self.mean.view(1, -1, 1)


class HTDemucsSeparator:
    """In-memory GPU HTDemucs vocal / accompaniment splitter matching LeVo 2's `htdemucs.pth`."""

    def __init__(self, runtime_dir: Path, device: str = "cuda") -> None:
        self.runtime_dir = runtime_dir
        self.device = device
        self._model: Any = None
        self._apply_model: Any = None
        self._sr_demucs = 44100
        self._rs_48_to_44: torchaudio.transforms.Resample | None = None
        self._rs_44_to_48: torchaudio.transforms.Resample | None = None

    def load(self) -> None:
        # Stub unused optional file-IO/wiener deps (htdemucs.pth uses cac=True, wiener_iters=0)
        for mod_name in ("openunmix", "openunmix.filtering", "julius", "lameenc"):
            if mod_name not in sys.modules:
                m = types.ModuleType(mod_name)
                if mod_name == "openunmix.filtering":
                    m.wiener = None  # type: ignore[attr-defined]
                sys.modules[mod_name] = m

        rt_str = str(self.runtime_dir)
        if rt_str not in sys.path:
            sys.path.insert(0, rt_str)

        from third_party.demucs.models.apply import apply_model
        from third_party.demucs.models.htdemucs import HTDemucs
        from third_party.demucs.models.states import load_state_dict as dm_load

        ckpt = self.runtime_dir / "third_party/demucs/ckpt/htdemucs.pth"
        self._model = dm_load(HTDemucs, str(ckpt)).eval().to(self.device)
        self._apply_model = apply_model
        self._sr_demucs = int(self._model.samplerate)
        self._rs_48_to_44 = torchaudio.transforms.Resample(48000, self._sr_demucs).to(self.device)
        self._rs_44_to_48 = torchaudio.transforms.Resample(self._sr_demucs, 48000).to(self.device)

    @property
    def param_count(self) -> int:
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    @torch.inference_mode()
    def separate_48k(self, wav_48k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Separate stereo 48 kHz tensor `(2, T)` into `(vocal_48k, bgm_48k)` each `(2, T)`.

        Follows `generate_septoken.py` / `extract_codes_stereo_7_1x1_sep.py`:
        `vocal = sources[3]`, `bgm = drums + bass + other = sources[0] + sources[1] + sources[2]`.
        """
        assert self._model is not None and self._apply_model is not None
        assert self._rs_48_to_44 is not None and self._rs_44_to_48 is not None

        t_orig = wav_48k.shape[-1]
        wav_48k = wav_48k.to(self.device, dtype=torch.float32)

        # Digital-zero guard (e.g., warmup or pure silence)
        if float(wav_48k.abs().max().item()) < 1e-7:
            zeros = torch.zeros_like(wav_48k)
            return zeros, zeros.clone()

        wav_44 = self._rs_48_to_44(wav_48k)
        ref = wav_44.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std()
        if float(ref_std.item()) < 1e-8:
            zeros = torch.zeros_like(wav_48k)
            return zeros, zeros.clone()

        wav_norm = (wav_44 - ref_mean) / ref_std
        # shifts=0 keeps separation deterministic for shift-invariance and idempotence tests
        sources = self._apply_model(
            self._model,
            wav_norm.unsqueeze(0),
            device=self.device,
            shifts=0,
            split=True,
            overlap=0.25,
            progress=False,
            num_workers=0,
        )[0]  # (4, 2, T_44)
        sources = sources * ref_std + ref_mean

        vocal_44 = sources[3]
        bgm_44 = sources[0] + sources[1] + sources[2]

        vocal_48 = self._rs_44_to_48(vocal_44)
        bgm_48 = self._rs_44_to_48(bgm_44)

        # Match exact input sample length T
        def _fit_len(x: torch.Tensor) -> torch.Tensor:
            if x.shape[-1] > t_orig:
                return x[:, :t_orig]
            if x.shape[-1] < t_orig:
                return torch.nn.functional.pad(x, (0, t_orig - x.shape[-1]))
            return x

        return _fit_len(vocal_48), _fit_len(bgm_48)


def load_safetensors_cpu(path: Path | str) -> dict[str, torch.Tensor]:
    return load_file(str(path), device="cpu")
