"""Fairseq-free inference-only MuQ Conformer encoder compatible with Python 3.12 + Transformers 5.x."""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio
from einops import rearrange
from torch import nn
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerConfig,
    Wav2Vec2ConformerEncoder,
)

# Default MSD Mel-STFT normalization stats from MuQ
MELSPEC_2048_MEAN = 6.768444971712967
MELSPEC_2048_STD = 18.417922652295623
MUQ_SAMPLE_RATE = 24000


class MelSTFT(nn.Module):
    def __init__(self, sample_rate: int = 24000, n_fft: int = 2048, hop_length: int = 240, n_mels: int = 128) -> None:
        super().__init__()
        self.mel_stft = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.amplitude_to_db(self.mel_stft(waveform))


class Res2dModule(nn.Module):
    def __init__(self, idim: int, odim: int, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(idim, odim, 3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(odim)
        self.conv2 = nn.Conv2d(odim, odim, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(odim)
        self.relu = nn.ReLU()
        self.diff = (idim != odim) or (stride[0] > 1)
        if self.diff:
            self.conv3 = nn.Conv2d(idim, odim, 3, padding=1, stride=stride)
            self.bn3 = nn.BatchNorm2d(odim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        if self.diff:
            x = self.bn3(self.conv3(x))
        return self.relu(x + out)


class Conv2dSubsampling(nn.Module):
    def __init__(self, idim: int, hdim: int, odim: int, strides: list[int], n_bands: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            Res2dModule(idim, hdim, (2, strides[0])),
            Res2dModule(hdim, hdim, (2, strides[1])),
        )
        self.linear = nn.Linear(hdim * n_bands // 4, odim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.conv(x)
        x = rearrange(x, "b c f t -> b t (c f)")
        return self.linear(x)


class MuQInferenceEncoder(nn.Module):
    """Exact inference-equivalent MuQ encoder (MelSTFT -> Conv2dSubsampling -> 12L Conformer) without fairseq."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        w2v2_config_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        model_cfg = ckpt.get("cfg", {}).get("model", {})

        self.label_rate = int(model_cfg.get("label_rate", 25))
        hop_length = int(model_cfg.get("hop_length", 240))
        n_mels = int(model_cfg.get("n_mels", 128))
        conv_dim = int(model_cfg.get("conv_dim", 512))
        encoder_dim = int(model_cfg.get("encoder_dim", 1024))
        encoder_depth = int(model_cfg.get("encoder_depth", 12))
        n_fold = int(100 // self.label_rate)

        self.preprocessor_melspec_2048 = MelSTFT(
            sample_rate=MUQ_SAMPLE_RATE, n_fft=2048, hop_length=hop_length, n_mels=n_mels
        )
        strides = {4: [2, 2], 2: [2, 1]}.get(n_fold, [2, 2])
        self.conv = Conv2dSubsampling(1, conv_dim, encoder_dim, strides=strides, n_bands=n_mels)

        if w2v2_config_path is None:
            w2v2_config_path = Path(__file__).parent / "w2v2_config.json"
        w2v2_cfg = Wav2Vec2ConformerConfig.from_pretrained(str(w2v2_config_path))
        w2v2_cfg.num_hidden_layers = encoder_depth
        w2v2_cfg.hidden_size = encoder_dim
        w2v2_cfg._attn_implementation = "eager"
        self.conformer = Wav2Vec2ConformerEncoder(w2v2_cfg)

        # Load matching weights (strip 'model.' prefix from Fairseq MuQModel wrapper)
        raw_sd = ckpt["model"]
        mapped_sd = {}
        for k, v in raw_sd.items():
            sub_k = k[6:] if k.startswith("model.") else k
            if sub_k.startswith(("preprocessor_melspec_2048.", "conv.", "conformer.")):
                mapped_sd[sub_k] = v

        res = self.load_state_dict(mapped_sd, strict=True)
        assert not res.missing_keys and not res.unexpected_keys

    def _run_conformer_with_hidden_states(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run Conformer encoder while explicitly recording all intermediate hidden states (transformers 4.x parity)."""
        hidden_states = self.conformer.dropout(hidden_states)
        rel_pos = self.conformer.embed_positions(hidden_states) if self.conformer.embed_positions is not None else None

        all_hidden_states: list[torch.Tensor] = []
        for layer in self.conformer.layers:
            all_hidden_states.append(hidden_states)
            out = layer(hidden_states, attention_mask=None, relative_position_embeddings=rel_pos)
            hidden_states = out[0] if isinstance(out, tuple) else out

        hidden_states = self.conformer.layer_norm(hidden_states)
        all_hidden_states.append(hidden_states)
        return tuple(all_hidden_states)

    @torch.inference_mode()
    def forward(self, source: torch.Tensor, features_only: bool = True) -> dict[str, tuple[torch.Tensor, ...]]:
        # Match MuQModel.forward truncation to integer frames of 24000 / label_rate (960 samples)
        unit = MUQ_SAMPLE_RATE // self.label_rate
        trunc = (source.shape[-1] // unit) * unit
        source = source[..., :trunc]

        # MelSTFT in float32, drop final frame to match upstream [..., :-1]
        mel = self.preprocessor_melspec_2048(source.float())[..., :-1]
        mel = (mel - MELSPEC_2048_MEAN) / MELSPEC_2048_STD
        mel = mel.to(dtype=source.dtype)

        x = self.conv(mel)  # (B, T_25hz, 1024)
        hidden_states = self._run_conformer_with_hidden_states(x)
        return {"layer_results": hidden_states}
