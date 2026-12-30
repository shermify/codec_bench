"""Clean, Transformers-5.x-compatible inference port of SongGeneration's non-causal RoPE+AdaLN GPT-2 ReFlow estimator.

Matches state_dict keys and forward math of
`codeclm/tokenizer/Flow1dVAE/models_gpt/models/gpt2_rope2_time_new_correct_mask_noncasual_reflow.py`
without Transformers 4.x legacy imports (`SequenceSummary`, `transformers.onnx`, etc.).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding
from transformers.activations import ACT2FN
from transformers.pytorch_utils import Conv1D


@dataclass
class ReflowGPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1000
    n_embd: int = 1200
    n_layer: int = 39
    n_head: int = 30
    n_inner: int | None = None
    activation_function: str = "gelu_new"
    layer_norm_epsilon: float = 1e-5
    scale_attn_weights: bool = True


def _precompute_freqs_cis(dim: int, end: int, device: torch.device, constant: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (constant ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=device)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64 (end, dim // 2)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    # x: (B, L, H, D)
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    fc = freqs_cis.view(1, x.shape[1], 1, -1)
    x_out = torch.view_as_real(x_complex * fc).flatten(3)
    return x_out.type_as(x)


class PixArtAlphaCombinedFlowEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int, size_emb_dim: int, use_additional_conditions: bool = False) -> None:
        super().__init__()
        self.flow_t_size = 512
        self.outdim = size_emb_dim
        self.timestep_embedder = TimestepEmbedding(in_channels=self.flow_t_size, time_embed_dim=embedding_dim)
        self.use_additional_conditions = use_additional_conditions

    def timestep_embedding(
        self, timesteps: torch.Tensor, max_period: int = 10000, scale: float = 1000.0
    ) -> torch.Tensor:
        half = self.flow_t_size // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / half
        ).to(dtype=timesteps.dtype)
        args = timesteps[:, None] * freqs[None] * scale
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.flow_t_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, timestep: torch.Tensor, hidden_dtype: torch.dtype) -> torch.Tensor:
        timesteps_proj = self.timestep_embedding(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_dtype))


class AdaLayerNormSingleFlow(nn.Module):
    def __init__(self, embedding_dim: int, use_additional_conditions: bool = False) -> None:
        super().__init__()
        self.emb = PixArtAlphaCombinedFlowEmbeddings(
            embedding_dim, size_emb_dim=embedding_dim // 3, use_additional_conditions=use_additional_conditions
        )
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def forward(self, timestep: torch.Tensor, hidden_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        embedded_timestep = self.emb(timestep, hidden_dtype=hidden_dtype)
        return self.linear(self.silu(embedded_timestep)), embedded_timestep


class ReflowGPT2Attention(nn.Module):
    def __init__(self, config: ReflowGPT2Config) -> None:
        super().__init__()
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})")
        self.scale_attn_weights = config.scale_attn_weights
        self.c_attn = Conv1D(3 * self.embed_dim, self.embed_dim)
        self.c_proj = Conv1D(self.embed_dim, self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cis: torch.Tensor,
        attn_mask_bool: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q, k, v = self.c_attn(hidden_states).split(self.embed_dim, dim=2)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim)

        q = _apply_rotary_emb(q, freqs_cis).transpose(1, 2)  # (B, H, L, D)
        k = _apply_rotary_emb(k, freqs_cis).transpose(1, 2)
        v = v.transpose(1, 2)

        scale = (self.head_dim**-0.5) if self.scale_attn_weights else 1.0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask_bool,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.c_proj(attn_out)


class ReflowGPT2MLP(nn.Module):
    def __init__(self, intermediate_size: int, config: ReflowGPT2Config) -> None:
        super().__init__()
        self.c_fc = Conv1D(intermediate_size, config.n_embd)
        self.c_proj = Conv1D(config.n_embd, intermediate_size)
        self.act = ACT2FN[config.activation_function]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act(self.c_fc(hidden_states)))


class ReflowGPT2Block(nn.Module):
    def __init__(self, config: ReflowGPT2Config) -> None:
        super().__init__()
        hidden_size = config.n_embd
        inner_dim = config.n_inner if config.n_inner is not None else 4 * hidden_size
        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = ReflowGPT2Attention(config)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = ReflowGPT2MLP(inner_dim, config)
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / (hidden_size**0.5))

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_step: torch.Tensor,
        freqs_cis: torch.Tensor,
        attn_mask_bool: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = hidden_states.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + time_step.reshape(bsz, 6, -1)
        ).chunk(6, dim=1)

        residual = hidden_states
        h = self.ln_1(hidden_states) * (1.0 + scale_msa) + shift_msa
        hidden_states = residual + self.attn(h, freqs_cis=freqs_cis, attn_mask_bool=attn_mask_bool) * gate_msa

        residual = hidden_states
        h = self.ln_2(hidden_states) * (1.0 + scale_mlp) + shift_mlp
        hidden_states = residual + self.mlp(h) * gate_mlp
        return hidden_states


class ReflowGPT2Model(nn.Module):
    """Exact state-dict match for Flow1dVAE's GPT2Model flow-matching estimator."""

    def __init__(self, config: ReflowGPT2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_dim = config.n_embd
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.n_positions, self.embed_dim)
        self.h = nn.ModuleList([ReflowGPT2Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.proj_out = nn.Linear(self.embed_dim, self.embed_dim)
        self.adaln_single = AdaLayerNormSingleFlow(self.embed_dim, use_additional_conditions=False)
        self.scale_shift_table = nn.Parameter(torch.randn(2, self.embed_dim) / (self.embed_dim**0.5))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        time_step: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        hidden_states = inputs_embeds + self.wpe(position_ids)

        attn_mask: torch.Tensor | None = None
        if attention_mask is not None:
            mask_b = attention_mask.to(dtype=torch.bool)
            # Only pass mask to SDPA if some positions are actually masked out (keeps FlashAttn fast path)
            if not bool(mask_b.all()):
                # Finite additive mask matches upstream (1 - mask) * finfo.min and avoids NaN on all-masked rows
                attn_mask = (1.0 - attention_mask.to(dtype=hidden_states.dtype)) * (-1e4)

        freqs_cis = _precompute_freqs_cis(self.embed_dim // self.config.n_head, seq_len, device=device)
        ts_mod, embedded_timestep = self.adaln_single(time_step, hidden_dtype=hidden_states.dtype)

        for block in self.h:
            hidden_states = block(
                hidden_states,
                time_step=ts_mod,
                freqs_cis=freqs_cis,
                attn_mask_bool=attn_mask,
            )

        shift, scale = (self.scale_shift_table[None] + embedded_timestep[:, None]).chunk(2, dim=1)
        hidden_states = self.ln_f(hidden_states) * (1.0 + scale) + shift
        return self.proj_out(hidden_states)
