"""Minimal, Fast, Ablatable Bidirectional Rectified-Flow Music DiT V1.

Operates on 2x-patched ACE-Step 1.5 VAE latents:
  - Raw VAE: 25.000 Hz x 64-D (40 ms/frame)
  - Patched tokens: 12.500 Hz x 128-D (80 ms/token), e.g. 512 tokens = 40.96 s

Conditioning pathways (all independently droppable/togglable):
  1. Cross-attention context:
       - Frozen `flan-t5-base` (768-D) `prompt_6slot` tokens -> Linear + RMSNorm
       - Optional 2 continuous PCA style tokens (`main_pca64`, `vocal_pca32`)
         with training-time Gaussian noise + 50% dropout (disambiguates tag collisions
         while preserving pure text-tag inference with null style tokens).
  2. Global AdaLN (`cond_vec`):
       - Sinusoidal timestep embedding + 12-D normalized DSP scalar MLP
         (BPM, key sin/cos/mode, LUFS, LRA, crest, stereo width, reverb sm_tail,
          attack sharpness, bandwidth, is_instrumental).
  3. Frame-aligned token stream (zero sequence-length overhead):
       - 10-class bar-snapped `[Section]` IDs on the 12.5 Hz grid.
       - Optional DiffRhythm-style frame-aligned lyric char stream with 2-layer 1D conv
         smoother (disabled by default for Run 1; zero-init projection for clean transfer).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VAE_DIM = 64
PATCH_FRAMES = 2
PATCH_DIM = VAE_DIM * PATCH_FRAMES  # 128
DSP_DIM = 12
T5_DIM = 768
SECTION_VOCAB_SIZE = 10
SECTION_NULL_ID = 9
LYRIC_SUBSAMPLE = 4    # 50.0 Hz (20 ms/slot) = 4 sub-slots per 80 ms DiT token
LYRIC_VOCAB_SIZE = 192
LYRIC_NULL_ID = 191

MODEL_PRESETS: dict[str, dict[str, int]] = {
    "small":  {"d_model": 768,  "n_layers": 12, "n_heads": 12, "ffn_dim": 2048},
    "base":   {"d_model": 1024, "n_layers": 16, "n_heads": 16, "ffn_dim": 2752},
    "medium": {"d_model": 1280, "n_layers": 20, "n_heads": 20, "ffn_dim": 3456},
}


@dataclass
class DiTConfig:
    patch_dim: int = PATCH_DIM
    d_model: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    ffn_dim: int = 2752
    t5_dim: int = T5_DIM
    dsp_dim: int = DSP_DIM
    main_pca_dim: int = 64
    vocal_pca_dim: int = 32
    section_vocab_size: int = SECTION_VOCAB_SIZE
    lyric_vocab_size: int = LYRIC_VOCAB_SIZE
    lyric_subsample: int = LYRIC_SUBSAMPLE
    use_style_emb: bool = True
    use_sections: bool = True
    use_lyrics: bool = False
    rope_base: float = 10000.0
    dropout: float = 0.0
    cross_attn_every: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DiTConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * norm * self.weight.float()).to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_1d_rope(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D_head)
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class LyricFrameEncoder(nn.Module):
    """Multi-scale 50 Hz -> 12.5 Hz Conv1d encoder with ±2.52 s receptive field.

    Downsamples dense 50 Hz (20 ms) word-aligned characters cleanly to the 12.5 Hz
    DiT grid via two stride-2 convs, then applies 4 dilated residual blocks
    (dilations 1, 2, 4, 8 at 12.5 Hz -> +/-2.52 s total context) to capture
    pre-phrase breaths, sustained vowels, and LRCLIB/Whisper alignment jitter.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        subsample: int = LYRIC_SUBSAMPLE,
        mid_dim: int = 256,
    ) -> None:
        super().__init__()
        self.subsample = subsample
        emb_dim = 192
        self.emb = nn.Embedding(vocab_size, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.02)

        if subsample == 4:
            self.down = nn.Sequential(
                nn.Conv1d(emb_dim, mid_dim, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv1d(mid_dim, mid_dim, kernel_size=5, stride=2, padding=2),
            )
        elif subsample == 1:
            self.down = nn.Conv1d(emb_dim, mid_dim, kernel_size=5, padding=2)
        else:
            raise ValueError(f"Unsupported lyric subsample={subsample}")

        # Dilated residual stack @ 12.5 Hz (80 ms/tok): k=5, d=(1,2,4,8) -> +/-31.5 tok = +/-2.52 s!
        self.res_convs = nn.ModuleList(
            [nn.Conv1d(mid_dim, mid_dim, kernel_size=5, dilation=d, padding=2 * d) for d in (1, 2, 4, 8)]
        )
        self.res_norms = nn.ModuleList([RMSNorm(mid_dim) for _ in range(4)])
        self.out_norm = RMSNorm(mid_dim)
        self.out_proj = nn.Linear(mid_dim, d_model, bias=False)
        # Zero-init output so enabling lyrics on an existing checkpoint starts smoothly
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, lyr_ids: torch.Tensor) -> torch.Tensor:
        # lyr_ids: (B, L * subsample) long -> returns (B, L, d_model)
        h = self.emb(lyr_ids).transpose(1, 2)  # (B, C, L * subsample)
        h = self.down(h)                       # (B, mid_dim, L)
        for conv, norm in zip(self.res_convs, self.res_norms):
            h_in = F.silu(norm(h.transpose(1, 2))).transpose(1, 2)
            h = h + conv(h_in)
        h = self.out_norm(h.transpose(1, 2))
        return self.out_proj(h)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        use_cross_attn: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_cross_attn = use_cross_attn

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop_attn = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if use_cross_attn:
            self.norm_x = RMSNorm(dim)
            self.norm_kv = RMSNorm(dim)
            self.q_x = nn.Linear(dim, dim, bias=False)
            self.kv_x = nn.Linear(dim, dim * 2, bias=False)
            self.qx_norm = RMSNorm(self.head_dim)
            self.kx_norm = RMSNorm(self.head_dim)
            self.proj_x = nn.Linear(dim, dim, bias=False)
            self.drop_x = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim, dropout=dropout)

        n_mod = 9 if use_cross_attn else 6
        ada_mid = min(256, dim)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, ada_mid),
            nn.SiLU(),
            nn.Linear(ada_mid, dim * n_mod),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        ctx: torch.Tensor | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        mod = self.ada(cond).unsqueeze(1)  # (B, 1, n_mod * D)
        if self.use_cross_attn:
            s_msa, sc_msa, g_msa, s_xa, sc_xa, g_xa, s_mlp, sc_mlp, g_mlp = mod.chunk(9, dim=-1)
        else:
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = mod.chunk(6, dim=-1)

        # 1. Full bidirectional self-attention (unmasked -> hits FA2 / cuDNN SDPA at peak speed)
        h = self.norm1(x) * (1.0 + sc_msa) + s_msa
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + g_msa * self.drop_attn(self.proj(attn.transpose(1, 2).reshape(B, L, D)))

        # 2. Cross-attention to [optional style tokens, flan-t5 tag tokens]
        if self.use_cross_attn and ctx is not None:
            hx = self.norm_x(x) * (1.0 + sc_xa) + s_xa
            hkv = self.norm_kv(ctx)
            L_ctx = hkv.shape[1]
            qx = self.qx_norm(self.q_x(hx).reshape(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
            kx, vx = self.kv_x(hkv).reshape(B, L_ctx, 2, self.n_heads, self.head_dim).unbind(dim=2)
            kx = self.kx_norm(kx).transpose(1, 2)
            vx = vx.transpose(1, 2)
            xa = F.scaled_dot_product_attention(qx, kx, vx, attn_mask=ctx_attn_mask, dropout_p=0.0)
            x = x + g_xa * self.drop_x(self.proj_x(xa.transpose(1, 2).reshape(B, L, D)))

        # 3. SwiGLU FFN
        h2 = self.norm2(x) * (1.0 + sc_mlp) + s_mlp
        x = x + g_mlp * self.ffn(h2)
        return x


class MusicDiTV1(nn.Module):
    def __init__(self, cfg: DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.head_dim = D // cfg.n_heads

        # Latent patch input
        self.in_proj = nn.Linear(cfg.patch_dim, D)

        # Global AdaLN conditioning: timestep + DSP scalars (value + validity mask)
        self.t_embed = TimestepEmbedder(D)
        self.dsp_mlp = nn.Sequential(
            nn.Linear(cfg.dsp_dim * 2, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.null_dsp_emb = nn.Parameter(torch.zeros(1, D))

        # Cross-attention conditioning: T5 prompt_6slot + optional bottlenecked PCA style tokens
        self.t5_proj = nn.Sequential(
            nn.Linear(cfg.t5_dim, D, bias=False),
            RMSNorm(D),
        )
        if cfg.use_style_emb:
            self.main_style_proj = nn.Sequential(
                nn.Linear(cfg.main_pca_dim, D),
                nn.SiLU(),
                nn.Linear(D, D),
                RMSNorm(D),
            )
            self.vocal_style_proj = nn.Sequential(
                nn.Linear(cfg.vocal_pca_dim, D),
                nn.SiLU(),
                nn.Linear(D, D),
                RMSNorm(D),
            )
            self.null_main_style = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.null_vocal_style = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        # Frame-aligned conditioning (12.5 Hz)
        if cfg.use_sections:
            self.section_emb = nn.Embedding(cfg.section_vocab_size, D)
            nn.init.normal_(self.section_emb.weight, std=0.02)
        if cfg.use_lyrics:
            self.lyric_enc = LyricFrameEncoder(cfg.lyric_vocab_size, D, subsample=cfg.lyric_subsample)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    D,
                    cfg.n_heads,
                    cfg.ffn_dim,
                    use_cross_attn=((i + 1) % cfg.cross_attn_every == 0),
                    dropout=cfg.dropout,
                )
                for i in range(cfg.n_layers)
            ]
        )

        # Output head
        self.final_norm = RMSNorm(D)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(D, D * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(D, cfg.patch_dim)

    def forward(
        self,
        x_t: torch.Tensor,                      # (B, L, 128)
        t: torch.Tensor,                        # (B,) in [0, 1]
        t5_hidden: torch.Tensor,                # (B, L_t5, 768)
        t5_mask: torch.Tensor,                  # (B, L_t5) bool (True = valid)
        dsp_feats: torch.Tensor,                # (B, 12)
        dsp_valid: torch.Tensor,                # (B, 12) bool/float
        dsp_keep: torch.Tensor,                 # (B,) bool (False = dropped)
        main_style: torch.Tensor | None = None,     # (B, 64)
        main_style_keep: torch.Tensor | None = None,# (B,) bool
        vocal_style: torch.Tensor | None = None,    # (B, 32)
        vocal_style_keep: torch.Tensor | None = None,# (B,) bool
        sec_ids: torch.Tensor | None = None,    # (B, L) long
        lyr_ids: torch.Tensor | None = None,    # (B, L) long
    ) -> torch.Tensor:
        B, L, _ = x_t.shape
        x = self.in_proj(x_t)

        if self.cfg.use_sections and sec_ids is not None:
            x = x + self.section_emb(sec_ids)
        if self.cfg.use_lyrics and lyr_ids is not None:
            x = x + self.lyric_enc(lyr_ids)

        # Global AdaLN conditioning
        dsp_in = torch.cat([dsp_feats, dsp_valid.to(dsp_feats.dtype)], dim=-1)
        dsp_emb = self.dsp_mlp(dsp_in.to(x.dtype))
        dk = dsp_keep.view(B, 1).to(x.dtype)
        dsp_emb = dsp_emb * dk + self.null_dsp_emb.to(x.dtype).expand(B, -1) * (1.0 - dk)
        cond = self.t_embed(t).to(x.dtype) + dsp_emb

        # Cross-attention context
        ctx = self.t5_proj(t5_hidden.to(x.dtype))  # (B, L_t5, D)
        ctx_mask = t5_mask.bool()
        if self.cfg.use_style_emb:
            if main_style is not None and main_style_keep is not None:
                ms = self.main_style_proj(main_style.to(x.dtype)).unsqueeze(1)
                mk = main_style_keep.view(B, 1, 1).to(x.dtype)
                ms = ms * mk + self.null_main_style.to(x.dtype).expand(B, -1, -1) * (1.0 - mk)
            else:
                ms = self.null_main_style.to(x.dtype).expand(B, -1, -1)

            if vocal_style is not None and vocal_style_keep is not None:
                vs = self.vocal_style_proj(vocal_style.to(x.dtype)).unsqueeze(1)
                vk = vocal_style_keep.view(B, 1, 1).to(x.dtype)
                vs = vs * vk + self.null_vocal_style.to(x.dtype).expand(B, -1, -1) * (1.0 - vk)
            else:
                vs = self.null_vocal_style.to(x.dtype).expand(B, -1, -1)

            ctx = torch.cat([ms, vs, ctx], dim=1)
            style_true = torch.ones((B, 2), dtype=torch.bool, device=x.device)
            ctx_mask = torch.cat([style_true, ctx_mask], dim=1)

        ctx_attn_mask = ctx_mask[:, None, None, :]  # (B, 1, 1, L_ctx), True = attend
        rope_cos, rope_sin = build_1d_rope(L, self.head_dim, x.device, base=self.cfg.rope_base)

        for blk in self.blocks:
            x = blk(x, cond, rope_cos, rope_sin, ctx=ctx, ctx_attn_mask=ctx_attn_mask)

        shift_f, scale_f = self.final_ada(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale_f) + shift_f
        return self.out_proj(x)


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """Apply weight decay strictly to 2D+ linear/conv weights (not norms, biases, lookup embeddings, nulls)."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_lookup_emb = name.endswith("section_emb.weight") or name.endswith("lyric_enc.emb.weight")
        is_excluded = (
            p.ndim < 2
            or is_lookup_emb
            or "null_" in name
            or "norm" in name
            or name.endswith(".bias")
        )
        if is_excluded:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return groups, sum(p.numel() for p in decay), sum(p.numel() for p in no_decay)


def make_time_schedule(n_steps: int, t_shift: float = 1.0, device: torch.device | None = None) -> torch.Tensor:
    """Descending schedule from t=1.0 (pure noise) to t=0.0 (clean data) with optional SD3/Flux shift."""
    lin = torch.linspace(1.0, 0.0, n_steps + 1, device=device, dtype=torch.float32)
    if abs(t_shift - 1.0) < 1e-4:
        return lin
    return (t_shift * lin) / (1.0 + (t_shift - 1.0) * lin)


@torch.inference_mode()
def sample_rectified_flow(
    model: MusicDiTV1,
    shape: tuple[int, int, int],       # (B, L, 128)
    cond_kwargs: dict[str, Any],
    null_kwargs: dict[str, Any],
    *,
    n_steps: int = 50,
    cfg_scale: float = 3.0,
    cfg_rescale: float = 0.35,
    t_shift: float = 2.5,
    solver: str = "heun",
    seed: int = 1234,
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    """CFG-guided Rectified Flow ODE sampler integrating from t=1 (noise) -> t=0 (clean).

    Uses Lin et al. CFG-rescaling (`cfg_rescale` in [0, 1]) to prevent off-manifold
    variance blowup / phase smearing on continuous audio VAE latents.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    ts = make_time_schedule(n_steps, t_shift=t_shift, device=device)
    B = shape[0]
    amp_enabled = use_bf16 and device.type == "cuda"

    def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            v_c = model(x_cur, t_vec, **cond_kwargs).float()
            if abs(cfg_scale - 1.0) < 1e-4:
                return v_c
            v_u = model(x_cur, t_vec, **null_kwargs).float()
        v_cfg = v_u + cfg_scale * (v_c - v_u)
        if cfg_rescale > 0.0 and t_val > 1e-3:
            # Lin et al. (2024, Alg. 2): rescale std in predicted clean x0_hat space, NOT velocity space!
            # (Scaling velocity v directly mixes (1 - alpha) * x_t un-removed noise back into x0_hat.)
            x0_c = x_cur - t_val * v_c
            x0_cfg = x_cur - t_val * v_cfg
            std_c = x0_c.std(dim=(1, 2), keepdim=True)
            std_cfg = x0_cfg.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            x0_rescaled = x0_cfg * (std_c / std_cfg)
            x0_out = cfg_rescale * x0_rescaled + (1.0 - cfg_rescale) * x0_cfg
            v_cfg = (x_cur - x0_out) / t_val
        return v_cfg

    for i in range(n_steps):
        t0 = float(ts[i].item())
        t1 = float(ts[i + 1].item())
        dt = t1 - t0  # negative
        v1 = eval_v(x, t0)
        x_euler = x + dt * v1
        if solver == "heun" and t1 > 1e-5:
            v2 = eval_v(x_euler, t1)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x_euler
    return x
