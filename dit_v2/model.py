"""Clean Bidirectional Rectified-Flow Music DiT V2 Architecture.

Upgrades over V1 based on empirical ablations & audits:
  1. Exact LMMSE velocity skip (`v_hat = (2t-1)/(t^2+(1-t)^2) * x_t + delta`) with
     zero-initialized `out_proj` -> starts at Bayes LMMSE floor, stabilizes t->0/1.
  2. Split AdaLN conditioning heads:
       - `music_mlp` (7-D: log_bpm, key sin/cos/mode gated by key_conf, key_conf,
         tuning_cents, is_instrumental) -> CFG-guided!
       - `master_mlp` (7-D: LUFS, LRA, crest, stereo width, sm_tail, atk, eff_bw) ->
         held fixed across CFG branches (with explicit 10% `drop_semantic_only` during
         training so the CFG null branch is 100% in-distribution!).
  3. Zero-truncation T5 (`max_len=128`) + 2 bottlenecked PCA style tokens (`main64`, `vocal32`).
  4. Compact 12.5 Hz frame-aligned rhythm & song-position stream:
       - `pos_cue` (3-D: `song_frac`, `min(t,30s)/30s`, `min(dur-t,30s)/30s`) -> prevents
         premature endings and transfers directly to Stage 2 long-context extension.
       - `beat_phase` (5-D: `sin/cos(beat)`, `sin/cos(bar)`, `valid`) -> locks tempo &
         bar-1 drums (~40% dropout so free-tempo/null still works).
  5. 50 Hz dense stretched lyrics -> widened +/-2.52 s dilated `LyricFrameEncoder` active from Step 0.
  6. Fixed x0-hat-space CFG-rescaling (Lin et al., 2024 Alg. 2) + SD3/Flux `t_shift` Heun ODE sampler.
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
PATCH_DIM = VAE_DIM * PATCH_FRAMES  # 128 (12.5 Hz, 80 ms/token)
MUSIC_DIM = 7
MASTER_DIM = 7
VOCAL_DSP_DIM = 11
T5_DIM = 768
POS_CUE_DIM = 3
BEAT_PHASE_DIM = 5
SECTION_VOCAB_SIZE = 10
SECTION_NULL_ID = 9
LYRIC_SUBSAMPLE = 4
LYRIC_VOCAB_SIZE = 192
LYRIC_NULL_ID = 191

MODEL_PRESETS: dict[str, dict[str, int]] = {
    "tiny":   {"d_model": 512,  "n_layers": 10, "n_heads": 8,  "ffn_dim": 1408},
    "small":  {"d_model": 768,  "n_layers": 12, "n_heads": 12, "ffn_dim": 2048},
    "base":   {"d_model": 1024, "n_layers": 16, "n_heads": 16, "ffn_dim": 2752},
    "medium": {"d_model": 1280, "n_layers": 20, "n_heads": 20, "ffn_dim": 3456},
}


@dataclass
class DiTV2Config:
    patch_dim: int = PATCH_DIM
    d_model: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    ffn_dim: int = 2752
    t5_dim: int = T5_DIM
    music_dim: int = MUSIC_DIM
    master_dim: int = MASTER_DIM
    vocal_dsp_dim: int = VOCAL_DSP_DIM
    main_pca_dim: int = 64
    vocal_pca_dim: int = 32
    section_vocab_size: int = SECTION_VOCAB_SIZE
    lyric_vocab_size: int = LYRIC_VOCAB_SIZE
    lyric_subsample: int = LYRIC_SUBSAMPLE
    use_lmmse_skip: bool = True
    use_style_emb: bool = True
    use_sections: bool = True
    use_lyrics: bool = True
    use_pos_cue: bool = True
    use_beat_phase: bool = True
    use_vocal_dsp: bool = False
    rope_base: float = 10000.0
    dropout: float = 0.0
    cross_attn_every: int = 2
    causal_block: bool = False
    tok_per_blk: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DiTV2Config":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


def lmmse_velocity_skip(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Exact Bayes-optimal zero-knowledge LMMSE velocity E[eps - x_0 | x_t] for x_t=(1-t)x_0 + t*eps."""
    tf = t.float()
    coeff = (2.0 * tf - 1.0) / (tf * tf + (1.0 - tf) * (1.0 - tf))
    while coeff.ndim < x_t.ndim:
        coeff = coeff.unsqueeze(-1)
    return (coeff * x_t.float()).to(x_t.dtype)


def lmmse_mse_floor(t_val: float) -> float:
    return 1.0 / (t_val * t_val + (1.0 - t_val) * (1.0 - t_val))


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
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    return build_1d_rope_from_pos(pos, head_dim, base=base)


def build_1d_rope_from_pos(
    pos: torch.Tensor,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=pos.device, dtype=torch.float32) / half))
    freqs = torch.outer(pos.float(), inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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
    """Multi-scale 50 Hz -> 12.5 Hz Conv1d encoder with +/-2.52 s receptive field."""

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

        self.res_convs = nn.ModuleList(
            [nn.Conv1d(mid_dim, mid_dim, kernel_size=5, dilation=d, padding=2 * d) for d in (1, 2, 4, 8)]
        )
        self.res_norms = nn.ModuleList([RMSNorm(mid_dim) for _ in range(4)])
        self.out_norm = RMSNorm(mid_dim)
        self.out_proj = nn.Linear(mid_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, lyr_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(lyr_ids).transpose(1, 2)
        h = self.down(h)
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
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        mod = self.ada(cond) if cond.ndim == 3 else self.ada(cond).unsqueeze(1)
        if self.use_cross_attn:
            s_msa, sc_msa, g_msa, s_xa, sc_xa, g_xa, s_mlp, sc_mlp, g_mlp = mod.chunk(9, dim=-1)
        else:
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + sc_msa) + s_msa
        q, k, v = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=self_attn_mask, dropout_p=0.0, is_causal=False)
        x = x + g_msa * self.drop_attn(self.proj(attn.transpose(1, 2).reshape(B, L, D)))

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

        h2 = self.norm2(x) * (1.0 + sc_mlp) + s_mlp
        x = x + g_mlp * self.ffn(h2)
        return x


class MusicDiTV2(nn.Module):
    def __init__(self, cfg: DiTV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.head_dim = D // cfg.n_heads

        self.in_proj = nn.Linear(cfg.patch_dim, D)

        # Global AdaLN conditioning: timestep + split musical anchors (CFG-guided) + mastering scalars (fixed in CFG)
        self.t_embed = TimestepEmbedder(D)
        self.music_mlp = nn.Sequential(
            nn.Linear(cfg.music_dim * 2, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.null_music_emb = nn.Parameter(torch.zeros(1, D))

        self.master_mlp = nn.Sequential(
            nn.Linear(cfg.master_dim * 2, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.null_master_emb = nn.Parameter(torch.zeros(1, D))

        if cfg.use_vocal_dsp:
            self.vocal_dsp_mlp = nn.Sequential(
                nn.Linear(cfg.vocal_dsp_dim + 1, D),
                nn.SiLU(),
                nn.Linear(D, D),
            )
            self.null_vocal_dsp_emb = nn.Parameter(torch.zeros(1, D))

        # Cross-attention conditioning: T5 (max_len=128) + optional 2 PCA style tokens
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

        # Frame-aligned conditioning @ 12.5 Hz
        if cfg.use_pos_cue:
            self.pos_cue_proj = nn.Sequential(
                nn.Linear(POS_CUE_DIM, D // 4),
                nn.SiLU(),
                nn.Linear(D // 4, D),
            )
            self.null_pos_cue = nn.Parameter(torch.zeros(1, 1, D))
        if cfg.use_beat_phase:
            self.beat_phase_proj = nn.Sequential(
                nn.Linear(BEAT_PHASE_DIM, D // 4),
                nn.SiLU(),
                nn.Linear(D // 4, D),
            )
            self.null_beat_phase = nn.Parameter(torch.zeros(1, 1, D))
        if cfg.use_sections:
            self.section_emb = nn.Embedding(cfg.section_vocab_size, D)
            nn.init.normal_(self.section_emb.weight, std=0.02)
        if cfg.use_lyrics:
            self.lyric_enc = LyricFrameEncoder(cfg.lyric_vocab_size, D, subsample=cfg.lyric_subsample)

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

        self.final_norm = RMSNorm(D)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(D, D * 2))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(D, cfg.patch_dim)
        if cfg.use_lmmse_skip:
            # Zero-init residual velocity head so step 0 begins at exact Bayes LMMSE floor!
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,                      # (B, L, 128)
        t: torch.Tensor,                        # (B,) in [0, 1] (0=clean, 1=noise)
        t5_hidden: torch.Tensor,                # (B, L_t5, 768)
        t5_mask: torch.Tensor,                  # (B, L_t5) bool
        music_feats: torch.Tensor,              # (B, 7)
        music_valid: torch.Tensor,              # (B, 7) bool
        music_keep: torch.Tensor,               # (B,) bool
        master_feats: torch.Tensor,             # (B, 7)
        master_valid: torch.Tensor,             # (B, 7) bool
        master_keep: torch.Tensor,              # (B,) bool
        main_style: torch.Tensor | None = None,     # (B, 64)
        main_style_keep: torch.Tensor | None = None,# (B,) bool
        vocal_style: torch.Tensor | None = None,    # (B, 32)
        vocal_style_keep: torch.Tensor | None = None,# (B,) bool
        vocal_dsp_feats: torch.Tensor | None = None,# (B, 11) continuous vocal pitch/gender/color/texture/resonance
        vocal_dsp_valid: torch.Tensor | None = None,# (B,) bool
        vocal_dsp_keep: torch.Tensor | None = None, # (B,) bool
        pos_cue: torch.Tensor | None = None,        # (B, L, 3)
        pos_keep: torch.Tensor | None = None,       # (B,) bool
        beat_phase: torch.Tensor | None = None,     # (B, L, 5)
        beat_keep: torch.Tensor | None = None,      # (B,) bool
        sec_ids: torch.Tensor | None = None,        # (B, L_cond) long
        lyr_ids: torch.Tensor | None = None,        # (B, L_cond*4) long
        return_hidden_layer: int | None = None,     # optional 1-indexed block hidden state for REPA / Dispersive Loss
        self_attn_mask: torch.Tensor | None = None, # optional (1|B, 1, L_seq, L_seq) bool mask for causal block mode
        rope_pos: torch.Tensor | None = None,       # optional (L_seq,) explicit RoPE positions for Two-Stream teacher mode
        frame_repeat: int = 1,                      # 2 for Two-Stream teacher mode ([hist, noisy] sharing frame cond!)
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, L_seq, _ = x_t.shape
        L_cond = L_seq // frame_repeat
        x = self.in_proj(x_t)

        # Frame-aligned conditioning (computed ONCE on L_cond, duplicated across streams when frame_repeat==2)
        frame_emb: torch.Tensor | None = None
        if self.cfg.use_pos_cue and pos_cue is not None:
            pe = self.pos_cue_proj(pos_cue.to(x.dtype))
            if pos_keep is not None:
                pk = pos_keep.view(B, 1, 1).to(x.dtype)
                pe = pe * pk + self.null_pos_cue.to(x.dtype).expand(B, L_cond, -1) * (1.0 - pk)
            frame_emb = pe if frame_emb is None else (frame_emb + pe)

        if self.cfg.use_beat_phase and beat_phase is not None:
            be = self.beat_phase_proj(beat_phase.to(x.dtype))
            if beat_keep is not None:
                bk = beat_keep.view(B, 1, 1).to(x.dtype)
                be = be * bk + self.null_beat_phase.to(x.dtype).expand(B, L_cond, -1) * (1.0 - bk)
            frame_emb = be if frame_emb is None else (frame_emb + be)

        if self.cfg.use_sections and sec_ids is not None:
            se = self.section_emb(sec_ids)
            frame_emb = se if frame_emb is None else (frame_emb + se)
        if self.cfg.use_lyrics and lyr_ids is not None:
            le = self.lyric_enc(lyr_ids)
            frame_emb = le if frame_emb is None else (frame_emb + le)

        if frame_emb is not None:
            if frame_repeat > 1:
                frame_emb = frame_emb.repeat(1, frame_repeat, 1)
            x = x + frame_emb

        # Global AdaLN: timestep (scalar per sample OR per-token for causal block!) + split musical anchors + mastering scalars
        mu_in = torch.cat([music_feats, music_valid.to(music_feats.dtype)], dim=-1)
        mu_emb = self.music_mlp(mu_in.to(x.dtype))
        mk = music_keep.view(B, 1).to(x.dtype)
        mu_emb = mu_emb * mk + self.null_music_emb.to(x.dtype).expand(B, -1) * (1.0 - mk)

        ma_in = torch.cat([master_feats, master_valid.to(master_feats.dtype)], dim=-1)
        ma_emb = self.master_mlp(ma_in.to(x.dtype))
        ak = master_keep.view(B, 1).to(x.dtype)
        ma_emb = ma_emb * ak + self.null_master_emb.to(x.dtype).expand(B, -1) * (1.0 - ak)

        g_emb = mu_emb + ma_emb
        if self.cfg.use_vocal_dsp:
            if vocal_dsp_feats is not None and vocal_dsp_valid is not None and vocal_dsp_keep is not None:
                vd_in = torch.cat([vocal_dsp_feats, vocal_dsp_valid.view(B, 1).to(vocal_dsp_feats.dtype)], dim=-1)
                vd_emb = self.vocal_dsp_mlp(vd_in.to(x.dtype))
                vdk = (vocal_dsp_keep & vocal_dsp_valid).view(B, 1).to(x.dtype)
                vd_emb = vd_emb * vdk + self.null_vocal_dsp_emb.to(x.dtype).expand(B, -1) * (1.0 - vdk)
            else:
                vd_emb = self.null_vocal_dsp_emb.to(x.dtype).expand(B, -1)
            g_emb = g_emb + vd_emb
        if t.ndim == 2:
            t_e = self.t_embed(t.reshape(-1)).reshape(B, L_seq, -1).to(x.dtype)
            cond = t_e + g_emb.unsqueeze(1)
        else:
            cond = self.t_embed(t).to(x.dtype) + g_emb

        # Cross-attention context
        ctx = self.t5_proj(t5_hidden.to(x.dtype))
        ctx_mask = t5_mask.bool()
        if self.cfg.use_style_emb:
            if main_style is not None and main_style_keep is not None:
                ms = self.main_style_proj(main_style.to(x.dtype)).unsqueeze(1)
                sk = main_style_keep.view(B, 1, 1).to(x.dtype)
                ms = ms * sk + self.null_main_style.to(x.dtype).expand(B, -1, -1) * (1.0 - sk)
            else:
                ms = self.null_main_style.to(x.dtype).expand(B, -1, -1)

            if vocal_style is not None and vocal_style_keep is not None:
                vs = self.vocal_style_proj(vocal_style.to(x.dtype)).unsqueeze(1)
                vk = vocal_style_keep.view(B, 1, 1).to(x.dtype)
                vs = vs * vk + self.null_vocal_style.to(x.dtype).expand(B, -1, -1) * (1.0 - vk)
            else:
                vs = self.null_vocal_style.to(x.dtype).expand(B, -1, -1)

            ctx = torch.cat([ms, vs, ctx], dim=1)
            ctx_mask = torch.cat([torch.ones((B, 2), dtype=torch.bool, device=x.device), ctx_mask], dim=1)

        ctx_attn_mask = ctx_mask[:, None, None, :]
        if rope_pos is not None:
            rope_cos, rope_sin = build_1d_rope_from_pos(rope_pos, self.head_dim, base=self.cfg.rope_base)
        else:
            rope_cos, rope_sin = build_1d_rope(L_seq, self.head_dim, x.device, base=self.cfg.rope_base)

        h_mid: torch.Tensor | None = None
        for bi, blk in enumerate(self.blocks):
            x = blk(
                x, cond, rope_cos, rope_sin,
                ctx=ctx, ctx_attn_mask=ctx_attn_mask, self_attn_mask=self_attn_mask,
            )
            if return_hidden_layer is not None and (bi + 1) == return_hidden_layer:
                h_mid = x

        fmod = self.final_ada(cond) if cond.ndim == 3 else self.final_ada(cond).unsqueeze(1)
        shift_f, scale_f = fmod.chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale_f) + shift_f

        # In Two-Stream Teacher mode (frame_repeat == 2), slice strictly the noisy target stream [:, L_cond:]
        if frame_repeat == 2:
            x = x[:, L_cond:]
            x_t_out = x_t[:, L_cond:]
            t_out = t[:, L_cond:] if t.ndim == 2 else t
            if h_mid is not None:
                h_mid = h_mid[:, L_cond:]
        else:
            x_t_out = x_t
            t_out = t

        delta = self.out_proj(x)
        v_out = (lmmse_velocity_skip(x_t_out, t_out).to(delta.dtype) + delta) if self.cfg.use_lmmse_skip else delta
        if return_hidden_layer is not None:
            assert h_mid is not None, f"Invalid return_hidden_layer={return_hidden_layer} (n_layers={len(self.blocks)})"
            return v_out, h_mid
        return v_out


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """Apply weight decay strictly to 2D+ linear/conv projection weights (not norms, biases, embeddings, nulls)."""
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


def make_time_schedule(n_steps: int, t_shift: float = 2.5, device: torch.device | None = None) -> torch.Tensor:
    """Descending schedule from t=1.0 (pure noise) -> t=0.0 (clean data) with SD3/Flux shift."""
    lin = torch.linspace(1.0, 0.0, n_steps + 1, device=device, dtype=torch.float32)
    if abs(t_shift - 1.0) < 1e-4:
        return lin
    return (t_shift * lin) / (1.0 + (t_shift - 1.0) * lin)


@torch.inference_mode()
def sample_rectified_flow(
    model: MusicDiTV2,
    shape: tuple[int, int, int],
    cond_kwargs: dict[str, Any],
    null_kwargs: dict[str, Any],
    *,
    band_kwargs: dict[str, Any] | None = None,
    n_steps: int = 50,
    cfg_scale: float = 3.2,
    cfg_detail: float = 1.6,
    cfg_rescale: float = 0.35,
    cfg_t_lo: float = 0.0,
    cfg_t_hi: float = 1.0,
    t_shift: float = 2.5,
    churn_sigma: float = 0.6,
    churn_t_min: float = 0.40,
    churn_t_max: float = 0.92,
    solver: str = "heun",
    seed: int = 1234,
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Decoupled CFG + early/mid SDE churn -> Heun ODE sampler with x0-hat CFG-rescaling.

    When `band_kwargs` is provided, guides full-band semantics (`tags + style + music + pos`)
    at `cfg_scale` (default 3.2) and fine time-locked details (`lyrics + beat + sec`) at
    `cfg_detail` (default 1.6) so vocals & drums integrate naturally into the stereo band.
    Mild Markov noise churn (`churn_sigma`) on `t in [0.40, 0.92]` breaks sparse-mean
    symmetry before switching to deterministic Heun ODE below `t=0.40` for crisp transients.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    ts = make_time_schedule(n_steps, t_shift=t_shift, device=device)
    B = shape[0]
    amp_enabled = use_bf16 and device.type == "cuda"
    use_split_cfg = (band_kwargs is not None) and (abs(cfg_scale - cfg_detail) >= 1e-4)

    def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
        in_cfg_interval = (cfg_t_lo <= t_val <= cfg_t_hi)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            v_c = model(x_cur, t_vec, **cond_kwargs).float()
            if (not in_cfg_interval) or (abs(cfg_scale - 1.0) < 1e-4 and (not use_split_cfg)):
                return v_c
            v_u = model(x_cur, t_vec, **null_kwargs).float()
            if use_split_cfg:
                v_b = model(x_cur, t_vec, **band_kwargs).float()
                v_cfg = v_u + cfg_scale * (v_b - v_u) + cfg_detail * (v_c - v_b)
            else:
                v_cfg = v_u + cfg_scale * (v_c - v_u)
        if cfg_rescale > 0.0 and t_val > 1e-3:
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
        if churn_sigma > 0.0 and churn_t_min <= t0 <= churn_t_max:
            t_hat = min(0.98, t0 + churn_sigma * abs(t1 - t0))
            alpha = (1.0 - t_hat) / max(1.0 - t0, 1e-4)
            noise_std = math.sqrt(max(t_hat * t_hat - (alpha * t0) ** 2, 0.0))
            x = alpha * x + noise_std * torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
            t_eff = t_hat
        else:
            t_eff = t0

        dt = t1 - t_eff
        v1 = eval_v(x, t_eff)
        x_euler = x + dt * v1
        if solver == "heun" and t1 > 1e-5:
            v2 = eval_v(x_euler, t1)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x_euler
    return x
