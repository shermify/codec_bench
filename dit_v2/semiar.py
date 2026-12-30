"""Two-Stream Teacher-Forced Causal Macro-Block Flow-DiT helpers (`dit_v2/semiar.py`).

Brings our winning Metal-Pilot Semi-AR Macro-Block recipe (`tok_per_blk=64` [5.12 s] /
`tok_per_blk=32` [2.56 s] + `collar=4` [320 ms] overlap-blend + anti-drift history noise
jitter) directly onto the full V2 `MusicDiTV2` backbone with 100% weight-shape compatibility:
  - Parallel single-pass Two-Stream Teacher Forcing (`[x_hist, x_noisy]` sharing RoPE & frame cond)
  - Zero `torch.compile` graph breaks (no `.item()` / `.any()` host syncs in mask builder)
  - Block-AR collar-blended inference with decoupled C-sampler CFG, x0-hat CFG-rescaling,
    Markov SDE churn -> deterministic Heun ODE, and automatic sliding-window long generation!
"""

from __future__ import annotations

import math
from typing import Any

import torch

from dit_v2.model import LYRIC_SUBSAMPLE, MusicDiTV2, make_time_schedule


def make_teacher_blk_mask(
    w_blk: int,
    tok_per_blk: int,
    device: torch.device,
    drop_hist: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build Two-Stream block-causal bool mask of shape (1|B, 1, 2*L, 2*L) with zero host syncs.

    Stream 0 (clean history blocks 0..W-1): attends to clean blocks k <= q (NEVER sees noisy!).
    Stream 1 (noisy target blocks 0..W-1) : attends to clean blocks k < q + noisy block k == q.
    When `drop_hist[b]` is True, noisy blocks for item `b` attend ONLY to themselves (k == q).
    """
    c = torch.arange(w_blk, device=device)
    q_c = c.unsqueeze(1)
    k_c = c.unsqueeze(0)
    cc = k_c <= q_c
    nc = k_c < q_c
    nn_m = k_c == q_c
    zeros = torch.zeros((w_blk, w_blk), device=device, dtype=torch.bool)

    top = torch.cat([cc, zeros], dim=1)
    bot = torch.cat([nc, nn_m], dim=1)
    blk_base = torch.cat([top, bot], dim=0)
    tok_base = blk_base.repeat_interleave(tok_per_blk, dim=0).repeat_interleave(tok_per_blk, dim=1)

    if drop_hist is None:
        return tok_base.unsqueeze(0).unsqueeze(0)

    bot_drop = torch.cat([zeros, nn_m], dim=1)
    blk_drop = torch.cat([top, bot_drop], dim=0)
    tok_drop = blk_drop.repeat_interleave(tok_per_blk, dim=0).repeat_interleave(tok_per_blk, dim=1)
    return torch.where(
        drop_hist.view(-1, 1, 1),
        tok_drop.unsqueeze(0),
        tok_base.unsqueeze(0),
    ).unsqueeze(1)


def make_infer_blk_mask(
    n_hist_tok: int,
    cur_blk_tok: int,
    tok_per_blk: int,
    device: torch.device,
) -> torch.Tensor:
    """Build inference block-causal mask of shape (1, 1, L_tot, L_tot) matching training `cc` + `[nc, nn]`."""
    if n_hist_tok == 0:
        return torch.ones((1, 1, cur_blk_tok, cur_blk_tok), device=device, dtype=torch.bool)
    hist_blk_ids = torch.arange(n_hist_tok, device=device) // tok_per_blk
    cur_blk_id = int(hist_blk_ids[-1].item()) + 1
    cur_ids = torch.full((cur_blk_tok,), cur_blk_id, device=device, dtype=torch.long)
    blk_ids = torch.cat([hist_blk_ids, cur_ids], dim=0)
    # Token q attends to token k iff blk_id[k] <= blk_id[q]
    m = blk_ids.unsqueeze(0) <= blk_ids.unsqueeze(1)
    return m.unsqueeze(0).unsqueeze(0)


def prepare_semiar_teacher_batch(
    x0: torch.Tensor,                      # (B, L, 128)
    tok_per_blk: int,
    sample_t_fn,
    *,
    hist_noise_max: float = 0.08,
    hist_noise_prob: float = 0.50,
    drop_hist_prob: float = 0.08,
    t_fixed: float | None = None,
    eps_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Construct Two-Stream Teacher-Forced inputs (`x_both`, `t_both`, `mask`, `rope_pos`, `v_tgt`)."""
    B, L, D = x0.shape
    if L % tok_per_blk != 0:
        raise ValueError(f"win_tokens={L} must be divisible by tok_per_blk={tok_per_blk}")
    w_blk = L // tok_per_blk
    device = x0.device

    # Target noisy stream: independent timestep per block (or fixed t_fixed for stratified val eval!)
    if t_fixed is not None:
        t_noisy_blk = torch.full((B, w_blk), float(t_fixed), device=device, dtype=torch.float32)
    else:
        t_noisy_blk = sample_t_fn(B * w_blk, device).view(B, w_blk)
    t_noisy_tok = t_noisy_blk.repeat_interleave(tok_per_blk, dim=1)  # (B, L)

    eps_noisy = eps_override if eps_override is not None else torch.randn_like(x0)
    tn_col = t_noisy_tok.unsqueeze(-1)
    x_noisy = (1.0 - tn_col) * x0 + tn_col * eps_noisy
    v_tgt = eps_noisy - x0

    # Clean history stream with optional mild anti-drift noise jitter (t_hist in [0, hist_noise_max])
    if hist_noise_max > 0.0 and hist_noise_prob > 0.0 and t_fixed is None:
        use_j = torch.rand((B, w_blk), device=device) < hist_noise_prob
        t_hist_blk = torch.where(use_j, torch.rand((B, w_blk), device=device) * hist_noise_max, torch.zeros((B, w_blk), device=device))
        t_hist_tok = t_hist_blk.repeat_interleave(tok_per_blk, dim=1)
        th_col = t_hist_tok.unsqueeze(-1)
        eps_hist = torch.randn_like(x0)
        x_hist = (1.0 - th_col) * x0 + th_col * eps_hist
    else:
        t_hist_tok = torch.zeros((B, L), device=device, dtype=torch.float32)
        x_hist = x0

    drop_hist = (torch.rand((B,), device=device) < drop_hist_prob) if (drop_hist_prob > 0.0 and t_fixed is None) else None
    mask = make_teacher_blk_mask(w_blk, tok_per_blk, device, drop_hist=drop_hist)
    pos = torch.arange(L, device=device, dtype=torch.float32)
    rope_pos = torch.cat([pos, pos], dim=0)

    return {
        "x_both": torch.cat([x_hist, x_noisy], dim=1),
        "t_both": torch.cat([t_hist_tok, t_noisy_tok], dim=1),
        "t_noisy_tok": t_noisy_tok,
        "x_noisy": x_noisy,
        "v_tgt": v_tgt,
        "self_attn_mask": mask,
        "rope_pos": rope_pos,
    }


def _slice_cond_window(
    cond: dict[str, Any],
    lo: int,
    hi: int,
    lyric_subsample: int = LYRIC_SUBSAMPLE,
) -> dict[str, Any]:
    """Slice frame-aligned conditioning tensors to token range [lo, hi) while keeping global tensors intact."""
    out = dict(cond)
    if cond.get("pos_cue") is not None:
        out["pos_cue"] = cond["pos_cue"][:, lo:hi]
    if cond.get("beat_phase") is not None:
        out["beat_phase"] = cond["beat_phase"][:, lo:hi]
    if cond.get("sec_ids") is not None:
        out["sec_ids"] = cond["sec_ids"][:, lo:hi]
    if cond.get("lyr_ids") is not None:
        out["lyr_ids"] = cond["lyr_ids"][:, lo * lyric_subsample : hi * lyric_subsample]
    return out


@torch.inference_mode()
def sample_semiar_flow(
    model: MusicDiTV2,
    shape: tuple[int, int, int],
    cond_kwargs: dict[str, Any],
    null_kwargs: dict[str, Any],
    *,
    band_kwargs: dict[str, Any] | None = None,
    tok_per_blk: int = 64,
    collar: int = 4,
    max_ctx_tokens: int | None = None,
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
    """Semi-AR Block-Causal Sampler with optional collar overlap-blend & sliding-window long generation.

    Generates block 0 [0..S) from noise, then chains subsequent S-token blocks with `collar`
    overlap (`step = S - collar`, linear crossfade over `[blk_start .. blk_start + collar)`).
    All CFG branches (`cond`, `band`, `null`) share the exact same clean past audio `x_hist`,
    so CFG strictly guides semantics/music/lyrics without amplifying history echo/feedback.
    """
    B, L_tot, D = shape
    S = int(tok_per_blk)
    C = int(collar)
    assert 0 <= C < S, f"Require 0 <= collar ({C}) < tok_per_blk ({S})"
    assert L_tot >= S, f"Target length L={L_tot} must be >= tok_per_blk={S}"

    max_ctx = int(max_ctx_tokens or L_tot)
    lyric_sub = int(model.cfg.lyric_subsample)
    gen = torch.Generator(device=device).manual_seed(seed)
    ts = make_time_schedule(n_steps, t_shift=t_shift, device=device)
    amp_enabled = use_bf16 and device.type == "cuda"
    use_split_cfg = (band_kwargs is not None) and (abs(cfg_scale - cfg_detail) >= 1e-4)

    x_gen = torch.zeros((B, L_tot, D), device=device, dtype=torch.float32)

    # Plan exact block start positions so every block has exact size S and covers [0..L_tot) cleanly
    blk_starts: list[int] = [0]
    filled = S
    while filled < L_tot:
        nxt = filled - C
        if nxt + S >= L_tot:
            blk_starts.append(L_tot - S)
            break
        blk_starts.append(nxt)
        filled = nxt + S

    # Smooth linear crossfade weights across the C-token collar (strictly in (0, 1))
    fade_w = torch.linspace(0.0, 1.0, C + 2, device=device, dtype=torch.float32)[1:-1].view(1, C, 1) if C > 0 else None

    for b_idx, blk_start in enumerate(blk_starts):
        blk_end = blk_start + S
        win_lo = max(0, blk_end - max_ctx)
        n_hist = blk_start - win_lo

        x_hist = x_gen[:, win_lo:blk_start] if n_hist > 0 else None
        t_hist = torch.zeros((B, n_hist), device=device, dtype=torch.float32) if n_hist > 0 else None
        mask = make_infer_blk_mask(n_hist, S, S, device)

        c_win = _slice_cond_window(cond_kwargs, win_lo, blk_end, lyric_sub)
        n_win = _slice_cond_window(null_kwargs, win_lo, blk_end, lyric_sub)
        b_win = _slice_cond_window(band_kwargs, win_lo, blk_end, lyric_sub) if use_split_cfg else None

        x_cur = torch.randn((B, S, D), generator=gen, device=device, dtype=torch.float32)

        def eval_v_blk(x_blk: torch.Tensor, t_val: float) -> torch.Tensor:
            t_cur = torch.full((B, S), t_val, device=device, dtype=torch.float32)
            if x_hist is not None:
                x_in = torch.cat([x_hist, x_blk], dim=1)
                t_in = torch.cat([t_hist, t_cur], dim=1)
            else:
                x_in = x_blk
                t_in = t_cur
            in_cfg = (cfg_t_lo <= t_val <= cfg_t_hi)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                v_c = model(x_in, t_in, self_attn_mask=mask, **c_win)[:, n_hist:].float()
                if (not in_cfg) or (abs(cfg_scale - 1.0) < 1e-4 and (not use_split_cfg)):
                    return v_c
                v_u = model(x_in, t_in, self_attn_mask=mask, **n_win)[:, n_hist:].float()
                if use_split_cfg:
                    v_b = model(x_in, t_in, self_attn_mask=mask, **b_win)[:, n_hist:].float()
                    v_cfg = v_u + cfg_scale * (v_b - v_u) + cfg_detail * (v_c - v_b)
                else:
                    v_cfg = v_u + cfg_scale * (v_c - v_u)
            if cfg_rescale > 0.0 and t_val > 1e-3:
                x0_c = x_blk - t_val * v_c
                x0_cfg = x_blk - t_val * v_cfg
                std_c = x0_c.std(dim=(1, 2), keepdim=True)
                std_cfg = x0_cfg.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                x0_rescaled = x0_cfg * (std_c / std_cfg)
                x0_out = cfg_rescale * x0_rescaled + (1.0 - cfg_rescale) * x0_cfg
                v_cfg = (x_blk - x0_out) / t_val
            return v_cfg

        for i in range(n_steps):
            t0 = float(ts[i].item())
            t1 = float(ts[i + 1].item())
            if churn_sigma > 0.0 and churn_t_min <= t0 <= churn_t_max:
                t_hat = min(0.98, t0 + churn_sigma * abs(t1 - t0))
                alpha = (1.0 - t_hat) / max(1.0 - t0, 1e-4)
                noise_std = math.sqrt(max(t_hat * t_hat - (alpha * t0) ** 2, 0.0))
                x_cur = alpha * x_cur + noise_std * torch.randn(x_cur.shape, generator=gen, device=device, dtype=torch.float32)
                t_eff = t_hat
            else:
                t_eff = t0

            dt = t1 - t_eff
            v1 = eval_v_blk(x_cur, t_eff)
            x_euler = x_cur + dt * v1
            if solver == "heun" and t1 > 1e-5:
                v2 = eval_v_blk(x_euler, t1)
                x_cur = x_cur + 0.5 * dt * (v1 + v2)
            else:
                x_cur = x_euler

        # Commit generated block into x_gen with smooth collar crossfade over [blk_start .. blk_start + C)
        if b_idx == 0 or C == 0:
            x_gen[:, blk_start:blk_end] = x_cur
        else:
            x_gen[:, blk_start : blk_start + C] = (
                (1.0 - fade_w) * x_gen[:, blk_start : blk_start + C] + fade_w * x_cur[:, :C]
            )
            x_gen[:, blk_start + C : blk_end] = x_cur[:, C:]

    return x_gen
