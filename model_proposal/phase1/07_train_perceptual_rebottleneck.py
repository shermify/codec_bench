"""Phase 1 — Move B: Train Perceptual (M/S MR-STFT + Vocal-Weighted Mel) Re-Bottlenecks through frozen ACE-Step 1.5 VAE.

Trains two 25 Hz (40 ms) temporal Re-Bottlenecks with strictly causal encoders (zero future leakage)
and bidirectional local-context decoders, backpropagating real perceptual audio loss through frozen
AutoencoderOobleck.decode:
  1. ace_perc_nested: Causal Conv1d -> nested-dropout continuous h (k in {8, 12, 16, 24, 32, 64}) -> Bidir Conv1d
  2. ace_perc_fsq_0.93kbps_16d: Causal Conv1d -> FSQ [5]*16 (0.93 kbps) -> Bidir Conv1d

Then decodes all 6 held-out listening tracks and compares directly against blind latent-MSE,
CoDiCodec PCA k=256, and DAC RVQ 1-3 codebooks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codec_bench.audio import save_audio
from codec_bench.codecs.acestep_vae import ACEStepVAEAdapter
from codec_bench.types import AudioSignal

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase1")))
from importlib import import_module

_m3 = import_module("03_train_rebottlenecks")
FSQ = _m3.FSQ
_m4 = import_module("04_eval_and_decode")
phrasing_and_acoustic_metrics = _m4.phrasing_and_acoustic_metrics

SR = 48000
RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
CACHE_DIR = RUN_DIR / "cache"
MOD_DIR = RUN_DIR / "models"
AUDIO_DIR = RUN_DIR / "audio"


class CausalConvBlock1d(nn.Module):
    """Strictly causal 1D residual conv block (left-pad only -> zero future leakage)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.norm = nn.GroupNorm(16, channels)
        self.conv1 = nn.Conv1d(channels, channels * 2, kernel_size=kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.pad(h, (self.pad, 0))
        a, b = self.conv1(h).chunk(2, dim=1)
        h = F.silu(a) * b
        return x + self.conv2(h)


class BidirConvBlock1d(nn.Module):
    """Bidirectional local-context 1D residual conv block for non-causal decoding."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.GroupNorm(16, channels)
        self.conv1 = nn.Conv1d(channels, channels * 2, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.conv1(h).chunk(2, dim=1)
        h = F.silu(a) * b
        return x + self.conv2(h)


class PerceptualCausalReBottleneck(nn.Module):
    """Strictly causal encoder -> nested continuous or FSQ bottleneck -> bidirectional decoder on [B, 64, T]."""

    def __init__(
        self,
        dim: int = 64,
        hidden: int = 384,
        fsq_levels: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.fsq_levels = list(fsq_levels) if fsq_levels is not None else None
        out_dim = len(self.fsq_levels) if self.fsq_levels is not None else dim

        self.register_buffer("in_mean", torch.zeros(1, dim, 1))
        self.register_buffer("in_std", torch.ones(1, dim, 1))

        # Strictly causal encoder: receptive field = 1 + 2*(1+2+1+2) = 13 frames (~520 ms past, 0 ms future)
        self.enc_in = nn.Conv1d(dim, hidden, kernel_size=1)
        self.enc_blocks = nn.ModuleList([
            CausalConvBlock1d(hidden, kernel_size=3, dilation=1),
            CausalConvBlock1d(hidden, kernel_size=3, dilation=2),
            CausalConvBlock1d(hidden, kernel_size=3, dilation=1),
            CausalConvBlock1d(hidden, kernel_size=3, dilation=2),
        ])
        self.enc_out = nn.Sequential(nn.GroupNorm(16, hidden), nn.Conv1d(hidden, out_dim, kernel_size=1))

        self.fsq = FSQ(self.fsq_levels) if self.fsq_levels is not None else None

        # Bidirectional decoder: receptive field = ~1 s around frame t
        self.dec_in = nn.Conv1d(out_dim, hidden, kernel_size=1)
        self.dec_blocks = nn.ModuleList([
            BidirConvBlock1d(hidden, kernel_size=5, dilation=1),
            BidirConvBlock1d(hidden, kernel_size=5, dilation=2),
            BidirConvBlock1d(hidden, kernel_size=5, dilation=1),
            BidirConvBlock1d(hidden, kernel_size=5, dilation=2),
        ])
        self.dec_out = nn.Sequential(nn.GroupNorm(16, hidden), nn.Conv1d(hidden, dim, kernel_size=1))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.in_mean.copy_(torch.from_numpy(mean.astype(np.float32)).view(1, self.dim, 1))
        self.in_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)).view(1, self.dim, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 64, T] -> [B, out_dim, T]."""
        xn = (x - self.in_mean) / self.in_std
        h = self.enc_in(xn)
        for blk in self.enc_blocks:
            h = blk(h)
        return self.enc_out(h)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        y = self.dec_in(h)
        for blk in self.dec_blocks:
            y = blk(y)
        yn = self.dec_out(y)
        return yn * self.in_std + self.in_mean

    def forward_nested(self, x: torch.Tensor, k_per_sample: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)  # [B, 64, T]
        if k_per_sample is not None:
            ch = torch.arange(self.dim, device=x.device).view(1, self.dim, 1)
            mask = (ch < k_per_sample.view(-1, 1, 1)).to(h.dtype)
            h_masked = h * mask
        else:
            h_masked = h
        return self.decode(h_masked), h

    def forward_fsq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.fsq is not None
        h = self.encode(x)  # [B, C, T]
        codes, ints = self.fsq(h.transpose(1, 2))  # [B, T, C]
        codes_ct = codes.transpose(1, 2)
        return self.decode(codes_ct), codes_ct, ints


class PerceptualAudioLoss(nn.Module):
    """Multi-resolution Mid/Side STFT + vocal-band-weighted Mel log-magnitude loss (float32-safe)."""

    def __init__(self, sr: int = SR, device: str = "cuda") -> None:
        super().__init__()
        self.ffts = (256, 512, 1024, 2048)
        for n_fft in self.ffts:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft))

        # 128-bin Mel filterbank for n_fft=2048 with 1.5x weight on 200-4000 Hz vocal/melodic band
        mel_fb = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=128, fmin=20.0, fmax=20000.0).astype(np.float32)
        mel_freqs = librosa.mel_frequencies(n_mels=128, fmin=20.0, fmax=20000.0)
        weights = np.ones(128, dtype=np.float32)
        weights[(mel_freqs >= 200.0) & (mel_freqs <= 4000.0)] = 1.5
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb))  # [128, 1025]
        self.register_buffer("mel_w", torch.from_numpy(weights).view(1, 128, 1))
        self.to(device)

    def _stft_loss(self, ref_1d: torch.Tensor, est_1d: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for n_fft in self.ffts:
            hop = n_fft // 4
            win = getattr(self, f"win_{n_fft}")
            sr_c = torch.stft(ref_1d, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            se_c = torch.stft(est_1d, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            mr = torch.sqrt(sr_c.real.pow(2) + sr_c.imag.pow(2) + 1e-7)
            me = torch.sqrt(se_c.real.pow(2) + se_c.imag.pow(2) + 1e-7)

            sc = torch.linalg.norm(mr - me, dim=(-2, -1)) / (torch.linalg.norm(mr, dim=(-2, -1)) + 1e-5)
            log_l1 = F.l1_loss(torch.log(me + 1e-5), torch.log(mr + 1e-5))
            total = total + sc.mean() + log_l1

            if n_fft == 2048:
                # Perceptually weighted log-Mel L1
                mel_r = torch.matmul(self.mel_fb, mr.pow(2))
                mel_e = torch.matmul(self.mel_fb, me.pow(2))
                mel_l1 = (torch.abs(torch.log(mel_e + 1e-7) - torch.log(mel_r + 1e-7)) * self.mel_w).mean()
                total = total + 0.75 * mel_l1
        return total / len(self.ffts)

    def forward(self, wav_ref: torch.Tensor, wav_est: torch.Tensor) -> torch.Tensor:
        # wav_*: [B, 2, T_samples] -> compute in float32, trim edge padding (3840 samples = 2 latent frames)
        trim = 3840
        r = wav_ref[..., trim:-trim].float()
        e = wav_est[..., trim:-trim].float()
        mid_r = 0.5 * (r[:, 0] + r[:, 1])
        mid_e = 0.5 * (e[:, 0] + e[:, 1])
        side_r = 0.5 * (r[:, 0] - r[:, 1])
        side_e = 0.5 * (e[:, 0] - e[:, 1])
        return self._stft_loss(mid_r, mid_e) + 0.35 * self._stft_loss(side_r, side_e)


def sample_crops(arr_gpu: torch.Tensor, batch_size: int, crop_frames: int) -> torch.Tensor:
    """Sample [B, 64, crop_frames] random contiguous latent crops from [N_tracks, T_full, 64]."""
    n_tracks, t_full, _ = arr_gpu.shape
    tr_idx = torch.randint(0, n_tracks, (batch_size,), device=arr_gpu.device)
    t0 = torch.randint(0, t_full - crop_frames + 1, (batch_size,), device=arr_gpu.device)
    offsets = torch.arange(crop_frames, device=arr_gpu.device).unsqueeze(0) + t0.unsqueeze(1)  # [B, T]
    crops = arr_gpu[tr_idx.unsqueeze(1), offsets]  # [B, T, 64]
    return crops.transpose(1, 2).contiguous()  # [B, 64, T]


def train_perceptual_model(
    name: str,
    ace_tr_gpu: torch.Tensor,
    vae: ACEStepVAEAdapter,
    audio_loss_fn: PerceptualAudioLoss,
    fsq_levels: list[int] | None = None,
    warmup_steps: int = 300,
    perc_steps: int = 1400,
    batch_size: int = 12,
    crop_frames: int = 32,
    device: str = "cuda",
) -> PerceptualCausalReBottleneck:
    t0 = time.time()
    model = PerceptualCausalReBottleneck(dim=64, hidden=384, fsq_levels=fsq_levels).to(device)
    flat = ace_tr_gpu.reshape(-1, 64).cpu().numpy()
    model.set_stats(flat.mean(axis=0), flat.std(axis=0))

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    total_steps = warmup_steps + perc_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    # Nested k distribution (focused on sweet spot 8..24 plus 32 and 64 anchor)
    k_choices = torch.tensor([8, 8, 12, 12, 16, 16, 24, 32, 64], device=device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {name} ({n_params:.2f}M params): {warmup_steps} MSE warmup + {perc_steps} perceptual VAE steps ===")

    for step in range(1, total_steps + 1):
        model.train()
        z = sample_crops(ace_tr_gpu, batch_size if step > warmup_steps else 32, crop_frames)

        if fsq_levels is None:
            k_vec = k_choices[torch.randint(0, len(k_choices), (len(z),), device=device)]
            z_hat, h = model.forward_nested(z, k_vec)
            reg_stat = h.mean(dim=(0, 2)).pow(2).mean() + (h.std(dim=(0, 2), unbiased=False) - 1.0).pow(2).mean()
        else:
            z_hat, _, _ = model.forward_fsq(z)
            reg_stat = torch.tensor(0.0, device=device)

        lat_mse = F.mse_loss(z_hat, z)

        if step <= warmup_steps:
            loss = lat_mse + 2e-3 * reg_stat
            perc_val = 0.0
        else:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    wav_ref = vae._vae.decode(z, return_dict=True).sample
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wav_hat = vae._vae.decode(z_hat, return_dict=True).sample
            p_loss = audio_loss_fn(wav_ref, wav_hat)
            loss = p_loss + 0.15 * lat_mse + 2e-3 * reg_stat
            perc_val = float(p_loss.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (warmup_steps, warmup_steps + 200, warmup_steps + 600, warmup_steps + 1000, total_steps):
            print(
                f"  [{name}] step {step:4d}/{total_steps} ({time.time()-t0:5.1f}s) | "
                f"perc={perc_val:.3f} lat_mse={lat_mse.item():.4f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    return model


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    ace_tr = np.load(CACHE_DIR / "acestep_train.npy")  # [456, 768, 64]
    ace_va = np.load(CACHE_DIR / "acestep_val.npy")    # [52, 768, 64]
    ace_tr_gpu = torch.from_numpy(ace_tr).to(device=device, dtype=torch.float32)
    eval_clips = torch.load(CACHE_DIR / "eval_clips.pt", map_location="cpu", weights_only=False)

    print("Loading frozen ACE-Step 1.5 VAE...")
    vae = ACEStepVAEAdapter(device=device)
    vae.load()
    for p in vae._vae.parameters():
        p.requires_grad_(False)

    audio_loss_fn = PerceptualAudioLoss(sr=SR, device=device)

    # Train both perceptual models
    m_nested = train_perceptual_model(
        "ace_perc_nested",
        ace_tr_gpu,
        vae,
        audio_loss_fn,
        fsq_levels=None,
        warmup_steps=300,
        perc_steps=1500,
        batch_size=12,
        crop_frames=32,
        device=device,
    )
    torch.save(
        {"state_dict": m_nested.state_dict(), "config": {"dim": 64, "hidden": 384, "fsq_levels": None}},
        MOD_DIR / "ace_perc_nested.pt",
    )

    m_fsq = train_perceptual_model(
        "ace_perc_fsq_0.93kbps_16d",
        ace_tr_gpu,
        vae,
        audio_loss_fn,
        fsq_levels=[5] * 16,
        warmup_steps=300,
        perc_steps=1300,
        batch_size=12,
        crop_frames=32,
        device=device,
    )
    torch.save(
        {"state_dict": m_fsq.state_dict(), "config": {"dim": 64, "hidden": 384, "fsq_levels": [5] * 16}},
        MOD_DIR / "ace_perc_fsq_0.93kbps_16d.pt",
    )

    # Check FSQ entropy efficiency on val & decode held-out clips
    m_fsq.eval()
    m_nested.eval()
    with torch.inference_mode():
        ace_va_t = torch.from_numpy(ace_va).transpose(1, 2).to(device=device, dtype=torch.float32)  # [52, 64, 768]
        ints_list = []
        for i in range(0, len(ace_va_t), 8):
            _, _, ints = m_fsq.forward_fsq(ace_va_t[i : i + 8])
            ints_list.append(ints.reshape(-1, 16).cpu().numpy())
        ints_np = np.concatenate(ints_list, axis=0)
        emp_bits = 0.0
        for d in range(16):
            _, c = np.unique(ints_np[:, d], return_counts=True)
            p = c / c.sum()
            emp_bits += float(-np.sum(p * np.log2(p + 1e-15)))
        max_bits = 16.0 * math.log2(5.0)
        print(f"\n[ace_perc_fsq_0.93kbps_16d] Val empirical bitrate: {emp_bits*25/1000:.3f} / {max_bits*25/1000:.3f} kbps ({100*emp_bits/max_bits:.1f}% eff)")

        # Decode & evaluate all 6 held-out clips
        all_metrics: dict[str, dict[str, dict[str, float]]] = {}
        for clip_name, item in eval_clips.items():
            print(f"\n=== Decoding Perceptual Re-Bottlenecks: {clip_name} ===", flush=True)
            clip_dir = AUDIO_DIR / clip_name
            wav_orig = item["wav_core"]
            z = torch.from_numpy(item["acestep"].T).unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 64, 512]

            variants: list[tuple[str, torch.Tensor]] = []
            for k in (8, 12, 16, 24, 32, 64):
                z_hat, _ = m_nested.forward_nested(z, torch.tensor([k], device=device))
                variants.append((f"ace_perc_k{k:02d}", z_hat))
            z_fsq, _, _ = m_fsq.forward_fsq(z)
            variants.append(("ace_perc_fsq_0.93kbps_16d", z_fsq))

            clip_m = {}
            for vname, z_hat in variants:
                wav_est = vae._vae.decode(z_hat, return_dict=True).sample[0].detach().cpu().float().numpy()
                save_audio(AudioSignal(waveform=wav_est, sample_rate=SR, name=vname), clip_dir / f"{vname}.wav")
                m = phrasing_and_acoustic_metrics(wav_orig, wav_est, SR)
                clip_m[vname] = m
                print(
                    f"  {vname:27s} | MR-STFT={m['mr_stft']:.3f} MelL1={m['mel_l1_db']:.2f} | "
                    f"Phr={m['phrasing_score']:.3f} [Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} "
                    f"RMS={m['rms_env_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}] | HF={m['hf_texture_corr']:.3f}",
                    flush=True,
                )
            all_metrics[clip_name] = clip_m

    vocal_clips = ["amy_winehouse_rehab", "alicia_keys_fallin", "childish_gambino_redbone"]
    vnames = list(next(iter(all_metrics.values())).keys())
    mkeys = list(next(iter(next(iter(all_metrics.values())).values())).keys())
    agg_all = {v: {mk: float(np.mean([all_metrics[c][v][mk] for c in all_metrics])) for mk in mkeys} for v in vnames}
    agg_voc = {v: {mk: float(np.mean([all_metrics[c][v][mk] for c in vocal_clips])) for mk in mkeys} for v in vnames}

    print("\n================ PERCEPTUAL RE-BOTTLENECK AGGREGATE (ALL 6 / 3 VOCALS) ================")
    for v in vnames:
        m, mv = agg_all[v], agg_voc[v]
        print(
            f"{v:27s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} | "
            f"Phr={m['phrasing_score']:.3f} (Voc={mv['phrasing_score']:.3f}) "
            f"[Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}] | "
            f"HF={m['hf_texture_corr']:.3f}"
        )

    out = {
        "fsq_val_empirical_kbps": round(emp_bits * 25.0 / 1000.0, 3),
        "fsq_val_efficiency_pct": round(100.0 * emp_bits / max_bits, 1),
        "aggregate_all_6": agg_all,
        "aggregate_vocal_3": agg_voc,
        "per_clip": all_metrics,
    }
    (RUN_DIR / "perceptual_rebottleneck_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"Saved metrics to {RUN_DIR / 'perceptual_rebottleneck_metrics.json'}")


if __name__ == "__main__":
    main()
