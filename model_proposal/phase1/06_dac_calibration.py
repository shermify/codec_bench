"""Phase 1 — Move A: Decode DAC-44k at 1, 2, 3, and 9 RVQ codebooks on the 6 held-out listening clips.

Calibrates what a true end-to-end perceptually-trained coarse RVQ bottleneck sounds like
compared to post-hoc latent-MSE truncation on ACE-Step and CoDiCodec.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from codec_bench.audio import resample_array, save_audio
from codec_bench.codecs.dac import DACAdapter
from codec_bench.types import AudioSignal

sys.path.insert(0, str(Path("/home/daniel/Projects/codec_bench/model_proposal/phase1")))
from importlib import import_module

_m4 = import_module("04_eval_and_decode")
phrasing_and_acoustic_metrics = _m4.phrasing_and_acoustic_metrics

SR = 48000
DAC_SR = 44100
RUN_DIR = Path("/home/daniel/Projects/codec_bench/runs/phase1_bottleneck")
CACHE_DIR = RUN_DIR / "cache"
AUDIO_DIR = RUN_DIR / "audio"


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_clips = torch.load(CACHE_DIR / "eval_clips.pt", map_location="cpu", weights_only=False)

    print("Loading DAC-44k...")
    dac = DACAdapter(n_quantizers=9, device=device)
    dac.load()

    cb_counts = [1, 2, 3, 9]
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}

    for clip_name, item in eval_clips.items():
        print(f"\n=== DAC RVQ calibration: {clip_name} ===")
        clip_dir = AUDIO_DIR / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)
        wav_48 = item["wav_core"]  # [2, 983040]
        # Give DAC 1 dB headroom on slammed masters (prevents tanh saturation noted in FINDINGS.md) and restore gain
        peak = float(np.max(np.abs(wav_48)))
        gain = 0.85 / peak if peak > 0.85 else 1.0
        wav_44 = resample_array(wav_48 * gain, SR, DAC_SR)
        x = torch.from_numpy(wav_44).unsqueeze(1).to(device=device, dtype=torch.float32)  # [2, 1, T]

        # Encode once with all 9 codebooks, then decode truncated prefixes [1, 2, 3, 9]
        enc_out = dac._model.encode(x, n_quantizers=9, return_dict=True)
        codes_full = enc_out.audio_codes  # [2, 9, T_lat]

        clip_m = {}
        for k_cb in cb_counts:
            kbps = round((10.0 * k_cb * (DAC_SR / 512.0) * 2.0) / 1000.0, 2)
            vname = f"dac_{k_cb}cb_{kbps:.2f}kbps"
            dec_out = dac._model.decode(audio_codes=codes_full[:, :k_cb, :], return_dict=True)
            wav_dec_44 = dec_out.audio_values
            if wav_dec_44.dim() == 3:
                wav_dec_44 = wav_dec_44.squeeze(1)
            wav_dec_44_np = wav_dec_44.detach().cpu().float().numpy() / gain
            wav_dec_48 = resample_array(wav_dec_44_np, DAC_SR, SR)[:, : wav_48.shape[-1]]

            save_audio(AudioSignal(waveform=wav_dec_48, sample_rate=SR, name=vname), clip_dir / f"{vname}.wav")
            m = phrasing_and_acoustic_metrics(wav_48, wav_dec_48, SR)
            clip_m[vname] = m
            print(
                f"  {vname:22s} | MR-STFT={m['mr_stft']:.3f} MelL1={m['mel_l1_db']:.2f} | "
                f"Phr={m['phrasing_score']:.3f} [Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} "
                f"RMS={m['rms_env_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}] | HF={m['hf_texture_corr']:.3f}"
            )
        all_metrics[clip_name] = clip_m

    vocal_clips = ["amy_winehouse_rehab", "alicia_keys_fallin", "childish_gambino_redbone"]
    vnames = list(next(iter(all_metrics.values())).keys())
    mkeys = list(next(iter(next(iter(all_metrics.values())).values())).keys())
    agg_all = {v: {mk: float(np.mean([all_metrics[c][v][mk] for c in all_metrics])) for mk in mkeys} for v in vnames}
    agg_voc = {v: {mk: float(np.mean([all_metrics[c][v][mk] for c in vocal_clips])) for mk in mkeys} for v in vnames}

    print("\n================ DAC RVQ AGGREGATE (ALL 6 / 3 VOCALS) ================")
    for v in vnames:
        m, mv = agg_all[v], agg_voc[v]
        print(
            f"{v:22s} | MR={m['mr_stft']:.3f} Mel={m['mel_l1_db']:.2f} | "
            f"Phr={m['phrasing_score']:.3f} (Voc={mv['phrasing_score']:.3f}) "
            f"[Chr={m['chroma_cos']:.3f} Ons={m['onset_corr']:.3f} Mid={m['mid_prosody_corr']:.3f}] | "
            f"HF={m['hf_texture_corr']:.3f}"
        )

    out = {"aggregate_all_6": agg_all, "aggregate_vocal_3": agg_voc, "per_clip": all_metrics, "elapsed_sec": round(time.time() - t0, 1)}
    (RUN_DIR / "dac_calibration_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
