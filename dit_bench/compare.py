#!/usr/bin/env python3
"""Compare all benchmark scorecards in `runs/bench/` against GT ceiling and an optional baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt_delta(val: float, base: float | None, fmt: str = "+.4f", invert: bool = False) -> str:
    if base is None:
        return ""
    d = val - base
    tag = ""
    if abs(d) > 1e-6:
        better = (d < 0) if invert else (d > 0)
        tag = "*" if better else ""
    return f" ({d:{fmt}}{tag})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Print leaderboard of all dit_bench scorecards.")
    ap.add_argument("--bench-root", type=Path, default=Path("/home/daniel/Projects/codec_bench/runs/bench"))
    ap.add_argument("--suite-path", type=Path, default=Path("/home/daniel/Projects/codec_bench/dit_bench/eval_suite.json"))
    ap.add_argument("--baseline", type=str, default=None, help="Run name to show deltas against")
    ap.add_argument("--sort-by", type=str, default="val_mse", choices=["val_mse", "vocal_timbre_div", "lufs_err_db", "name"])
    args = ap.parse_args()

    gt_voc = {}
    if args.suite_path.exists():
        suite = json.loads(args.suite_path.read_text(encoding="utf-8"))
        gt_voc = suite.get("gt_vocal_summary", {})

    rows = []
    for sc_path in sorted(args.bench_root.glob("*/scorecard.json")):
        d = json.loads(sc_path.read_text(encoding="utf-8"))
        name = sc_path.parent.name
        rows.append((name, d))

    if not rows:
        print(f"No scorecards found under {args.bench_root}")
        return

    base_s = None
    if args.baseline:
        for name, d in rows:
            if name == args.baseline:
                base_s = d["summary"]
                break

    if args.sort_by == "val_mse":
        rows.sort(key=lambda r: r[1]["summary"].get("val_mse", 99.0))
    elif args.sort_by == "vocal_timbre_div":
        rows.sort(key=lambda r: -r[1]["summary"].get("vocal_timbre_div", 0.0))
    elif args.sort_by == "lufs_err_db":
        rows.sort(key=lambda r: abs(r[1]["summary"].get("lufs_err_db", 99.0)))
    else:
        rows.sort(key=lambda r: r[0])

    if gt_voc:
        print(
            f"GT Latent Ceiling (ScragVAE): "
            f"VocTimbreDiv={gt_voc.get('vocal_timbre_div', 0):.4f} | "
            f"VocF0_std={gt_voc.get('vocal_f0_spread_st', 0):.2f} st | "
            f"VocKeyLock={gt_voc.get('vocal_key_lock_mean', 0):.3f} | "
            f"LUFS_err=0.0 dB | VocRMS_err=0.000\n"
        )

    hdr = (
        f"{'Experiment':22s} | {'Win':4s} | {'ValMSE':7s} {'t15':6s} {'t85':6s} {'Txt85':6s} {'Gap':7s} | "
        f"{'LUFS_e':6s} {'Key%':5s} {'|Tc|':4s} | "
        f"{'VocDiv':6s} {'F0std':5s} {'F0IQR':5s} {'Chrd%':5s} {'VLock':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, d in rows:
        s = d["summary"]
        win = f"{d.get('sampler', {}).get('win_tokens', 0):4d}"
        mark = " <-base" if name == args.baseline else ""
        txt85_v = s.get("txt_t85", float("nan"))
        txt85_s = f"{txt85_v:6.4f}" if txt85_v == txt85_v else "   -  "
        iqr_v = s.get("vocal_f0_iqr_mean", 0.0)
        iqr_s = f"{iqr_v:5.2f}" if iqr_v > 0 else "  -  "
        ch_v = s.get("vocal_chord_hit_pct", 0.0)
        ch_s = f"{ch_v:4.0f}%" if ch_v > 0 else "  -  "
        print(
            f"{name[:22]:22s} | {win} | "
            f"{s['val_mse']:7.4f} {s['val_t15']:6.4f} {s['val_t85']:6.4f} {txt85_s} {s['gap_mean']:+7.4f} | "
            f"{s['lufs_err_db']:+6.1f} {s['key_exact_pct']:4.0f}% {s['tuning_abs_cents']:4.1f} | "
            f"{s.get('vocal_timbre_div', 0):6.4f} {s.get('vocal_f0_spread_st', 0):5.2f} "
            f"{iqr_s} {ch_s} {s.get('vocal_key_lock_mean', 0):5.3f}{mark}"
        )

    if base_s is not None:
        print(f"\nDeltas vs baseline `{args.baseline}` (* = better):")
        for name, d in rows:
            if name == args.baseline:
                continue
            s = d["summary"]
            t85_str = (
                f"| Txt85{_fmt_delta(s['txt_t85'], base_s['txt_t85'], '+.4f', invert=True)} "
                if ("txt_t85" in s and "txt_t85" in base_s) else ""
            )
            print(
                f"  {name:22s} | ValMSE{_fmt_delta(s['val_mse'], base_s['val_mse'], '+.4f', invert=True)} "
                f"{t85_str}"
                f"| LUFS{_fmt_delta(abs(s['lufs_err_db']), abs(base_s['lufs_err_db']), '+.1f', invert=True)}dB "
                f"| VocDiv{_fmt_delta(s.get('vocal_timbre_div',0), base_s.get('vocal_timbre_div',0), '+.4f')} "
                f"| F0std{_fmt_delta(s.get('vocal_f0_spread_st',0), base_s.get('vocal_f0_spread_st',0), '+.2f')}st "
                f"| VLock{_fmt_delta(s.get('vocal_key_lock_mean',0), base_s.get('vocal_key_lock_mean',0), '+.3f')}"
            )


if __name__ == "__main__":
    main()
