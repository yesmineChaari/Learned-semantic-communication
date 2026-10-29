"""
Figure F11: the temporal video scheme against frame-by-frame coding, from CSVs only.

Two kinds of figure (--kind):
  rate    one panel per test SNR, a metric against symbols per frame / k (log2 axis). Lines: frame-by-frame
          B (the lower-rate runs plus the gop=1 point of --ref_run), one line over p per (temporal run, gop),
          and optionally a star for the gop=1 point of --extra_points runs (e.g. C at rate k).
  frames  one panel per clip, a metric against the frame index at one SNR, one line per --series
          "run:gop:p" (gop 1 = frame by frame). Keyframe positions of the first non-1 gop are drawn
          as faint vertical lines.

Colors are fixed per series (run, gop) in the order given. Relative paths are resolved under --out_root.

Examples:
  python plot_temporal.py --kind rate --temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv \
         --runs B_div2k_c8_rand --gops 4 12 60 --ref_run B_div2k_c8_rand \
         --fbf_runs B_div2k_c2_rand B_div2k_c4_rand --extra_points C_div2k_c8_rand \
         --metric psnr --out figures/F11_rate_psnr.png
  python plot_temporal.py --kind frames --frames_csv results/uvg_temporal_frames.csv --snr 5 \
         --series B_div2k_c8_rand:1:1 B_div2k_c8_rand:12:0.2 --out figures/F11_frames_psnr_5dB.png
"""
import argparse
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import LABELS
from semcom.paths import resolve

METRIC_LABELS = {**LABELS, "tpsnr": "tPSNR (dB, higher is steadier)"}
TICKS = [2.0 ** -e for e in range(6, -1, -1)]   # 1/64 .. 1


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["rate", "frames"], required=True)
    p.add_argument("--out_root", default=".", help="relative input and --out paths are under out_root")
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="psnr", choices=["psnr", "tpsnr", "lpips", "clip", "ms_ssim"])
    p.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 20], help="rate: one panel per SNR")
    p.add_argument("--temporal", help="rate: summary CSV of eval_temporal.py")
    p.add_argument("--fbf", help="rate: frame-by-frame CSV of the lower-rate runs")
    p.add_argument("--runs", nargs="+", default=[], help="rate: temporal runs, one line per (run, gop)")
    p.add_argument("--gops", type=int, nargs="+", default=[4, 12, 60], help="rate: gops drawn for each run")
    p.add_argument("--ref_run", help="rate: run whose gop=1 point ends the frame-by-frame curve (rate k)")
    p.add_argument("--fbf_runs", nargs="+", default=[], help="rate: lower-rate frame-by-frame runs")
    p.add_argument("--extra_points", nargs="+", default=[], help="rate: runs whose gop=1 point is a star")
    p.add_argument("--dataset", default="uvg")
    p.add_argument("--frame_hw", type=int, nargs=2, default=[288, 512], help="frame height and width")
    p.add_argument("--frames_csv", help="frames: per-frame CSV of eval_temporal.py")
    p.add_argument("--series", nargs="+", default=[], help='frames: curves as "run:gop:p" strings')
    p.add_argument("--snr", type=float, help="frames: test SNR")
    return p.parse_args()


def short(run: str) -> str:
    """Short label of a run: its system letter (B_div2k_c8_rand -> B)."""
    return run.split("_")[0]


def tick_label(x: float) -> str:
    return "1" if x == 1 else f"1/{round(1 / x)}"


def plot_rate(a: argparse.Namespace) -> plt.Figure:
    temporal = pd.read_csv(resolve(a.out_root, a.temporal))
    fbf = pd.read_csv(resolve(a.out_root, a.fbf))
    temporal = temporal[temporal["dataset"] == a.dataset]
    fbf = fbf[fbf["dataset"] == a.dataset]
    cols = 2 if len(a.snrs) > 1 else 1
    fig, axes = plt.subplots((len(a.snrs) + cols - 1) // cols, cols, figsize=(5.6 * cols, 4.0 * ((len(a.snrs) + cols - 1) // cols)),
                             squeeze=False)
    colors = {(r, g): f"C{i}" for i, (r, g) in enumerate((r, g) for r in a.runs for g in a.gops)}
    for ax, snr in zip(axes.ravel(), a.snrs):
        t, f = temporal[temporal["test_snr"] == snr], fbf[fbf["test_snr"] == snr]
        piv = t.pivot_table(index=["run", "gop", "p"], columns="metric", values="mean")
        k = piv.loc[(a.ref_run, 1, 1.0), "symbols"]
        # Frame-by-frame: lower-rate runs (rate from c) plus the gop=1 point of the reference run.
        d = f[(f["run"].isin(a.fbf_runs)) & (f["metric"] == a.metric)]
        xs = list(d["c"] * a.frame_hw[0] * a.frame_hw[1] / 32 / k) + [1.0]
        ys = list(d["mean"]) + [piv.loc[(a.ref_run, 1, 1.0), a.metric]]
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], "s-", color="k", ms=4, label=f"{short(a.ref_run)} frame by frame")
        for run in a.runs:
            for gop in a.gops:
                g = piv.xs((run, gop), level=("run", "gop")).sort_values("symbols")
                ax.plot(g["symbols"] / k, g[a.metric], "o-", ms=4, color=colors[(run, gop)],
                        label=f"{short(run)} temporal N={gop}")
        for i, run in enumerate(a.extra_points):
            ax.plot([1.0], [piv.loc[(run, 1, 1.0), a.metric]], "*", ms=11, color=f"C{len(colors) + i}",
                    label=f"{short(run)} frame by frame")
        ax.set_xscale("log", base=2)
        ax.set_xticks(TICKS)
        ax.set_xticklabels([tick_label(x) for x in TICKS], fontsize=8)
        ax.minorticks_off()
        ax.set_xlim(TICKS[0] * 0.85, 1.15)
        ax.set_title(f"Test SNR {snr:g} dB", fontsize=9)
        ax.set_xlabel("Symbols per frame / k", fontsize=8)
        ax.set_ylabel(METRIC_LABELS.get(a.metric, a.metric), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    for ax in axes.ravel()[len(a.snrs):]:
        ax.set_visible(False)
    return fig


def parse_series(s: str) -> Tuple[str, int, float]:
    """"run:gop:p" -> (run, gop, p)."""
    run, gop, p = s.rsplit(":", 2)
    return run, int(gop), float(p)


def plot_frames(a: argparse.Namespace) -> plt.Figure:
    df = pd.read_csv(resolve(a.out_root, a.frames_csv))
    df = df[(df["metric"] == a.metric) & (df["test_snr"] == a.snr)]
    series: List[Tuple[str, int, float]] = [parse_series(s) for s in a.series]
    clips = list(df["clip"].unique())
    fig, axes = plt.subplots(len(clips), 1, figsize=(7.5, 2.8 * len(clips)), sharex=True, squeeze=False)
    gop_lines = next((g for _, g, _ in series if g != 1), None)
    for ax, clip in zip(axes[:, 0], clips):
        for i, (run, gop, p) in enumerate(series):
            s = df[(df["clip"] == clip) & (df["run"] == run) & (df["gop"] == gop) & np.isclose(df["p"], p)]
            g = s.groupby("frame")["value"].mean()   # mean over noise repeats
            label = f"{short(run)} frame by frame" if gop == 1 else f"{short(run)} temporal N={gop}, p={p:g}"
            ax.plot(g.index, g.values, "o-", ms=2.5, color=f"C{i}", label=label)
        if gop_lines:
            for x in range(1, int(df["frame"].max()) + 1, gop_lines):
                ax.axvline(x, color="gray", alpha=0.2, lw=0.8)
        ax.set_title(clip, fontsize=9)
        ax.set_ylabel(METRIC_LABELS.get(a.metric, a.metric), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[-1, 0].set_xlabel(f"Frame index (test SNR {a.snr:g} dB)")
    return fig


def main() -> None:
    a = get_args()
    fig = plot_rate(a) if a.kind == "rate" else plot_frames(a)
    fig.tight_layout()
    out_path = resolve(a.out_root, a.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
