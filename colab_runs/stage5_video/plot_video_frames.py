"""
Figure F10: a metric frame by frame on each UVG clip, from the per-frame CSV of eval_video.py.

One subplot per clip (stacked, shared frame axis), one line per run at a single test SNR and noise
repeat, the same color for a run in every subplot. Figures are made from the CSV only. Relative
--csv and --out paths are resolved under --out_root (default "."); absolute paths are used as is.

Example:
  python plot_video_frames.py --csv results/uvg_ABC_frames.csv --snr 5 --metric psnr \
         --runs A-practical-best B_div2k_c8_rand C_div2k_c8_rand --out figures/F10_uvg_frames_psnr_5dB.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from plots import LABELS
from semcom.paths import resolve


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=".", help="relative --csv and --out paths are under out_root")
    p.add_argument("--csv", required=True, help="per-frame CSV written by eval_video.py --frames_out")
    p.add_argument("--snr", type=float, required=True, help="test SNR (must be in the CSV)")
    p.add_argument("--metric", default="psnr")
    p.add_argument("--runs", nargs="+", required=True, help="runs to draw, in this order")
    p.add_argument("--clips", nargs="+", default=None, help="clips to draw (default: all, in CSV order)")
    p.add_argument("--repeat", type=int, default=0, help="noise realization drawn")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    a = get_args()
    df = pd.read_csv(resolve(a.out_root, a.csv))
    clips = a.clips or list(df["clip"].unique())
    df = df[(df["metric"] == a.metric) & (df["test_snr"] == a.snr) & (df["repeat"] == a.repeat)]
    fig, axes = plt.subplots(len(clips), 1, figsize=(7, 2.6 * len(clips)), sharex=True, squeeze=False)
    colors = {run: f"C{i}" for i, run in enumerate(a.runs)}   # same color in every subplot
    for ax, clip in zip(axes[:, 0], clips):
        for run in a.runs:
            g = df[(df["clip"] == clip) & (df["run"] == run)].sort_values("frame")
            ax.plot(g["frame"], g["value"], marker="o", ms=2.5, color=colors[run], label=run)
        ax.set_title(clip, fontsize=9)
        ax.set_ylabel(LABELS.get(a.metric, a.metric), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))   # frame indices are integers
    axes[-1, 0].set_xlabel(f"Frame index (test SNR {a.snr:g} dB)")
    fig.tight_layout()
    out_path = resolve(a.out_root, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
