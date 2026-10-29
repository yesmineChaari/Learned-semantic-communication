"""
Turn a results CSV into a figure. Figures are NEVER made by hand: always from a CSV,
so every figure in the article can be regenerated with one command.

Relative --csv, --log and --out paths are resolved under --out_root (default "."); absolute
paths are used as is.

Examples:
  python plots.py --csv results/cifar_sweep.csv --metric psnr --out figures/psnr_vs_snr.png
  python plots.py --csv results/cifar_mismatch.csv --metric psnr --group train_snr \
                  --out figures/mismatch.png
  python plots.py --log runs/B_cifar_c8_snr10/log.csv --out figures/train.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from semcom.paths import resolve

LABELS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "lpips": "LPIPS (lower is better)",
          "agree_h1": "Agreement of H1 on x_hat and x (%)", "agree_h2": "Agreement of H2 on x_hat and x (%)",
          "acc_h2": "H2 accuracy on x_hat (%)", "clip": "CLIP cosine similarity",
          "ms_ssim": "MS-SSIM", "agree_effb0": "Agreement of EfficientNet-B0 on x_hat and x (%)",
          "success": "Images decoded (%)", "bpp": "JPEG bits per pixel", "jpeg_quality": "JPEG quality",
          "tpsnr": "Temporal PSNR, flicker (dB, higher is steadier)"}
LOG_LABELS = {"val_psnr_db": "Validation PSNR (dB)", "val_lpips": "Validation LPIPS (lower is better)",
              "val_loss": "Validation loss", "train_loss": "Training loss", "train_mse": "Training MSE",
              "val_ce": "Validation cross-entropy", "val_sem": "Validation semantic term"}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=".", help="relative --csv, --log and --out paths are under out_root")
    p.add_argument("--csv", nargs="+", help="one or more results CSVs (they are concatenated)")
    p.add_argument("--metric", default="psnr")
    p.add_argument("--group", default="run", help="column used to draw one curve per value")
    p.add_argument("--runs", nargs="+", default=None,
                   help="keep only these runs, drawn in this order (stable colors across figures)")
    p.add_argument("--dataset", default=None, help="keep only rows of this dataset column value (e.g. uvg)")
    p.add_argument("--log", default=None, help="instead: plot a training log.csv")
    p.add_argument("--log_col", default="val_psnr_db", help="with --log: column to plot (e.g. val_lpips, val_loss)")
    p.add_argument("--title", default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = get_args()
    out_path = resolve(a.out_root, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.2))

    if a.log:
        df = pd.read_csv(resolve(a.out_root, a.log))
        ax.plot(df["epoch"], df[a.log_col], marker="o", ms=3)
        ax.set_xlabel("Epoch")
        label = LOG_LABELS.get(a.log_col, a.log_col)
        ax.set_ylabel(f"{label} at {df['val_snr_db'].iloc[0]:g} dB SNR" if a.log_col.startswith("val_") else label)
    else:
        df = pd.concat([pd.read_csv(resolve(a.out_root, f)) for f in a.csv])
        df = df[df["metric"] == a.metric]
        if a.dataset:
            df = df[df["dataset"] == a.dataset]
        if a.runs:
            df = df[df["run"].isin(a.runs)]
            df = df.iloc[df["run"].map(a.runs.index).argsort(kind="stable")]   # curves in the order of --runs
        for key, g in df.groupby(a.group, sort=False):
            g = g.sort_values("test_snr")
            label = f"trained at {key} dB" if a.group == "train_snr" else str(key)
            ax.plot(g["test_snr"], g["mean"], marker="o", ms=3, label=label)
        ax.set_xlabel("Test channel SNR (dB)")
        ax.set_ylabel(LABELS.get(a.metric, a.metric))
        ax.legend(fontsize=8)

    if a.title:
        ax.set_title(a.title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
