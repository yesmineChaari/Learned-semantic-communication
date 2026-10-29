"""
Evaluate systems B and C (trained DeepJSCC runs) on the 24 Kodak images.

Same protocol as system A (eval_separated.py): full-size images (two orientations, so a batch of 1
each; the model is fully convolutional), symbol budget k = c * H * W / 32 (98,304 at c = 8), same
seeded noise (for each SNR and repeat r the generator is seeded with 1000 * r + int(snr * 10) and
the images are then sent in file order), same metrics (psnr, ms_ssim, lpips, clip, agree_effb0)
and same CSV format with the extra column `dataset`, so plots.py draws A, B and C together.
Mean and std are over all (image, repeat) values. Weights are those of the last epoch
(<out_root>/runs/<run>/last.pt, unfinished runs are refused).

Example:
  python eval_kodak.py --runs B_div2k_c8_rand C_div2k_c8_rand --out results/kodak_BC.csv
"""
import argparse
import csv
import os

import numpy as np
import torch

from eval_sweep import load_run, train_snr_label
from semcom.kodak import load_kodak
from semcom.kodak_metrics import KodakMetrics
from semcom.paths import data_dir, resolve

METRICS = ["psnr", "ms_ssim", "lpips", "clip", "agree_effb0"]
FIELDS = ["run", "system", "c", "ratio", "channel", "train_snr", "test_snr", "metric", "mean", "std", "dataset"]


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="names of folders in <out_root>/runs/")
    p.add_argument("--snrs", type=float, nargs="+",
                   default=[-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25])
    p.add_argument("--repeats", type=int, default=10, help="noise realizations per image")
    p.add_argument("--n_images", type=int, default=24, help="Kodak images used (24 = all)")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--out", default="results/kodak_BC.csv", help="relative paths are under out_root")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def make_rows(run: str, cfg: dict, snr: float, vals: dict) -> list:
    """CSV rows (one per metric) of one run at one test SNR, from lists of per-(image, repeat) values."""
    rows = []
    for metric in METRICS:
        v = np.array(vals[metric])
        rows.append({"run": run, "system": cfg.get("system"), "c": cfg["c"], "ratio": f"1/{96 // cfg['c']}",
                     "channel": cfg["channel"], "train_snr": train_snr_label(cfg), "test_snr": snr,
                     "metric": metric, "mean": float(np.mean(v)), "std": float(np.std(v)), "dataset": "kodak"})
    return rows


@torch.no_grad()
def main() -> None:
    args = get_args()
    device = args.device
    images = load_kodak(data_dir(args.out_root, args.data_root), args.n_images)
    xs = [img.unsqueeze(0).to(device) for _, img in images]   # batches of 1: two orientations
    for x in xs:
        assert x.shape[-2] % 4 == 0 and x.shape[-1] % 4 == 0, f"image size {tuple(x.shape[-2:])} not divisible by 4"

    metrics = KodakMetrics(device)
    refs = [metrics.reference(x) for x in xs]
    rows = []
    for run in args.runs:
        model, cfg = load_run(args.out_root, run, device)
        h, w = xs[0].shape[-2:]
        print(f"{run}: c = {cfg['c']}, k = {cfg['c'] * h * w // 32} symbols for a {w}x{h} image, device {device}")
        for snr in args.snrs:
            vals = {m: [] for m in METRICS}
            for r in range(args.repeats):
                torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every system -> fair
                for x, ref in zip(xs, refs):
                    out = metrics.per_image(x, model(x, snr), ref)
                    for m in METRICS:
                        vals[m].append(float(out[m][0]))
            rows += make_rows(run, cfg, snr, vals)
            summary = " | ".join(f"{m} {np.mean(vals[m]):.3f}" for m in METRICS)
            print(f"{run:25s} test SNR {snr:6.1f} dB | {summary}")

    out_path = resolve(args.out_root, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
