"""
STEP 3: test trained models over a whole range of SNRs and save the results in a CSV.

Checkpoints are read from <out_root>/runs/<run>/model.pt and a relative --out is written
under <out_root> (default "."; an absolute --out is used as is).

Example:
  python eval_sweep.py --runs B_cifar_c8_snr10 --out results/cifar_sweep.csv
  python eval_sweep.py --runs B_cifar_c8_snr1 B_cifar_c8_snr10 B_cifar_c8_snr20 B_cifar_c8_rand \
                       --out results/cifar_mismatch.csv

CSV format (one row per model x test SNR x metric), the SAME format for every system,
so that plots.py can draw anything from it:
  run, system, c, ratio, channel, train_snr, test_snr, metric, mean, std
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from semcom.models import DeepJSCC
from semcom.metrics import psnr, ssim
from semcom.paths import data_dir, resolve


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="names of folders in <out_root>/runs/")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--snrs", type=float, nargs="+",
                   default=[-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25])
    p.add_argument("--repeats", type=int, default=5, help="noise realizations per image")
    p.add_argument("--n_images", type=int, default=2000, help="test images used (10000 = full CIFAR test)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--out", default="results/sweep.csv", help="relative paths are under out_root")
    return p.parse_args()


def train_snr_label(cfg):
    if cfg.get("snr") is not None:
        return f"{cfg['snr']:g}"
    return f"U[{cfg['snr_min']:g},{cfg['snr_max']:g}]"


@torch.no_grad()
def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = torchvision.datasets.CIFAR10(data_dir(args.out_root, args.data_root), train=False, download=True, transform=T.ToTensor())
    test = Subset(test, range(min(args.n_images, len(test))))
    loader = DataLoader(test, batch_size=500, shuffle=False)

    out_path = resolve(args.out_root, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    for run in args.runs:
        ckpt = torch.load(os.path.join(args.out_root, "runs", run, "model.pt"), map_location=device)
        cfg = ckpt["config"]
        model = DeepJSCC(c=cfg["c"], channel_kind=cfg["channel"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        for snr in args.snrs:
            vals = {"psnr": [], "ssim": []}
            for r in range(args.repeats):
                torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every model -> fair
                for x, _ in loader:
                    x = x.to(device)
                    x_hat = model(x, snr)
                    vals["psnr"].append(psnr(x, x_hat).cpu())
                    vals["ssim"].append(ssim(x, x_hat).cpu())
            for metric, chunks in vals.items():
                v = torch.cat(chunks).numpy()
                rows.append({
                    "run": run, "system": cfg.get("system", "B"), "c": cfg["c"],
                    "ratio": f"1/{96 // cfg['c']}", "channel": cfg["channel"],
                    "train_snr": train_snr_label(cfg), "test_snr": snr,
                    "metric": metric, "mean": float(np.mean(v)), "std": float(np.std(v)),
                })
            print(f"{run:25s} test SNR {snr:6.1f} dB | PSNR {rows[-2]['mean']:.2f} dB | SSIM {rows[-1]['mean']:.3f}")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
