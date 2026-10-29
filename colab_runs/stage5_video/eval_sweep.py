"""
STEP 3: test trained models over a whole range of SNRs and save the results in a CSV.

The model of the last epoch is read from <out_root>/runs/<run>/last.pt (unfinished runs are
refused) and a relative --out is written under <out_root> (default "."; an absolute --out is
used as is).

Metrics per test SNR: psnr, ssim, lpips (always); agree_h1 with --h1 PATH (agreement of the
classifier H1 on x_hat and on x, in %); agree_h2 and acc_h2 with --h2 PATH (agreement and accuracy
of the referee classifier H2, in %). --split holdout evaluates on the last N training images
(the data that train.py --holdout N validates on) to tune lambda without touching the test set.
--split div2k_val evaluates on the center crops (--val_crop) of the 100 DIV2K valid images, the
tuning data of the DIV2K runs: it has no labels, so it gives psnr, ssim, lpips and sem_dist
(1 - cosine similarity of the frozen ResNet-50 features of x and x_hat) instead of the classifier
metrics (--h1 and --h2 are refused). Kodak has its own script, eval_kodak.py.

Example:
  python eval_sweep.py --runs B_cifar_c8_snr10 --out results/cifar_sweep.csv
  python eval_sweep.py --runs B_cifar_c8_rand C_cifar_c8_rand --h1 classifiers/H1_resnet18/model.pt \
                       --h2 classifiers/H2_mobilenetv2/model.pt --out results/cifar_semantic.csv
  python eval_sweep.py --runs C_tune --split holdout --holdout 5000 --out results/tune.csv
  python eval_sweep.py --runs B_div2k_c8_rand C_div2k_tune --split div2k_val --div2k_root /content/div2k \
                       --snrs 0 5 10 15 20 --repeats 1 --out results/tune_div2k.csv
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

from semcom.classifiers import load_frozen
from semcom.div2k import DIV2KVal, prepare_div2k
from semcom.features import ResNet50Features, feature_distance
from semcom.models import DeepJSCC
from semcom.metrics import accuracy, agreement, build_lpips, lpips_dist, psnr, ssim
from semcom.paths import data_dir, resolve


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="names of folders in <out_root>/runs/")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--snrs", type=float, nargs="+",
                   default=[-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25])
    p.add_argument("--repeats", type=int, default=5, help="noise realizations per image")
    p.add_argument("--n_images", type=int, default=2000, help="test images used (10000 = full CIFAR test)")
    p.add_argument("--h1", default=None, help="H1 classifier model.pt (relative = under out_root): adds agree_h1")
    p.add_argument("--h2", default=None, help="H2 classifier model.pt (relative = under out_root): adds agree_h2, acc_h2")
    p.add_argument("--split", default="test", choices=["test", "holdout", "div2k_val"],
                   help="test = CIFAR test set, holdout = last N training images (for tuning), "
                        "div2k_val = DIV2K valid center crops (for tuning on DIV2K)")
    p.add_argument("--holdout", type=int, default=5000, help="size of the holdout split")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--div2k_root", default=None, help="div2k_val: folder holding the zips and npy/ (downloaded if missing)")
    p.add_argument("--val_crop", type=int, default=512, help="div2k_val: center crop size")
    p.add_argument("--batch", type=int, default=None, help="images per batch (default: 500 cifar10, 8 div2k_val)")
    p.add_argument("--out", default="results/sweep.csv", help="relative paths are under out_root")
    a = p.parse_args()
    if a.split == "div2k_val":
        if a.div2k_root is None:
            p.error("--split div2k_val needs --div2k_root")
        if a.h1 or a.h2:
            p.error("--h1 and --h2 need CIFAR labels: not available with --split div2k_val")
    if a.batch is None:
        a.batch = 8 if a.split == "div2k_val" else 500
    return a


def train_snr_label(cfg):
    if cfg.get("snr") is not None:
        return f"{cfg['snr']:g}"
    return f"U[{cfg['snr_min']:g},{cfg['snr_max']:g}]"


def get_eval_set(args):
    """The images to evaluate on (ToTensor only): the first n_images of the test set or of the holdout split,
    or the center crops of the first n_images DIV2K valid images."""
    if args.split == "div2k_val":
        prepare_div2k(args.div2k_root, ["valid"])
        return DIV2KVal(args.div2k_root, "valid", crop=args.val_crop, n_images=args.n_images)
    root = data_dir(args.out_root, args.data_root)
    train = args.split == "holdout"
    data = torchvision.datasets.CIFAR10(root, train=train, download=True, transform=T.ToTensor())
    start = len(data) - args.holdout if train else 0
    return Subset(data, range(start, min(start + args.n_images, len(data))))


def load_run(out_root, run, device):
    """Model of the last epoch of a finished run."""
    ckpt = torch.load(os.path.join(out_root, "runs", run, "last.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if ckpt["epoch"] < cfg["epochs"]:
        raise SystemExit(f"run {run} is unfinished ({ckpt['epoch']}/{cfg['epochs']} epochs): finish it with --resume")
    model = DeepJSCC(c=cfg["c"], channel_kind=cfg["channel"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


@torch.no_grad()
def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = DataLoader(get_eval_set(args), batch_size=args.batch, shuffle=False)
    lpips_net = build_lpips(device)
    h1 = load_frozen(resolve(args.out_root, args.h1), device) if args.h1 else None
    h2 = load_frozen(resolve(args.out_root, args.h2), device) if args.h2 else None
    feat_net = ResNet50Features(device) if args.split == "div2k_val" else None

    out_path = resolve(args.out_root, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    for run in args.runs:
        model, cfg = load_run(args.out_root, run, device)

        for snr in args.snrs:
            vals = {"psnr": [], "ssim": [], "lpips": []}
            if feat_net:
                vals["sem_dist"] = []
            if h1:
                vals["agree_h1"] = []
            if h2:
                vals["agree_h2"] = []
                vals["acc_h2"] = []
            for r in range(args.repeats):
                torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every model -> fair
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    x_hat = model(x, snr)
                    vals["psnr"].append(psnr(x, x_hat).cpu())
                    vals["ssim"].append(ssim(x, x_hat).cpu())
                    vals["lpips"].append(lpips_dist(x, x_hat, lpips_net).cpu())
                    if feat_net:
                        vals["sem_dist"].append(feature_distance(x, x_hat, feat_net).cpu())
                    if h1:
                        vals["agree_h1"].append(agreement(x, x_hat, h1).cpu())
                    if h2:
                        vals["agree_h2"].append(agreement(x, x_hat, h2).cpu())
                        vals["acc_h2"].append(accuracy(x_hat, y, h2).cpu())
            means = {}
            for metric, chunks in vals.items():
                v = torch.cat(chunks).numpy()
                means[metric] = float(np.mean(v))
                rows.append({
                    "run": run, "system": cfg.get("system", "B"), "c": cfg["c"],
                    "ratio": f"1/{96 // cfg['c']}", "channel": cfg["channel"],
                    "train_snr": train_snr_label(cfg), "test_snr": snr,
                    "metric": metric, "mean": means[metric], "std": float(np.std(v)),
                })
            summary = " | ".join(f"{m} {v:.3f}" for m, v in means.items())
            print(f"{run:25s} test SNR {snr:6.1f} dB | {summary}")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
