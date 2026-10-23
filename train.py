"""
STEP 2: train a DeepJSCC model.

Examples:
  # syntactic DeepJSCC (system B), CIFAR-10, ratio 1/12, trained at a fixed 10 dB
  python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --epochs 30

  # same, but a random SNR in [0, 20] dB for every image (robust model)
  python train.py --name B_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --epochs 30

  # quick debug run (2 epochs on 5000 images) to check nothing crashes
  python train.py --name debug --epochs 2 --subset 5000

Everything is saved in runs/<name>/ :
  config.json   all arguments (so the experiment can be re-run exactly)
  log.csv       one line per epoch: loss and validation PSNR
  model.pt      the trained weights (best validation PSNR)
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from semcom.models import DeepJSCC
from semcom.metrics import psnr


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="experiment name (folder in runs/)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    p.add_argument("--data_root", default="./data")
    p.add_argument("--c", type=int, default=8, help="encoder output channels: 8 -> k/n=1/12, 16 -> 1/6")
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh"])
    p.add_argument("--snr", type=float, default=None, help="fixed training SNR in dB")
    p.add_argument("--snr_min", type=float, default=None, help="random training SNR: lower bound (dB)")
    p.add_argument("--snr_max", type=float, default=None, help="random training SNR: upper bound (dB)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--subset", type=int, default=None, help="use only N training images (debug)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.snr is None and (a.snr_min is None or a.snr_max is None):
        p.error("give either --snr, or both --snr_min and --snr_max")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_data(args):
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor()])   # ToTensor puts pixels in [0,1]
    test_tf = T.ToTensor()
    train = torchvision.datasets.CIFAR10(args.data_root, train=True, download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(args.data_root, train=False, download=True, transform=test_tf)
    if args.subset:
        train = Subset(train, range(args.subset))
    return train, test


def sample_snr(args, batch_size, device):
    if args.snr is not None:
        return args.snr
    # one random SNR per image, uniform in [snr_min, snr_max]
    return torch.empty(batch_size, device=device).uniform_(args.snr_min, args.snr_max)


@torch.no_grad()
def validate(model, loader, snr_db, device):
    model.eval()
    total, n = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        x_hat = model(x, snr_db)
        total += psnr(x, x_hat).sum().item()
        n += x.shape[0]
    return total / n


def main():
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join("runs", args.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_set, test_set = get_data(args)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=args.workers)

    model = DeepJSCC(c=args.c, channel_kind=args.channel).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | params={n_params:,} | bandwidth ratio k/n = 1/{96 // args.c}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # divide the learning rate by 10 halfway through training
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[args.epochs // 2], gamma=0.1)

    # validation always at a fixed SNR: the training SNR, or the middle of the random range
    val_snr = args.snr if args.snr is not None else (args.snr_min + args.snr_max) / 2

    best = -1.0
    log_path = os.path.join(out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_mse", "val_psnr_db", "val_snr_db", "lr", "seconds"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, count = time.time(), 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            snr_db = sample_snr(args, x.shape[0], device)
            x_hat = model(x, snr_db)          # encoder -> normalize -> noisy channel -> decoder
            loss = F.mse_loss(x_hat, x)       # system B: pixel fidelity

            opt.zero_grad()
            loss.backward()                   # compute which way to turn every knob
            opt.step()                        # turn the knobs a little
            running += loss.item() * x.shape[0]
            count += x.shape[0]
        sched.step()

        val = validate(model, test_loader, val_snr, device)
        lr = opt.param_groups[0]["lr"]
        dt = time.time() - t0
        print(f"epoch {epoch:3d} | train MSE {running / count:.5f} | "
              f"val PSNR {val:.2f} dB @ {val_snr} dB SNR | {dt:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, running / count, val, val_snr, lr, round(dt, 1)])

        if val > best:
            best = val
            torch.save({"state_dict": model.state_dict(), "config": vars(args), "epoch": epoch,
                        "val_psnr": val}, os.path.join(out, "model.pt"))

    print(f"done. best val PSNR = {best:.2f} dB. saved to {out}/model.pt")


if __name__ == "__main__":
    main()
