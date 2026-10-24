"""
STEP 2: train a DeepJSCC model.

Examples:
  # syntactic DeepJSCC (system B), CIFAR-10, ratio 1/12, trained at a fixed 10 dB
  python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --epochs 30

  # same, but a random SNR in [0, 20] dB for every image (robust model)
  python train.py --name B_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --epochs 30

  # quick debug run (2 epochs on 5000 images) to check nothing crashes
  python train.py --name debug --epochs 2 --subset 5000

  # on Colab: write everything to Google Drive and continue after a disconnection
  python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --out_root /content/drive/MyDrive/semcom_outputs --resume

Everything is saved in <out_root>/runs/<name>/ (out_root defaults to "."; the dataset
goes to <out_root>/data unless --data_root is given):
  config.json   all arguments plus the system letter (so the experiment can be re-run exactly)
  log.csv       one line per epoch: loss and validation PSNR
  model.pt      the trained weights (best validation PSNR), used by eval_sweep.py
  last.pt       full state after the latest epoch (model, optimizer, scheduler, RNG states)

last.pt is written after every epoch, atomically (temp file, then rename). Running a
command whose run already has a last.pt is an error unless --resume is given. With --resume
the run continues from the next epoch (the settings must match the saved ones), or does
nothing if it is already finished, so the same command can be re-run after a disconnection.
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
from semcom.paths import data_dir

SYSTEMS = {"mse": "B"}                                           # loss -> system letter
RESUME_IGNORE = {"resume", "workers", "out_root", "data_root"}   # settings that may change on resume
VAL_SEED = 0


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="experiment name (folder in <out_root>/runs/)")
    p.add_argument("--out_root", default=".", help="root folder for runs/, results/, figures/, data/ (e.g. on Google Drive)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--c", type=int, default=8, help="encoder output channels: 8 -> k/n=1/12, 16 -> 1/6")
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh"])
    p.add_argument("--snr", type=float, default=None, help="fixed training SNR in dB")
    p.add_argument("--snr_min", type=float, default=None, help="random training SNR: lower bound (dB)")
    p.add_argument("--snr_max", type=float, default=None, help="random training SNR: upper bound (dB)")
    p.add_argument("--loss", default="mse", choices=list(SYSTEMS), help="training loss: mse = system B")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--subset", type=int, default=None, help="use only N training images (debug)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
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
    root = data_dir(args.out_root, args.data_root)
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor()])   # ToTensor puts pixels in [0,1]
    test_tf = T.ToTensor()
    train = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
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
    """Mean PSNR with the same channel noise at every call; the training RNG stream is untouched."""
    model.eval()
    total, n = 0.0, 0
    cuda_devices = [torch.device(device)] if device == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):   # restores the RNG states on exit
        torch.manual_seed(VAL_SEED)                      # fixed noise: val PSNR comparable across epochs
        for x, _ in loader:
            x = x.to(device)
            x_hat = model(x, snr_db)
            total += psnr(x, x_hat).sum().item()
            n += x.shape[0]
    return total / n


def save_atomic(obj, path):
    """Write to a temp file, then rename, so a disconnection never leaves a half-written file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def get_rng_states():
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def check_config(saved, current):
    """Exit with an error if a training-relevant setting differs from the saved run."""
    keys = (set(saved) | set(current)) - RESUME_IGNORE
    diff = sorted(k for k in keys if saved.get(k) != current.get(k))
    if diff:
        lines = [f"  {k}: saved {saved.get(k)!r}, now {current.get(k)!r}" for k in diff]
        raise SystemExit("cannot resume, settings differ from the saved run:\n" + "\n".join(lines))


def read_log(log_path, last_epoch):
    """Rows of log.csv up to last_epoch (a crash may have logged an epoch whose checkpoint is missing)."""
    with open(log_path, newline="") as f:
        rows = list(csv.reader(f))
    return [rows[0]] + [r for r in rows[1:] if int(r[0]) <= last_epoch]


def main():
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out_root, "runs", args.name)
    last_path = os.path.join(out, "last.pt")
    log_path = os.path.join(out, "log.csv")
    config = {**vars(args), "system": SYSTEMS[args.loss]}

    state = None
    if os.path.exists(last_path):
        if not args.resume:
            raise SystemExit(f"{last_path} already exists: pass --resume to continue this run, or use another --name")
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        check_config(state["config"], config)
        if state["epoch"] >= args.epochs:
            print(f"already finished ({state['epoch']} epochs done): {out}")
            return
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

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

    best, first_epoch = -1.0, 1
    if state is None:
        log_rows = [["epoch", "train_mse", "val_psnr_db", "val_snr_db", "lr", "seconds"]]
    else:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        set_rng_states(state["rng"])
        best, first_epoch = state["best_val_psnr"], state["epoch"] + 1
        log_rows = read_log(log_path, state["epoch"])
        print(f"resumed from epoch {state['epoch']}, best val PSNR so far {best:.2f} dB")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerows(log_rows)

    for epoch in range(first_epoch, args.epochs + 1):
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

        # log first, then checkpoints: a crash in between only repeats this epoch on resume
        if val > best:
            best = val
            save_atomic({"state_dict": model.state_dict(), "config": config, "epoch": epoch,
                         "val_psnr": val}, os.path.join(out, "model.pt"))
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "epoch": epoch, "best_val_psnr": best,
                     "config": config, "rng": get_rng_states()}, last_path)

    print(f"done. best val PSNR = {best:.2f} dB. saved to {out}/model.pt")


if __name__ == "__main__":
    main()
