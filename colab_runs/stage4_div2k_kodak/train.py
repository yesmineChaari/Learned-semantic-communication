"""
STEP 2: train a DeepJSCC model.

Examples:
  # syntactic DeepJSCC (system B, MSE loss), CIFAR-10, ratio 1/12, trained at a fixed 10 dB
  python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --epochs 30

  # same, but a random SNR in [0, 20] dB for every image (robust model)
  python train.py --name B_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --epochs 30

  # semantic DeepJSCC (system C): same model, loss = MSE + lambda_p * LPIPS + lambda_s * CE(H1(x_hat), y)
  python train.py --name C_cifar_c8_rand --c 8 --snr_min 0 --snr_max 20 --epochs 30 \
                  --loss semantic --lambda_p 0.5 --lambda_s 0.1 --helper classifiers/H1_resnet18/model.pt

  # tuning lambda without touching the test set: train on the first 45000 training images,
  # validate on the last 5000 (then use eval_sweep.py --split holdout)
  python train.py --name C_tune --c 8 --snr 10 --epochs 30 --loss semantic --helper ... --holdout 5000

  # DIV2K (high resolution photos, random 128x128 crops, validation on 512x512 center crops):
  # system B, then system C whose semantic term is label-free (ResNet-50 feature distance, no --helper)
  python train.py --name B_div2k_c8_rand --dataset div2k --div2k_root /content/div2k --batch 32 --epochs 100 --c 8 --snr_min 0 --snr_max 20
  python train.py --name C_div2k_c8_rand --dataset div2k --div2k_root /content/div2k --batch 32 --epochs 100 --c 8 --snr_min 0 --snr_max 20 \
                  --loss semantic --lambda_p 0.1 --lambda_s 0.1

  # quick debug run (2 epochs on 5000 images) to check nothing crashes
  python train.py --name debug --epochs 2 --subset 5000

  # on Colab: write everything to Google Drive and continue after a disconnection
  python train.py --name B_cifar_c8_snr10 --c 8 --snr 10 --out_root /content/drive/MyDrive/semcom_outputs --resume

Everything is saved in <out_root>/runs/<name>/ (out_root defaults to "."; the dataset
goes to <out_root>/data unless --data_root is given):
  config.json   all arguments plus the system letter (so the experiment can be re-run exactly)
  log.csv       one line per epoch: training loss, validation PSNR / LPIPS / loss (and the semantic term for system C)
  last.pt       full state after the latest epoch (model, optimizer, scheduler, RNG states)

The model of the LAST epoch is the one used by eval_sweep.py (no best-epoch selection), for B and C.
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

from semcom.div2k import DIV2KCrops, DIV2KVal, prepare_div2k
from semcom.models import DeepJSCC
from semcom.losses import SemanticLoss
from semcom.metrics import build_lpips, lpips_dist, mse, psnr
from semcom.paths import data_dir, resolve

SYSTEMS = {"mse": "B", "semantic": "C"}                          # loss -> system letter
RESUME_IGNORE = {"resume", "workers", "out_root", "data_root", "div2k_root"}   # settings that may change on resume
VAL_SEED = 0


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="experiment name (folder in <out_root>/runs/)")
    p.add_argument("--out_root", default=".", help="root folder for runs/, results/, figures/, data/ (e.g. on Google Drive)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "div2k"])
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--div2k_root", default=None,
                   help="div2k: folder holding the zips and npy/ (downloaded there if missing), e.g. /content/div2k")
    p.add_argument("--crops_per_image", type=int, default=16,
                   help="div2k: random crops per training image (one epoch = 800 * crops_per_image crops)")
    p.add_argument("--crop", type=int, default=128, help="div2k: training crop size")
    p.add_argument("--val_crop", type=int, default=512, help="div2k: validation center crop size")
    p.add_argument("--val_batch", type=int, default=None, help="validation batch size (default: 256 cifar10, 8 div2k)")
    p.add_argument("--n_train", type=int, default=None, help="div2k: use only the first N training images (debug)")
    p.add_argument("--div2k_train_split", default="train", choices=["train", "valid"],
                   help="div2k: split used for training; 'valid' is for CPU tests only (never for a real run)")
    p.add_argument("--c", type=int, default=8, help="encoder output channels: 8 -> k/n=1/12, 16 -> 1/6")
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh"])
    p.add_argument("--snr", type=float, default=None, help="fixed training SNR in dB")
    p.add_argument("--snr_min", type=float, default=None, help="random training SNR: lower bound (dB)")
    p.add_argument("--snr_max", type=float, default=None, help="random training SNR: upper bound (dB)")
    p.add_argument("--loss", default="mse", choices=list(SYSTEMS), help="training loss: mse = system B, semantic = system C")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda_p", type=float, default=0.5, help="semantic loss: LPIPS weight")
    p.add_argument("--lambda_s", type=float, default=0.1, help="semantic loss: weight of the semantic term (CE of H1 on cifar10, ResNet-50 feature distance on div2k)")
    p.add_argument("--helper", default=None,
                   help="semantic loss, cifar10 only: frozen H1 classifier model.pt (a relative path is under out_root)")
    p.add_argument("--subset", type=int, default=None, help="use only N training images (debug)")
    p.add_argument("--holdout", type=int, default=None,
                   help="train on the first 50000-N training images, validate on the last N (never the test set)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
    a = p.parse_args()
    if a.snr is None and (a.snr_min is None or a.snr_max is None):
        p.error("give either --snr, or both --snr_min and --snr_max")
    if a.dataset == "div2k":
        if a.div2k_root is None:
            p.error("--dataset div2k needs --div2k_root")
        if a.subset or a.holdout:
            p.error("--subset and --holdout are cifar10 only (use --n_train for div2k)")
        if a.helper is not None:
            p.error("--helper is cifar10 only: the div2k semantic term uses frozen ResNet-50 features")
    elif a.loss == "semantic" and a.helper is None:
        p.error("--loss semantic needs --helper (path to the H1 classifier model.pt)")
    if a.val_batch is None:
        a.val_batch = 8 if a.dataset == "div2k" else 256
    if a.loss == "mse":
        a.lambda_p = a.lambda_s = a.helper = None   # unused by system B: keep them out of its config
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_data(args):
    """Training set (augmented) and validation set (ToTensor only): the test set, or with
    --holdout the last N training images. --subset applies to the training part.
    DIV2K: random crops of the training images, center crops of the 100 valid images."""
    if args.dataset == "div2k":
        prepare_div2k(args.div2k_root, sorted({args.div2k_train_split, "valid"}))
        train = DIV2KCrops(args.div2k_root, split=args.div2k_train_split,
                           crops_per_image=args.crops_per_image, crop=args.crop, n_images=args.n_train)
        return train, DIV2KVal(args.div2k_root, "valid", crop=args.val_crop)
    root = data_dir(args.out_root, args.data_root)
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor()])   # ToTensor puts pixels in [0,1]
    test_tf = T.ToTensor()
    train = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    if args.holdout:
        val_full = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=test_tf)
        n_train = len(train) - args.holdout
        val = Subset(val_full, range(n_train, len(train)))
        train = Subset(train, range(min(args.subset or n_train, n_train)))
        return train, val
    val = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    if args.subset:
        train = Subset(train, range(args.subset))
    return train, val


def sample_snr(args, batch_size, device):
    if args.snr is not None:
        return args.snr
    # one random SNR per image, uniform in [snr_min, snr_max]
    return torch.empty(batch_size, device=device).uniform_(args.snr_min, args.snr_max)


@torch.no_grad()
def validate(model, loader, snr_db, device, lpips_net, criterion=None):
    """Mean val PSNR, LPIPS, loss (and the semantic term for system C) with the same channel noise at every call;
    the training RNG stream is untouched. For system B (criterion None) the loss is the MSE."""
    model.eval()
    sums = {"psnr": 0.0, "lpips": 0.0, "loss": 0.0, "sem": 0.0}
    n = 0
    cuda_devices = [torch.device(device)] if device == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):   # restores the RNG states on exit
        torch.manual_seed(VAL_SEED)                      # fixed noise: val metrics comparable across epochs
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x_hat = model(x, snr_db)
            sums["psnr"] += psnr(x, x_hat).sum().item()
            if criterion is None:
                sums["lpips"] += lpips_dist(x, x_hat, lpips_net).sum().item()
                sums["loss"] += mse(x, x_hat).sum().item()
            else:
                parts = criterion.per_image(x, x_hat, y)
                sums["lpips"] += parts["lpips"].sum().item()
                sums["sem"] += parts["sem"].sum().item()
                sums["loss"] += criterion.weighted(parts).sum().item()
            n += x.shape[0]
    return {k: v / n for k, v in sums.items()}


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
    sem = None if args.loss == "mse" else ("feat" if args.dataset == "div2k" else "ce")   # semantic term form
    config = {**vars(args), "system": SYSTEMS[args.loss], "sem": sem}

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

    train_set, val_set = get_data(args)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.val_batch, shuffle=False, num_workers=args.workers)
    if args.dataset == "div2k":
        print(f"div2k: {len(train_set.paths)} train images ({args.div2k_train_split}), {len(train_set)} crops per epoch, "
              f"{len(train_loader)} iterations per epoch (batch {args.batch})")

    model = DeepJSCC(c=args.c, channel_kind=args.channel).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | params={n_params:,} | bandwidth ratio k/n = 1/{96 // args.c}")

    # both constructors restore the RNG state (see build_lpips), so the training stream is unchanged
    criterion = None
    if args.loss == "semantic":
        helper = resolve(args.out_root, args.helper) if sem == "ce" else None
        criterion = SemanticLoss(args.lambda_p, args.lambda_s, device, sem=sem, helper_path=helper)
    lpips_net = criterion.lpips_net if criterion else build_lpips(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # divide the learning rate by 10 halfway through training
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[args.epochs // 2], gamma=0.1)

    # validation always at a fixed SNR: the training SNR, or the middle of the random range
    val_snr = args.snr if args.snr is not None else (args.snr_min + args.snr_max) / 2

    first_epoch = 1
    if state is None:
        log_rows = [["epoch", "train_loss", "train_mse", "val_loss", "val_psnr_db", "val_lpips", "val_sem",
                     "val_snr_db", "lr", "seconds"]]
    else:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        set_rng_states(state["rng"])
        first_epoch = state["epoch"] + 1
        log_rows = read_log(log_path, state["epoch"])
        print(f"resumed from epoch {state['epoch']}")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerows(log_rows)

    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        t0, run_loss, run_mse, count = time.time(), 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            snr_db = sample_snr(args, x.shape[0], device)
            x_hat = model(x, snr_db)          # encoder -> normalize -> noisy channel -> decoder
            if criterion is None:
                loss = F.mse_loss(x_hat, x)   # system B: pixel fidelity
                mse_value = loss.item()
            else:
                loss, parts = criterion(x, x_hat, y)   # system C: MSE + LPIPS + classification
                mse_value = parts["mse"]

            opt.zero_grad()
            loss.backward()                   # compute which way to turn every knob
            opt.step()                        # turn the knobs a little
            run_loss += loss.item() * x.shape[0]
            run_mse += mse_value * x.shape[0]
            count += x.shape[0]
        lr = opt.param_groups[0]["lr"]        # the lr used during this epoch
        sched.step()

        val = validate(model, val_loader, val_snr, device, lpips_net, criterion)
        dt = time.time() - t0
        print(f"epoch {epoch:3d} | train loss {run_loss / count:.5f} (MSE {run_mse / count:.5f}) | "
              f"val PSNR {val['psnr']:.2f} dB, LPIPS {val['lpips']:.4f} @ {val_snr} dB SNR | {dt:.0f}s")
        val_sem = val["sem"] if criterion else ""
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, run_loss / count, run_mse / count, val["loss"], val["psnr"],
                                    val["lpips"], val_sem, val_snr, lr, round(dt, 1)])

        # log first, then the checkpoint: a crash in between only repeats this epoch on resume
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "epoch": epoch,
                     "config": config, "rng": get_rng_states()}, last_path)

    print(f"done. saved the last-epoch model to {last_path}")


if __name__ == "__main__":
    main()
