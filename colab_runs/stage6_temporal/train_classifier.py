"""
Train a frozen CIFAR-10 classifier: H1 (ResNet-18, used inside the semantic loss of system C)
or H2 (MobileNetV2, evaluation referee only).

Examples:
  python train_classifier.py --name H1_resnet18 --arch resnet18
  python train_classifier.py --name H2_mobilenetv2 --arch mobilenetv2

  # quick debug run (2 epochs on 512 images) to check nothing crashes
  python train_classifier.py --name debug --arch resnet18 --epochs 2 --subset 512

  # on Colab: write everything to Google Drive and continue after a disconnection
  python train_classifier.py --name H1_resnet18 --arch resnet18 --out_root /content/drive/MyDrive/semcom_outputs --resume

Everything is saved in <out_root>/classifiers/<name>/ (out_root defaults to "."; the dataset
goes to <out_root>/data unless --data_root is given):
  config.json   all arguments
  log.csv       one line per epoch: train loss/accuracy, test accuracy, lr used in that epoch, seconds
  model.pt      {"arch", "state_dict", "config", "epoch", "test_acc"} of the FINAL epoch (no best-epoch
                selection: the test set is never used to choose a checkpoint), read by semcom.classifiers.load_frozen
  last.pt       full state after the latest epoch (model, optimizer, scheduler, RNG states)

Images stay in [0,1]: the CIFAR normalization is inside the model. last.pt is written after every
epoch, atomically. A run that already has a last.pt is an error unless --resume is given. With
--resume the run continues from the next epoch (settings must match), or does nothing if finished.
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from semcom.classifiers import ARCHS, build
from semcom.paths import data_dir

RESUME_IGNORE = {"resume", "workers", "out_root", "data_root"}   # settings that may change on resume
LOG_HEADER = ["epoch", "train_loss", "train_acc", "test_acc", "lr", "seconds"]


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="experiment name (folder in <out_root>/classifiers/)")
    p.add_argument("--arch", required=True, choices=sorted(ARCHS))
    p.add_argument("--out_root", default=".", help="root folder for classifiers/, data/ (e.g. on Google Drive)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--subset", type=int, default=None, help="use only N training images (debug)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_data(args: argparse.Namespace):
    """CIFAR-10 train (crop + flip) and test (plain) sets, pixels in [0,1]."""
    root = data_dir(args.out_root, args.data_root)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
    train = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=T.ToTensor())
    if args.subset:
        train = Subset(train, range(args.subset))
    return train, test


@torch.no_grad()
def test_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Top-1 accuracy (in [0,1]) on the whole loader, BatchNorm in eval mode."""
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        n += y.shape[0]
    return correct / n


def save_atomic(obj, path: str) -> None:
    """Write to a temp file, then rename, so a disconnection never leaves a half-written file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def get_rng_states() -> dict:
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: dict) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def check_config(saved: dict, current: dict) -> None:
    """Exit with an error if a training-relevant setting differs from the saved run."""
    keys = (set(saved) | set(current)) - RESUME_IGNORE
    diff = sorted(k for k in keys if saved.get(k) != current.get(k))
    if diff:
        lines = [f"  {k}: saved {saved.get(k)!r}, now {current.get(k)!r}" for k in diff]
        raise SystemExit("cannot resume, settings differ from the saved run:\n" + "\n".join(lines))


def read_log(log_path: str, last_epoch: int) -> list:
    """Rows of log.csv up to last_epoch (a crash may have logged an epoch whose checkpoint is missing)."""
    with open(log_path, newline="") as f:
        rows = list(csv.reader(f))
    return [rows[0]] + [r for r in rows[1:] if int(r[0]) <= last_epoch]


def main() -> None:
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out_root, "classifiers", args.name)
    last_path = os.path.join(out, "last.pt")
    log_path = os.path.join(out, "log.csv")
    config = vars(args)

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
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=args.workers)

    model = build(args.arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | arch={args.arch} | params={n_params:,}")

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)   # stepped once per epoch
    criterion = nn.CrossEntropyLoss()

    first_epoch = 1
    if state is None:
        log_rows = [LOG_HEADER]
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

    test_acc = float("nan")
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        t0, loss_sum, correct, count = time.time(), 0.0, 0, 0
        lr = opt.param_groups[0]["lr"]          # the lr used during this epoch (before sched.step())
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.shape[0]
            correct += (logits.argmax(1) == y).sum().item()
            count += y.shape[0]
        sched.step()

        test_acc = test_accuracy(model, test_loader, device)
        dt = time.time() - t0
        print(f"epoch {epoch:3d} | train loss {loss_sum / count:.4f} | train acc {correct / count:.4f} | "
              f"test acc {test_acc:.4f} | lr {lr:.5f} | {dt:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, loss_sum / count, correct / count, test_acc, lr, round(dt, 1)])

        # log first, then checkpoints: a crash in between only repeats this epoch on resume
        # (model.pt goes before the final last.pt, so a finished run always has its model.pt)
        if epoch == args.epochs:
            save_atomic({"arch": args.arch, "state_dict": model.state_dict(), "config": config,
                         "epoch": epoch, "test_acc": test_acc}, os.path.join(out, "model.pt"))
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "epoch": epoch,
                     "config": config, "rng": get_rng_states()}, last_path)

    print(f"done. clean test accuracy = {test_acc:.4f}. saved to {out}/model.pt")


if __name__ == "__main__":
    main()
