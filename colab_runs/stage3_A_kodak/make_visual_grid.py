"""
Visual grid: original CIFAR-10 test images and what each model reconstructs at several SNRs.

One block of rows per run (the run name is the row label), one column per SNR after the
original. The channel noise is seeded per SNR column (torch.manual_seed(j)) and the seed is reset
before every run, so all runs see exactly the same noise. Weights are those of the last epoch
(<out_root>/runs/<run>/last.pt, unfinished runs are refused). Pixels are clamped to [0, 1].

Example:
  python make_visual_grid.py --runs B_cifar_c8_rand C_cifar_c8_rand --out figures/BC_visual_grid.png \
                             --out_root /content/drive/MyDrive/semcom_outputs
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as T

from eval_sweep import load_run
from semcom.paths import data_dir, resolve


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="names of folders in <out_root>/runs/")
    p.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 5, 10, 20])
    p.add_argument("--n", type=int, default=6, help="number of test images")
    p.add_argument("--out", default="figures/visual_grid.png", help="relative paths are under out_root")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, figures/, data/")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    return p.parse_args()


@torch.no_grad()
def reconstruct(model: torch.nn.Module, x: torch.Tensor, snrs: list) -> list:
    """One (n,3,32,32) tensor in [0,1] per SNR; the noise seed is j for SNR column j (same for every model)."""
    outs = []
    for j, snr in enumerate(snrs):
        torch.manual_seed(j)
        outs.append(model(x, snr).clamp(0, 1).cpu())
    return outs


def main() -> None:
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = torchvision.datasets.CIFAR10(data_dir(args.out_root, args.data_root), train=False,
                                        download=True, transform=T.ToTensor())
    x = torch.stack([test[i][0] for i in range(args.n)]).to(device)

    n_cols = len(args.snrs) + 1
    n_rows = args.n * len(args.runs)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols + 1.2, 1.6 * n_rows), squeeze=False)
    for r, run in enumerate(args.runs):
        model, _ = load_run(args.out_root, run, device)
        outs = reconstruct(model, x, args.snrs)
        for i in range(args.n):
            row = r * args.n + i
            ax[row, 0].imshow(x[i].permute(1, 2, 0).cpu())
            for j, y in enumerate(outs):
                ax[row, j + 1].imshow(y[i].permute(1, 2, 0))
        mid = r * args.n + args.n // 2
        ax[mid, 0].text(-0.1, 0.5 if args.n % 2 else 1.0, run, transform=ax[mid, 0].transAxes,
                        ha="right", va="center", fontsize=9, rotation=90)
    ax[0, 0].set_title("original")
    for j, snr in enumerate(args.snrs):
        ax[0, j + 1].set_title(f"{snr:g} dB")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    plt.tight_layout()
    out_path = resolve(args.out_root, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
