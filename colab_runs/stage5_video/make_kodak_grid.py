"""
Figure F8: one Kodak image reconstructed by system A (practical) and by the trained runs (B and C).

Columns: the original (repeated on every row), then one per SNR. Rows: A-practical-best (--with_a,
default on, budget of --c), then each run of --runs. Under each reconstruction: its PSNR and LPIPS (computed on the full image, also when --crop
is used). With --crop y0 x0 size, every image is shown as a square zoom (useful to see texture) and a
second figure <out stem>_crop.png is saved next to the full one.

Everything here is an illustration of ONE image sent alone with the repeat-0 seed
(torch.manual_seed(1000 * 0 + int(snr * 10)) for B and C), not the exact noise draw of the evaluation.
In particular A's row is a fresh transmission of this image alone: at each SNR it uses the MCS chosen
by the A-practical-best envelope (metric best_mcs of --a_csv), the best JPEG that fits that MCS, the
LDPC + QAM link seeded with torch.manual_seed(int(snr * 10)), and shows the mean Kodak colour with
"lost" in the subtitle if the image cannot be decoded (or the JPEG does not fit).

Example:
  python make_kodak_grid.py --runs B_div2k_c8_rand C_div2k_c8_rand --image kodim23 --snrs 0 5 10 20
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from eval_sweep import load_run
from semcom.kodak import kodak_mean, load_kodak, mean_image
from semcom.metrics import build_lpips, lpips_dist, psnr
from semcom.paths import data_dir, resolve
from semcom.separated import MCS_TABLE, LinkSim, info_budget, jpeg_decode, jpeg_fit, jpeg_table, send_image_practical

A_RUN = "A-practical-best"


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="B and C runs: names of folders in <out_root>/runs/")
    p.add_argument("--image", default="kodim23", help="Kodak image name")
    p.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 20])
    p.add_argument("--with_a", action=argparse.BooleanOptionalAction, default=True, help="add the A-practical-best row")
    p.add_argument("--a_csv", default="results/kodak_A_practical.csv", help="gives the MCS chosen at each SNR")
    p.add_argument("--c", type=int, default=8, help="A's budget k = c * H * W / 32, the same as the runs")
    p.add_argument("--crop", type=int, nargs=3, metavar=("Y0", "X0", "SIZE"), default=None,
                   help="also save a square zoom of every image")
    p.add_argument("--out", default="figures/kodak_visual_grid.png", help="relative paths are under out_root")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, figures/, data/")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def chosen_mcs(df: pd.DataFrame, snr: float) -> str:
    """Name of the MCS that A-practical-best uses at this SNR (best_mcs is an index in MCS_TABLE order)."""
    row = df[(df["run"] == A_RUN) & (df["metric"] == "best_mcs") & ((df["test_snr"] - snr).abs() < 1e-6)]
    assert len(row) == 1, f"no best_mcs for {A_RUN} at {snr} dB in the A csv"
    return list(MCS_TABLE)[int(row["mean"].iloc[0])]


@torch.no_grad()
def send_a(img: torch.Tensor, snrs: list, a_df: pd.DataFrame, lost_img: torch.Tensor, c: int, device: str) -> list:
    """[(image (3,H,W), lost flag)] per SNR: one practical transmission of img with the envelope MCS."""
    h, w = img.shape[-2:]
    k = c * h * w // 32
    table = jpeg_table(img, range(1, 101))
    sims, outs = {}, []
    for snr in snrs:
        name = chosen_mcs(a_df, snr)
        mcs = MCS_TABLE[name]
        jpeg, _ = jpeg_fit(table, info_budget(k, mcs))
        rec = None
        if jpeg is not None:
            sims.setdefault(name, LinkSim(mcs, device))
            torch.manual_seed(int(snr * 10))
            rec = jpeg_decode(send_image_practical(jpeg, k, sims[name], snr, device), (h, w))
        outs.append((lost_img, True) if rec is None else (rec, False))
    return outs


def zoom(img: torch.Tensor, crop) -> torch.Tensor:
    """Square crop (y0, x0, size) of an image (3,H,W)."""
    y0, x0, s = crop
    return img[:, y0:y0 + s, x0:x0 + s]


def draw(rows: list, x: torch.Tensor, snrs: list, crop, path: str) -> None:
    """rows: [(label, [(image (3,H,W), subtitle)] per SNR)]. Saves the grid to path."""
    view = (lambda t: zoom(t, crop)) if crop else (lambda t: t)
    n_cols = len(snrs) + 1
    ratio = view(x).shape[-2] / view(x).shape[-1]
    fig, ax = plt.subplots(len(rows), n_cols, figsize=(2.6 * n_cols + 0.8, 2.6 * ratio * len(rows) + 0.4),
                           squeeze=False)
    for a in ax.flat:
        a.axis("off")
    ax[0, 0].set_title("original", fontsize=10)
    for r, (label, outs) in enumerate(rows):
        ax[r, 0].imshow(view(x).permute(1, 2, 0).cpu())
        ax[r, 0].text(-0.05, 0.5, label, transform=ax[r, 0].transAxes, ha="right", va="center",
                      fontsize=9, rotation=90)
        for j, (img, sub) in enumerate(outs):
            ax[r, j + 1].imshow(view(img).permute(1, 2, 0).cpu().clamp(0, 1))
            ax[r, j + 1].text(0.5, -0.03, sub, transform=ax[r, j + 1].transAxes, ha="center", va="top", fontsize=7)
            if r == 0:
                ax[r, j + 1].set_title(f"{snrs[j]:g} dB", fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


@torch.no_grad()
def main() -> None:
    args = get_args()
    device = args.device
    images = load_kodak(data_dir(args.out_root, args.data_root))
    name_to_img = dict(images)
    img = name_to_img[args.image]
    x = img.unsqueeze(0).to(device)
    lpips_net = build_lpips(device)

    def subtitle(x_hat: torch.Tensor, note: str = "") -> str:
        x_hat = x_hat.unsqueeze(0).to(device).clamp(0, 1)
        return f"{psnr(x, x_hat).item():.2f} dB, LPIPS {lpips_dist(x, x_hat, lpips_net).item():.3f}{note}"

    rows = []
    if args.with_a:
        a_df = pd.read_csv(resolve(args.out_root, args.a_csv))
        lost_img = mean_image(kodak_mean(images), *img.shape[-2:])
        outs = send_a(img, args.snrs, a_df, lost_img, args.c, device)
        rows.append((A_RUN, [(rec, subtitle(rec, "\nlost" if lost else "")) for rec, lost in outs]))
    for run in args.runs:
        model, _ = load_run(args.out_root, run, device)
        outs = []
        for snr in args.snrs:
            torch.manual_seed(1000 * 0 + int(snr * 10))   # repeat-0 protocol of eval_kodak.py
            rec = model(x, snr).clamp(0, 1)[0].cpu()
            outs.append((rec, subtitle(rec)))
        rows.append((run, outs))

    out_path = resolve(args.out_root, args.out)
    draw(rows, img, args.snrs, None, out_path)
    if args.crop:
        stem, ext = os.path.splitext(out_path)
        draw(rows, img, args.snrs, args.crop, f"{stem}_crop{ext}")


if __name__ == "__main__":
    main()
