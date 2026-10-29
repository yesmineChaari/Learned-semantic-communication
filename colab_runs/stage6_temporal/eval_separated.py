"""
STEP 3 (system A): evaluate the classical separated scheme (JPEG + 5G LDPC + QAM) on Kodak.

Same symbol budget as systems B and C: k = c * H * W / 32 complex symbols per image (98,304 at
c = 8 on Kodak, ratio 1/12), same seeded noise as eval_sweep.py, same CSV format, so plots.py
draws A, B and C together.

  --mode ideal      A-ideal: capacity-achieving code, budget k * log2(1 + SNR) bits, the JPEG of the
                    highest quality that fits is received perfectly. Deterministic (no channel
                    noise), so there are no repeats. An image whose JPEG does not fit even at
                    quality 1 is lost.
  --mode practical  A-practical: for each MCS of semcom.separated.MCS_TABLE the JPEG of the highest
                    quality that fits the MCS budget is protected by the 5G LDPC code, mapped to QAM,
                    sent over AWGN, demapped, decoded and JPEG-decoded. Runs are named A-<MCS>.
                    The envelope run A-practical-best keeps, at each SNR, the MCS with the highest
                    mean PSNR at that SNR (link adaptation: the transmitter must know the SNR) and
                    adds the metric best_mcs (index in MCS_TABLE order, std 0).

Lost image rule: if the JPEG does not fit, or the received bytes cannot be decoded to an image of the
right size, the receiver shows the mean colour of the Kodak images (kodak_mean) as a constant image.

Metrics per (image, repeat): psnr, ms_ssim, lpips, clip, agree_effb0 (KodakMetrics), plus success
(100 if the image is not lost, else 0), bpp (bits per pixel of the JPEG that was sent, 0 if nothing
fits) and jpeg_quality (0 if nothing fits). Mean and std are over all (image, repeat) values.

Speed: metrics of an intact JPEG depend only on (image, quality) and metrics of a lost image only
on the image, so both are cached; only corrupted-but-decodable JPEGs need a fresh metrics call. All
images of one (MCS, SNR, repeat) go through the link in ONE LinkSim.transmit call.

Example:
  python eval_separated.py --mode ideal --out results/kodak_A_ideal.csv
  python eval_separated.py --mode practical --mcs QPSK-1/2 64QAM-2/3 --repeats 10 \
                           --out results/kodak_A_practical.csv
"""
import argparse
import csv
import os

import numpy as np
import torch

from semcom.kodak import kodak_mean, load_kodak, mean_image
from semcom.kodak_metrics import KodakMetrics
from semcom.paths import data_dir, resolve
from semcom.separated import (MCS_TABLE, LinkSim, bytes_to_bits, bits_to_bytes, ideal_budget,
                              info_budget, jpeg_decode, jpeg_fit, jpeg_table, num_codewords)

METRICS = ["psnr", "ms_ssim", "lpips", "clip", "agree_effb0", "success", "bpp", "jpeg_quality"]
BEST = "A-practical-best"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["ideal", "practical"])
    p.add_argument("--mcs", nargs="+", default=list(MCS_TABLE), choices=list(MCS_TABLE),
                   help="MCS to evaluate (practical only)")
    p.add_argument("--snrs", type=float, nargs="+",
                   default=[-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25])
    p.add_argument("--repeats", type=int, default=10, help="noise realizations per image (practical only)")
    p.add_argument("--c", type=int, default=8, help="k = c * H * W / 32 symbols per image (c = 8: ratio 1/12)")
    p.add_argument("--n_images", type=int, default=24, help="Kodak images used (24 = all)")
    p.add_argument("--qualities_max", type=int, default=100, help="JPEG table over qualities 1..qualities_max")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--out", default=None, help="relative paths are under out_root (default results/kodak_A_<mode>.csv)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def budget_k(c, h, w):
    """Symbols per image k = c * H * W / 32, which must be an integer."""
    assert (c * h * w) % 32 == 0, f"c * H * W = {c * h * w} is not divisible by 32"
    return c * h * w // 32


class Evaluator:
    """Metrics of one received image with the caches described in the module docstring."""

    def __init__(self, images, device):
        self.device = device
        self.metrics = KodakMetrics(device)
        self.mean = kodak_mean(images)
        self.x = [img.unsqueeze(0).to(device) for _, img in images]   # batches of 1: two orientations
        self.refs = [self.metrics.reference(x) for x in self.x]
        self.clean = {}   # (image, quality) -> metrics of the intact JPEG
        self.lost = {}    # image -> metrics of the mean-colour image
        self.fresh_calls = 0

    def _score(self, i, x_hat):
        out = self.metrics.per_image(self.x[i], x_hat.to(self.device), self.refs[i])
        return {m: float(v[0]) for m, v in out.items()}

    def intact(self, i, q, data, size_hw):
        """Metrics of the JPEG received without error (computed once per image and quality)."""
        if (i, q) not in self.clean:
            self.clean[(i, q)] = self._score(i, jpeg_decode(data, size_hw).unsqueeze(0))
        return self.clean[(i, q)]

    def lost_image(self, i, size_hw):
        """Metrics of the replacement of a lost image (computed once per image)."""
        if i not in self.lost:
            self.lost[i] = self._score(i, mean_image(self.mean, *size_hw).unsqueeze(0))
        return self.lost[i]

    def corrupted(self, i, img):
        """Metrics of a decodable but corrupted JPEG (no cache: the bytes differ every time)."""
        self.fresh_calls += 1
        return self._score(i, img.unsqueeze(0))


def make_rows(run, c, snr, vals):
    """CSV rows (one per metric) of one run at one test SNR, from lists of per-(image, repeat) values."""
    rows = []
    for metric in METRICS:
        v = np.array(vals[metric])
        rows.append({"run": run, "system": "A", "c": c, "ratio": f"1/{96 // c}", "channel": "awgn",
                     "train_snr": "", "test_snr": snr, "metric": metric,
                     "mean": float(np.mean(v)), "std": float(np.std(v)), "dataset": "kodak"})
    return rows


def record(vals, scores, sent, size_hw, ok):
    """Append the metrics of one received image to vals. sent = (jpeg, quality) or (None, None)."""
    jpeg, q = sent
    for m, v in scores.items():
        vals[m].append(v)
    vals["success"].append(100.0 if ok else 0.0)
    vals["bpp"].append(len(jpeg) * 8 / (size_hw[0] * size_hw[1]) if jpeg is not None else 0.0)
    vals["jpeg_quality"].append(float(q) if jpeg is not None else 0.0)


def run_ideal(args, ev, tables, sizes, k):
    """A-ideal: perfect reception of the best JPEG that fits the Shannon budget."""
    rows = []
    for snr in args.snrs:
        vals = {m: [] for m in METRICS}
        qs, n_lost = [], 0
        for i, table in enumerate(tables):
            jpeg, q = jpeg_fit(table, ideal_budget(k, snr))
            if jpeg is None:
                scores, ok = ev.lost_image(i, sizes[i]), False
                n_lost += 1
            else:
                scores, ok = ev.intact(i, q, jpeg, sizes[i]), True
            record(vals, scores, (jpeg, q), sizes[i], ok)
            qs.append(q or 0)
        rows += make_rows("A-ideal", args.c, snr, vals)
        print(f"A-ideal  SNR {snr:6.1f} dB | psnr {np.mean(vals['psnr']):6.2f} | lost {n_lost}/{len(tables)} | "
              f"quality min/mean/max {min(qs)}/{np.mean(qs):.1f}/{max(qs)}")
    return rows


def run_practical(args, ev, tables, sizes, k, device):
    """A-practical: every MCS over the LDPC + QAM + AWGN link, then the best-MCS envelope."""
    rows, per_mcs = [], {}   # per_mcs[(name, snr)] = (rows, mean psnr)
    n = len(tables)
    for name in args.mcs:
        mcs = MCS_TABLE[name]
        sim = LinkSim(mcs, device)
        n_cw, info = num_codewords(k, mcs), mcs.info_per_cw
        sent = [jpeg_fit(t, info_budget(k, mcs)) for t in tables]
        send_idx = [i for i in range(n) if sent[i][0] is not None]
        bits = torch.cat([bytes_to_bits(sent[i][0], n_cw * info, device).reshape(n_cw, info) for i in send_idx]) \
            if send_idx else None
        for snr in args.snrs:
            vals = {m: [] for m in METRICS}
            n_intact = n_corrupt = n_lost = 0
            for r in range(args.repeats):
                torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every system -> fair
                rx = sim.transmit(bits, snr) if send_idx else None
                for j, i in enumerate(send_idx):
                    jpeg, q = sent[i]
                    got = bits_to_bytes(rx[j * n_cw:(j + 1) * n_cw], len(jpeg))
                    if got == jpeg:
                        scores, ok = ev.intact(i, q, jpeg, sizes[i]), True
                        n_intact += 1
                    else:
                        img = jpeg_decode(got, sizes[i])
                        if img is None:
                            scores, ok = ev.lost_image(i, sizes[i]), False
                            n_lost += 1
                        else:
                            scores, ok = ev.corrupted(i, img), True
                            n_corrupt += 1
                    record(vals, scores, sent[i], sizes[i], ok)
                for i in range(n):
                    if sent[i][0] is None:   # never fits: lost at every SNR
                        record(vals, ev.lost_image(i, sizes[i]), sent[i], sizes[i], False)
                        n_lost += 1
            run = f"A-{name}"
            per_mcs[(name, snr)] = (make_rows(run, args.c, snr, vals), float(np.mean(vals["psnr"])))
            rows += per_mcs[(name, snr)][0]
            tot = n * args.repeats
            print(f"{run:16s} SNR {snr:6.1f} dB | psnr {np.mean(vals['psnr']):6.2f} | "
                  f"intact {n_intact}/{tot} corrupted-decoded {n_corrupt}/{tot} lost {n_lost}/{tot}")

    names = list(MCS_TABLE)
    for snr in args.snrs:   # envelope: best mean PSNR at each SNR (the transmitter knows the SNR)
        best = max(args.mcs, key=lambda m: per_mcs[(m, snr)][1])
        for row in per_mcs[(best, snr)][0]:
            rows.append({**row, "run": BEST})
        rows.append({"run": BEST, "system": "A", "c": args.c, "ratio": f"1/{96 // args.c}", "channel": "awgn",
                     "train_snr": "", "test_snr": snr, "metric": "best_mcs",
                     "mean": float(names.index(best)), "std": 0.0, "dataset": "kodak"})
        print(f"{BEST:16s} SNR {snr:6.1f} dB | best MCS {best} | psnr {per_mcs[(best, snr)][1]:6.2f}")
    return rows


@torch.no_grad()
def main():
    args = get_args()
    device = args.device
    images = load_kodak(data_dir(args.out_root, args.data_root), args.n_images)
    sizes = [tuple(img.shape[-2:]) for _, img in images]
    ks = {budget_k(args.c, h, w) for h, w in sizes}
    assert len(ks) == 1, f"images do not share one budget k: {ks}"   # true for both Kodak orientations
    k = ks.pop()
    print(f"{len(images)} Kodak images, c = {args.c}, k = {k} symbols per image, device {device}")

    ev = Evaluator(images, device)
    tables = [jpeg_table(img, range(1, args.qualities_max + 1)) for _, img in images]   # independent of SNR
    if args.mode == "ideal":
        rows = run_ideal(args, ev, tables, sizes, k)
    else:
        rows = run_practical(args, ev, tables, sizes, k, device)
        print(f"fresh metric calls on corrupted JPEGs: {ev.fresh_calls}")

    out_path = resolve(args.out_root, args.out or f"results/kodak_A_{args.mode}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "system", "c", "ratio", "channel", "train_snr", "test_snr",
                                          "metric", "mean", "std", "dataset"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
