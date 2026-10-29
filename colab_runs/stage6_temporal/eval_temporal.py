"""
STEP 6 (video, temporal coding): evaluate B and C on UVG clips with keyframes plus residual updates.

Same data, budget, metrics and CSV format as eval_video.py (read its docstring for the metrics, in
particular tpsnr); here the frames of a clip are no longer sent independently. The latent of every
frame is computed once (it does not depend on the SNR), then sent with the scheme of
semcom/temporal.py for each configuration (gop, p): a keyframe every `gop` frames (k symbols) and,
in between, the fraction p of the 4x4 latent blocks whose residual is largest (plus the side
information that locates them). Clips are independent (state resets at the first frame of each clip).
Configuration (1, 1.0) is always evaluated first: every frame is a keyframe, so its results must
equal those of eval_video.py bit for bit. The block indices and the gain are assumed received
without error and charged at the Shannon rate, like A-ideal (see semcom/temporal.py).

Fairness: for each SNR and repeat r the generator is seeded with 1000 * r + int(snr * 10) and one
standard normal tensor per consecutive batch of --batch frames is drawn, in the order of
eval_video.run_model. These draws are made once and shared by every configuration and every run, so
the comparison between configurations (and between B and C) is paired.

Extra metric `symbols`: mean number of complex symbols spent per frame (side information included).
Divide by k to get the rate relative to frame-by-frame transmission.

Outputs:
  --out         summary CSV, columns of eval_video.py plus gop and p (datasets `uvg` and `uvg_<clip>`).
  --frames_out  per-frame CSV, columns of eval_video.py plus gop and p, only for --frames_snrs.

Example:
  python eval_temporal.py --runs B_div2k_c8_rand C_div2k_c8_rand \
                          --out results/uvg_temporal.csv --frames_out results/uvg_temporal_frames.csv
"""
import argparse
import csv
import os

import numpy as np
import torch

from eval_separated import Evaluator, budget_k
from eval_sweep import load_run, train_snr_label
from eval_video import FIELDS, FRAME_FIELDS, make_frame_rows, make_rows, pass_values
from semcom.channel import power_normalize
from semcom.paths import data_dir, resolve
from semcom.temporal import transmit_clip
from semcom.uvg import UVG_CLIPS, UVG_SIZE, load_uvg


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="B/C names of folders in <out_root>/runs/")
    p.add_argument("--gops", type=int, nargs="+", default=[4, 12, 60], help="keyframe periods")
    p.add_argument("--ps", type=float, nargs="+", default=[0, 0.05, 0.1, 0.2, 0.4, 0.7, 1],
                   help="fraction of the latent blocks sent in a P-frame")
    p.add_argument("--clips", nargs="+", default=list(UVG_CLIPS), help="UVG clips, sent in this order")
    p.add_argument("--n_frames", type=int, default=60, help="frames per clip (the first ones)")
    p.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 20])
    p.add_argument("--repeats", type=int, default=2, help="noise realizations per frame")
    p.add_argument("--c", type=int, default=8, help="k = c * H * W / 32 symbols per frame (c = 8: ratio 1/12)")
    p.add_argument("--batch", type=int, default=12, help="frames per model call (as in eval_video.py)")
    p.add_argument("--frames_snrs", type=float, nargs="+", default=[0],
                   help="SNRs for which per-frame values are written to --frames_out")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--out", required=True, help="summary CSV, relative paths are under out_root")
    p.add_argument("--frames_out", required=True, help="per-frame CSV, relative paths are under out_root")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def clip_slices(clip_ids: list) -> list:
    """Slice of the frame list of each clip (clips are contiguous)."""
    out, start = [], 0
    for i in range(1, len(clip_ids) + 1):
        if i == len(clip_ids) or clip_ids[i] != clip_ids[start]:
            out.append(slice(start, i))
            start = i
    return out


def encode(model, ev: Evaluator, batch: int) -> torch.Tensor:
    """Power-normalized latents (N, c, H, W) of all frames, in consecutive batches (as model.forward)."""
    return torch.cat([power_normalize(model.encoder(torch.cat(ev.x[b:b + batch])))
                      for b in range(0, len(ev.x), batch)])


def draw_noise(z: torch.Tensor, snr: float, r: int, batch: int) -> torch.Tensor:
    """Noise (N, c, H, W) of one (SNR, repeat): the draws of eval_video.run_model, batch by batch."""
    torch.manual_seed(1000 * r + int(snr * 10))
    return torch.cat([torch.randn(z[b:b + batch].shape, dtype=z.dtype, device=z.device)
                      for b in range(0, len(z), batch)])


def run_config(model, ev: Evaluator, refs: list, z: torch.Tensor, noise: torch.Tensor, snr: float, gop: int,
               p: float, slices: list, batch: int, frames: list, clip_ids: list) -> dict:
    """One pass of one configuration: transmit each clip, decode, score. Returns metric -> array (N,)."""
    y, symbols = [], []
    for s in slices:
        y_clip, sym = transmit_clip(z[s], noise[s], snr, gop, p)
        y.append(y_clip)
        symbols += sym
    y = torch.cat(y)
    per_frame, x_hat = [], []
    for b, ref in zip(range(0, len(frames), batch), refs):
        x = torch.cat(ev.x[b:b + batch])
        out = model.decoder(y[b:b + batch])
        scores = ev.metrics.per_image(x, out, ref)
        per_frame += [{m: float(v[j]) for m, v in scores.items()} for j in range(len(x))]
        x_hat += list(out.clamp(0, 1).cpu())
    for score, n in zip(per_frame, symbols):
        score["symbols"] = float(n)
    return pass_values(per_frame, x_hat, frames, clip_ids)


@torch.no_grad()
def main() -> None:
    args = get_args()
    device = args.device
    images = load_uvg(data_dir(args.out_root, args.data_root), args.clips, args.n_frames, UVG_SIZE)
    names = [n for n, _ in images]
    clip_ids = [n.split("/")[0] for n in names]
    frames = [img for _, img in images]
    size_hw = tuple(frames[0].shape[-2:])
    assert all(tuple(f.shape[-2:]) == size_hw for f in frames), "frames do not share one size"
    assert size_hw[0] % 4 == 0 and size_hw[1] % 4 == 0, f"frame size {size_hw} not divisible by 4"
    k = budget_k(args.c, *size_hw)
    print(f"{len(frames)} frames of {len(args.clips)} clips, c = {args.c}, k = {k} symbols per frame, device {device}")

    configs = [(1, 1.0)] + [(g, p) for g in args.gops for p in args.ps]
    slices = clip_slices(clip_ids)
    ev = Evaluator(images, device)
    refs = [ev.metrics.reference(torch.cat(ev.x[b:b + args.batch])) for b in range(0, len(frames), args.batch)]
    frames_snrs = [s for s in args.frames_snrs if s in args.snrs]
    rows, frame_rows = [], []

    for run in args.runs:
        model, cfg = load_run(args.out_root, run, device)
        assert cfg["c"] == args.c, f"{run} has c = {cfg['c']}, not {args.c}: the budget k would differ from A"
        info = {"system": cfg.get("system"), "c": cfg["c"], "ratio": f"1/{96 // cfg['c']}",
                "channel": cfg["channel"], "train_snr": train_snr_label(cfg)}
        z = encode(model, ev, args.batch)   # latents do not depend on the SNR
        for snr in args.snrs:
            passes = {conf: [] for conf in configs}
            for r in range(args.repeats):
                noise = draw_noise(z, snr, r, args.batch)   # shared by every configuration
                for gop, p in configs:
                    passes[(gop, p)].append(run_config(model, ev, refs, z, noise, snr, gop, p, slices,
                                                       args.batch, frames, clip_ids))
            for gop, p in configs:
                vals = {m: np.stack([ps[m] for ps in passes[(gop, p)]]) for m in passes[(gop, p)][0]}
                extra = {"gop": gop, "p": p}
                rows += [{**row, **extra} for row in make_rows(run, info, snr, vals, clip_ids, args.clips)]
                if snr in frames_snrs:
                    frame_rows += [{**row, **extra} for row in make_frame_rows(run, info["system"], snr, vals, names)]
                print(f"{run:25s} SNR {snr:5.1f} dB gop {gop:3d} p {p:4.2f} | psnr {np.mean(vals['psnr']):6.2f}"
                      f" | tpsnr {np.nanmean(vals['tpsnr']):6.2f} | symbols/k {np.mean(vals['symbols']) / k:5.3f}")

    for path, fields, data in [(args.out, FIELDS + ["gop", "p"], rows),
                               (args.frames_out, FRAME_FIELDS + ["gop", "p"], frame_rows)]:
        out_path = resolve(args.out_root, path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
        print(f"saved {len(data)} rows to {out_path}")


if __name__ == "__main__":
    main()
