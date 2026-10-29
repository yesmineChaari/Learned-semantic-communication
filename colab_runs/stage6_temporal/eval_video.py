"""
STEP 5 (video, frame by frame): evaluate A, B and C on UVG clips.

Each frame is sent independently, exactly like a Kodak image (no temporal coding), so the protocol
is that of eval_kodak.py and eval_separated.py: same symbol budget k = c * H * W / 32 per frame for
every system (36,864 at 512x288, c = 8), same seeded noise (for each SNR and repeat r the generator
is seeded with 1000 * r + int(snr * 10) and the frames are then sent in order: clips in --clips
order, frames in order), same metrics and same CSV format. Frames all have one size, so B and C
go through the model in consecutive batches of --batch frames (the same batches for every run, so
B and C see the same noise). All frames of one (MCS, SNR, repeat) go through the A-practical link
in ONE LinkSim.transmit call.

Systems:
  B, C (--runs)         trained DeepJSCC runs, weights of the last epoch.
  A-ideal               (--a_modes ideal) perfect reception of the best JPEG that fits k * log2(1 + SNR)
                        bits. Deterministic, so one pass (repeat 0).
  A-practical           (--a_modes practical) JPEG + 5G LDPC + QAM over AWGN for each MCS of --mcs, named
                        A-<MCS>, plus the envelope A-practical-best (at each SNR the MCS with the highest
                        mean PSNR over all frames, plus the metric best_mcs).
The JPEG choice, the lost frame rule (constant image of the mean colour of ALL loaded frames) and the
caches are those of eval_separated.py.

Metrics per (frame, repeat): psnr, ms_ssim, lpips, clip, agree_effb0 (KodakMetrics), tpsnr, and for A
also success, bpp and jpeg_quality (see eval_separated.py).
  tpsnr   temporal PSNR, a flicker measure. For frame t >= 2 of a clip, within the same (run, SNR,
          repeat): mse_t = mean(((x_hat_t - x_hat_{t-1}) - (x_t - x_{t-1}))^2) over all pixels and
          channels, tpsnr_t = 10 * log10(1 / mse_t) (100 dB if mse_t is 0). It compares the change
          between two consecutive reconstructed frames with the true change, so a reconstruction that
          flickers (errors that differ from frame to frame) scores low. Frame 1 of each clip has no
          value. Higher is steadier. It measures steadiness only, not quality: a frozen or constant
          output (e.g. every frame lost) has no flicker, so tpsnr is read together with psnr.

Outputs:
  --out         summary CSV, standard columns (run, system, c, ratio, channel, train_snr, test_snr,
                metric, mean, std, dataset). dataset is `uvg` (all frames and repeats, tpsnr over its
                frames 2..N) and `uvg_<clip>` for each clip. plots.py --dataset uvg draws the first.
  --frames_out  per-frame CSV in long format (run, system, clip, frame, test_snr, repeat, metric,
                value), only for the SNRs of --frames_snrs that are also in --snrs. Used by
                plot_video_frames.py.

Example:
  python eval_video.py --runs B_div2k_c8_rand C_div2k_c8_rand --a_modes ideal practical \
                       --out results/uvg_ABC.csv --frames_out results/uvg_ABC_frames.csv
"""
import argparse
import csv
import math
import os

import numpy as np
import torch

from eval_separated import BEST, Evaluator, budget_k
from eval_sweep import load_run, train_snr_label
from semcom.kodak import mean_image
from semcom.paths import data_dir, resolve
from semcom.separated import (MCS_TABLE, LinkSim, bytes_to_bits, bits_to_bytes, ideal_budget,
                              info_budget, jpeg_decode, jpeg_fit, jpeg_table, num_codewords)
from semcom.uvg import UVG_CLIPS, UVG_SIZE, load_uvg

METRICS = ["psnr", "ms_ssim", "lpips", "clip", "agree_effb0", "tpsnr"]
FIELDS = ["run", "system", "c", "ratio", "channel", "train_snr", "test_snr", "metric", "mean", "std", "dataset"]
FRAME_FIELDS = ["run", "system", "clip", "frame", "test_snr", "repeat", "metric", "value"]
TPSNR_CAP = 100.0


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[], help="B/C names of folders in <out_root>/runs/ (may be omitted)")
    p.add_argument("--a_modes", nargs="+", default=[], choices=["ideal", "practical"],
                   help="system A variants to evaluate (may be omitted)")
    p.add_argument("--mcs", nargs="+", default=list(MCS_TABLE), choices=list(MCS_TABLE),
                   help="MCS to evaluate (A-practical only)")
    p.add_argument("--clips", nargs="+", default=list(UVG_CLIPS), help="UVG clips, sent in this order")
    p.add_argument("--n_frames", type=int, default=60, help="frames per clip (the first ones)")
    p.add_argument("--snrs", type=float, nargs="+",
                   default=[-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25])
    p.add_argument("--repeats", type=int, default=2, help="noise realizations per frame (B, C and A-practical)")
    p.add_argument("--c", type=int, default=8, help="k = c * H * W / 32 symbols per frame (c = 8: ratio 1/12)")
    p.add_argument("--batch", type=int, default=12, help="frames per model call for B and C")
    p.add_argument("--frames_snrs", type=float, nargs="+", default=[0, 1.5, 5, 10],
                   help="SNRs for which per-frame values are written to --frames_out")
    p.add_argument("--qualities_max", type=int, default=100, help="JPEG table over qualities 1..qualities_max")
    p.add_argument("--out_root", default=".", help="root folder holding runs/, results/, data/ (e.g. on Google Drive)")
    p.add_argument("--data_root", default=None, help="dataset folder (default: <out_root>/data)")
    p.add_argument("--out", required=True, help="summary CSV, relative paths are under out_root")
    p.add_argument("--frames_out", required=True, help="per-frame CSV, relative paths are under out_root")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not a.runs and not a.a_modes:
        p.error("nothing to evaluate: give --runs and/or --a_modes")
    return a


def tpsnr(frames: list, x_hat: list, clip_ids: list) -> np.ndarray:
    """Temporal PSNR (N,) of one pass, NaN for the first frame of each clip. Images are (3,H,W) in [0,1]."""
    out = np.full(len(frames), np.nan)
    for t in range(1, len(frames)):
        if clip_ids[t] == clip_ids[t - 1]:
            mse = float(((x_hat[t] - x_hat[t - 1]) - (frames[t] - frames[t - 1])).pow(2).mean())
            out[t] = TPSNR_CAP if mse == 0 else min(TPSNR_CAP, 10 * math.log10(1 / mse))
    return out


def pass_values(per_frame: list, x_hat: list, frames: list, clip_ids: list) -> dict:
    """Metric -> array (N,) of one pass, from the per-frame score dicts and the reconstructed images."""
    vals = {m: np.array([s[m] for s in per_frame]) for m in per_frame[0]}
    vals["tpsnr"] = tpsnr(frames, x_hat, clip_ids)
    return vals


def run_model(model, snr: float, repeats: int, ev: Evaluator, refs: list, batch: int, frames: list,
              clip_ids: list) -> list:
    """B or C at one SNR: one pass_values dict per repeat, frames sent in consecutive batches of `batch`."""
    out = []
    for r in range(repeats):
        torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every system -> fair
        per_frame, x_hat = [], []
        for b, ref in zip(range(0, len(frames), batch), refs):
            x = torch.cat(ev.x[b:b + batch])
            y = model(x, snr)
            scores = ev.metrics.per_image(x, y, ref)
            per_frame += [{m: float(v[j]) for m, v in scores.items()} for j in range(len(x))]
            x_hat += list(y.clamp(0, 1).cpu())
        out.append(pass_values(per_frame, x_hat, frames, clip_ids))
    return out


def a_frame(ev: Evaluator, i: int, sent: tuple, got, size_hw: tuple):
    """Metrics, reconstruction and kind (intact, corrupted, lost) of frame i. sent = (jpeg, quality)
    or (None, None) if nothing fits; got = received bytes, None if nothing was sent."""
    jpeg, q = sent
    if jpeg is None:
        kind, scores, x_hat = "lost", ev.lost_image(i, size_hw), None
    elif got == jpeg:
        kind, scores, x_hat = "intact", ev.intact(i, q, jpeg, size_hw), jpeg_decode(jpeg, size_hw)
    else:
        x_hat = jpeg_decode(got, size_hw)   # tPSNR needs the image, so decoded again (cheap)
        kind, scores = ("lost", ev.lost_image(i, size_hw)) if x_hat is None else ("corrupted", ev.corrupted(i, x_hat))
    if x_hat is None:
        x_hat = mean_image(ev.mean, *size_hw)
    ok = kind != "lost"
    scores = {**scores, "success": 100.0 if ok else 0.0,
              "bpp": len(jpeg) * 8 / (size_hw[0] * size_hw[1]) if jpeg is not None else 0.0,
              "jpeg_quality": float(q) if jpeg is not None else 0.0}
    return scores, x_hat, kind


def run_ideal(ev: Evaluator, tables: list, k: int, snr: float, frames: list, clip_ids: list, size_hw: tuple):
    """A-ideal at one SNR: one pass, perfect reception of the best JPEG that fits. Returns (vals, kinds)."""
    per_frame, x_hat, kinds = [], [], []
    for i, table in enumerate(tables):
        sent = jpeg_fit(table, ideal_budget(k, snr))
        scores, img, kind = a_frame(ev, i, sent, sent[0], size_hw)
        per_frame.append(scores)
        x_hat.append(img)
        kinds.append(kind)
    return pass_values(per_frame, x_hat, frames, clip_ids), kinds


def run_practical(ev: Evaluator, sim: LinkSim, sent: list, bits, n_cw: int, snr: float, repeats: int,
                  frames: list, clip_ids: list, size_hw: tuple):
    """A-practical (one MCS) at one SNR: one pass_values dict per repeat, and the kinds of all passes."""
    send_idx = [i for i in range(len(sent)) if sent[i][0] is not None]
    out, kinds = [], []
    for r in range(repeats):
        torch.manual_seed(1000 * r + int(snr * 10))   # same noise for every system -> fair
        rx = sim.transmit(bits, snr) if send_idx else None
        got = {i: bits_to_bytes(rx[j * n_cw:(j + 1) * n_cw], len(sent[i][0])) for j, i in enumerate(send_idx)}
        per_frame, x_hat = [], []
        for i in range(len(sent)):
            scores, img, kind = a_frame(ev, i, sent[i], got.get(i), size_hw)
            per_frame.append(scores)
            x_hat.append(img)
            kinds.append(kind)
        out.append(pass_values(per_frame, x_hat, frames, clip_ids))
    return out, kinds


def stack(passes: list) -> dict:
    """Metric -> array (repeats, N) from a list of pass_values dicts."""
    return {m: np.stack([p[m] for p in passes]) for m in passes[0]}


def make_rows(run: str, info: dict, snr: float, vals: dict, clip_ids: list, clips: list) -> list:
    """Summary rows of one run at one SNR: for the dataset `uvg` and for each `uvg_<clip>`, one per metric.
    vals: metric -> array (repeats, N), NaN where undefined (tpsnr of the first frame of a clip)."""
    rows = []
    ids = np.array(clip_ids)
    for dataset, mask in [("uvg", np.ones(len(ids), dtype=bool))] + [(f"uvg_{c}", ids == c) for c in clips]:
        for metric, v in vals.items():
            v = v[:, mask]
            v = v[~np.isnan(v)]
            rows.append({"run": run, **info, "test_snr": snr, "metric": metric,
                         "mean": float(np.mean(v)), "std": float(np.std(v)), "dataset": dataset})
    return rows


def make_frame_rows(run: str, system: str, snr: float, vals: dict, names: list) -> list:
    """Per-frame rows (long format) of one run at one SNR, NaN values (no tpsnr) skipped."""
    rows = []
    for metric, v in vals.items():
        for r in range(v.shape[0]):
            for name, x in zip(names, v[r]):
                if not np.isnan(x):
                    clip, frame = name.split("/")
                    rows.append({"run": run, "system": system, "clip": clip, "frame": int(frame),
                                 "test_snr": snr, "repeat": r, "metric": metric, "value": float(x)})
    return rows


def a_info(c: int) -> dict:
    """System, c, ratio, channel and train_snr columns of system A."""
    return {"system": "A", "c": c, "ratio": f"1/{96 // c}", "channel": "awgn", "train_snr": ""}


def kind_counts(kinds: list) -> str:
    """Counts of intact, corrupted and lost frames, for the summary line."""
    return " ".join(f"{k} {kinds.count(k)}/{len(kinds)}" for k in ("intact", "corrupted", "lost"))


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

    ev = Evaluator(images, device)
    frames_snrs = [s for s in args.frames_snrs if s in args.snrs]
    results, infos = {}, {}   # results[(run, snr)] = vals of shape (repeats, N)

    for run in args.runs:
        model, cfg = load_run(args.out_root, run, device)
        assert cfg["c"] == args.c, f"{run} has c = {cfg['c']}, not {args.c}: the budget k would differ from A"
        infos[run] = {"system": cfg.get("system"), "c": cfg["c"], "ratio": f"1/{96 // cfg['c']}",
                      "channel": cfg["channel"], "train_snr": train_snr_label(cfg)}
        refs = [ev.metrics.reference(torch.cat(ev.x[b:b + args.batch])) for b in range(0, len(frames), args.batch)]
        for snr in args.snrs:
            results[(run, snr)] = stack(run_model(model, snr, args.repeats, ev, refs, args.batch, frames, clip_ids))
            print(f"{run:25s} test SNR {snr:6.1f} dB | " + " | ".join(
                f"{m} {np.nanmean(results[(run, snr)][m]):.3f}" for m in METRICS))

    if "ideal" in args.a_modes:
        tables = [jpeg_table(f, range(1, args.qualities_max + 1)) for f in frames]
        infos["A-ideal"] = a_info(args.c)
        for snr in args.snrs:
            vals, kinds = run_ideal(ev, tables, k, snr, frames, clip_ids, size_hw)
            results[("A-ideal", snr)] = stack([vals])   # deterministic: repeat 0 only
            print(f"A-ideal  SNR {snr:6.1f} dB | psnr {np.mean(vals['psnr']):6.2f} | tpsnr {np.nanmean(vals['tpsnr']):6.2f}"
                  f" | {kind_counts(kinds)}")

    if "practical" in args.a_modes:
        tables = tables if "ideal" in args.a_modes else [jpeg_table(f, range(1, args.qualities_max + 1)) for f in frames]
        for name in args.mcs:
            mcs = MCS_TABLE[name]
            sim = LinkSim(mcs, device)
            n_cw, info = num_codewords(k, mcs), mcs.info_per_cw   # asserts that the codewords fill k exactly
            sent = [jpeg_fit(t, info_budget(k, mcs)) for t in tables]
            bits = torch.cat([bytes_to_bits(s[0], n_cw * info, device).reshape(n_cw, info) for s in sent if s[0] is not None]) \
                if any(s[0] is not None for s in sent) else None
            run = f"A-{name}"
            infos[run] = a_info(args.c)
            for snr in args.snrs:
                passes, kinds = run_practical(ev, sim, sent, bits, n_cw, snr, args.repeats, frames, clip_ids, size_hw)
                results[(run, snr)] = stack(passes)
                print(f"{run:16s} SNR {snr:6.1f} dB | psnr {np.mean(results[(run, snr)]['psnr']):6.2f} | "
                      f"tpsnr {np.nanmean(results[(run, snr)]['tpsnr']):6.2f} | {kind_counts(kinds)}")

        names_mcs = list(MCS_TABLE)   # envelope: best mean PSNR at each SNR (the transmitter knows the SNR)
        infos[BEST] = a_info(args.c)
        best_mcs = {}
        for snr in args.snrs:
            best = max(args.mcs, key=lambda m: np.mean(results[(f"A-{m}", snr)]["psnr"]))
            results[(BEST, snr)] = results[(f"A-{best}", snr)]
            best_mcs[snr] = float(names_mcs.index(best))
            print(f"{BEST:16s} SNR {snr:6.1f} dB | best MCS {best} | psnr {np.mean(results[(BEST, snr)]['psnr']):6.2f}")

    rows, frame_rows = [], []
    for (run, snr), vals in results.items():
        rows += make_rows(run, infos[run], snr, vals, clip_ids, args.clips)
        if snr in frames_snrs:
            frame_rows += make_frame_rows(run, infos[run]["system"], snr, vals, names)
    if "practical" in args.a_modes:
        rows += [{"run": BEST, **a_info(args.c), "test_snr": snr, "metric": "best_mcs", "mean": v, "std": 0.0,
                  "dataset": "uvg"} for snr, v in best_mcs.items()]

    for path, fields, data in [(args.out, FIELDS, rows), (args.frames_out, FRAME_FIELDS, frame_rows)]:
        out_path = resolve(args.out_root, path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
        print(f"saved {len(data)} rows to {out_path}")


if __name__ == "__main__":
    main()
