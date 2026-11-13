"""
Results figures of the IEEE article, built from the committed result CSVs only (stage*_results/).

Run from the repo root:  python article/make_result_figures.py            (all figures)
                         python article/make_result_figures.py --only R4  (one figure)
Outputs go to article/figures/ (vector PDF, R6 is a JPEG). A PNG preview of each figure is also written
to --preview_dir (outside the repo) so the figures can be looked at.

Figures and sources
  R1_cifar_mismatch    (1 col)  CIFAR B, PSNR vs test SNR, fixed training SNR 1/10/20 dB vs U[0,20]
                                stage2_results/results/cifar_B_mismatch_last.csv
  R2_cifar_bc          (2 col)  CIFAR B vs C, c=8 and c=16: PSNR, LPIPS, H2 agreement (percent in the CSV)
                                stage2_results/results/cifar_BC_bandwidth.csv
  R3_cifar_lambda      (1 col)  H2 agreement gain of C over B (points) for several lambda_s
                                (a) cifar_BC_bandwidth.csv + cifar_C_ablation_s0.csv (gain over B_cifar_c8_rand)
                                (b) cifar_C_dose_lambda_s.csv (gain over B_tune)
  R4_kodak_fidelity    (2 col)  Kodak PSNR and MS-SSIM: A-ideal, A-practical, B, C
                                stage3_results/results/kodak_A_ideal.csv, kodak_A_practical.csv,
                                stage4_results/results/kodak_BC.csv
  R5_kodak_semantic    (2 col)  Kodak LPIPS, CLIP, EfficientNet-B0 agreement (+ C with lambda_s=0.01)
                                same files + stage4_results/results/kodak_C_s0.01.csv
  R6_kodak_grid.jpg             JPEG copy of stage4_results/figures/kodak_visual_grid.png (not plotted)
  R7_uvg               (2 col)  UVG (3 clips pooled) PSNR, LPIPS, CLIP, tPSNR vs SNR
                                stage5_results/results/uvg_A.csv, uvg_BC.csv
  R8_uvg_frames        (1 col)  per-frame PSNR at 1.5 dB, 3 clips concatenated
                                stage5_results/results/uvg_frames.csv
  R9_temporal_rate     (2 col)  temporal scheme: PSNR / tPSNR vs symbols per frame / k at 0, 5, 10, 20 dB
                                stage6_results/results/uvg_fbf.csv, uvg_temporal.csv
                                (data logic of colab_runs/stage6_temporal/plot_temporal.py --kind rate)
  R10_temporal_frames  (1 col)  per-frame PSNR at 0 dB: frame-by-frame B at k and k/4 vs temporal B N=12 p=0.1
                                stage6_results/results/uvg_temporal_frames.csv, uvg_fbf_c2_frames.csv

Colours (consistent across figures, colour-blind safe, Okabe-Ito based)
  A-ideal black; A-practical best dark grey; A MCS curves thin light grey; B blue; C vermillion;
  C lambda_s=0.01 orange dashed. Other families:
  R1  train SNR 1 dB green, 10 dB reddish purple, 20 dB sky blue, U[0,20] = B blue.
  R3  lambda_s = 0 purple dashed, 3e-5 light red, 1e-4 red, 3e-4 dark red.
  R9/R10 temporal B: N=4/12/60 light/mid/dark blue; frame-by-frame B black squares (R9) / black (R10);
         frame-by-frame B at k/4 in green (R10); temporal C N=12 dashed red.
"""
import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "article", "figures")
COL1, COL2 = 3.5, 7.16

# ----------------------------------------------------------------------------------------------
# All visible text
# ----------------------------------------------------------------------------------------------
TEXT: Dict[str, str] = {
    "snr": "Test SNR (dB)",
    "psnr": "PSNR (dB)",
    "ms_ssim": "MS-SSIM",
    "lpips_low": "LPIPS (lower is better)",
    "clip": "CLIP cosine similarity",
    "effb0": "EfficientNet-B0 top-1 agreement (%)",
    "h2": "H2 agreement (%)",
    "tpsnr": "tPSNR (dB, higher is steadier)",
    "h2_gain": "H2 agreement gain (points)",
    "frame_psnr": "PSNR (dB)",
    "frame": "Frame index (3 clips concatenated)",
    "rate": "Symbols per frame / k",
    "A-ideal": "A-ideal",
    "A-best": "A-practical (best MCS)",
    "A-each": "A-practical, each MCS",
    "B": "B (MSE)",
    "C": "C (MSE+LPIPS)",
    "C-s001": r"C, $\lambda_s$=0.01",
    "B8": "B, c=8", "C8": "C, c=8", "B16": "B, c=16", "C16": "C, c=16",
    "p_a": "(a) PSNR", "p_b": "(b) LPIPS", "p_c": "(c) H2 agreement",
    "k_a": "(a) PSNR", "k_b": "(b) MS-SSIM",
    "s_a": "(a) LPIPS", "s_b": "(b) CLIP", "s_c": "(c) EfficientNet-B0",
    "u_a": "(a) PSNR", "u_b": "(b) LPIPS", "u_c": "(c) CLIP", "u_d": "(d) tPSNR",
    "r3_a": r"(a) final runs, gain over B", "r3_b": r"(b) tuning runs, gain over B$_\mathrm{tune}$",
    "l0": r"$\lambda_s=0$", "l3e5": r"$\lambda_s=3\times10^{-5}$",
    "l1e4": r"$\lambda_s=10^{-4}$", "l3e4": r"$\lambda_s=3\times10^{-4}$",
    "tr1": "train 1 dB", "tr10": "train 10 dB", "tr20": "train 20 dB", "trrand": r"train U[0,20] dB",
    "B-fbf": "B, frame by frame", "C-fbf": "C, frame by frame",
    "B-fbf-k": "B, frame by frame (k)", "B-fbf-k4": "B, frame by frame (k/4)",
    "B-N12": "B, temporal N=12, p=0.1", "C-N12": "C, N=12",
    "snr_title": "{} dB",
}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3,
    "grid.color": "0.85", "grid.linewidth": 0.4, "axes.grid": True, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
    "pdf.fonttype": 42,
})

# Colours
BLACK, DGREY, LGREY = "black", "0.30", "0.72"
BLUE, RED, ORANGE = "#0072B2", "#D55E00", "#E69F00"
BLUES = {4: "#9ECAE1", 12: "#4292C6", 60: "#08306B"}

SCRATCH_PREVIEW = r"C:\Users\LENOVO\AppData\Local\Temp\claude\C--Users-LENOVO-Desktop-learned-semantic-communication\cdcd16c5-205d-4d30-ad7c-9cd0d779b6fd\scratchpad\previews"

LOG: List[Tuple[str, str, str, int]] = []      # (figure, run, metric, n points)
SPOT: Dict[str, float] = {}


def read(path: str, **kw) -> pd.DataFrame:
    return pd.read_csv(os.path.join(ROOT, path), **kw)


def curve(df: pd.DataFrame, run: str, metric: str, fig: str, dataset: Optional[str] = None) -> pd.Series:
    """Mean metric of one run against test SNR (sorted), and log it."""
    d = df[(df["run"] == run) & (df["metric"] == metric)]
    if dataset is not None:
        d = d[d["dataset"] == dataset]
    s = d.set_index("test_snr")["mean"].sort_index()
    assert len(s) > 0 and s.index.is_unique, (run, metric)
    LOG.append((fig, run, metric, len(s)))
    return s


def save(fig: plt.Figure, name: str, preview_dir: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    os.makedirs(preview_dir, exist_ok=True)
    fig.savefig(os.path.join(preview_dir, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def shared_legend(fig: plt.Figure, ax: plt.Axes, ncol: int, handles=None, labels=None) -> None:
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
               borderaxespad=0.2)


# ----------------------------------------------------------------------------------------------
# CIFAR
# ----------------------------------------------------------------------------------------------
def fig_r1(pd_: str) -> None:
    df = read("stage2_results/results/cifar_B_mismatch_last.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    spec = [("B_cifar_c8_snr1", "tr1", "#009E73", 1), ("B_cifar_c8_snr10", "tr10", "#CC79A7", 10),
            ("B_cifar_c8_snr20", "tr20", "#56B4E9", 20), ("B_cifar_c8_rand", "trrand", BLUE, None)]
    for run, key, col, tr in spec:
        s = curve(df, run, "psnr", "R1")
        ax.plot(s.index, s.values, color=col, label=TEXT[key])
        if tr is not None:     # marker at the training SNR (not on the 2.5 dB grid: linear interpolation)
            ax.plot([tr], [np.interp(tr, s.index, s.values)], "o", color=col, ms=4.5, mec="white", mew=0.5, zorder=3)
    ax.set_xlabel(TEXT["snr"]); ax.set_ylabel(TEXT["psnr"])
    ax.legend(loc="lower right")
    save(fig, "R1_cifar_mismatch", pd_)


def fig_r2(pd_: str) -> None:
    df = read("stage2_results/results/cifar_BC_bandwidth.csv")
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.1))
    spec = [("B_cifar_c8_rand", "B8", BLUE, "-"), ("C_cifar_c8_rand", "C8", RED, "-"),
            ("B_cifar_c16_rand", "B16", BLUE, "--"), ("C_cifar_c16_rand", "C16", RED, "--")]
    for ax, metric, ttl, yl in zip(axes, ["psnr", "lpips", "agree_h2"], ["p_a", "p_b", "p_c"],
                                   [TEXT["psnr"], TEXT["lpips_low"], TEXT["h2"]]):
        for run, key, col, ls in spec:
            s = curve(df, run, metric, "R2")   # agree_h2 is already in percent in the CSV
            ax.plot(s.index, s.values, color=col, ls=ls, label=TEXT[key])
        ax.set_title(TEXT[ttl]); ax.set_xlabel(TEXT["snr"]); ax.set_ylabel(yl)
    shared_legend(fig, axes[0], 4)
    fig.tight_layout(w_pad=0.8)
    save(fig, "R2_cifar_bc", pd_)


def gain(df_c: pd.DataFrame, run_c: str, df_b: pd.DataFrame, run_b: str, fig: str) -> pd.Series:
    c = curve(df_c, run_c, "agree_h2", fig)
    b = curve(df_b, run_b, "agree_h2", fig)
    common = c.index.intersection(b.index)
    return c.loc[common] - b.loc[common]


def fig_r3(pd_: str) -> None:
    bc = read("stage2_results/results/cifar_BC_bandwidth.csv")
    s0 = read("stage2_results/results/cifar_C_ablation_s0.csv")
    dose = read("stage2_results/results/cifar_C_dose_lambda_s.csv")
    cols = {"l0": ("#CC79A7", "--"), "l3e5": ("#F4A582", "-"), "l1e4": (RED, "-"), "l3e4": ("#7F2704", "-")}
    fig, axes = plt.subplots(2, 1, figsize=(COL1, 4.0), sharex=True)
    a, b = axes
    a_curves = [("l3e5", gain(bc, "C_cifar_c8_rand", bc, "B_cifar_c8_rand", "R3")),
                ("l0", gain(s0, "C_cifar_c8_rand_s0", bc, "B_cifar_c8_rand", "R3"))]
    b_curves = [("l3e5", gain(dose, "C_tune_p0.03_s3e-05", dose, "B_tune", "R3")),
                ("l1e4", gain(dose, "C_tune_p0.03_s0.0001", dose, "B_tune", "R3")),
                ("l3e4", gain(dose, "C_tune_p0.03_s0.0003", dose, "B_tune", "R3"))]
    for ax, curves, ttl in [(a, a_curves, "r3_a"), (b, b_curves, "r3_b")]:
        for key, g in curves:
            ax.plot(g.index, g.values, color=cols[key][0], ls=cols[key][1], label=TEXT[key])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(TEXT[ttl]); ax.set_ylabel(TEXT["h2_gain"])
    b.set_xlabel(TEXT["snr"])
    keys = ["l0", "l3e5", "l1e4", "l3e4"]
    handles = [plt.Line2D([], [], color=cols[k][0], ls=cols[k][1]) for k in keys]
    shared_legend(fig, a, 4, handles, [TEXT[k] for k in keys])
    fig.tight_layout(h_pad=0.8)
    save(fig, "R3_cifar_lambda", pd_)


# ----------------------------------------------------------------------------------------------
# Kodak
# ----------------------------------------------------------------------------------------------
def kodak_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (read("stage3_results/results/kodak_A_ideal.csv"), read("stage3_results/results/kodak_A_practical.csv"),
            read("stage4_results/results/kodak_BC.csv"), read("stage4_results/results/kodak_C_s0.01.csv"))


def draw_systems(ax: plt.Axes, fig: str, metric: str, ideal: pd.DataFrame, prac: pd.DataFrame, bc: pd.DataFrame,
                 c001: Optional[pd.DataFrame], dataset: str, each_mcs: bool, spot: str = "") -> None:
    if each_mcs:
        mcs = [r for r in prac["run"].unique() if r != "A-practical-best"]
        for i, r in enumerate(mcs):
            s = curve(prac, r, metric, fig, dataset)
            ax.plot(s.index, s.values, color=LGREY, lw=0.6, label=TEXT["A-each"] if i == 0 else None)
    spec = [(ideal, "A-ideal", BLACK, "-", "A-ideal"), (prac, "A-practical-best", DGREY, "-", "A-best"),
            (bc, "B_div2k_c8_rand", BLUE, "-", "B"), (bc, "C_div2k_c8_rand", RED, "-", "C")]
    if c001 is not None:
        spec.append((c001, "C_div2k_c8_rand_s0.01", ORANGE, "--", "C-s001"))
    for df, run, col, ls, key in spec:
        s = curve(df, run, metric, fig, dataset)
        ax.plot(s.index, s.values, color=col, ls=ls, label=TEXT[key])
        if spot:
            SPOT[f"{spot} {run} @0 dB"] = float(s.loc[0.0])


def fig_r4(pd_: str) -> None:
    ideal, prac, bc, _ = kodak_data()
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.4))
    draw_systems(axes[0], "R4", "psnr", ideal, prac, bc, None, "kodak", True, spot="Kodak PSNR")
    draw_systems(axes[1], "R4", "ms_ssim", ideal, prac, bc, None, "kodak", False)
    for ax, ttl, yl in zip(axes, ["k_a", "k_b"], [TEXT["psnr"], TEXT["ms_ssim"]]):
        ax.set_title(TEXT[ttl]); ax.set_xlabel(TEXT["snr"]); ax.set_ylabel(yl)
    shared_legend(fig, axes[0], 6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "R4_kodak_fidelity", pd_)


def fig_r5(pd_: str) -> None:
    ideal, prac, bc, c001 = kodak_data()
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.1))
    for ax, m, ttl, yl in zip(axes, ["lpips", "clip", "agree_effb0"], ["s_a", "s_b", "s_c"],
                              [TEXT["lpips_low"], TEXT["clip"], TEXT["effb0"]]):
        draw_systems(ax, "R5", m, ideal, prac, bc, c001, "kodak", False)
        ax.set_title(TEXT[ttl]); ax.set_xlabel(TEXT["snr"]); ax.set_ylabel(yl)
    shared_legend(fig, axes[0], 5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "R5_kodak_semantic", pd_)


def fig_r6(pd_: str) -> None:
    from PIL import Image
    src = os.path.join(ROOT, "stage4_results", "figures", "kodak_visual_grid.png")
    im = Image.open(src).convert("RGB")
    if im.width > 2400:
        im = im.resize((2400, round(im.height * 2400 / im.width)), Image.LANCZOS)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "R6_kodak_grid.jpg")
    im.save(out, quality=90)
    print(f"R6: {im.width}x{im.height} px, {os.path.getsize(out)} bytes")


# ----------------------------------------------------------------------------------------------
# UVG
# ----------------------------------------------------------------------------------------------
def fig_r7(pd_: str) -> None:
    a = read("stage5_results/results/uvg_A.csv")
    bc = read("stage5_results/results/uvg_BC.csv")
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.9))
    for ax, m, ttl, yl in zip(axes, ["psnr", "lpips", "clip", "tpsnr"], ["u_a", "u_b", "u_c", "u_d"],
                              [TEXT["psnr"], TEXT["lpips_low"], TEXT["clip"], TEXT["tpsnr"]]):
        draw_systems(ax, "R7", m, a, a, bc, None, "uvg", False, spot="UVG tPSNR" if m == "tpsnr" else "")
        ax.set_title(TEXT[ttl]); ax.set_xlabel(TEXT["snr"]); ax.set_ylabel(yl)
    SPOT.pop("UVG tPSNR A-practical-best @0 dB", None)
    shared_legend(fig, axes[0], 4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "R7_uvg", pd_)


def concat_axis(df: pd.DataFrame, clips: List[str]) -> Tuple[pd.DataFrame, Dict[str, Tuple[int, int]]]:
    """Add column x (1..180) = frame index with clips concatenated; return the span of each clip."""
    spans, off = {}, 0
    parts = []
    for c in clips:
        d = df[df["clip"] == c].copy()
        n = 60 if d.empty else int(d["frame"].max())
        d["x"] = d["frame"] + off
        spans[c] = (off + 1, off + n)
        off += n
        parts.append(d)
    return pd.concat(parts), spans


def decorate_clips(ax: plt.Axes, spans: Dict[str, Tuple[int, int]]) -> None:
    for i, (c, (lo, hi)) in enumerate(spans.items()):
        if i > 0:
            ax.axvline(lo - 0.5, color="0.4", lw=0.6)
        ax.text((lo + hi) / 2, 1.01, c, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0.5, max(h for _, h in spans.values()) + 0.5)


def fig_r8(pd_: str) -> None:
    df = read("stage5_results/results/uvg_frames.csv")
    df = df[(df["metric"] == "psnr") & (df["test_snr"] == 1.5) & (df["repeat"] == 0)]
    clips = ["Beauty", "Bosphorus", "Jockey"]
    df, spans = concat_axis(df, clips)
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    spec = [("A-ideal", BLACK, "A-ideal"), ("A-practical-best", DGREY, "A-best"),
            ("B_div2k_c8_rand", BLUE, "B"), ("C_div2k_c8_rand", RED, "C")]
    for run, col, key in spec:
        d = df[df["run"] == run].sort_values("x")
        assert len(d) == 180, (run, len(d))
        LOG.append(("R8", run, "psnr", len(d)))
        ax.plot(d["x"], d["value"], color=col, lw=0.8, label=TEXT[key])
    decorate_clips(ax, spans)
    ax.set_xlabel(TEXT["frame"]); ax.set_ylabel(TEXT["frame_psnr"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=2, columnspacing=0.8, handlelength=1.4)
    save(fig, "R8_uvg_frames", pd_)


# ----------------------------------------------------------------------------------------------
# Temporal
# ----------------------------------------------------------------------------------------------
TICKS = [2.0 ** -e for e in range(6, -1, -1)]   # 1/64 .. 1


def tick_label(x: float) -> str:
    return "1" if x == 1 else f"1/{round(1 / x)}"


def fig_r9(pd_: str) -> None:
    temporal = read("stage6_results/results/uvg_temporal.csv")
    fbf = read("stage6_results/results/uvg_fbf.csv")
    temporal, fbf = temporal[temporal["dataset"] == "uvg"], fbf[fbf["dataset"] == "uvg"]
    snrs, H, W = [0.0, 5.0, 10.0, 20.0], 288, 512
    fig, axes = plt.subplots(2, 4, figsize=(COL2, 3.9), sharex=True)
    for row, metric in enumerate(["psnr", "tpsnr"]):
        for col, snr in enumerate(snrs):
            ax = axes[row, col]
            t, f = temporal[temporal["test_snr"] == snr], fbf[fbf["test_snr"] == snr]
            piv = t.pivot_table(index=["run", "gop", "p"], columns="metric", values="mean")
            kb, kc = piv.loc[("B_div2k_c8_rand", 1, 1.0), "symbols"], piv.loc[("C_div2k_c8_rand", 1, 1.0), "symbols"]
            assert kb == kc
            k = kb
            assert k == 8 * H * W / 32, k      # c=8 costs k symbols, so c * H * W / 32 / k is the relative rate
            d = f[f["run"].isin(["B_div2k_c2_rand", "B_div2k_c4_rand"]) & (f["metric"] == metric)]
            xs = list(d["c"] * H * W / 32 / k) + [1.0]
            ys = list(d["mean"]) + [piv.loc[("B_div2k_c8_rand", 1, 1.0), metric]]
            o = np.argsort(xs)
            ax.plot(np.array(xs)[o], np.array(ys)[o], "s-", color=BLACK, ms=3.5, label=TEXT["B-fbf"])
            LOG.append(("R9", f"B_div2k_c{{2,4,8}}_rand fbf @{snr:g}dB", metric, len(xs)))
            for gop in [4, 12, 60]:
                g = piv.xs(("B_div2k_c8_rand", gop), level=("run", "gop")).sort_values("symbols")
                ax.plot(g["symbols"] / k, g[metric], "o-", ms=3, color=BLUES[gop], label=f"B, N={gop}")
                LOG.append(("R9", f"B_div2k_c8_rand N={gop} @{snr:g}dB", metric, len(g)))
            g = piv.xs(("C_div2k_c8_rand", 12), level=("run", "gop")).sort_values("symbols")
            ax.plot(g["symbols"] / k, g[metric], "o--", ms=3, color=RED, label=TEXT["C-N12"])
            LOG.append(("R9", f"C_div2k_c8_rand N=12 @{snr:g}dB", metric, len(g)))
            ax.plot([1.0], [piv.loc[("C_div2k_c8_rand", 1, 1.0), metric]], "*", ms=8, color=RED,
                    mec="white", mew=0.4, label=TEXT["C-fbf"])
            LOG.append(("R9", f"C_div2k_c8_rand gop 1 @{snr:g}dB", metric, 1))
            ax.set_xscale("log", base=2)
            ax.set_xticks(TICKS)
            ax.set_xticklabels([tick_label(x) for x in TICKS], fontsize=6)
            ax.minorticks_off()
            ax.set_xlim(TICKS[0] * 0.85, 1.15)
            if row == 0:
                ax.set_title(TEXT["snr_title"].format(f"{snr:g}"))
            if row == 1:
                ax.set_xlabel(TEXT["rate"])
            if col == 0:
                ax.set_ylabel(TEXT["psnr"] if metric == "psnr" else TEXT["tpsnr"])
    shared_legend(fig, axes[0, 0], 6)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, "R9_temporal_rate", pd_)


def fig_r10(pd_: str) -> None:
    tf = read("stage6_results/results/uvg_temporal_frames.csv",
              usecols=["run", "clip", "frame", "test_snr", "repeat", "metric", "value", "gop", "p"])
    tf = tf[(tf["metric"] == "psnr") & (tf["test_snr"] == 0.0) & (tf["repeat"] == 0)]
    c2 = read("stage6_results/results/uvg_fbf_c2_frames.csv")
    c2 = c2[(c2["metric"] == "psnr") & (c2["test_snr"] == 0.0) & (c2["repeat"] == 0)]
    clips = ["Beauty", "Bosphorus", "Jockey"]
    assert tf["frame"].min() == 1                        # frames are 1-based
    series = [
        (tf[(tf["run"] == "B_div2k_c8_rand") & (tf["gop"] == 1) & np.isclose(tf["p"], 1.0)],
         "B-fbf-k", BLACK, "B_div2k_c8_rand gop1"),
        (tf[(tf["run"] == "B_div2k_c8_rand") & (tf["gop"] == 12) & np.isclose(tf["p"], 0.1)],
         "B-N12", BLUE, "B_div2k_c8_rand N=12 p=0.1"),
        (c2[c2["run"] == "B_div2k_c2_rand"], "B-fbf-k4", "#009E73", "B_div2k_c2_rand"),
    ]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    spans: Dict[str, Tuple[int, int]] = {}
    for d, key, col, name in series:
        d, spans = concat_axis(d, clips)
        d = d.sort_values("x")
        assert len(d) == 180, (name, len(d))
        LOG.append(("R10", name, "psnr", len(d)))
        ax.plot(d["x"], d["value"], color=col, lw=0.8, label=TEXT[key])
        SPOT[f"PSNR 0 dB {name} (mean over 180 frames)"] = float(d["value"].mean())
    for c, (lo, hi) in spans.items():       # keyframes of N=12 inside each clip (frames 1, 13, 25, ...)
        for fr in range(1, hi - lo + 2, 12):
            ax.axvline(lo - 1 + fr, color="0.5", alpha=0.25, lw=0.5, zorder=0)
    decorate_clips(ax, spans)
    ax.set_xlabel(TEXT["frame"]); ax.set_ylabel(TEXT["frame_psnr"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=2, columnspacing=0.8, handlelength=1.4)
    save(fig, "R10_temporal_frames", pd_)
    # Summary quantities quoted in the caption
    t = read("stage6_results/results/uvg_temporal.csv")
    t = t[(t["dataset"] == "uvg") & (t["run"] == "B_div2k_c8_rand") & (t["test_snr"] == 0.0)]
    k = t[(t["gop"] == 1) & (t["metric"] == "symbols")]["mean"].iloc[0]
    sel = (t["gop"] == 12) & np.isclose(t["p"], 0.1)
    rate = t[sel & (t["metric"] == "symbols")]["mean"].iloc[0] / k
    SPOT["temporal B N=12 p=0.1 0 dB PSNR (summary CSV)"] = float(t[sel & (t["metric"] == "psnr")]["mean"].iloc[0])
    SPOT["temporal B N=12 p=0.1 0 dB rate (symbols/k)"] = float(rate)


# ----------------------------------------------------------------------------------------------
FIGS = {"R1": fig_r1, "R2": fig_r2, "R3": fig_r3, "R4": fig_r4, "R5": fig_r5, "R6": fig_r6,
        "R7": fig_r7, "R8": fig_r8, "R9": fig_r9, "R10": fig_r10}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="build one figure, e.g. R4")
    p.add_argument("--preview_dir", default=SCRATCH_PREVIEW, help="where PNG previews go (outside the repo)")
    a = p.parse_args()
    for name, fn in FIGS.items():
        if a.only is None or a.only == name:
            fn(a.preview_dir)
    print("\n== plotted (figure, run, metric, n points)")
    for row in LOG:
        print(row)
    print("\n== spot values")
    for k_, v in SPOT.items():
        print(f"{k_}: {v:.4f}")


if __name__ == "__main__":
    main()
