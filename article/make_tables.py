"""Build the experiment tables of the article from the committed result files.

Run from the repository root:  python article/make_tables.py

Every table is written twice to article/tables/: <name>.md (Markdown) and <name>.tex (LaTeX,
booktabs, bare tabular, ready to \\input). All numbers are read from stage*_results/ (configs, logs,
CSVs, console files) or from the frozen code in colab_runs/; nothing is typed in by hand, except the
few constants that only exist as code defaults, each of which cites its source next to its definition.
All text shown in the tables is gathered in the TEXT dictionary (switch the language there).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "article" / "tables"
CODE = ROOT / "colab_runs" / "stage6_temporal"  # last frozen code version, the one the article describes

# ---------------------------------------------------------------------------------------------
# All text of the tables (English). Keys are used by the builders below.
# ---------------------------------------------------------------------------------------------
TEXT = {
    # table 1
    "training_runs_title": "Training runs used in the article",
    "training_runs_headers": ["Run", "Stage", "System", "Dataset", "Train image size", "c", "k/n", "Train SNR (dB)",
                              "Loss", "Epochs", "Iterations", "Batch", "Final validation result", "Training time (h)",
                              "GPU"],
    "system_helper": "helper",
    "loss_mse": "MSE",
    "loss_ce": "cross-entropy",
    "loss_lpips": "{lp} LPIPS",
    "loss_sem_ce": "{ls} CE(H1)",
    "loss_sem_feat": "{ls} (1 - cos ResNet-50)",
    "snr_random": "U[{a}, {b}]",
    "crop": "{n}x{n} crops",
    "val_psnr": "{psnr:.2f} dB @ {snr:g} dB",
    "val_acc": "{acc:.2f} % test acc.",
    "gpu_colab": "Colab T4 (*)",
    "gpu_kaggle": "Kaggle T4 (*)",
    "dash": "-",
    "compact_title": "Training runs used in the article (compact)",
    "compact_headers": ["Run", "System", "Dataset", "c (k/n)", "Train SNR (dB)", "Loss", "Epochs", "Val PSNR",
                        "Hours"],
    "compact_notes": ["Compact view of training_runs: same rows and values, only the columns needed in the "
                      "article (val PSNR = last epoch, at the validation SNR shown; helpers: test accuracy)."],
    "training_runs_notes": [
        "(*) The GPU model is not printed in any committed log or config. The platform is certain (out_root of "
        "the config: Google Drive means Colab, /kaggle/working means Kaggle). The T4 is the GPU named in the "
        "notebook instructions (Colab: 'a Tesla T4'; Kaggle: accelerator 'GPU T4 x2', one GPU used by train.py) "
        "and is consistent with the epoch times; it is not verified run by run.",
        "Iterations = epochs x batches per epoch (drop_last: {cifar_train} // batch for CIFAR-10; "
        "{div2k_train} images x crops per image // batch for DIV2K, checked against the console line "
        "'iterations per epoch'; helpers have no drop_last, so ceil({cifar_train} / batch)).",
        "Final validation result: val PSNR of the last epoch at the validation SNR of the log (middle of the "
        "training range, or the fixed training SNR); CIFAR-10 helpers: test accuracy of the last epoch.",
        "Training time = sum of the 'seconds' column of log.csv (wall clock of each epoch including its "
        "validation). Set-up, downloads and the time lost in an interrupted session are not included, and a "
        "resumed run cannot be told from an uninterrupted one in the log. Every log has exactly one row per "
        "epoch and the per-epoch times are steady, so no restart shows in the numbers.",
        "{copies}",
    ],
    "copies_identical": "Stage 1 runs also appear in stage2_results/runs/: config.json and log.csv are "
                        "byte-identical in both copies (checked by the script); the stage 2 copy is read.",
    "copies_differ": "Stage 1 runs also appear in stage2_results/runs/ and the copies DIFFER ({names}): the "
                     "stage 2 copy is read.",
    # table 2
    "tuning_title": "Tuning of the loss weights of system C",
    "tuning_headers": ["Dataset", "Run", "lambda_p", "lambda_s", "Epochs", "Max PSNR drop vs B (dB)", "Mean LPIPS",
                       "Mean H1 agreement (%)", "Mean ResNet-50 feature distance", "Result", "Selected"],
    "ref": "reference B",
    "pass": "pass",
    "fail": "fail",
    "yes": "yes",
    "no": "no",
    "tuning_notes": [
        "A run passes when its PSNR is at most {max_drop:g} dB below the reference B run at every tuning SNR "
        "(0, 5, 10, 15, 20 dB), the default of tune_report.py (--max_drop).",
        "CIFAR-10: the last 5000 training images held out from training, 5 noise repeats; "
        "DIV2K: the 100 validation images (512x512 centre crops), 2 repeats. Never the test sets.",
        "Selected = the setting that was then trained in full (lambda_p and lambda_s of the config of "
        "{cifar_final} and {div2k_final}). The CSV flag 'selected' is not used because the stage 2 reports "
        "were made in sub-steps, each with its own winner (the rescaled grid also lists settings that appear "
        "in the lambda_s report; the first occurrence is kept).",
        "H1 agreement is measured with the network used in the C loss on CIFAR-10; the ResNet-50 distance "
        "(1 - cos of pooled features) with the network used in the C loss on DIV2K, so neither is an "
        "independent referee.",
    ],
    # table 3
    "common_title": "Settings shared by all systems and experiments",
    "common_headers": ["Group", "Setting", "Value"],
    "g_train": "Training",
    "g_channel": "Channel",
    "g_eval": "Evaluation",
    "g_nets": "Networks inside the loss or the referees",
    # table 4
    "channel_title": "Channel sanity check (check_channel.py)",
    "channel_headers": ["Check", "Target", "Measured", "Error"],
    "channel_notes": ["Output of check_channel.py run from colab_runs/stage6_temporal/ with a fixed seed "
                      "(torch.manual_seed(0)); raw output in channel_check.txt."],
    # table 5
    "link_title": "Validation of the system A link (LDPC n = {n}, QAM, AWGN)",
    "link_headers": ["MCS", "Modulation", "Code rate", "Spectral efficiency (bit/symbol)", "Shannon threshold (dB)",
                     "Measured threshold (dB)", "Gap (dB)"],
    "link_notes": ["Measured threshold = lowest SNR from which every higher SNR of the grid has BLER of at most "
                   "{bler:g} (grid {lo:g} to {hi:g} dB, step {step:g} dB, {n_cw} codewords per point); the script "
                   "checks it against the thresholds printed in A_check_separated.txt. Shannon threshold = "
                   "10 log10(2^eff - 1) with eff = bits per QAM symbol x code rate."],
    "ber_title": "Uncoded QPSK bit error rate, measured vs theory",
    "ber_headers": ["SNR (dB)", "Measured BER", "Theory BER", "Bits simulated", "Measured / theory"],
    "ber_notes": ["Theory = Q(sqrt(SNR)) printed by check_separated.py (section 3 of A_check_separated.txt)."],
    # table 6
    "gain_title": "Rate saving and quality gain of the temporal scheme (B, UVG, groups of N = {n} frames)",
    "gain_headers": ["SNR (dB)", "Saving k/4 (%)", "Saving k/2 (%)", "dPSNR k/4 (dB)",
                     "dPSNR k/2 (dB)", "dtPSNR k/4 (dB)", "dtPSNR k/2 (dB)"],
    "gain_not_reached": "n.r.",
    "gain_lower_bound": "†",
    "gain_notes": [
        "Run {run}, dataset uvg ({clips} clips pooled), groups of N = {n} frames. Rates are mean symbols per "
        "frame including side information; k is the full rate of the model (c = 8), k/2 and k/4 are the "
        "frame-by-frame B runs at c = 4 and c = 2.",
        "Saving = 1 - R_temporal / R_frame-by-frame, where R_temporal is the lowest temporal rate whose PSNR "
        "reaches the PSNR of frame-by-frame B at k/4 (resp. k/2), at the same test SNR. Positive means the "
        "temporal scheme needs fewer symbols.",
        "n.r. = not reached: no temporal point (any fraction p of updated blocks) attains the frame-by-frame "
        "PSNR of that rate.",
        "{lb} = lower bound on the saving: the lowest temporal point already exceeds the target PSNR "
        "(bound = upper in {csv}), so the true rate is lower and the true saving higher.",
        "dPSNR and dtPSNR = temporal minus frame-by-frame B at equal rate (k/4, k/2); positive favours the "
        "temporal scheme. Both curves are interpolated linearly in log2 of the rate, without extrapolation.",
    ],
    "gain_clips_title": "Rate saving at equal PSNR by clip and group size (B, UVG)",
    "gain_clips_headers": ["Set, N, quality target", "{snr} dB"],
    "gain_clips_row": "{label}, N = {n}, k/{d}",
    "gain_pooled": "All clips",
    "gain_clips_notes": [
        "Same measure and symbols as the rate_gain table: saving (%) at the frame-by-frame PSNR of k/4 or k/2; "
        "n.r. = not reached; {lb} = lower bound on the saving.",
        "Rows with N = {n_main} give the three clips separately; the other rows are the pooled uvg set "
        "({clips} clips) for the other group sizes of the CSV.",
    ],
}

# ---------------------------------------------------------------------------------------------
# Constants that only exist as code defaults (source cited for each one)
# ---------------------------------------------------------------------------------------------
CIFAR_TRAIN_IMAGES = 50000  # CIFAR-10 training set; train.py: '--holdout ... first 50000-N training images'
DIV2K_TRAIN_IMAGES = 800  # DIV2K train split; console line 'div2k: 800 train images (train)'
CIFAR_TEST_IMAGES, CIFAR_REPEATS = 2000, 5  # eval_sweep.py: --n_images default 2000, --repeats default 5
KODAK_IMAGES, KODAK_REPEATS = 24, 10  # eval_kodak.py: --n_images default 24, --repeats default 10
VIDEO_FRAMES_PER_CLIP, VIDEO_REPEATS = 60, 2  # eval_video.py / eval_temporal.py: --n_frames 60, --repeats 2
UVG_CLIPS = ("Beauty", "Bosphorus", "Jockey")  # semcom/uvg.py: UVG_CLIPS
UVG_HW = (288, 512)  # semcom/uvg.py: UVG_SIZE (H, W)
KODAK_HW = (512, 768)  # semcom/kodak.py: SIZES, 768x512 (some images are portrait, k is identical)
CIFAR_HW = (32, 32)
OPTIMIZER = "Adam"  # train.py: torch.optim.Adam
LR = 1e-3  # train.py: --lr default
LR_DROP_FACTOR = 10  # train.py: MultiStepLR(milestones=[epochs // 2], gamma=0.1)
SEED = 42  # train.py: --seed default
VAL_SEED = 0  # train.py: VAL_SEED (fixed validation noise)
NOISE_SEED = "1000 r + int(10 snr)"  # eval_*.py: torch.manual_seed(1000 * r + int(snr * 10))
CLIP_MODEL = "CLIP ViT-B-32 laion2b_s34b_b79k"  # semcom/kodak_metrics.py: CLIP_MODEL, CLIP_PRETRAINED
EFFB0 = "EfficientNet-B0 (torchvision IMAGENET1K_V1)"  # semcom/kodak_metrics.py: EFFB0_WEIGHTS
RESNET50 = "ResNet-50 (torchvision IMAGENET1K_V1)"  # semcom/features.py
LDPC_N = 6144  # semcom/separated.py: N_CW
BLER_TARGET = 0.01  # check_separated.py: BLER <= 0.01 (threshold definition)
RATE_GAIN_CSV = "stage6_results/results/uvg_rate_gain.csv"  # made by colab_runs/stage6_temporal/rate_gain.py
RATE_GAIN_RUN = "B_div2k_c8_rand"  # rate_gain.py --run
RATE_GAIN_GOP = 12  # rate_gain.py --headline_gop default (group size shown first in its printed table)
STAGES = ["stage6_results", "stage5_results", "stage4_results", "stage3_results", "stage2_results",
          "stage1_results"]  # latest first

# Final training runs: (stage in the article, run name). Order = order of the table.
FINAL_RUNS = [
    (1, "B_cifar_c8_snr1"), (1, "B_cifar_c8_snr10"), (1, "B_cifar_c8_snr20"), (1, "B_cifar_c8_rand"),
    (1, "B_cifar_c16_rand"), (2, "C_cifar_c8_rand"), (2, "C_cifar_c16_rand"), (2, "C_cifar_c8_rand_s0"),
]
HELPERS = [(2, "H1_resnet18", "H1 (ResNet-18)"), (2, "H2_mobilenetv2", "H2 (MobileNetV2)")]
FINAL_RUNS_DIV2K = [
    (4, "B_div2k_c8_rand"), (4, "C_div2k_c8_rand"), (4, "C_div2k_c8_rand_s0.01"),
    (6, "B_div2k_c4_rand"), (6, "B_div2k_c2_rand"),
]
STAGE1_RUNS = [name for stage, name in FINAL_RUNS if stage == 1]

METRIC_LABELS = {
    "psnr": "PSNR", "ssim": "SSIM", "ms_ssim": "MS-SSIM", "lpips": "LPIPS (VGG)", "clip": "CLIP cosine",
    "agree_effb0": "EfficientNet-B0 top-1 agreement", "agree_h2": "H2 agreement", "acc_h2": "H2 accuracy",
    "agree_h1": "H1 agreement", "tpsnr": "tPSNR", "symbols": "symbols per frame",
}


# ---------------------------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------------------------
TEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "†": r"\textdagger{}"}


def tex_cell(text: str) -> str:
    """Escape a cell for LaTeX; the words lambda_p and lambda_s become math."""
    out = "".join(TEX_ESCAPES.get(ch, ch) for ch in text)
    return out.replace(r"lambda\_p", r"$\lambda_p$").replace(r"lambda\_s", r"$\lambda_s$")


def is_numeric(cell: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[\d,]*\.?\d+(e[-+]?\d+)?|-", cell))


def write_table(name: str, title: str, headers: list[str], rows: list[list[str]], code_cols: tuple[int, ...] = (),
                notes: list[str] | None = None, align: str | None = None) -> None:
    """Write OUT/<name>.md and OUT/<name>.tex. code_cols: columns shown in code font in Markdown.
    align: LaTeX column spec; default r for all-numeric columns and l otherwise."""
    notes = notes or []
    md = [f"### {title}", "", "| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [f"`{c}`" if i in code_cols and c != "-" else c for i, c in enumerate(row)]
        md.append("| " + " | ".join(cells) + " |")
    md += [""] + [f"- {n}" for n in notes] + [""]
    (OUT / f"{name}.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    align = align or "".join("r" if all(is_numeric(r[i]) for r in rows) else "l" for i in range(len(headers)))
    tex = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(tex_cell(h) for h in headers) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_cell(c) for c in row) + r" \\" for row in rows]
    tex += [r"\bottomrule", r"\end{tabular}"] + [f"% {n}" for n in notes]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_g(x: float) -> str:
    """Compact number: 0.03 -> 0.03, 3e-05 -> 3e-05, 1.0 -> 1."""
    return format(x, "g")


# ---------------------------------------------------------------------------------------------
# Table 1: training runs
# ---------------------------------------------------------------------------------------------
def find_run(name: str, kind: str = "runs") -> Path:
    """Latest stage folder holding <kind>/<name> (runs/ for codecs, classifiers/ for helpers)."""
    for stage in STAGES:
        path = ROOT / stage / kind / name
        if path.is_dir():
            return path
    raise FileNotFoundError(name)


def stage1_copies_note() -> str:
    """Compare the stage 1 runs copied into stage2_results/runs/ with the stage1_results/runs/ originals."""
    differing = [n for n in STAGE1_RUNS for f in ("config.json", "log.csv")
                 if (ROOT / "stage1_results/runs" / n / f).read_bytes() != (ROOT / "stage2_results/runs" / n / f).read_bytes()]
    if differing:
        return TEXT["copies_differ"].format(names=", ".join(sorted(set(differing))))
    return TEXT["copies_identical"]


def console_iterations(run_dir: Path) -> int | None:
    """'N iterations per epoch' printed by train.py in stage*_results/console/<run>.txt (DIV2K only)."""
    console = run_dir.parent.parent / "console" / f"{run_dir.name}.txt"
    if not console.exists():
        return None
    match = re.search(r"(\d+) iterations per epoch", console.read_text(encoding="utf-8", errors="replace"))
    return int(match.group(1)) if match else None


def batches_per_epoch(cfg: dict, run_dir: Path) -> int:
    if cfg["dataset"] == "div2k":
        n_images = cfg.get("n_train") or DIV2K_TRAIN_IMAGES
        batches = n_images * cfg["crops_per_image"] // cfg["batch"]
        printed = console_iterations(run_dir)
        if printed is not None and printed != batches:
            raise ValueError(f"{run_dir.name}: computed {batches} iterations per epoch, console says {printed}")
        return batches
    n_train = CIFAR_TRAIN_IMAGES - (cfg.get("holdout") or 0)
    if cfg.get("subset"):
        n_train = min(n_train, cfg["subset"])
    return n_train // cfg["batch"]


def checked_log(run_dir: Path, cfg: dict) -> pd.DataFrame:
    """log.csv with the guarantee of exactly one row per epoch."""
    log = pd.read_csv(run_dir / "log.csv")
    if list(log["epoch"]) != list(range(1, cfg["epochs"] + 1)):
        raise ValueError(f"{run_dir.name}: log does not hold epochs 1..{cfg['epochs']} once each")
    return log


def loss_text(cfg: dict) -> str:
    if cfg["loss"] == "mse":
        return TEXT["loss_mse"]
    parts = [TEXT["loss_mse"], TEXT["loss_lpips"].format(lp=fmt_g(cfg["lambda_p"]))]
    if cfg["lambda_s"]:
        key = "loss_sem_feat" if (cfg.get("sem") or "ce") == "feat" else "loss_sem_ce"  # losses.py: sem default "ce"
        parts.append(TEXT[key].format(ls=fmt_g(cfg["lambda_s"])))
    return " + ".join(parts)


def snr_text(cfg: dict) -> str:
    if cfg["snr"] is not None:
        return fmt_g(cfg["snr"])
    return TEXT["snr_random"].format(a=fmt_g(cfg["snr_min"]), b=fmt_g(cfg["snr_max"]))


def gpu_text(cfg: dict) -> str:
    return TEXT["gpu_kaggle"] if cfg["out_root"].startswith("/kaggle") else TEXT["gpu_colab"]


def codec_row(stage: int, name: str) -> list[str]:
    run_dir = find_run(name)
    cfg = read_json(run_dir / "config.json")
    log = checked_log(run_dir, cfg)
    last = log.iloc[-1]
    div2k = cfg["dataset"] == "div2k"
    size = TEXT["crop"].format(n=cfg["crop"]) if div2k else "x".join(map(str, CIFAR_HW))
    return [name, str(stage), cfg["system"], "DIV2K" if div2k else "CIFAR-10", size, str(cfg["c"]),
            f"1/{96 // cfg['c']}", snr_text(cfg), loss_text(cfg), str(cfg["epochs"]),
            f"{cfg['epochs'] * batches_per_epoch(cfg, run_dir):,}", str(cfg["batch"]),
            TEXT["val_psnr"].format(psnr=last["val_psnr_db"], snr=last["val_snr_db"]),
            f"{log['seconds'].sum() / 3600:.2f}", gpu_text(cfg)]


def helper_row(stage: int, name: str, label: str) -> list[str]:
    run_dir = find_run(name, "classifiers")
    cfg = read_json(run_dir / "config.json")
    log = checked_log(run_dir, cfg)
    batches = math.ceil(CIFAR_TRAIN_IMAGES / cfg["batch"])  # train_classifier.py: DataLoader without drop_last
    dash = TEXT["dash"]
    return [label, str(stage), TEXT["system_helper"], "CIFAR-10", "x".join(map(str, CIFAR_HW)), dash, dash, dash,
            TEXT["loss_ce"], str(cfg["epochs"]), f"{cfg['epochs'] * batches:,}", str(cfg["batch"]),
            TEXT["val_acc"].format(acc=100 * log.iloc[-1]["test_acc"]), f"{log['seconds'].sum() / 3600:.2f}",
            gpu_text(cfg)]


COMPACT_COLUMNS = (0, 2, 3, 5, 6, 7, 8, 9, 12, 13)  # indices in the full rows: run, system, dataset, c, k/n, SNR, loss, epochs, val, hours


def compact_row(row: list[str]) -> list[str]:
    """Reduce a full training_runs row to the columns of the compact table; c and k/n are merged ('8 (1/12)')."""
    run, system, dataset, c, ratio, snr, loss, epochs, val, hours = (row[i] for i in COMPACT_COLUMNS)
    c_text = TEXT["dash"] if c == TEXT["dash"] else f"{c} ({ratio})"
    return [run, system, dataset, c_text, snr, loss, epochs, val, hours]


def table_training_runs() -> None:
    rows = [codec_row(s, n) for s, n in FINAL_RUNS] + [helper_row(*h) for h in HELPERS]
    rows += [codec_row(s, n) for s, n in FINAL_RUNS_DIV2K]
    notes = [n.format(cifar_train=CIFAR_TRAIN_IMAGES, div2k_train=DIV2K_TRAIN_IMAGES, copies=stage1_copies_note())
             for n in TEXT["training_runs_notes"]]
    write_table("training_runs", TEXT["training_runs_title"], TEXT["training_runs_headers"], rows, (0,), notes)
    write_table("training_runs_compact", TEXT["compact_title"], TEXT["compact_headers"],
                [compact_row(r) for r in rows], (0,), TEXT["compact_notes"])


# ---------------------------------------------------------------------------------------------
# Table 2: tuning
# ---------------------------------------------------------------------------------------------
TUNING_SETS = [  # (dataset, stage folder, report CSVs in the order of the experiments, final run of that dataset)
    ("CIFAR-10", "stage2_results", ["tune_lambda_p_report.csv", "tune_lambda_s_report.csv", "tune_rescaled_report.csv"],
     "C_cifar_c8_rand"),
    ("DIV2K", "stage4_results", ["tune_div2k_lp_report.csv", "tune_div2k_ls_report.csv"], "C_div2k_c8_rand"),
]
TUNE_MAX_DROP = 2.0  # tune_report.py: --max_drop default (the pass flag itself is read from the report CSVs)


def opt(value: float, spec: str) -> str:
    """Format a number, or a dash when the CSV cell is empty."""
    return TEXT["dash"] if pd.isna(value) else format(value, spec)


def table_tuning() -> None:
    rows: list[list[str]] = []
    for dataset, stage, reports, final in TUNING_SETS:
        reports_df = pd.concat([pd.read_csv(ROOT / stage / "results" / r) for r in reports], ignore_index=True)
        reports_df = reports_df.drop_duplicates("run", keep="first")
        final_cfg = read_json(find_run(final) / "config.json")
        ordered = pd.concat([reports_df[reports_df["is_ref"]],
                             reports_df[~reports_df["is_ref"]].sort_values(["lambda_p", "lambda_s"])])
        for r in ordered.itertuples():
            cfg = read_json(ROOT / stage / "runs" / r.run / "config.json")
            if r.is_ref:
                result, selected = TEXT["ref"], TEXT["dash"]
            else:
                result = TEXT["pass"] if r.passes else TEXT["fail"]
                chosen = (math.isclose(r.lambda_p, final_cfg["lambda_p"])
                          and math.isclose(r.lambda_s, final_cfg["lambda_s"], abs_tol=1e-12))
                selected = TEXT["yes"] if chosen else TEXT["no"]
            sem_dist = getattr(r, "mean_sem_dist", float("nan"))
            rows.append([dataset, r.run, opt(r.lambda_p, "g"), opt(r.lambda_s, "g"), str(cfg["epochs"]),
                         f"{r.max_drop:.2f}", f"{r.mean_lpips:.4f}", opt(r.mean_agree_h1, ".2f"),
                         opt(sem_dist, ".4f"), result, selected])
    notes = [n.format(max_drop=TUNE_MAX_DROP, cifar_final="C_cifar_c8_rand", div2k_final="C_div2k_c8_rand")
             for n in TEXT["tuning_notes"]]
    write_table("tuning", TEXT["tuning_title"], TEXT["tuning_headers"], rows, (1,), notes)


# ---------------------------------------------------------------------------------------------
# Table 3: common settings
# ---------------------------------------------------------------------------------------------
def compress_grid(values: list[float], min_run: int = 4) -> str:
    """'-5, -2.5, -1 to 17.5 (step 0.5), 20, 22.5, 25 (43 points)': arithmetic runs of >= min_run points are ranges."""
    parts, i = [], 0
    while i < len(values):
        j = i + 1
        if j < len(values):
            step = values[j] - values[i]
            while j + 1 < len(values) and math.isclose(values[j + 1] - values[j], step):
                j += 1
        if j - i + 1 >= min_run:
            parts.append(f"{fmt_g(values[i])} to {fmt_g(values[j])} (step {fmt_g(step)})")
            i = j + 1
        else:
            parts.append(fmt_g(values[i]))
            i += 1
    return f"{', '.join(parts)} dB ({len(values)} points)"


def snr_grid(csv: str) -> list[float]:
    return sorted(pd.read_csv(ROOT / csv)["test_snr"].unique())


def metrics_text(csv: str, keep: list[str]) -> str:
    present = pd.read_csv(ROOT / csv)["metric"].unique()
    return ", ".join(METRIC_LABELS[m] for m in keep if m in present)


def k_symbols(c: int, hw: tuple[int, int]) -> int:
    """Complex symbols per image: c * H * W / 32 (stride-4 encoder, 2 reals per symbol)."""
    return c * hw[0] * hw[1] // 32


def ks(hw: tuple[int, int], cs: tuple[int, ...]) -> str:
    return ", ".join(f"{k_symbols(c, hw):,} (c = {c})" for c in cs)


def table_common_settings() -> None:
    cifar_cfg = read_json(find_run("B_cifar_c8_rand") / "config.json")
    div2k_cfg = read_json(find_run("B_div2k_c8_rand") / "config.json")
    cifar_csv, kodak_csv = "stage2_results/results/cifar_BC_c8.csv", "stage4_results/results/kodak_BC.csv"
    uvg_csv, temporal_csv = "stage5_results/results/uvg_BC.csv", "stage6_results/results/uvg_temporal.csv"
    kodak_grid, uvg_grid = snr_grid(kodak_csv), snr_grid(uvg_csv)
    if kodak_grid != uvg_grid:
        raise ValueError("Kodak and UVG grids differ: split the row")
    a_grid = snr_grid("stage3_results/results/kodak_A_ideal.csv")
    clips = len(UVG_CLIPS)
    frames = clips * VIDEO_FRAMES_PER_CLIP
    train, chan, ev, nets = TEXT["g_train"], TEXT["g_channel"], TEXT["g_eval"], TEXT["g_nets"]
    rows = [
        [train, "Optimizer", OPTIMIZER],
        [train, "Learning rate", f"{LR:g}, divided by {LR_DROP_FACTOR} at half of the epochs"],
        [train, "Batch size", f"{cifar_cfg['batch']} (CIFAR-10), {div2k_cfg['batch']} (DIV2K)"],
        [train, "Epochs", f"{cifar_cfg['epochs']} (CIFAR-10), {div2k_cfg['epochs']} (DIV2K)"],
        [train, "Random seed", str(SEED)],
        [train, "Model selection", "last epoch, no best-epoch selection (all evaluated runs)"],
        [train, "Augmentation", f"CIFAR-10: random horizontal flip; DIV2K: random {div2k_cfg['crop']}x{div2k_cfg['crop']} "
                                f"crop and horizontal flip (p = 0.5), {div2k_cfg['crops_per_image']} crops per image per epoch"],
        [train, "Validation noise", f"seed {VAL_SEED}, SNR in the middle of the training range"],
        [train, "Pixel range", "[0, 1]"],
        [chan, "Channel", "AWGN, noise variance 1 / SNR per complex symbol"],
        [chan, "Power normalization", "per image, average power per complex symbol = 1"],
        [chan, "Training SNR", "fixed (1, 10 or 20 dB) or uniform in [0, 20] dB, drawn per image"],
        [chan, "Test noise seed", f"{NOISE_SEED} for repeat r, identical for every system"],
        [ev, "Test SNR grid, CIFAR-10", compress_grid(snr_grid(cifar_csv))],
        [ev, "Test SNR grid, Kodak and UVG (B, C, A-practical)", compress_grid(kodak_grid)],
        [ev, "Test SNR grid, Kodak (A-ideal)", compress_grid(a_grid)],
        [ev, "Test SNR grid, temporal video", compress_grid(snr_grid(temporal_csv))],
        [ev, "Test set and noise repeats, CIFAR-10", f"{CIFAR_TEST_IMAGES} test images x {CIFAR_REPEATS} repeats"],
        [ev, "Test set and noise repeats, Kodak", f"{KODAK_IMAGES} images x {KODAK_REPEATS} repeats"],
        [ev, "Test set and noise repeats, UVG",
         f"{clips} clips ({', '.join(UVG_CLIPS)}) x {VIDEO_FRAMES_PER_CLIP} frames = {frames} frames x {VIDEO_REPEATS} repeats"],
        [ev, "Image size and k per image, CIFAR-10",
         f"{CIFAR_HW[1]}x{CIFAR_HW[0]}: k = {ks(CIFAR_HW, (8, 16))} complex symbols"],
        [ev, "Image size and k per image, Kodak", f"{KODAK_HW[1]}x{KODAK_HW[0]}: k = {ks(KODAK_HW, (8,))} complex symbols"],
        [ev, "Image size and k per image, UVG",
         f"{UVG_HW[1]}x{UVG_HW[0]}: k = {ks(UVG_HW, (8, 4, 2))} complex symbols"],
        [ev, "Bandwidth ratio k/n", "c / 96 (n = 3 H W real source values): 1/12 at c = 8"],
        [ev, "Metrics, CIFAR-10", metrics_text(cifar_csv, ["psnr", "ssim", "lpips", "agree_h2", "acc_h2", "agree_h1"])],
        [ev, "Metrics, Kodak", metrics_text(kodak_csv, ["psnr", "ms_ssim", "lpips", "clip", "agree_effb0"])],
        [ev, "Metrics, UVG", metrics_text(temporal_csv, ["psnr", "ms_ssim", "lpips", "clip", "agree_effb0", "tpsnr"])],
        [ev, "Referee, CIFAR-10", "H2 (MobileNetV2), never used in a loss: top-1 agreement between x and x_hat"],
        [ev, "Referees, Kodak and UVG",
         f"{CLIP_MODEL} (cosine of image embeddings); {EFFB0} (top-1 agreement)"],
        [nets, "Training only, CIFAR-10", "H1 (ResNet-18) cross-entropy term of the C loss; LPIPS (VGG)"],
        [nets, "Training only, DIV2K", f"{RESNET50} pooled features, 1 - cos term of the C loss; LPIPS (VGG)"],
    ]
    write_table("common_settings", TEXT["common_title"], TEXT["common_headers"], rows,
                align=r"p{2.0cm}p{4.2cm}p{10.4cm}")  # long values wrap so the table fits a full page width


# ---------------------------------------------------------------------------------------------
# Table 4: channel check
# ---------------------------------------------------------------------------------------------
def table_channel_check() -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}  # nothing may be written in the frozen folder
    proc = subprocess.run([sys.executable, "check_channel.py"], cwd=CODE, env=env, capture_output=True, text=True,
                          check=True)
    (OUT / "channel_check.txt").write_text(proc.stdout, encoding="utf-8", newline="\n")
    text = proc.stdout
    k = int(re.search(r"k = (\d+) complex symbols", text).group(1))
    before = float(re.search(r"BEFORE normalization:\s*([\d.]+)", text).group(1))
    after = float(re.search(r"AFTER normalization:\s*([\d.]+)", text).group(1))
    dash = TEXT["dash"]
    rows = [
        ["Complex symbols per image (c = 8, 32x32)", f"{k_symbols(8, CIFAR_HW)}", f"{k}", dash],
        ["Power per symbol before normalization", dash, f"{before:.3f}", dash],
        ["Power per symbol after normalization", "1.0000", f"{after:.4f}", f"{after - 1:+.4f}"],
    ]
    for target, measured in re.findall(r"^\s*(-?\d+)\s*\|\s*(-?[\d.]+)\s*$", text, flags=re.M):
        rows.append([f"Measured SNR at {target} dB (dB)", f"{int(target):.2f}", f"{float(measured):.2f}",
                     f"{float(measured) - int(target):+.2f}"])
    write_table("channel_check", TEXT["channel_title"], TEXT["channel_headers"], rows, notes=TEXT["channel_notes"])


# ---------------------------------------------------------------------------------------------
# Table 5: link check (system A)
# ---------------------------------------------------------------------------------------------
LINK_CONSOLE = ROOT / "stage3_results/console/A_check_separated.txt"


def measured_threshold(snr: list[float], bler: list[float]) -> float | None:
    """Lowest SNR from which every higher SNR has BLER <= BLER_TARGET (rule of check_separated.py)."""
    for i in range(len(snr)):
        if all(b <= BLER_TARGET for b in bler[i:]):
            return snr[i]
    return None


def table_link_check() -> None:
    bler = pd.read_csv(ROOT / "stage3_results/results/A_bler.csv")
    console = LINK_CONSOLE.read_text(encoding="utf-8")
    printed = {m: (float(t), float(s)) for m, t, s in
               re.findall(r"^-> (\S+): threshold \(BLER <= 0\.01\) (\S+) dB, Shannon (\S+) dB", console, flags=re.M)}
    rows = []
    for mcs, grp in bler.groupby("mcs", sort=False):
        grp = grp.sort_values("snr_db")
        m, rate = int(grp["m"].iloc[0]), float(grp["rate"].iloc[0])
        eff = m * rate
        shannon = 10 * math.log10(2 ** eff - 1)
        thr = measured_threshold(list(grp["snr_db"]), list(grp["bler"]))
        if thr is None or abs(thr - printed[mcs][0]) > 1e-9 or abs(shannon - printed[mcs][1]) > 0.005:
            raise ValueError(f"{mcs}: CSV and console disagree")
        rows.append([mcs, f"{2 ** m}-QAM", f"{rate:.3f}", f"{eff:.3f}", f"{shannon:.2f}", f"{thr:.1f}",
                     f"{thr - shannon:.2f}"])
    n_cw = int(bler["n_cw"].iloc[0])
    snrs = sorted(bler["snr_db"].unique())
    notes = [n.format(bler=BLER_TARGET, lo=snrs[0], hi=snrs[-1], step=snrs[1] - snrs[0], n_cw=n_cw)
             for n in TEXT["link_notes"]]
    write_table("link_check", TEXT["link_title"].format(n=LDPC_N), TEXT["link_headers"], rows, (), notes)

    section = console.split("3. Uncoded QPSK")[1].split("4. Coded link")[0]
    ber_rows = []
    for snr, meas, theory, bits in re.findall(r"^\s*(\d+) \|\s*(\S+) \|\s*(\S+) \|\s*(\d+)$", section, flags=re.M):
        ber_rows.append([snr, f"{float(meas):.3e}", f"{float(theory):.3e}", f"{int(bits):,}",
                         f"{float(meas) / float(theory):.3f}"])
    write_table("link_check_ber", TEXT["ber_title"], TEXT["ber_headers"], ber_rows, notes=TEXT["ber_notes"])


# ---------------------------------------------------------------------------------------------
# Table 6: rate gain of the temporal scheme
# ---------------------------------------------------------------------------------------------
def signed(value: float, digits: int) -> str:
    """Signed fixed-point text; a value that rounds to zero is shown without sign."""
    rounded = round(value, digits)
    return f"{0:.{digits}f}" if rounded == 0 else f"{rounded:+.{digits}f}"


def gain_cell(rg: pd.DataFrame, dataset: str, gop: int, snr: float, measure: str, target: str) -> str:
    """One value of uvg_rate_gain.csv. Savings in % (no decimal), dB with one decimal, both signed.
    NaN saving = target never reached (n.r.); bound == 'upper' = lower bound on the saving (dagger)."""
    sel = rg[(rg["dataset"] == dataset) & (rg["gop"] == gop) & (rg["test_snr"] == snr)
             & (rg["measure"] == measure) & (rg["target"] == target)]
    if len(sel) != 1:
        raise ValueError(f"{dataset} N={gop} {snr:g} dB {measure} {target}: {len(sel)} rows")
    value, bound = sel["value"].iloc[0], sel["bound"].iloc[0]
    if pd.isna(value):
        return TEXT["gain_not_reached"] if measure == "saving_eq_psnr" else TEXT["dash"]
    if measure == "saving_eq_psnr":
        return signed(100 * value, 0) + (TEXT["gain_lower_bound"] if bound == "upper" else "")
    return signed(value, 1)


def table_rate_gain() -> None:
    rg = pd.read_csv(ROOT / RATE_GAIN_CSV)
    rg = rg[rg["run"] == RATE_GAIN_RUN]
    snrs = sorted(rg["test_snr"].unique())
    n_main, lb, clips = RATE_GAIN_GOP, TEXT["gain_lower_bound"], len(UVG_CLIPS)
    rows = []
    for snr in snrs:
        cells = [gain_cell(rg, "uvg", n_main, snr, m, t)
                 for m in ("saving_eq_psnr", "dpsnr_eq_rate", "dtpsnr_eq_rate") for t in ("k/4", "k/2")]
        rows.append([f"{snr:g}"] + cells)
    notes = [n.format(run=RATE_GAIN_RUN, clips=clips, n=n_main, lb=lb, csv=Path(RATE_GAIN_CSV).name)
             for n in TEXT["gain_notes"]]
    write_table("rate_gain", TEXT["gain_title"].format(n=n_main), TEXT["gain_headers"], rows, notes=notes,
                align="r" * len(TEXT["gain_headers"]))

    # second table, transposed (settings in rows, SNRs in columns) to fit one column
    other_gops = sorted(g for g in rg["gop"].unique() if g != n_main)
    settings = [(f"uvg_{c}", c, n_main, "4") for c in UVG_CLIPS]
    settings += [("uvg", TEXT["gain_pooled"], g, d) for g in other_gops for d in ("4", "2")]
    rows2 = [[TEXT["gain_clips_row"].format(label=label, n=g, d=d)]
             + [gain_cell(rg, ds, g, snr, "saving_eq_psnr", f"k/{d}") for snr in snrs]
             for ds, label, g, d in settings]
    headers2 = [TEXT["gain_clips_headers"][0]] + [TEXT["gain_clips_headers"][1].format(snr=f"{s:g}") for s in snrs]
    notes2 = [n.format(lb=lb, n_main=n_main, clips=clips) for n in TEXT["gain_clips_notes"]]
    write_table("rate_gain_clips", TEXT["gain_clips_title"], headers2, rows2, notes=notes2,
                align="l" + "r" * len(snrs))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for build in (table_training_runs, table_tuning, table_common_settings, table_channel_check, table_link_check,
                  table_rate_gain):
        build()
        print(f"{build.__name__}: done")


if __name__ == "__main__":
    main()
