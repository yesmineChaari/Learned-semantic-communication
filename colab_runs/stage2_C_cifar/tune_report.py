"""
Apply the pre-registered lambda tuning criterion to holdout sweeps (PROJECT_SPEC.md, section 16).

Input: one or more CSVs written by eval_sweep.py with --split holdout (never the test set).
A system C run passes if its PSNR is at most --max_drop dB below the reference B run at EVERY
tuning SNR. Among the passing runs, the selected one has the lowest mean LPIPS over the SNRs
(ties broken by the higher mean H1 agreement). H2 is a pure referee: the script refuses any CSV
that contains agree_h2 or acc_h2 rows.

The table (reference included) is printed and saved as <first csv without .csv>_report.csv.
lambda_p and lambda_s of each run are read from <out_root>/runs/<run>/config.json.

Example:
  python tune_report.py --csv results/tune_lambda_p.csv --out_root /content/drive/MyDrive/semcom_outputs
  python tune_report.py --csv results/tune_lambda_s.csv --ref B_tune --max_drop 2.0
"""
import argparse
import json
import os
from typing import Optional

import pandas as pd

from semcom.paths import resolve

FORBIDDEN_METRICS = {"agree_h2", "acc_h2"}


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", nargs="+", required=True, help="holdout sweep CSVs (relative = under out_root)")
    p.add_argument("--ref", default="B_tune", help="reference system B run")
    p.add_argument("--out_root", default=".", help="root folder holding runs/ and results/")
    p.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 15, 20], help="tuning SNRs (dB)")
    p.add_argument("--max_drop", type=float, default=2.0, help="largest allowed PSNR drop vs ref (dB)")
    return p.parse_args()


def load_csvs(out_root: str, csvs: list) -> pd.DataFrame:
    """Concatenate the CSVs; refuse any H2 metric (H2 must never be used for tuning)."""
    df = pd.concat([pd.read_csv(resolve(out_root, f)) for f in csvs], ignore_index=True)
    bad = FORBIDDEN_METRICS & set(df["metric"])
    if bad:
        raise SystemExit(f"refused: the CSV contains {sorted(bad)}. H2 must never be used for tuning: "
                         "re-run eval_sweep.py with --split holdout and without --h2")
    return df


def metric_by_snr(df: pd.DataFrame, run: str, metric: str, snrs: list) -> Optional[list]:
    """Mean of a metric at each tuning SNR for a run, or None if the metric is absent."""
    sub = df[(df["run"] == run) & (df["metric"] == metric)]
    if sub.empty:
        return None
    vals = []
    for s in snrs:
        row = sub[(sub["test_snr"] - s).abs() < 1e-6]
        if row.empty:
            raise SystemExit(f"run {run} has no {metric} value at {s:g} dB in the CSV")
        vals.append(float(row["mean"].iloc[0]))
    return vals


def read_lambdas(out_root: str, run: str) -> tuple:
    """(lambda_p, lambda_s) from the run's config.json (None for system B)."""
    with open(os.path.join(out_root, "runs", run, "config.json")) as f:
        cfg = json.load(f)
    return cfg.get("lambda_p"), cfg.get("lambda_s")


def build_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """One row per run: PSNR drop at each SNR, max drop, mean LPIPS, mean H1 agreement, pass flag."""
    ref_psnr = metric_by_snr(df, args.ref, "psnr", args.snrs)
    if ref_psnr is None:
        raise SystemExit(f"reference run {args.ref} is not in the CSV")
    rows = []
    for run in [args.ref] + [r for r in dict.fromkeys(df["run"]) if r != args.ref]:
        psnr = metric_by_snr(df, run, "psnr", args.snrs)
        lp = metric_by_snr(df, run, "lpips", args.snrs)
        ag = metric_by_snr(df, run, "agree_h1", args.snrs)
        drops = [r - p for r, p in zip(ref_psnr, psnr)]
        lambda_p, lambda_s = read_lambdas(args.out_root, run)
        row = {"run": run, "lambda_p": lambda_p, "lambda_s": lambda_s}
        row.update({f"drop_{s:g}dB": d for s, d in zip(args.snrs, drops)})
        row.update({"max_drop": max(drops), "mean_lpips": sum(lp) / len(lp),
                    "mean_agree_h1": sum(ag) / len(ag) if ag else float("nan"),
                    "is_ref": run == args.ref, "passes": run != args.ref and max(drops) <= args.max_drop})
        rows.append(row)
    return pd.DataFrame(rows)


def select(table: pd.DataFrame) -> Optional[str]:
    """Passing run with the lowest mean LPIPS (ties: higher mean H1 agreement), or None."""
    ok = table[table["passes"]]
    if ok.empty:
        return None
    ok = ok.assign(_neg_agree=-ok["mean_agree_h1"].fillna(-1e9))
    return str(ok.sort_values(["mean_lpips", "_neg_agree"]).iloc[0]["run"])


def main() -> None:
    args = get_args()
    df = load_csvs(args.out_root, args.csv)
    table = build_table(df, args)
    chosen = select(table)
    table["selected"] = table["run"] == chosen

    drop_cols = [c for c in table.columns if c.startswith("drop_")]
    print(f"criterion: PSNR at most {args.max_drop:g} dB below {args.ref} at every SNR in {args.snrs}; "
          "then lowest mean LPIPS (tiebreak: H1 agreement). Holdout data only, H2 not used.\n")
    for _, r in table.iterrows():
        tag = "REF" if r["is_ref"] else ("SELECTED" if r["selected"] else ("pass" if r["passes"] else "FAIL"))
        drops = " ".join(f"{r[c]:5.2f}" for c in drop_cols)
        lam = "" if r["is_ref"] else f"lp={r['lambda_p']:g} ls={r['lambda_s']:g}"
        print(f"{r['run']:22s} {tag:9s} {lam:15s} drops[{drops}] max {r['max_drop']:5.2f} dB | "
              f"mean LPIPS {r['mean_lpips']:.4f} | mean agree_h1 {r['mean_agree_h1']:.2f}")
    print("(drop columns are for SNRs " + " ".join(f"{s:g}" for s in args.snrs) + " dB)\n")

    if chosen is None:
        print("NO run passes the criterion: report this to the team, do not pick a lambda by hand.")
    else:
        r = table[table["run"] == chosen].iloc[0]
        print(f"SELECTED: {chosen}  ->  lambda_p = {r['lambda_p']:g}, lambda_s = {r['lambda_s']:g}")

    out_path = os.path.splitext(resolve(args.out_root, args.csv[0]))[0] + "_report.csv"
    table.to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
