"""
Stage 6 rate gain of the temporal video scheme against frame-by-frame coding, from CSVs only.

For each (test SNR, dataset) the frame-by-frame (fbf) quality-rate curve is built from the lower-rate
fbf runs (c = 2 and 4, rate = c * H * W / 32 symbols per frame) plus the gop=1 row of the temporal
run (rate k, each frame a keyframe). For each gop, the temporal curve is the (symbols, PSNR) points
over all p. Both are piecewise linear in log2(rate), without extrapolation. The measures are the
pre-registered ones of stage 6:

  saving_eq_psnr   1 - R_t(Q) / R_target, with Q the fbf PSNR at the target rate (k/4, k/2, k) and
                   R_t(Q) the lowest temporal rate that reaches Q. bound = "upper" when the lowest
                   temporal point already exceeds Q (the true rate is lower, the saving is a lower bound).
  dpsnr_eq_rate    temporal PSNR minus fbf PSNR at the same rate (k/4 and k/2 only).
  dtpsnr_eq_rate   same for tPSNR (k/4 and k/2 only).
  saving_point     for every (gop, p) point: 1 - R_t / R_fbf(PSNR_t), target "p=<p>".

The G9(a) check compares the gop=1 rows of the temporal CSV with the stage 5 frame-by-frame CSV:
the temporal evaluator must reproduce stage 5 (PSNR within 0.01 dB). Relative --temporal, --fbf and
--out paths are resolved under --out_root; --stage5 may be absolute or relative to the cwd.

Example:
  python rate_gain.py --temporal results/uvg_temporal.csv --fbf results/uvg_fbf.csv \
         --run B_div2k_c8_rand --fbf_runs B_div2k_c2_rand B_div2k_c4_rand \
         --stage5 ../../stage5_results/results/uvg_BC.csv --out results/uvg_rate_gain.csv
"""
import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd

from semcom.paths import resolve

PSNR_TOL_DB = 0.01   # G9(a) pass threshold on max |PSNR difference| at gop=1
OUT_COLS = ["run", "system", "test_snr", "dataset", "gop", "measure", "target", "value", "bound"]


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=".", help="relative --temporal, --fbf and --out paths are under out_root")
    p.add_argument("--temporal", required=True, help="summary CSV written by eval_temporal.py")
    p.add_argument("--fbf", required=True, help="frame-by-frame CSV of the lower-rate runs (eval_video.py)")
    p.add_argument("--run", required=True, help="temporal model run, e.g. B_div2k_c8_rand")
    p.add_argument("--fbf_runs", nargs="+", required=True,
                   help="lower-rate frame-by-frame runs of the same system, e.g. B_div2k_c2_rand B_div2k_c4_rand")
    p.add_argument("--headline_gop", type=int, default=12, help="gop shown first in the printed table")
    p.add_argument("--frame_hw", type=int, nargs=2, default=[288, 512], help="frame height and width")
    p.add_argument("--stage5", default=None, help="stage 5 CSV for the G9(a) check (absolute or relative to cwd)")
    p.add_argument("--out", default="results/uvg_rate_gain.csv")
    return p.parse_args()


def interp_log2(rates: np.ndarray, values: np.ndarray, rate: float) -> float:
    """Value at `rate` of the piecewise-linear (in log2 rate) curve through the points; NaN outside the range."""
    rates, values = np.asarray(rates, float), np.asarray(values, float)
    if len(rates) == 0:
        return float("nan")
    eps = 1e-9 * rates.max()
    if rate < rates.min() - eps or rate > rates.max() + eps:
        return float("nan")
    return float(np.interp(np.log2(rate), np.log2(rates), values))


def first_crossing(rates: np.ndarray, values: np.ndarray, q: float) -> Tuple[float, str]:
    """Lowest rate at which the curve (points sorted by rate, linear in log2 rate) reaches `q`.

    Returns (rate, bound). bound is "upper" when the first point already has value >= q: the returned
    rate is then only an upper bound of the true rate. Returns (NaN, "") if q is never reached."""
    rates, values = np.asarray(rates, float), np.asarray(values, float)
    if len(rates) == 0:
        return float("nan"), ""
    if values[0] >= q:
        return float(rates[0]), "upper"
    for i in range(len(rates) - 1):
        v0, v1 = values[i], values[i + 1]
        if v0 < q <= v1:
            t = (q - v0) / (v1 - v0)
            return float(2 ** (np.log2(rates[i]) + t * (np.log2(rates[i + 1]) - np.log2(rates[i])))), ""
    return float("nan"), ""


def inverse_log2(rates: np.ndarray, values: np.ndarray, q: float) -> float:
    """Rate at which the (increasing) fbf curve equals `q`; NaN if q is outside the curve's quality range."""
    if len(values) == 0 or q < np.min(values):
        return float("nan")
    return first_crossing(rates, values, q)[0]


def check_g9a(temporal: pd.DataFrame, stage5_path: str) -> bool:
    """G9(a): gop=1 rows of the temporal CSV vs stage 5 (dataset uvg, SNRs of the temporal CSV)."""
    s5 = pd.read_csv(stage5_path)
    t = temporal[(temporal["gop"] == 1) & (temporal["dataset"] == "uvg")]
    s5 = s5[(s5["dataset"] == "uvg") & s5["run"].isin(t["run"].unique()) & s5["test_snr"].isin(t["test_snr"].unique())]
    keys = ["run", "test_snr", "metric"]
    m = t.merge(s5, on=keys, suffixes=("_t", "_s5"))
    if m.empty:
        print("G9(a) FAIL (no common run, SNR and metric between the temporal CSV and stage 5)")
        return False
    m["absdiff"] = (m["mean_t"] - m["mean_s5"]).abs()
    print("G9(a) max |temporal gop=1 - stage 5| per metric:")
    for metric, d in m.groupby("metric"):
        print(f"  {metric:12s} {d['absdiff'].max():.6g}  ({len(d)} rows)")
    ok = "psnr" in set(m["metric"]) and m.loc[m["metric"] == "psnr", "absdiff"].max() <= PSNR_TOL_DB
    print(f"G9(a) {'PASS' if ok else 'FAIL'} (PSNR tolerance {PSNR_TOL_DB} dB)")
    return ok


def fbf_curve(fbf: pd.DataFrame, ref: pd.Series, runs: list, hw: Tuple[int, int],
              dataset: str, snr: float) -> pd.DataFrame:
    """Frame-by-frame points (rate, psnr, tpsnr) sorted by rate: the lower-rate runs plus the gop=1 row `ref`."""
    d = fbf[fbf["run"].isin(runs) & (fbf["dataset"] == dataset) & (fbf["test_snr"] == snr)]
    wide = d.pivot_table(index=["run", "c"], columns="metric", values="mean").reset_index()
    wide["rate"] = wide["c"] * hw[0] * hw[1] / 32
    wide = wide.reindex(columns=["rate", "psnr", "tpsnr"])
    top = pd.DataFrame([{"rate": ref["symbols"], "psnr": ref["psnr"], "tpsnr": ref.get("tpsnr", np.nan)}])
    pts = pd.concat([wide, top], ignore_index=True).sort_values("rate").reset_index(drop=True)
    if len(pts) > 1 and not (np.diff(pts["psnr"].to_numpy()) > 0).all():
        print(f"WARNING: fbf PSNR is not increasing with rate ({dataset}, {snr:g} dB): {pts['psnr'].round(2).tolist()}")
    return pts


def measures_for_curve(base: dict, gop: int, tcurve: pd.DataFrame, fbfc: pd.DataFrame, k: float) -> list:
    """All measures of one (gop, SNR, dataset): `tcurve` has columns p, symbols, psnr, tpsnr sorted by rate."""
    rows = []

    def add(measure: str, target: str, value: float, bound: str = "") -> None:
        rows.append({**base, "gop": gop, "measure": measure, "target": target, "value": value, "bound": bound})

    for target, rate in {"k/4": k / 4, "k/2": k / 2, "k": k}.items():
        q = interp_log2(fbfc["rate"], fbfc["psnr"], rate)
        if np.isnan(q):
            add("saving_eq_psnr", target, float("nan"))
        else:
            r_t, bound = first_crossing(tcurve["symbols"], tcurve["psnr"], q)
            add("saving_eq_psnr", target, 1 - r_t / rate, bound)
        if target == "k":
            continue
        for measure, col in (("dpsnr_eq_rate", "psnr"), ("dtpsnr_eq_rate", "tpsnr")):
            t_ok, f_ok = tcurve.dropna(subset=[col]), fbfc.dropna(subset=[col])
            add(measure, target, interp_log2(t_ok["symbols"], t_ok[col], rate) - interp_log2(f_ok["rate"], f_ok[col], rate))
    for _, r in tcurve.iterrows():
        r_fbf = inverse_log2(fbfc["rate"], fbfc["psnr"], r["psnr"])
        add("saving_point", f"p={r['p']:g}", 1 - r["symbols"] / r_fbf)
    return rows


def compute(temporal: pd.DataFrame, fbf: pd.DataFrame, run: str, fbf_runs: list, hw: Tuple[int, int]) -> pd.DataFrame:
    """Long-format measures for every dataset, SNR and gop (except 1) of the temporal run."""
    t = temporal[temporal["run"] == run]
    system = t["system"].iloc[0]
    wide = t.pivot_table(index=["dataset", "test_snr", "gop", "p"], columns="metric", values="mean").reset_index()
    rows = []
    for (dataset, snr), g in wide.groupby(["dataset", "test_snr"]):
        ref = g[g["gop"] == 1]
        if ref.empty:
            print(f"WARNING: no gop=1 row for {dataset} at {snr:g} dB, skipped")
            continue
        ref = ref.iloc[0]
        fbfc = fbf_curve(fbf, ref, fbf_runs, hw, dataset, snr)
        base = {"run": run, "system": system, "test_snr": snr, "dataset": dataset}
        for gop, tc in g[g["gop"] != 1].groupby("gop"):
            tc = tc.sort_values("symbols").reset_index(drop=True)
            rows += measures_for_curve(base, int(gop), tc.reindex(columns=["p", "symbols", "psnr", "tpsnr"]),
                                       fbfc, float(ref["symbols"]))
    return pd.DataFrame(rows, columns=OUT_COLS)


def fmt_saving(d: pd.DataFrame, target: str) -> str:
    """Saving at `target` as a percentage with one decimal; '>=' marks a lower bound."""
    r = d[(d["measure"] == "saving_eq_psnr") & (d["target"] == target)]
    if r.empty or np.isnan(r["value"].iloc[0]):
        return "n/a"
    return f"{'>=' if r['bound'].iloc[0] == 'upper' else ''}{100 * r['value'].iloc[0]:.1f}%"


def print_table(out: pd.DataFrame, headline_gop: int) -> None:
    """Saving at equal PSNR at k/2 and k/4 per dataset and SNR: headline gop, other gops, best gop (by k/2)."""
    gops = sorted(out["gop"].unique(), key=lambda x: (x != headline_gop, x))
    print(f"\nSaving at equal PSNR (k/2 | k/4); '>=' = lower bound; headline gop {headline_gop} first")
    for dataset, dd in out.groupby("dataset"):
        print(f"\n[{dataset}]")
        print("  snr  " + "".join(f"{'N=' + str(g) + (' *' if g == headline_gop else ''):>22s}" for g in gops) + "   best N (k/2)")
        for snr, ds in dd.groupby("test_snr"):
            cells, best = [], {}
            for g in gops:
                d = ds[ds["gop"] == g]
                cells.append(f"{fmt_saving(d, 'k/2') + ' | ' + fmt_saving(d, 'k/4'):>22s}")
                v = d[(d["measure"] == "saving_eq_psnr") & (d["target"] == "k/2")]["value"]
                if len(v) and not np.isnan(v.iloc[0]):
                    best[g] = v.iloc[0]
            print(f"  {snr:>4g} " + "".join(cells) + f"   {max(best, key=best.get) if best else 'n/a'}")


def main() -> None:
    a = get_args()
    temporal = pd.read_csv(resolve(a.out_root, a.temporal))
    fbf = pd.read_csv(resolve(a.out_root, a.fbf))
    if a.stage5:
        check_g9a(temporal, a.stage5)
    out = compute(temporal, fbf, a.run, a.fbf_runs, tuple(a.frame_hw))
    print_table(out[out["measure"] == "saving_eq_psnr"], a.headline_gop)
    out_path = resolve(a.out_root, a.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nsaved {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
