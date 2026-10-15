"""Audit of interpolated DT samples and metrics on measured DT only.

Addresses R2 #2 (are interpolated DT values included in the evaluation?) and R1 #5.

The processed table (wells_iqr_with_lithology.csv) does not keep a flag telling which DT
samples were filled by linear interpolation in notebook 01 (gaps <= 10 consecutive samples).
This script rebuilds that flag from the raw LAS files, replicating the notebook-01 steps
that affect DT:
   1. rename DT mnemonic;  2. physical limits (DT outside 40-250 us/ft -> NaN);
   3. linear interpolation of gaps with limit = 10 samples;  4. merge of 3-BRSA-1297 + 1297A.
(The IQR/CALI filter and the final dropna only REMOVE rows, so they do not change the flag.)
The flag is matched to the final table by (Well_Name, DEPTH rounded to 4 decimals).

Outputs (results/revision/dt_audit/)
  dt_interpolation_mask.csv     Well_Name, DEPTH, DT_interpolated
  dt_interpolation_summary.csv  per well: samples in final table, interpolated samples, %
  metrics_all_vs_measured.csv   per-well and pooled metrics with / without interpolated DT

Usage
  python 01_dt_interpolation_audit.py                 # original XGBoost predictions
  python 01_dt_interpolation_audit.py --model lightgbm
Requires: lasio, numpy, pandas.
"""
from __future__ import annotations

import argparse

import lasio
import numpy as np
import pandas as pd

from common import BASELINE_PREDICTIONS, REV, ROOT, load_data, regression_metrics

LAS_DIR = ROOT / "data" / "raw" / "LAS"
DT_NAMES = ["DTCO", "DTC", "DT24"]       # mnemonics mapped to DT in notebook 01
MAX_GAP = 10
DT_LIMITS = (40, 250)


def build_mask() -> pd.DataFrame:
    frames = []
    for f in sorted(LAS_DIR.glob("*.las")):
        well = f.stem
        d = lasio.read(str(f)).df().reset_index()
        d = d.rename(columns={"DEPT": "DEPTH", "DEPTH": "DEPTH"})
        if "DEPTH" not in d.columns:
            d = d.rename(columns={d.columns[0]: "DEPTH"})
        dtcol = "DT" if "DT" in d.columns else next((c for c in DT_NAMES if c in d.columns), None)
        if dtcol is None:
            print(f"[warn] no DT curve in {well}")
            continue
        dt = d[dtcol].astype(float).copy()
        dt[(dt < DT_LIMITS[0]) | (dt > DT_LIMITS[1])] = np.nan
        interp = dt.interpolate(method="linear", limit=MAX_GAP)
        was_nan = dt.isna()
        flag = was_nan & interp.notna()
        name = "3-BRSA-1297-SES" if well == "3-BRSA-1297A-SES" else well
        frames.append(pd.DataFrame({"Well_Name": name, "DEPTH": d["DEPTH"].round(4), "DT_interpolated": flag.values}))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["Well_Name", "DEPTH"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="xgboost", choices=list(BASELINE_PREDICTIONS))
    ap.add_argument("--pred", default=None, help="alternative predictions CSV")
    args = ap.parse_args()
    out = REV / "dt_audit"
    out.mkdir(parents=True, exist_ok=True)

    mask = build_mask()
    mask.to_csv(out / "dt_interpolation_mask.csv", index=False)

    df = load_data()
    df["DEPTH_r"] = df["DEPTH"].round(4)
    m = df[["Well_Name", "DEPTH", "DEPTH_r"]].merge(mask, left_on=["Well_Name", "DEPTH_r"],
                                                     right_on=["Well_Name", "DEPTH"], how="left",
                                                     suffixes=("", "_mask"))
    matched = m["DT_interpolated"].notna().mean()
    print(f"Samples of the final table matched to the raw-LAS mask: {100*matched:.2f}%")
    m["DT_interpolated"] = m["DT_interpolated"].fillna(False).astype(bool)

    summ = (m.groupby("Well_Name")["DT_interpolated"].agg(["size", "sum"]).rename(
        columns={"size": "N_final", "sum": "N_interpolated"}))
    summ["pct_interpolated"] = 100 * summ["N_interpolated"] / summ["N_final"]
    summ.to_csv(out / "dt_interpolation_summary.csv")
    print(f"\nInterpolated DT samples in the final table: {int(summ.N_interpolated.sum()):,} of "
          f"{int(summ.N_final.sum()):,} ({100*summ.N_interpolated.sum()/summ.N_final.sum():.3f}%)")
    print(summ.sort_values("pct_interpolated", ascending=False).head(10).round(3).to_string())

    # ---- metrics with / without interpolated DT
    pred = pd.read_csv(args.pred or BASELINE_PREDICTIONS[args.model])
    pred["DEPTH_r"] = pred["DEPTH"].round(4)
    pred = pred.merge(m[["Well_Name", "DEPTH_r", "DT_interpolated"]], on=["Well_Name", "DEPTH_r"], how="left")
    pred["DT_interpolated"] = pred["DT_interpolated"].fillna(False).astype(bool)
    rows = []
    for w, g in pred.groupby("Well_Name"):
        a = regression_metrics(g["DT_real"], g["DT_pred"])
        g2 = g[~g["DT_interpolated"]]
        b = regression_metrics(g2["DT_real"], g2["DT_pred"]) if len(g2) > 10 else {k: np.nan for k in a}
        rows.append({"Well_Name": w, "N": len(g), "N_measured": len(g2),
                     "R2_all": a["R2"], "R2_measured": b["R2"], "RMSE_all": a["RMSE"],
                     "RMSE_measured": b["RMSE"], "MAE_all": a["MAE"], "MAE_measured": b["MAE"]})
    r = pd.DataFrame(rows)
    r.to_csv(out / "metrics_all_vs_measured.csv", index=False)
    print("\nMean per-well metrics: all samples vs measured DT only")
    print(r[["R2_all", "R2_measured", "RMSE_all", "RMSE_measured", "MAE_all", "MAE_measured"]].mean().round(4).to_string())
    print(f"Max |R2 difference| across wells: {(r.R2_all - r.R2_measured).abs().max():.4f}")
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()
