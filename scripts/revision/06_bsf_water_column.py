"""Does the water column (seafloor depth) matter once depth below seafloor is accounted for?

Addresses the hypothesis that low compaction in the upper part of some wells, and the water
column above them, could influence the model (reviewer R2 #10 asks for multivariable control).

Uses the 200 m bin table written by 05_mixed_models.py (results/revision/mixed_<source>/bin_table.csv)
and the seafloor depth of each well from data/raw/well_coordinates.csv:

    seabed_m = water_depth_m + KB            (measured depth of the seafloor, from the rotary table)
    BSF      = DEPTH - seabed_m              (depth below seafloor)

Models (random intercept per well; same other predictors as Model A of script 05):
    M0 : MAE ~ depth_z + others         (measured depth, as in Model A)
    M1 : MAE ~ bsf_z   + others         (depth below seafloor replaces measured depth)
    M2 : MAE ~ bsf_z + seabed_z + others (seafloor depth added)

Since depth = BSF + seabed, both M0 and M1 are nested in M2. Likelihood-ratio tests (ML fits):
    M2 vs M1 : does the seafloor depth add anything once BSF is in the model?
    M2 vs M0 : is a metre of water column equivalent to a metre of sediment?

Limitations (print them in the manuscript if used): seabed depth is a well-level covariate
(27 values, low power); DEPTH is assumed to be measured depth from the rotary table also in
the deviated wells (930D, 1178D...), so BSF is approximate there.

Usage: python 06_bsf_water_column.py --source nested
"""
from __future__ import annotations

import argparse
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import REV, ROOT

OTHERS = ["frac_dt_out", "knn_z", "shale_frac", "log_thick_z", "calumbi_frac", "log_n_z"]


def fit_mixed(formula: str, data: pd.DataFrame, reml: bool = True):
    """Same acceptance rule as 05_mixed_models.fit_mixed (reject degenerate fits)."""
    last_err = None
    for method in ("bfgs", "lbfgs", "powell", "nm"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = smf.mixedlm(formula, data, groups=data["Well_Name"]).fit(
                    reml=reml, method=[method], maxiter=2000)
            ok = (np.isfinite(r.llf) and np.all(np.isfinite(np.asarray(r.bse_fe)))
                  and abs(float(r.fe_params.get("Intercept", 1.0))) > 1e-8)
            if ok:
                r.method_used = method
                return r
            last_err = f"degenerate fit with {method}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{method}: {e}"
    raise RuntimeError(f"no valid mixed-model fit ({last_err})")


def zscore(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def coef_table(res, label: str) -> pd.DataFrame:
    ci = res.conf_int()
    idx = res.fe_params.index
    return pd.DataFrame({"model": label, "term": idx, "coef": res.fe_params.values, "se": res.bse_fe.values,
                         "p": res.pvalues[idx].values, "ci_low": ci.loc[idx, 0].values,
                         "ci_high": ci.loc[idx, 1].values})


def chi2_sf_df1(x: float) -> float:
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="nested", choices=["original", "nested"])
    args = ap.parse_args()
    folder = REV / f"mixed_{args.source}"

    b = pd.read_csv(folder / "bin_table.csv")
    wc = pd.read_csv(ROOT / "data" / "raw" / "well_coordinates.csv").set_index("Well_Name")
    seabed = (wc["water_depth_m"] + wc["KB"]).rename("seabed_m")
    b = b.merge(seabed, left_on="Well_Name", right_index=True, how="left")
    if b["seabed_m"].isna().any():
        missing = sorted(b.loc[b["seabed_m"].isna(), "Well_Name"].unique())
        raise ValueError(f"seafloor depth missing for: {missing}")
    b["bsf"] = b["depth"] - b["seabed_m"]
    b["bsf_z"] = zscore(b["bsf"])
    b["seabed_z"] = zscore(b["seabed_m"])
    print(f"Bins: {len(b)} | wells: {b['Well_Name'].nunique()}")
    print(f"BSF range (bins): {b['bsf'].min():.0f} to {b['bsf'].max():.0f} m | "
          f"seafloor depth range (wells): {seabed.min():.0f} to {seabed.max():.0f} m")
    print("Bins with BSF < 0 (should be 0):", int((b["bsf"] < 0).sum()))
    print("\nCorrelations between bin-level predictors:")
    print(b[["depth_z", "bsf_z", "seabed_z"]].corr().round(3).to_string())

    others = " + ".join(OTHERS)
    forms = {"M0 measured depth": f"MAE ~ depth_z + {others}",
             "M1 depth below seafloor": f"MAE ~ bsf_z + {others}",
             "M2 BSF + seafloor depth": f"MAE ~ bsf_z + seabed_z + {others}"}

    rows, ml = [], {}
    for label, f in forms.items():
        reml_fit = fit_mixed(f, b, reml=True)
        ml_fit = fit_mixed(f, b, reml=False)
        tau2 = float(reml_fit.cov_re.iloc[0, 0])
        icc = tau2 / (tau2 + reml_fit.scale)
        k = len(ml_fit.fe_params) + 2                       # fixed effects + random-intercept variance + residual variance
        ml[label] = {"llf": float(ml_fit.llf), "AIC": -2 * float(ml_fit.llf) + 2 * k, "k": k, "ICC": icc}
        rows.append(coef_table(reml_fit, label))
        print("\n" + "=" * 90 + f"\n{label}  (REML coefficients; ICC = {icc:.3f})\n" + "=" * 90)
        key = [t for t in reml_fit.fe_params.index if t in ("depth_z", "bsf_z", "seabed_z")]
        print(coef_table(reml_fit, label).set_index("term").loc[key, ["coef", "se", "p", "ci_low", "ci_high"]].round(4).to_string())
    coefs = pd.concat(rows, ignore_index=True)
    coefs.to_csv(folder / "bsf_model_coefficients.csv", index=False)

    comp = pd.DataFrame(ml).T
    comp.to_csv(folder / "bsf_model_comparison.csv")
    print("\n" + "=" * 90 + "\nML fit comparison (same data and random-effects structure)\n" + "=" * 90)
    print(comp.round(3).to_string())

    l0, l1, l2 = (ml[k]["llf"] for k in forms)
    lr_21 = 2 * (l2 - l1)
    lr_20 = 2 * (l2 - l0)
    print(f"\nLR test M2 vs M1 (seafloor depth added to BSF): chi2 = {lr_21:.2f}, df = 1, p = {chi2_sf_df1(lr_21):.4f}")
    print(f"LR test M2 vs M0 (equal effect of water column and sediment per metre): chi2 = {lr_20:.2f}, df = 1, p = {chi2_sf_df1(lr_20):.4f}")
    print(f"Log-likelihood: M0 = {l0:.2f} | M1 = {l1:.2f} (difference M1 - M0 = {l1 - l0:+.2f}; same number of parameters)")
    print("\nReading: if M2 vs M1 is not significant, the seafloor depth adds nothing once depth below seafloor is known;\n"
          "if M1 has a higher likelihood than M0, depth below seafloor describes the error pattern at least as well as measured depth.\n"
          "A non-significant test with 27 wells is absence of evidence, not evidence of no effect.")
    print(f"\nTables written to {folder}")


if __name__ == "__main__":
    main()
