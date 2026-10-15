"""Which wells are NOT explained by the statistical covariates of Model A?

Exploratory follow-up to 05_mixed_models.py (reviewer R2 #6 and #10). For each well it asks:
is the prediction error larger or smaller than the covariates of Model A would lead us to expect?

Uses the 200 m bin table written by 05 (results/revision/mixed_<source>/bin_table.csv):
MAE per well x depth bin and seven covariates (depth_z, frac_dt_out, knn_z, shale_frac,
log_thick_z, calumbi_frac, log_n_z).

Two complementary views
  A. In-sample well effect: random intercept of each well (BLUP) in the mixed model fitted
     with all 27 wells, with its conditional standard error. A large positive value means
     the well errs more than its covariates suggest. Wells with 3-12 bins have noisy effects.
  B. Leave-one-well-out expectation: the mixed model is refitted WITHOUT the well, and only the
     fixed part (no random effect) predicts that well's bins. Observed - expected is the
     out-of-well residual; this removes the circularity of letting a poor well shape the
     coefficients that are then used to "explain" it.

Both are associations with the covariates, not mechanisms. frac_dt_out uses the DT of the
test well (retrospective diagnostic), so it is partly circular with the error.

Usage: python 07_well_effects.py --source nested
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import REV

TERMS = ["depth_z", "frac_dt_out", "knn_z", "shale_frac", "log_thick_z", "calumbi_frac", "log_n_z"]
FORMULA = "MAE ~ " + " + ".join(TERMS)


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


def design(df: pd.DataFrame) -> np.ndarray:
    return np.c_[np.ones(len(df)), df[TERMS].values.astype(float)]


def fixed_part(res, df: pd.DataFrame) -> np.ndarray:
    beta = np.array([res.fe_params["Intercept"]] + [res.fe_params[t] for t in TERMS], dtype=float)
    return design(df) @ beta


def wmean(x, w) -> float:
    return float(np.average(x, weights=w))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="nested", choices=["original", "nested"])
    args = ap.parse_args()
    folder = REV / f"mixed_{args.source}"
    b = pd.read_csv(folder / "bin_table.csv")
    wells = sorted(b["Well_Name"].unique())
    print(f"Bins: {len(b)} | wells: {len(wells)}")

    # ---------------- A. in-sample well effects --------------------------------------------
    full = fit_mixed(FORMULA, b)
    b = b.copy()
    b["fixed_all"] = fixed_part(full, b)
    re = full.random_effects
    try:
        recov = full.random_effects_cov()
    except Exception:  # noqa: BLE001
        recov = None
    tau2 = float(full.cov_re.iloc[0, 0])
    icc = tau2 / (tau2 + full.scale)
    print(f"Mixed model on all wells ({full.method_used}); ICC = {icc:.3f}")

    rows = []
    for w in wells:
        g = b[b["Well_Name"] == w]
        u = float(np.asarray(re[w]).ravel()[0])
        se_u = np.nan
        if recov is not None:
            try:
                se_u = float(np.sqrt(np.asarray(recov[w]).ravel()[0]))
            except Exception:  # noqa: BLE001
                se_u = np.nan
        if not np.isfinite(se_u):
            # Fallback (approximate): conditional SD of a random intercept given the estimated variance
            # components and n_j equally weighted bins; ignores uncertainty in the fixed effects.
            n_j = len(g)
            se_u = float(np.sqrt(tau2 * full.scale / (full.scale + n_j * tau2)))
            se_is_fallback = True
        rows.append({"Well_Name": w, "bins": len(g), "N": int(g["N"].sum()),
                     "MAE_observed": wmean(g["MAE"], g["N"]),
                     "MAE_expected_fixed": wmean(g["fixed_all"], g["N"]),
                     "well_effect_u": u, "well_effect_se": se_u})
    tab = pd.DataFrame(rows)
    tab["u_ci_low"] = tab["well_effect_u"] - 1.96 * tab["well_effect_se"]
    tab["u_ci_high"] = tab["well_effect_u"] + 1.96 * tab["well_effect_se"]
    tab["u_excludes_zero"] = (tab["u_ci_low"] > 0) | (tab["u_ci_high"] < 0)

    # ---------------- B. leave-one-well-out expectation ------------------------------------
    oow_exp, oow_res, oow_ok = [], [], []
    for w in wells:
        tr, te = b[b["Well_Name"] != w], b[b["Well_Name"] == w]
        try:
            m = fit_mixed(FORMULA, tr)
            exp_bin = fixed_part(m, te)
            oow_exp.append(wmean(exp_bin, te["N"]))
            oow_res.append(wmean(te["MAE"], te["N"]) - oow_exp[-1])
            oow_ok.append(True)
        except RuntimeError as e:
            print(f"[warn] {w}: {e}")
            oow_exp.append(np.nan); oow_res.append(np.nan); oow_ok.append(False)
        print(f"  leave-one-well-out fit done: {w}")
    tab["MAE_expected_without_well"] = oow_exp
    tab["residual_without_well"] = oow_res
    sd_res = float(np.nanstd(tab["residual_without_well"], ddof=1))
    tab["residual_z"] = tab["residual_without_well"] / sd_res

    tab = tab.sort_values("residual_without_well", ascending=False).reset_index(drop=True)
    tab["Well"] = tab["Well_Name"].str.replace("-SES", "", regex=False)
    tab.to_csv(folder / "well_effects.csv", index=False)

    cols = ["Well", "bins", "MAE_observed", "MAE_expected_fixed", "well_effect_u", "well_effect_se",
            "u_excludes_zero", "MAE_expected_without_well", "residual_without_well", "residual_z"]
    pd.set_option("display.width", 220)
    print("\n" + "=" * 100 + "\nWell effects (sorted by out-of-well residual)\n" + "=" * 100)
    print(tab[cols].round(2).to_string(index=False))
    print(f"\nSD of the out-of-well residuals across wells = {sd_res:.2f} µs/ft")
    print("Reading: residual > 0 = the well errs more than the covariates (fitted without it) lead us to expect.\n"
          "A large residual_z (> 2) marks a well that the covariates do not explain; |u| with an interval excluding 0\n"
          "is the in-sample counterpart. These are associations, not mechanisms; 3-12 bins per well make each value noisy.")

    # ---------------- figure ---------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = tab.iloc[::-1].reset_index(drop=True)
        fig, ax = plt.subplots(1, 2, figsize=(12, 7.5), sharey=True)
        ax[0].errorbar(s["well_effect_u"], range(len(s)), xerr=1.96 * s["well_effect_se"], fmt="o",
                       color="#2c3e50", ecolor="#7f8c8d", capsize=2)
        ax[0].axvline(0, color="k", lw=.8)
        ax[0].set_title("A. Well effect (random intercept ± 1.96 SE)")
        ax[0].set_xlabel("MAE above (+) / below (−) the covariate expectation [µs/ft]")
        ax[1].scatter(s["residual_without_well"], range(len(s)), color="#c0392b")
        ax[1].axvline(0, color="k", lw=.8)
        ax[1].set_title("B. Observed − expected MAE, model fitted without the well")
        ax[1].set_xlabel("[µs/ft]")
        ax[0].set_yticks(range(len(s)))
        ax[0].set_yticklabels(s["Well"], fontsize=8)
        for a in ax:
            a.grid(axis="x", alpha=.3)
        plt.tight_layout()
        plt.savefig(folder / "fig_well_effects.png", dpi=200, bbox_inches="tight")
        print(f"Figure written to {folder / 'fig_well_effects.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] figure not written: {e}")
    print(f"Table written to {folder / 'well_effects.csv'}")


if __name__ == "__main__":
    main()
