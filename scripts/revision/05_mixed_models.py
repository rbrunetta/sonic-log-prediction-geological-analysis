"""Multivariable analysis with well-level clustering (mixed-effects models).

Addresses R2 #10 (independent contribution of factors), R2 #13 (formation x lithology
interaction), R2 #14 (non-independence of samples within wells) and R2 #11 (extrapolation
defined retrospectively / normalised k-NN).

Unit of analysis: depth bins (default 200 m) inside each well - the same aggregation
already used for H1 in the manuscript - so that the ~230,000 autocorrelated samples are NOT
treated as independent observations.

Per outer (held-out) well the training set is "all other wells", exactly as in LOWO, and
the following quantities are computed for every test sample:
  * response extrapolation (H2): DT outside the P5-P95 range of the training DT
  * attribute extrapolation (H3): any feature outside its training P5-P95 range
  * normalised k-NN distance: mean distance to the k nearest TRAINING samples in the
    standardised (GR, RT90, RHOB, NPHI) space (k = --knn-k)
Then bins are aggregated and two models are fitted:
  Model A (bin level): MAE_bin ~ depth + frac_DT_outside + knn_distance + shale_fraction
                       + log(segment thickness) + calumbi_fraction + log(N), random intercept = well
  Model B (cell level): MAE_cell ~ formation_group * lithology_group, random intercept = well,
                       with a likelihood-ratio test of the interaction.
Sensitivity: cluster-robust OLS, VIF, leave-out of the four low-performing wells.

Usage
  python 05_mixed_models.py                 # original XGBoost predictions
  python 05_mixed_models.py --source nested # nested XGBoost predictions
Needs: numpy, pandas, scipy, scikit-learn, statsmodels.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from common import BASELINE_PREDICTIONS, FEATURES, REV, load_data

LOW_WELLS = ["3-BRSA-1069-SES", "1-BRSA-930D-SES", "3-BRSA-1207-SES", "1-BRSA-1013-SES"]


def get_predictions(source: str, seeds=(0,)) -> pd.DataFrame:
    """XGBoost LOWO predictions. For source='nested', DT_pred is the mean over the seed runs
    nested_xgboost (offset 0) and nested_xgboost_seed<k> (offset k) that exist and are complete."""
    if source == "nested":
        frames = []
        for k in seeds:
            stem = "nested_xgboost" if k == 0 else f"nested_xgboost_seed{k}"
            p = REV / stem / "lowo_xgboost_nested_predictions.csv"
            if p.exists():
                frames.append(pd.read_csv(p))
            else:
                print(f"[warn] {p} not found; seed offset {k} skipped")
        if frames:
            ref = frames[0]
            for d in frames[1:]:
                if len(d) != len(ref) or not np.allclose(d["DEPTH"].values, ref["DEPTH"].values):
                    raise ValueError("XGBoost seed runs are not row-aligned")
            out = ref.copy()
            out["DT_pred"] = np.mean([d["DT_pred"].values for d in frames], axis=0)
            print(f"[info] XGBoost nested predictions: mean of {len(frames)} seed run(s)")
            return out
        print("[warn] nested predictions not found, using original")
    return pd.read_csv(BASELINE_PREDICTIONS["xgboost"])


def sample_table(df: pd.DataFrame, pred: pd.DataFrame, k: int, stride: int) -> pd.DataFrame:
    cols = ["Well_Name", "DEPTH", "Formation", "Lithology", "Lithology_Segment_Thickness"]
    t = pred[["Well_Name", "DEPTH", "DT_real", "DT_pred"]].merge(df[cols], on=["Well_Name", "DEPTH"], how="left")
    t["abs_err"] = (t["DT_pred"] - t["DT_real"]).abs()
    t["dt_out"] = False
    t["feat_out"] = False
    t["knn_dist"] = np.nan
    for w in sorted(t["Well_Name"].unique()):
        tr, te = df[df["Well_Name"] != w], df[df["Well_Name"] == w]
        p5, p95 = tr["DT"].quantile(0.05), tr["DT"].quantile(0.95)
        feat_out = np.zeros(len(te), dtype=bool)
        for f in FEATURES:
            lo, hi = tr[f].quantile(0.05), tr[f].quantile(0.95)
            feat_out |= ((te[f] < lo) | (te[f] > hi)).values
        mu, sd = tr[FEATURES].mean(), tr[FEATURES].std(ddof=0)
        nn = NearestNeighbors(n_neighbors=k).fit(((tr[FEATURES] - mu) / sd).values[::stride])
        dist, _ = nn.kneighbors(((te[FEATURES] - mu) / sd).values)
        m = (t["Well_Name"] == w).values
        # align by DEPTH (te is depth sorted; t preserves prediction order -> merge on depth)
        order = pd.Series(np.arange(len(te)), index=te["DEPTH"].values)
        idx = order.reindex(t.loc[m, "DEPTH"].values).values.astype(int)
        t.loc[m, "dt_out"] = ((t.loc[m, "DT_real"] < p5) | (t.loc[m, "DT_real"] > p95)).values
        t.loc[m, "feat_out"] = feat_out[idx]
        t.loc[m, "knn_dist"] = dist.mean(axis=1)[idx]
        print(f"  k-NN/extrapolation flags computed for {w}")
    return t


def bin_table(t: pd.DataFrame, width: float, min_n: int) -> pd.DataFrame:
    t = t.copy()
    t["bin"] = np.floor(t["DEPTH"] / width).astype(int)
    t["is_shale"] = (t["Lithology"] == "shale").astype(float)
    t["is_calumbi"] = t["Formation"].str.contains("CALUMBI").astype(float)
    g = t.groupby(["Well_Name", "bin"])
    b = g.agg(N=("abs_err", "size"), MAE=("abs_err", "mean"), depth=("DEPTH", "mean"),
              frac_dt_out=("dt_out", "mean"), frac_feat_out=("feat_out", "mean"),
              knn=("knn_dist", "mean"), shale_frac=("is_shale", "mean"),
              calumbi_frac=("is_calumbi", "mean"),
              thick=("Lithology_Segment_Thickness", "mean")).reset_index()
    b = b[b["N"] >= min_n].copy()
    for c in ("depth", "knn"):
        b[c + "_z"] = (b[c] - b[c].mean()) / b[c].std(ddof=0)
    b["log_thick_z"] = (np.log1p(b["thick"]) - np.log1p(b["thick"]).mean()) / np.log1p(b["thick"]).std(ddof=0)
    b["log_n_z"] = (np.log(b["N"]) - np.log(b["N"]).mean()) / np.log(b["N"]).std(ddof=0)
    return b


def vif_table(b: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = b[cols].values.astype(float)
    corr = np.corrcoef(X, rowvar=False)
    inv = np.linalg.inv(corr)
    return pd.DataFrame({"term": cols, "VIF": np.diag(inv)})


def fit_mixed(formula: str, data: pd.DataFrame, reml: bool = True):
    """Fit a random-intercept model and REJECT degenerate fits.

    statsmodels may report 'Converged: Yes' while returning a degenerate solution
    (intercept 0, log-likelihood inf, NaN standard errors). Several optimisers are tried
    and a fit is accepted only if the likelihood, the fixed-effect SEs and the intercept
    are finite / non-zero.
    """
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


def cluster_ols(formula: str, data: pd.DataFrame):
    return smf.ols(formula, data).fit(cov_type="cluster",
                                      cov_kwds={"groups": pd.factorize(data["Well_Name"])[0]})


def lith_group(s: str) -> str:
    if s == "shale":
        return "shale"
    if s in ("sandstone", "conglomeratic_sandstone", "conglomerate", "breccia", "diamictite"):
        return "sandstone_coarse"
    if s in ("marl", "calcilutite", "limestone"):
        return "carbonate_marl"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="original", choices=["original", "nested"])
    ap.add_argument("--bin-width", type=float, default=200.0)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--knn-stride", type=int, default=2, help="use every k-th training sample for the k-NN index")
    ap.add_argument("--xgb-seeds", default="0",
                    help="nested source only: seed offsets of XGBoost runs to average (e.g. 0,1,2); "
                         "default '0' = single run (unchanged behaviour)")
    args = ap.parse_args()
    xgb_seeds = tuple(int(x) for x in args.xgb_seeds.split(",") if x.strip() != "")
    out = REV / f"mixed_{args.source}"
    out.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print("Computing extrapolation flags and k-NN distances ...")
    t = sample_table(df, get_predictions(args.source, xgb_seeds), args.knn_k, args.knn_stride)
    b = bin_table(t, args.bin_width, args.min_n)
    b.to_csv(out / "bin_table.csv", index=False)
    print(f"\nBins: {len(b)} | wells: {b['Well_Name'].nunique()}")

    terms = ["depth_z", "frac_dt_out", "knn_z", "shale_frac", "log_thick_z", "calumbi_frac", "log_n_z"]
    formula = "MAE ~ " + " + ".join(terms)

    print("\n" + "=" * 90 + "\nVIF (Model A predictors)\n" + "=" * 90)
    vif = vif_table(b, terms)
    vif.to_csv(out / "vif.csv", index=False)
    print(vif.round(2).to_string(index=False))

    print("\n" + "=" * 90 + "\nMODEL A - linear mixed model, random intercept per well\n" + "=" * 90)
    mixed_ok = True
    try:
        ma = fit_mixed(formula, b)
        print(f"(optimiser accepted: {ma.method_used})")
        print(ma.summary())
        tau2 = float(ma.cov_re.iloc[0, 0])
        icc = tau2 / (tau2 + ma.scale)
        print(f"ICC (share of residual variance between wells) = {icc:.3f}")
        ci = ma.conf_int()
        coefs = pd.DataFrame({"coef": ma.fe_params, "se": ma.bse_fe, "p": ma.pvalues[ma.fe_params.index],
                              "ci_low": ci.loc[ma.fe_params.index, 0], "ci_high": ci.loc[ma.fe_params.index, 1]})
        coefs.to_csv(out / "model_A_mixed_coefficients.csv")
    except RuntimeError as e:
        mixed_ok = False
        print(f"[warn] {e}\n       Mixed-effects fit is NOT reliable for this data; use the cluster-robust OLS below.")

    print("\nCluster-robust OLS (SE clustered by well; 27 clusters - small-sample caveat)")
    ols = cluster_ols(formula, b)
    print(ols.summary().tables[1])
    pd.DataFrame({"coef": ols.params, "se": ols.bse, "p": ols.pvalues,
                  "ci_low": ols.conf_int()[0], "ci_high": ols.conf_int()[1]}).to_csv(
        out / "model_A_cluster_ols_coefficients.csv")
    print(f"R2 (OLS) = {ols.rsquared:.3f}")

    print("\nSensitivity (cluster-robust OLS): refitted excluding each low-performing well")
    rows = []
    for w in LOW_WELLS:
        m = cluster_ols(formula, b[b["Well_Name"] != w])
        for term in terms:
            rows.append({"excluded": w, "term": term, "coef": m.params[term], "p": m.pvalues[term]})
    sens = pd.DataFrame(rows)
    sens.to_csv(out / "model_A_leave_out_low_wells.csv", index=False)
    print("coefficients:\n" + sens.pivot(index="term", columns="excluded", values="coef").round(3).to_string())
    print("p-values:\n" + sens.pivot(index="term", columns="excluded", values="p").round(3).to_string())

    # ----------------------------------------------------------------- model B
    print("\n" + "=" * 90 + "\nMODEL B - formation x lithology (cell level), cluster-robust OLS\n" + "=" * 90)
    t["form2"] = np.where(t["Formation"].str.contains("CALUMBI"), "Calumbi", "nonCalumbi")
    t["lith3"] = t["Lithology"].map(lith_group)
    t = t[t["lith3"] != "other"]
    cell = (t.groupby(["Well_Name", "form2", "lith3"]).agg(N=("abs_err", "size"), MAE=("abs_err", "mean"))
            .reset_index())
    cell = cell[cell["N"] >= 30]
    cell.to_csv(out / "cell_table.csv", index=False)
    print(f"Cells (well x formation x lithology group, N>=30): {len(cell)}")
    print(cell.groupby(["form2", "lith3"]).agg(cells=("MAE", "size"), wells=("Well_Name", "nunique"),
                                                N=("N", "sum"), MAE_mean=("MAE", "mean")).round(2).to_string())
    try:
        mb = cluster_ols("MAE ~ C(form2) * C(lith3)", cell)
        print(mb.summary().tables[1])
        idx = [i for i, n in enumerate(mb.params.index) if ":" in n]
        R = np.eye(len(mb.params))[idx]
        w = mb.wald_test(R, use_f=False, scalar=True)
        print(f"\nJoint Wald test of the formation x lithology interaction (cluster-robust): "
              f"chi2={float(w.statistic):.2f}, df={len(idx)}, p={float(w.pvalue):.4f}")
        print("Few wells per cell (see table): low power; a non-significant interaction is NOT evidence of no interaction.")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Model B could not be fitted ({e}). Report the stratified table instead.")

    print(f"\nTables written to {out}")
    print("Caution: predictors are observational and correlated; coefficients describe associations, "
          "not demonstrated physical mechanisms.")


if __name__ == "__main__":
    main()
