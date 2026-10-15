"""Recompute, from data, every hypothesis test that feeds Table S8 (Holm / BH adjustment).

WHY THIS SCRIPT EXISTS
  04_stats_existing.py applies Holm and BH to p-values that were typed by hand (lines 295-300) and that
  came from the single-search run. This script computes each p-value from the data and then adjusts
  them, so every number in Table S8 is reproducible. It reads the same inputs as notebook
  13b_geological_hypotheses_nested.ipynb and re-derives the same quantities.

TESTS (family of 6, as in Table S8)
  H1 bins          Spearman(depth bin, bin MAE); bins of 200 m with N >= 50
  H1 partial       rank-based partial Spearman of depth and MAE controlling for N (Pearson partial
                   correlation of the ranks; df = bins - 3). The notebook 13b version (Spearman of residuals
                   of regressions on raw N) is also reported as information.
  H1 well level    Spearman(top of the mapped formation interval, well R2) - EXPLORATORY; other
                   definitions of "top" (logged interval, bottom, mean) are reported for comparison
  H3 well 1069     Spearman(RHOB, |error|) within the well
  H6 samples       Spearman(layer thickness, |error|), all samples
  H7               Mann-Whitney U, R2 of vertical (<=5 deg or no survey) vs directional (>20 deg) wells

OUTPUT (results/revision/final/)
  table_hypothesis_tests_nested.csv   exact statistics and p-values, Holm and BH adjusted
  table_hypothesis_tests_checks.csv   comparison with the values printed by notebook 13b (self-check)

BACKEND
  scipy is used when installed. Otherwise a small built-in implementation (Student-t via the
  incomplete beta function; Mann-Whitney with tie correction and continuity correction, as
  scipy.stats.mannwhitneyu(method='asymptotic')) is used. The backend is printed and saved.

Usage:  python 11_hypothesis_tests_nested.py [--source nested|original]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "results" / "revision"
DATA = ROOT / "data" / "processed" / "wells_iqr_with_lithology.csv"
DIRECTIONAL = ROOT / "data" / "raw" / "directionals" / "directional_wells.csv"
FORMATIONS = ROOT / "data" / "formations.csv"
NESTED_DIR = REV / "final" / "nested_xgb_3seeds"
ORIG_METRICS = REV / "stats_original" / "per_well_metrics_xgboost.csv"
OUT = REV / "final"

# ----------------------------------------------------------------------------- statistics backend
try:
    from scipy import stats as _st
    BACKEND = "scipy " + __import__("scipy").__version__

    def spearman(x, y):
        r = _st.spearmanr(x, y)
        return float(r[0]), float(r[1])

    def mwu(x, y):
        r = _st.mannwhitneyu(x, y, alternative="two-sided")
        return float(r.statistic), float(r.pvalue)

    def _t_two_sided_p(t, df):
        return float(2 * _st.t.sf(abs(t), df))
except ImportError:  # pragma: no cover - fallback used where scipy is unavailable
    BACKEND = "built-in fallback (numpy)"

    def _betacf(a, b, x):
        tiny, eps = 1e-300, 3e-16
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 10000):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d; d = d if abs(d) > tiny else tiny
            c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
            d = 1.0 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d; d = d if abs(d) > tiny else tiny
            c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
            d = 1.0 / d; de = d * c; h *= de
            if abs(de - 1.0) < eps:
                break
        return h

    def _log_betai(a, b, x):  # log of regularized incomplete beta I_x(a, b)
        if x <= 0:
            return -math.inf
        if x >= 1:
            return 0.0
        lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
        if x < (a + 1) / (a + b + 2):
            return lbt + math.log(_betacf(a, b, x)) - math.log(a)
        return math.log1p(-math.exp(lbt + math.log(_betacf(b, a, 1 - x)) - math.log(b)))

    def _t_two_sided_p(t, df):
        x = df / (df + t * t)
        return math.exp(_log_betai(df / 2.0, 0.5, x))

    def spearman(x, y):
        rx = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
        ry = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
        r = float(np.corrcoef(rx, ry)[0, 1])
        n = len(rx)
        if abs(r) >= 1:
            return r, 0.0
        t = r * math.sqrt((n - 2) / (1 - r * r))
        return r, _t_two_sided_p(t, n - 2)

    def _u_counts(n1, n2):
        """number of rank arrangements giving each value of U (exact null distribution)"""
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def c(a, b):
            if a == 0 or b == 0:
                return (1,)
            left, right = c(a - 1, b), c(a, b - 1)       # c(a,b,u) = c(a-1,b,u-b) + c(a,b-1,u)
            out = [0] * (a * b + 1)
            for u, v in enumerate(left):
                out[u + b] += v
            for u, v in enumerate(right):
                out[u] += v
            return tuple(out)
        return c(n1, n2)

    def mwu(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        n1, n2 = len(x), len(y)
        allv = np.concatenate([x, y])
        ranks = pd.Series(allv).rank(method="average").to_numpy()
        u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
        u2 = n1 * n2 - u1
        n = n1 + n2
        has_ties = len(np.unique(allv)) < n
        if min(n1, n2) <= 8 and not has_ties:             # same rule as scipy method='auto'
            cnt = _u_counts(n1, n2)
            tot = float(sum(cnt))
            umax = int(round(max(u1, u2)))
            return float(u1), min(1.0, 2.0 * sum(cnt[umax:]) / tot)
        _, cn = np.unique(allv, return_counts=True)
        s = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - (cn ** 3 - cn).sum() / (n * (n - 1))))
        z = (max(u1, u2) - n1 * n2 / 2.0 - 0.5) / s
        return float(u1), min(1.0, math.erfc(z / math.sqrt(2.0)))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0; m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def benjamini_hochberg(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)[::-1]; adj = np.empty_like(p); prev = 1.0
    for rank, i in enumerate(order):
        prev = min(prev, p[i] * m / (m - rank)); adj[i] = prev
    return adj


# ----------------------------------------------------------------------------- data (same merges as notebook 13b)
def load(source: str):
    main = pd.read_csv(DATA)
    if source == "nested":
        pred = pd.read_csv(NESTED_DIR / "lowo_xgboost_predictions.csv")
        metr = pd.read_csv(NESTED_DIR / "lowo_xgboost_results.csv")
    else:
        raise SystemExit("--source original needs the original prediction files; see 04_stats_existing.py")
    cols = [c for c in ["DEPTH", "Well_Name", "Lithology", "Lithology_Segment_ID", "Lithology_Segment_Thickness"]
            if c in main.columns]
    df = pred.merge(main[cols], on=["DEPTH", "Well_Name"], how="left")
    df["residual"] = df["DT_pred"] - df["DT_real"]
    df["abs_error"] = df["residual"].abs()
    df = df.merge(metr[["Well_Name", "R2", "RMSE", "MAE"]], on="Well_Name", how="left")
    return df, metr


def residualize(y, x):
    """Exactly the function of notebook 13b (np.cov uses ddof=1, np.var uses ddof=0)."""
    slope = np.cov(x, y)[0, 1] / np.var(x)
    intercept = np.mean(y) - slope * np.mean(x)
    return y - (slope * x + intercept)


def partial_spearman_ranks(a, b, c):
    """Textbook partial Spearman: Pearson partial correlation of the ranks (sensitivity check)."""
    ra, rb, rc = (pd.Series(v).rank().to_numpy() for v in (a, b, c))
    rab, rac, rbc = np.corrcoef(ra, rb)[0, 1], np.corrcoef(ra, rc)[0, 1], np.corrcoef(rb, rc)[0, 1]
    r = (rab - rac * rbc) / math.sqrt((1 - rac ** 2) * (1 - rbc ** 2))
    n = len(ra)
    t = r * math.sqrt((n - 3) / (1 - r * r))
    return r, _t_two_sided_p(t, n - 3), n - 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="nested", choices=["nested"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"statistics backend: {BACKEND}")

    df, metr = load(args.source)
    print(f"samples {len(df):,}  wells {df['Well_Name'].nunique()}  (thickness missing: "
          f"{df['Lithology_Segment_Thickness'].isna().sum():,})")

    rows, checks = [], []

    def add(test, family, rho_or_stat, p, n, note=""):
        rows.append({"test": test, "in_multiple_testing_family": family, "statistic": rho_or_stat,
                     "p_exact": p, "n": n, "note": note})

    # ---- H1 depth bins ------------------------------------------------------------------------
    df["DEPTH_bin"] = (df["DEPTH"] // 200 * 200).astype(int)
    ds = (df.groupby("DEPTH_bin").agg(MAE_mean=("abs_error", "mean"), N=("residual", "count"))
          .reset_index().query("N >= 50"))
    r_h1, p_h1 = spearman(ds["DEPTH_bin"], ds["MAE_mean"])
    r_nm, p_nm = spearman(ds["N"], ds["MAE_mean"])
    r_dn, p_dn = spearman(ds["DEPTH_bin"], ds["N"])
    mae_res = residualize(ds["MAE_mean"].to_numpy(float), ds["N"].to_numpy(float))
    dep_res = residualize(ds["DEPTH_bin"].to_numpy(float), ds["N"].to_numpy(float))
    r_pa, p_pa = spearman(dep_res, mae_res)
    r_pr, p_pr, dfp = partial_spearman_ranks(ds["DEPTH_bin"].to_numpy(float), ds["MAE_mean"].to_numpy(float),
                                             ds["N"].to_numpy(float))
    n_bins = len(ds)
    add("H1 depth-bin level, Spearman (MAE vs depth)", True, r_h1, p_h1, n_bins)
    add("H1 depth-bin level, partial Spearman (controlling N)", True, r_pr, p_pr, n_bins,
        f"rank-based partial Spearman (Pearson partial correlation of ranks); df={dfp}")
    add("(info) N x MAE, Spearman", False, r_nm, p_nm, n_bins)
    add("(info) depth x N, Spearman", False, r_dn, p_dn, n_bins)
    add("(info) partial, notebook 13b version (Spearman of residuals of regressions on raw N)", False, r_pa, p_pa,
        n_bins, "kept only to document the first computation; not used in the manuscript")

    # ---- H1 well level: several definitions of 'top' ---------------------------------------------
    wd = (df.groupby("Well_Name").agg(DEPTH_min=("DEPTH", "min"), DEPTH_max=("DEPTH", "max"),
                                      DEPTH_mean=("DEPTH", "mean"), N=("DT_real", "count"),
                                      DT_std=("DT_real", "std"))
          .reset_index().merge(metr[["Well_Name", "R2", "RMSE"]], on="Well_Name"))
    well_levels = {}
    for col, label in [("DEPTH_min", "top of logged interval (min DEPTH)"),
                       ("DEPTH_max", "bottom of logged interval (max DEPTH)"),
                       ("DEPTH_mean", "mean depth")]:
        r, p = spearman(wd[col], wd["R2"])
        well_levels[col] = (r, p)
        add(f"(info) H1 well level, {label} vs R2", False, r, p, len(wd))
    if FORMATIONS.exists():
        fm = pd.read_csv(FORMATIONS, sep=";")
        top = fm.groupby("Well_Name")["depth_start"].min().rename("Formation_top").reset_index()
        w2 = wd.merge(top, on="Well_Name")
        r, p = spearman(w2["Formation_top"], w2["R2"])
        add("(info) H1 well level, top of mapped formation interval vs R2", False, r, p, len(w2))
        well_levels["Formation_top"] = (r, p)
    # entry of the multiple-testing family: top of the mapped formation interval (formations.csv)
    r_w, p_w = well_levels["Formation_top"]
    add("H1 well level, Spearman (top of mapped formation interval vs R2)", True, r_w, p_w, len(wd),
        "exploratory; top = smallest depth_start in data/formations.csv")
    # same quantity with the single-search R2 (the run that produced Table S8) to prove the origin of 0.408 / 0.035
    if ORIG_METRICS.exists():
        o = pd.read_csv(ORIG_METRICS)[["Well_Name", "R2"]].merge(w2[["Well_Name", "Formation_top"]], on="Well_Name")
        r_wo, p_wo = spearman(o["Formation_top"], o["R2"])
        add("(info) H1 well level, same, single-search R2", False, r_wo, p_wo, len(o),
            "reproduces the value printed in the first submission")

    # ---- H3 well 1069 -----------------------------------------------------------------------------
    sub = df[df["Well_Name"] == "3-BRSA-1069-SES"]
    feats = pd.read_csv(DATA, usecols=["DEPTH", "Well_Name", "RHOB", "NPHI"])
    if "RHOB" not in sub.columns:
        sub = sub.merge(feats, on=["DEPTH", "Well_Name"], how="left")
    r_rh, p_rh = spearman(sub["RHOB"], sub["abs_error"])
    r_np, p_np = spearman(sub["NPHI"], sub["abs_error"])
    add("H3 well 1069, Spearman RHOB x error", True, r_rh, p_rh, len(sub))
    add("(info) well 1069, Spearman NPHI x error", False, r_np, p_np, len(sub))

    # ---- H6 ---------------------------------------------------------------------------------------
    dth = df.dropna(subset=["Lithology_Segment_Thickness"])
    r_h6, p_h6 = spearman(dth["Lithology_Segment_Thickness"], dth["abs_error"])
    add("H6 sample level, Spearman (thickness vs error)", True, r_h6, p_h6, len(dth),
        "samples are serially correlated within wells: p is not interpretable as independent evidence")

    # ---- H7 ---------------------------------------------------------------------------------------
    dd = pd.read_csv(DIRECTIONAL)
    mx = dd.groupby("Well_Name")["INCL"].max().rename("Max_INCL").reset_index()
    mx["Dir_Category"] = np.where(mx["Max_INCL"] > 20, "Directional (>20)",
                                  np.where(mx["Max_INCL"] > 5, "Slight (5-20)", "Vertical (<=5)"))
    h7 = metr[["Well_Name", "R2"]].merge(mx[["Well_Name", "Dir_Category"]], on="Well_Name", how="left")
    h7["Dir_Category"] = h7["Dir_Category"].fillna("Vertical (<=5)")  # no survey -> vertical (notebook 13b)
    xv = h7.loc[h7["Dir_Category"] == "Vertical (<=5)", "R2"].to_numpy()
    xd = h7.loc[h7["Dir_Category"] == "Directional (>20)", "R2"].to_numpy()
    u, p_u = mwu(xv, xd)
    add("H7 Mann-Whitney U (vertical vs directional)", True, u, p_u, len(xv) + len(xd),
        f"n_vertical={len(xv)}, n_directional={len(xd)}, mean R2 {xv.mean():.4f} vs {xd.mean():.4f}")

    # ---- triage: DT variability x R2 ---------------------------------------------------------------
    r_sd, p_sd = spearman(wd["DT_std"], wd["R2"])
    add("(info) DT std x R2 across wells, Spearman", False, r_sd, p_sd, len(wd))

    res = pd.DataFrame(rows)
    res.loc[res["p_exact"] == 0, "note"] = res.loc[res["p_exact"] == 0, "note"].astype(str) + \
        " p underflows float64 (< 1e-300)"
    fam = res["in_multiple_testing_family"]
    res.loc[fam, "p_holm"] = holm(res.loc[fam, "p_exact"].to_numpy())
    res.loc[fam, "q_BH"] = benjamini_hochberg(res.loc[fam, "p_exact"].to_numpy())
    res["significant_after_BH_0.05"] = res["q_BH"] < 0.05
    res["backend"] = BACKEND
    res.to_csv(OUT / "table_hypothesis_tests_nested.csv", index=False)

    # ---- self-check against what notebook 13b printed ------------------------------------------------
    def chk(name, got, exp, tol, what="value"):
        ok = abs(got - exp) <= tol
        checks.append({"quantity": name, "recomputed": got, "notebook_13b_printed": exp, "tolerance": tol,
                       "status": "OK" if ok else "DIFFERENT"})
    chk("H1 rho depth x MAE", r_h1, -0.676, 0.0006); chk("H1 p depth x MAE", p_h1, 0.0004, 0.00006)
    chk("N x MAE rho", r_nm, -0.450, 0.0006); chk("N x MAE p", p_nm, 0.0314, 0.00006)
    chk("depth x N rho", r_dn, 0.362, 0.0006); chk("depth x N p", p_dn, 0.0899, 0.00006)
    chk("partial rho, notebook 13b version (residuals)", r_pa, -0.548, 0.0006)
    chk("partial p, notebook 13b version (residuals)", p_pa, 0.0067, 0.00006)
    chk("H6 rho", r_h6, -0.0193, 0.00006)
    chk("DT std x R2 rho", r_sd, 0.439, 0.0006); chk("DT std x R2 p", p_sd, 0.0220, 0.00006)
    chk("H7 U", u, 59.0, 0.05); chk("H7 p", p_u, 0.4464, 0.00006)
    chk("H7 mean R2 vertical", xv.mean(), 0.8010, 0.00006); chk("H7 mean R2 directional", xd.mean(), 0.7592, 0.00006)
    chk("1069 rho RHOB x error (manuscript 4.2)", r_rh, -0.648, 0.0006)
    chk("1069 rho NPHI x error (manuscript 4.2)", r_np, 0.467, 0.0006)
    if ORIG_METRICS.exists():
        chk("H1 well level rho, single-search R2 (first submission)", r_wo, 0.408, 0.0006)
        chk("H1 well level p, single-search R2 (first submission)", p_wo, 0.0347, 0.00006)
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "table_hypothesis_tests_checks.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70)
    print("\n=== tests ===")
    print(res[["test", "statistic", "p_exact", "p_holm", "q_BH", "n"]].to_string(index=False,
          float_format=lambda v: f"{v:.6g}"))
    print("\n=== self-check vs notebook 13b ===")
    print(ck.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    bad = ck[ck["status"] != "OK"]
    print("\nALL CHECKS OK" if bad.empty else f"\n{len(bad)} CHECK(S) DIFFER - inspect before using Table S8")


if __name__ == "__main__":
    main()
