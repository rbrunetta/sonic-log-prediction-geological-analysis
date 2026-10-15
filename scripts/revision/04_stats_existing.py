"""Statistical re-analysis of LOWO results (CPU only, runs in seconds-minutes).

Works on already-saved predictions (original results) or on the nested re-runs
(--source nested). Needs only numpy, pandas and scipy.

Addresses
  R2 #5 + minor #4 : non-significance != equivalence. All 15 pairwise comparisons, paired
                     bootstrap CIs (resampling wells), equivalence check (TOST via 90% CI
                     inside +/- delta) and Holm correction.
  R2 #7            : robustness of the "low-performing well" definition (thresholds,
                     normalised errors, cluster gap).
  R1 #4, R2 #13    : metrics stratified by formation and formation x lithology
                     (Calumbi vs non-Calumbi), with sample and well counts.
  R2 #14           : H7 with every well accounted for (vertical / 5-20 deg / >20 deg /
                     no survey), alternative groupings, permutation test and minimum
                     detectable difference (power).
  R1 #2a           : justification/power for alpha = 0.05 at n = 27 wells.

Usage
  python 04_stats_existing.py                      # original results
  python 04_stats_existing.py --source nested      # after running scripts 02 and 03
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (BASELINE_PREDICTIONS, REV, ROOT, TARGET, load_data, regression_metrics)

MODELS = ["xgboost", "histgb", "lightgbm", "randomforest", "mlp", "cnn"]
TREES = ["xgboost", "histgb", "lightgbm", "randomforest"]


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order):
        k = m - rank
        prev = min(prev, p[i] * m / k)
        adj[i] = prev
    return adj


def prediction_path(model: str, source: str) -> Path:
    if source == "nested":
        for stem in (f"nested_{model}",):  # never fall back to a *_smoke folder (3-4 wells only)
            cand = REV / stem / f"lowo_{model}_nested_predictions.csv"
            if cand.exists():
                return cand
        print(f"[warn] nested predictions for {model} not found; using original")
    return BASELINE_PREDICTIONS[model]


def per_well_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for w, g in pred.groupby("Well_Name"):
        rows.append({"Well_Name": w, "N": len(g), **regression_metrics(g["DT_real"], g["DT_pred"]),
                     "DT_sd": g["DT_real"].std(ddof=0)})
    return pd.DataFrame(rows)


def pairwise(res: dict[str, pd.DataFrame], deltas, B: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in combinations(res, 2):
        m = res[a][["Well_Name", "R2"]].merge(res[b][["Well_Name", "R2"]], on="Well_Name", suffixes=("_a", "_b"))
        d = (m["R2_a"] - m["R2_b"]).values
        n = len(d)
        boot = rng.choice(d, size=(B, n), replace=True).mean(axis=1)
        ci95, ci90 = np.percentile(boot, [2.5, 97.5]), np.percentile(boot, [5, 95])
        try:
            p_w = stats.wilcoxon(d).pvalue
        except ValueError:
            p_w = 1.0
        row = {"A": a, "B": b, "n_wells": n, "mean_diff_A_minus_B": d.mean(),
               "CI95_low": ci95[0], "CI95_high": ci95[1], "CI90_low": ci90[0], "CI90_high": ci90[1],
               "p_wilcoxon": p_w, "p_ttest": stats.ttest_rel(m["R2_a"], m["R2_b"]).pvalue,
               "cohen_dz": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan}
        for dl in deltas:
            row[f"equivalent_delta_{dl}"] = bool(ci90[0] > -dl and ci90[1] < dl)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].values)
    out["p_ttest_holm"] = holm(out["p_ttest"].values)
    return out


def classify_wells(df: pd.DataFrame) -> pd.Series:
    surv = pd.read_csv(ROOT / "data" / "processed" / "directional_wells.csv")
    mx = surv.groupby("Well_Name")["INCL"].max()
    cat = {}
    for w in sorted(df["Well_Name"].unique()):
        if w not in mx.index:
            cat[w] = "vertical_no_survey"
        else:
            v = mx[w]
            cat[w] = "vertical_<=5" if v <= 5 else ("directional_>20" if v > 20 else "slight_5-20")
    return pd.Series(cat, name="dir_class")


def perm_test_mean_diff(x, y, n_perm=20000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(np.mean(x) - np.mean(y))
    pool = np.concatenate([x, y])
    nx = len(x)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(pool[:nx].mean() - pool[nx:].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="original", choices=["original", "nested"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--deltas", default="0.01,0.02,0.03,0.05")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nn-seeds", default="0,1,2",
                    help="nested source only: training-seed offsets of MLP/CNN runs to average "
                         "(0 = nested_<model>, k = nested_<model>_seed<k>); per-well metrics are averaged "
                         "over seeds, predictions used by later sections are the seed-mean")
    ap.add_argument("--tree-seeds", default="0",
                    help="nested source only: seed offsets of tree-model runs to average "
                         "(0 = nested_<model>, k = nested_<model>_seed<k>). Default '0' = single run "
                         "(unchanged behaviour). Use '0,1,2' after running 02 with --seed-offset/--tag seedK.")
    ap.add_argument("--tree-seed-models", default="xgboost",
                    help="comma separated tree models to which --tree-seeds applies")
    args = ap.parse_args()
    deltas = [float(x) for x in args.deltas.split(",")]
    out = REV / f"stats_{args.source}"
    out.mkdir(parents=True, exist_ok=True)

    df = load_data()
    preds, res = {}, {}
    nn_offsets = [int(x) for x in args.nn_seeds.split(",") if x.strip() != ""]
    tree_offsets = [int(x) for x in args.tree_seeds.split(",") if x.strip() != ""]
    tree_seed_models = {x.strip() for x in args.tree_seed_models.split(",") if x.strip()}
    for m in MODELS:
        offsets = nn_offsets if m in ("mlp", "cnn") else (tree_offsets if m in tree_seed_models else [0])
        if args.source == "nested" and len(offsets) > 1:
            frames, per_seed = [], []
            for k in offsets:
                stem = f"nested_{m}" if k == 0 else f"nested_{m}_seed{k}"
                path = REV / stem / f"lowo_{m}_nested_predictions.csv"
                if not path.exists():
                    print(f"[warn] {path} not found; seed offset {k} skipped for {m}")
                    continue
                d = pd.read_csv(path)
                frames.append(d)
                per_seed.append(per_well_metrics(d).assign(seed=k))
            if len(frames) < 2:
                print(f"[warn] fewer than 2 seed runs found for {m}; using a single run")
                p = frames[0] if frames else pd.read_csv(prediction_path(m, args.source))
                res_m = per_well_metrics(p)
            else:
                ref = frames[0]
                for d in frames[1:]:
                    if len(d) != len(ref) or not np.allclose(d["DEPTH"].values, ref["DEPTH"].values):
                        raise ValueError(f"Seed runs of {m} are not row-aligned")
                p = ref.copy()
                p["DT_pred"] = np.mean([d["DT_pred"].values for d in frames], axis=0)  # seed-mean prediction
                allm = pd.concat(per_seed, ignore_index=True)
                mean_m = allm.drop(columns=["seed"]).groupby("Well_Name", as_index=False).mean(numeric_only=True)
                sd_m = allm.groupby("Well_Name")[["R2", "RMSE"]].std(ddof=1).add_suffix("_seed_sd").reset_index()
                res_m = mean_m.merge(sd_m, on="Well_Name")
                print(f"[info] {m}: per-well metrics averaged over {len(frames)} seeds "
                      f"(mean of seed-wise R2 = {res_m['R2'].mean():.4f})")
        else:
            p = pd.read_csv(prediction_path(m, args.source))
            res_m = per_well_metrics(p)
        preds[m] = p
        res[m] = res_m
        res[m].to_csv(out / f"per_well_metrics_{m}.csv", index=False)

    # ------------------------------------------------------------ 1. pairwise comparisons
    print("\n" + "=" * 100 + "\n1) PAIRWISE COMPARISONS (per-well R2; 15 pairs; bootstrap over wells)\n" + "=" * 100)
    pw = pairwise(res, deltas, args.boot, args.seed)
    pw.to_csv(out / "pairwise_comparisons.csv", index=False)
    show = ["A", "B", "mean_diff_A_minus_B", "CI95_low", "CI95_high", "p_wilcoxon", "p_wilcoxon_holm"] + \
           [f"equivalent_delta_{d}" for d in deltas]
    print(pw[show].round(4).to_string(index=False))
    print("\nReading: 'equivalent_delta_X' = True only if the 90% CI of the paired difference lies inside "
          "(-X, +X). A non-significant Wilcoxon test alone does NOT establish equivalence.")

    # ------------------------------------------------------------ 2. low-performing wells
    print("\n" + "=" * 100 + "\n2) ROBUSTNESS OF THE LOW-PERFORMING WELL DEFINITION\n" + "=" * 100)
    x = res["xgboost"].sort_values("R2")
    print("Sorted XGBoost R2 (lowest 10) and gap to the next well:")
    s = x[["Well_Name", "R2", "RMSE", "NRMSE", "MAE", "Bias", "DT_sd"]].head(10).copy()
    s["gap_to_next"] = x["R2"].diff().shift(-1).head(10)
    print(s.round(3).to_string(index=False))

    rules = {}
    for r2t in (0.60, 0.65, 0.70, 0.75, 0.80):
        rules[f"R2<{r2t}"] = lambda d, t=r2t: d["R2"] < t
    for rm in (5.0, 5.5, 6.0, 6.5, 7.0):
        rules[f"RMSE>{rm}"] = lambda d, t=rm: d["RMSE"] > t
    for nr in (0.45, 0.50, 0.55, 0.60):
        rules[f"NRMSE>{nr}"] = lambda d, t=nr: d["NRMSE"] > t
    rules["R2<0.70 OR RMSE>6.0"] = lambda d: (d["R2"] < 0.70) | (d["RMSE"] > 6.0)
    rules["R2<0.70 AND RMSE>6.0"] = lambda d: (d["R2"] < 0.70) & (d["RMSE"] > 6.0)
    rows = []
    for name, fn in rules.items():
        sets = {m: set(res[m].loc[fn(res[m]), "Well_Name"]) for m in TREES}
        inter = set.intersection(*sets.values())
        rows.append({"rule": name, "n_xgboost": len(sets["xgboost"]), "flagged_xgboost": ", ".join(sorted(sets["xgboost"])),
                     "n_in_all_4_trees": len(inter), "in_all_4_trees": ", ".join(sorted(inter))})
    rt = pd.DataFrame(rows)
    rt.to_csv(out / "low_performing_rules.csv", index=False)
    print("\n", rt[["rule", "n_xgboost", "n_in_all_4_trees", "in_all_4_trees"]].to_string(index=False))
    print("\nNOTE: a well meeting only the R2 criterion (e.g. 1-BRSA-930D-SES: R2=0.566, RMSE=5.35) contradicts the "
          "sentence stating that the R2 and RMSE criteria identify the same wells.")

    # ------------------------------------------------------------ 3. strata
    print("\n" + "=" * 100 + "\n3) METRICS BY FORMATION AND FORMATION x LITHOLOGY (XGBoost)\n" + "=" * 100)
    px = preds["xgboost"].merge(df[["Well_Name", "DEPTH", "Formation", "Lithology"]], on=["Well_Name", "DEPTH"], how="left")
    rows = []
    for key, g in px.groupby("Formation"):
        rows.append({"group": key, "N": len(g), "N_pct": 100 * len(g) / len(px), "wells": g["Well_Name"].nunique(),
                     **regression_metrics(g["DT_real"], g["DT_pred"])})
    calumbi = px["Formation"].str.contains("CALUMBI")
    for key, g in (("Calumbi", px[calumbi]), ("non-Calumbi", px[~calumbi])):
        rows.append({"group": key, "N": len(g), "N_pct": 100 * len(g) / len(px), "wells": g["Well_Name"].nunique(),
                     **regression_metrics(g["DT_real"], g["DT_pred"])})
    st = pd.DataFrame(rows)
    st.to_csv(out / "metrics_by_formation.csv", index=False)
    print(st.round(3).to_string(index=False))

    rows = []
    for (fm, lt), g in px.groupby(["Formation", "Lithology"]):
        rows.append({"Formation": fm, "Lithology": lt, "N": len(g), "wells": g["Well_Name"].nunique(),
                     "DT_real_mean": g["DT_real"].mean(), "DT_pred_mean": g["DT_pred"].mean(),
                     "Bias(pred-real)": (g["DT_pred"] - g["DT_real"]).mean(),
                     "MAE": (g["DT_pred"] - g["DT_real"]).abs().mean()})
    fl = pd.DataFrame(rows)
    fl.to_csv(out / "formation_x_lithology.csv", index=False)
    print("\nFormation x lithology (first 40 rows; full table in CSV):")
    print(fl.round(2).head(40).to_string(index=False))
    print("\nWells per formation x lithology cell: cells with 1 well cannot separate lithology from well effects.")

    # ------------------------------------------------------------ 4. H7
    print("\n" + "=" * 100 + "\n4) H7 - WELL DIRECTIONALITY (all 27 wells accounted for)\n" + "=" * 100)
    cls = classify_wells(df)
    h7 = res["xgboost"].merge(cls, left_on="Well_Name", right_index=True)
    print(h7.groupby("dir_class")["R2"].agg(["count", "mean", "median", "std"]).round(3).to_string())
    v_all = h7.loc[h7.dir_class.str.startswith("vertical"), "R2"].values
    v_surv = h7.loc[h7.dir_class == "vertical_<=5", "R2"].values
    dirc = h7.loc[h7.dir_class == "directional_>20", "R2"].values
    dev_all = h7.loc[~h7.dir_class.str.startswith("vertical"), "R2"].values
    rows = []
    for name, a, b in (("vertical(<=5 + no survey) vs directional(>20) [manuscript]", v_all, dirc),
                       ("vertical(<=5, with survey) vs directional(>20)", v_surv, dirc),
                       ("vertical(<=5 + no survey) vs all deviated(>5)", v_all, dev_all)):
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        mdd = (1.96 + 0.84) * sp * np.sqrt(1 / len(a) + 1 / len(b))
        rows.append({"comparison": name, "n_a": len(a), "n_b": len(b), "mean_a": a.mean(), "mean_b": b.mean(),
                     "delta": a.mean() - b.mean(), "MWU_p": u.pvalue,
                     "perm_p": perm_test_mean_diff(a, b), "min_detectable_diff_80%power": mdd})
    groups3 = [h7.loc[h7.dir_class.str.startswith("vertical"), "R2"].values,
               h7.loc[h7.dir_class == "slight_5-20", "R2"].values, dirc]
    kw = stats.kruskal(*groups3)
    h7t = pd.DataFrame(rows)
    h7t.to_csv(out / "h7_alternative_groupings.csv", index=False)
    print(h7t.round(4).to_string(index=False))
    print(f"Kruskal-Wallis (3 groups: vertical / 5-20 / >20): H={kw.statistic:.3f}, p={kw.pvalue:.3f}")
    print("Interpretation: with 5 directional wells only differences larger than 'min_detectable_diff' can be "
          "detected; a non-significant test is absence of evidence, not evidence of no effect.")

    # ------------------------------------------------------------ 5. multiple testing helper
    print("\n" + "=" * 100 + "\n5) MULTIPLE TESTING (family of hypothesis tests reported in the manuscript)\n" + "=" * 100)
    # NOTE: the p-values below are TYPED BY HAND (single-search run). The reproducible version is
    # 11_hypothesis_tests_nested.py, which recomputes them from the data. Do not use this block for Table S8.
    tests = pd.DataFrame([
        ("H1 depth-bin level, Spearman (MAE vs depth)", 0.0006),
        ("H1 depth-bin level, partial Spearman (controlling N)", 0.008),
        ("H1 well level, Spearman (top of mapped formation interval vs R2; exploratory)", 0.035),  # notebook 13: rho=+0.408, p=0.0347
        ("H3 well 1069, Spearman RHOB x error", 0.001),   # reported as p < 0.001
        ("H6 sample level, Spearman (thickness vs error)", 0.001),  # reported as p < 0.001
        ("H7 Mann-Whitney U (vertical vs directional)", 0.406),
    ], columns=["test", "p_reported"])
    tests["p_holm"] = holm(tests["p_reported"].values)
    tests["q_BH"] = benjamini_hochberg(tests["p_reported"].values)
    tests["significant_after_BH_0.05"] = tests["q_BH"] < 0.05
    tests.to_csv(out / "hypothesis_tests_multiple_correction.csv", index=False)
    print(tests.round(4).to_string(index=False))
    print("Update 'p_reported' with the exact values from notebook 13 (p<0.001 entries above use 0.001 as an upper "
          "bound, i.e. a conservative choice). Tests on pseudo-replicated samples (H6, H1 sample-level) are not "
          "independent: see 05_mixed_models.py.")

    print(f"\nAll tables written to {out}")


if __name__ == "__main__":
    main()
