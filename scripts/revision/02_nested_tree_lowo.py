"""Nested hyperparameter tuning inside Leave-One-Well-Out (tree-based models).

Addresses reviewer comments R2 #1 and #20 (information leakage during tuning) and R1 #5c.

Original pipeline (notebooks 04-07): RandomizedSearchCV + GroupKFold was run ONCE on
all 27 wells and the resulting hyperparameters were reused in every LOWO iteration, so
each held-out well had influenced model selection.

This script, for each held-out (outer) well:
  1. removes the well from ALL model-selection steps;
  2. runs RandomizedSearchCV with GroupKFold (inner CV) on the remaining 26 wells;
  3. refits the best configuration on the 26 wells and predicts the held-out well.

Modes
  --mode nested : the procedure above (default)
  --mode fixed  : no tuning; load hyperparameters from --params (used for ablations,
                  e.g. LOWO without NPHI: --features GR,RT90,RHOB)

The script is resumable: finished wells are stored in <out>/wells/ and skipped on re-run.

Examples
  # smoke test (a few minutes, validates the whole pipeline)
  python 02_nested_tree_lowo.py --model xgboost --smoke
  # full run
  python 02_nested_tree_lowo.py --model xgboost --device cuda
  # reduced budget (recommended for Random Forest)
  python 02_nested_tree_lowo.py --model randomforest --n-iter 20 --inner-splits 5 --n-jobs 8
  # ablation without NPHI using the original hyperparameters
  python 02_nested_tree_lowo.py --model xgboost --mode fixed --features GR,RT90,RHOB \
      --params ../../results/xgboost/models/xgboost_best_params.json --tag noNPHI
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from common import (BASELINE_RESULTS, FEATURES, RANDOM_STATE, REV, TARGET,
                    WellCheckpoint, build_prediction_frame, compare_with_baseline,
                    fmt_eta, load_data, regression_metrics)

# --------------------------------------------------------------------------------------
# Search spaces: identical to notebooks 04-07 so that nested and original runs are comparable
# --------------------------------------------------------------------------------------
SEARCH_SPACES = {
    "xgboost": {
        "n_estimators": randint(100, 500),
        "max_depth": randint(1, 10),
        "learning_rate": uniform(0.01, 0.49),
        "subsample": uniform(0.1, 0.9),
        "colsample_bytree": uniform(0.5, 0.5),
        "gamma": uniform(1, 10),
        "reg_alpha": uniform(1, 10),
        "reg_lambda": uniform(100, 800),
        "min_child_weight": randint(1, 5),
    },
    "lightgbm": {
        "n_estimators": randint(100, 500),
        "max_depth": randint(4, 9),
        "learning_rate": uniform(0.02, 0.18),
        "num_leaves": randint(20, 60),
        "subsample": uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_alpha": uniform(0, 10),
        "reg_lambda": uniform(0, 10),
        "min_child_samples": randint(10, 50),
    },
    "histgb": {
        "max_iter": randint(100, 500),
        "max_depth": randint(4, 9),
        "learning_rate": uniform(0.02, 0.18),
        "max_leaf_nodes": randint(20, 50),
        "min_samples_leaf": randint(10, 50),
        "l2_regularization": uniform(0, 10),
    },
    "randomforest": {
        "n_estimators": randint(200, 500),
        "max_depth": randint(10, 30),
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 5),
        "max_features": uniform(0.5, 0.5),
        "bootstrap": [True],
    },
}

PARAMS_FILES = {
    "xgboost": "xgboost/models/xgboost_best_params.json",
    "lightgbm": "lightgbm/models/lightgbm_best_params.json",
    "histgb": "histgb/models/histgb_best_params.json",
    "randomforest": "randomforest/models/rf_best_params.json",
}


def make_estimator(name: str, device: str, n_jobs: int, params: dict | None = None,
                   seed: int = RANDOM_STATE):
    params = dict(params or {})
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:squarederror", tree_method="hist", device=device,
                            random_state=seed, **params)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        # Original tuning used device='gpu'; the GPU build of LightGBM is often unavailable.
        dev = "gpu" if device == "cuda" else "cpu"
        return LGBMRegressor(objective="regression", device=dev, random_state=seed,
                             verbose=-1, **params)
    if name == "histgb":
        return HistGradientBoostingRegressor(random_state=seed, verbose=0, **params)
    if name == "randomforest":
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, verbose=0, **params)
    raise ValueError(name)


def load_fixed_params(model: str, params_path: str | None) -> dict:
    path = Path(params_path) if params_path else (Path(__file__).resolve().parents[2] / "results" / PARAMS_FILES[model])
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg["best_params"] if "best_params" in cfg else cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(SEARCH_SPACES))
    ap.add_argument("--mode", default="nested", choices=["nested", "fixed"])
    ap.add_argument("--params", default=None, help="JSON with best_params (mode=fixed)")
    ap.add_argument("--features", default=",".join(FEATURES), help="comma separated feature list")
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--inner-splits", type=int, default=10)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--n-jobs", type=int, default=-1, help="threads for RandomForest")
    ap.add_argument("--wells", default=None, help="comma separated subset of outer wells (testing)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="seed = RANDOM_STATE + 1000*offset, used by the search (candidate sampling, "
                         "CV) and by the model; offset 0 reproduces the default run. Use with "
                         "--tag seed1 / seed2 so that script 04 finds the folders.")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 4 wells, 3 trials, 3 inner folds")
    args = ap.parse_args()

    features = [f.strip() for f in args.features.split(",")]
    seed = RANDOM_STATE + 1000 * args.seed_offset
    if args.smoke:
        args.n_iter, args.inner_splits = 3, 3

    df = load_data()
    all_wells = sorted(df["Well_Name"].unique())
    wells = [w for w in args.wells.split(",")] if args.wells else all_wells
    if args.smoke and not args.wells:
        wells = all_wells[:4]

    tag = f"_{args.tag}" if args.tag else ""
    out_dir = Path(args.out) if args.out else REV / f"{args.mode}_{args.model}{tag}{'_smoke' if args.smoke else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = WellCheckpoint(out_dir)

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "features_used": features, "n_wells": len(wells)}, f, indent=2)

    fixed_params = load_fixed_params(args.model, args.params) if args.mode == "fixed" else None
    print(f"Model={args.model} mode={args.mode} features={features}")
    print(f"Outer wells: {len(wells)} | n_iter={args.n_iter} | inner splits={args.inner_splits} | device={args.device}")

    t0 = time.time()
    n_done_now = 0
    n_todo = sum(not ckpt.done(w) for w in wells)
    for idx, test_well in enumerate(wells, 1):
        if ckpt.done(test_well):
            print(f"[{idx:2d}/{len(wells)}] {test_well:22s} cached")
            continue
        t_w = time.time()
        train_df = df[df["Well_Name"] != test_well]
        test_df = df[df["Well_Name"] == test_well]
        X_tr, y_tr = train_df[features].values, train_df[TARGET].values
        X_te, y_te = test_df[features].values, test_df[TARGET].values
        groups = train_df["Well_Name"].values

        record = {"Well_Name": test_well, "N_samples_train": len(train_df), "N_samples_test": len(test_df)}
        if args.mode == "nested":
            search = RandomizedSearchCV(
                estimator=make_estimator(args.model, args.device, args.n_jobs, seed=seed),
                param_distributions=SEARCH_SPACES[args.model],
                n_iter=args.n_iter, scoring="r2",
                cv=GroupKFold(n_splits=min(args.inner_splits, train_df["Well_Name"].nunique())),
                n_jobs=1, random_state=seed, refit=True, verbose=0,
            )
            search.fit(X_tr, y_tr, groups=groups)
            model = search.best_estimator_
            record["best_params"] = search.best_params_
            record["inner_cv_r2"] = float(search.best_score_)
        else:
            model = make_estimator(args.model, args.device, args.n_jobs, fixed_params, seed=seed)
            model.fit(X_tr, y_tr)
            record["best_params"] = fixed_params

        y_pred = model.predict(X_te)
        record.update(regression_metrics(y_te, y_pred))
        record["Time_seconds"] = time.time() - t_w
        ckpt.save(test_well, record, build_prediction_frame(test_df, y_pred))
        n_done_now += 1
        print(f"[{idx:2d}/{len(wells)}] {test_well:22s} R2={record['R2']:.4f} RMSE={record['RMSE']:.2f} "
              f"{'innerCV=%.4f ' % record['inner_cv_r2'] if 'inner_cv_r2' in record else ''}"
              f"| {record['Time_seconds']:.0f}s | {fmt_eta(n_done_now, n_todo, t0)}")

    # ---------------- assemble outputs ----------------
    records, preds = ckpt.load_all(wells)
    if not records:
        return
    res = pd.DataFrame([{k: v for k, v in r.items() if k not in ("best_params",)} for r in records])
    res.to_csv(out_dir / f"lowo_{args.model}_{args.mode}_results.csv", index=False)
    preds.to_csv(out_dir / f"lowo_{args.model}_{args.mode}_predictions.csv", index=False)

    if args.mode == "nested":
        pdf = pd.DataFrame([{"Well_Name": r["Well_Name"], **r["best_params"]} for r in records])
        pdf.to_csv(out_dir / f"nested_best_params_{args.model}.csv", index=False)
        num = pdf.drop(columns="Well_Name").select_dtypes("number")
        stab = num.describe(percentiles=[0.25, 0.5, 0.75]).T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
        stab.to_csv(out_dir / f"nested_param_stability_{args.model}.csv")
        print("\nHyperparameter stability across outer folds:\n", stab.round(4).to_string())

    print(f"\nWells completed: {len(records)}/{len(wells)} | mean R2 = {res['R2'].mean():.4f} "
          f"| median = {res['R2'].median():.4f} | mean RMSE = {res['RMSE'].mean():.3f}")
    if args.mode == "nested" or args.tag:
        compare_with_baseline(res, BASELINE_RESULTS[args.model], f"{args.model} [{args.mode}{tag}]")


if __name__ == "__main__":
    main()
