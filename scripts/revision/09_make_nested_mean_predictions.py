"""Builds the XGBoost reference files used by notebook 13 (geological analysis) from the nested LOWO runs.

predictions : DT_pred = mean over the three seed runs (nested_xgboost, _seed1, _seed2)
metrics     : R2/RMSE/MAE = mean over seeds of the per-seed per-well metrics (same definition as Table 8/9)
Output folder: results/revision/final/nested_xgb_3seeds (same column layout as results/xgboost/*).
"""
import numpy as np, pandas as pd
from common import REV, ROOT
out = REV / "final" / "nested_xgb_3seeds"; out.mkdir(parents=True, exist_ok=True)
stems = ["nested_xgboost", "nested_xgboost_seed1", "nested_xgboost_seed2"]
pr = [pd.read_csv(REV / s / "lowo_xgboost_nested_predictions.csv") for s in stems]
me = [pd.read_csv(REV / s / "lowo_xgboost_nested_results.csv") for s in stems]
for p in pr[1:]:
    assert (p.DEPTH.values == pr[0].DEPTH.values).all() and (p.Well_Name.values == pr[0].Well_Name.values).all()
m = pr[0].copy(); m["DT_pred"] = np.mean([p.DT_pred.values for p in pr], axis=0)
m.to_csv(out / "lowo_xgboost_predictions.csv", index=False)
base = me[0][["Well_Name", "N_samples_train", "N_samples_test"]].copy()
for c in ["R2", "RMSE", "MAE"]:
    base[c] = np.mean([d.set_index("Well_Name").loc[base.Well_Name, c].values for d in me], axis=0)
base["Time_seconds"] = np.mean([d.set_index("Well_Name").loc[base.Well_Name, "Time_seconds"].values for d in me], axis=0)
base[["Well_Name", "R2", "RMSE", "MAE", "N_samples_train", "N_samples_test", "Time_seconds"]].to_csv(out / "lowo_xgboost_results.csv", index=False)
print(base.sort_values("R2").head(5)[["Well_Name", "R2", "RMSE"]])
