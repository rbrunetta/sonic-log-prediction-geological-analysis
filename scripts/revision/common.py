"""Shared utilities for the revision experiments (manuscript ACAGS-D-26-00238).

All revision scripts live in ``scripts/revision`` and write ONLY to
``results/revision/``. Existing notebooks and results are never modified.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Silence harmless noise in long logs (does not change any result):
#  - joblib/loky cannot count physical cores on some Windows setups
#  - lightgbm 4.4 + recent scikit-learn emit a FutureWarning on every fit
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT =Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "processed" / "wells_iqr_with_lithology.csv"
RESULTS = ROOT / "results"
REV = RESULTS / "revision"

FEATURES = ["GR", "RT90", "RHOB", "NPHI"]
TARGET = "DT"
RANDOM_STATE = 42

# Original (non-nested) LOWO result files used as comparison baseline
BASELINE_RESULTS = {
    "xgboost": RESULTS / "xgboost" / "metrics" / "lowo_xgboost_results.csv",
    "lightgbm": RESULTS / "lightgbm" / "metrics" / "lowo_lightgbm_results.csv",
    "histgb": RESULTS / "histgb" / "metrics" / "lowo_histgb_results.csv",
    "randomforest": RESULTS / "randomforest" / "metrics" / "lowo_rf_results.csv",
    "mlp": RESULTS / "mlp" / "metrics" / "mlp_lowo_results.csv",
    "cnn": RESULTS / "cnn" / "metrics" / "cnn1d_lowo_results.csv",
}
BASELINE_PREDICTIONS = {
    "xgboost": RESULTS / "xgboost" / "predictions" / "lowo_xgboost_predictions.csv",
    "lightgbm": RESULTS / "lightgbm" / "predictions" / "lowo_lightgbm_predictions.csv",
    "histgb": RESULTS / "histgb" / "predictions" / "lowo_histgb_predictions.csv",
    "randomforest": RESULTS / "randomforest" / "predictions" / "lowo_rf_predictions.csv",
    "mlp": RESULTS / "mlp" / "predictions" / "lowo_mlp_predictions.csv",
    "cnn": RESULTS / "cnn" / "predictions" / "lowo_cnn_predictions.csv",
}


def load_data(path: Path = DATA_CSV) -> pd.DataFrame:
    """Load the modelling table, sorted by well and depth (CNN windows need depth order)."""
    df = pd.read_csv(path)
    return df.sort_values(["Well_Name", "DEPTH"]).reset_index(drop=True)


def regression_metrics(y_true, y_pred) -> dict:
    """R2, RMSE, MAE, Bias (pred - real) and normalised errors (divided by SD of y_true)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    sd = float(y_true.std(ddof=0))
    return {
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "RMSE": rmse,
        "MAE": mae,
        "Bias": float(err.mean()),
        "NRMSE": rmse / sd if sd > 0 else float("nan"),
        "NMAE": mae / sd if sd > 0 else float("nan"),
    }


class WellCheckpoint:
    """Per-well checkpoint so long runs can be interrupted and resumed safely."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.dir = self.out_dir / "wells"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _json(self, well: str) -> Path:
        return self.dir / f"{well}.json"

    def _csv(self, well: str) -> Path:
        return self.dir / f"{well}_pred.csv"

    def done(self, well: str) -> bool:
        return self._json(well).exists() and self._csv(well).exists()

    def save(self, well: str, record: dict, preds: pd.DataFrame) -> None:
        preds.to_csv(self._csv(well), index=False)
        with open(self._json(well), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=_json_default)

    def load_all(self, wells: list[str]) -> tuple[list[dict], pd.DataFrame]:
        records, preds = [], []
        for w in wells:
            if self.done(w):
                with open(self._json(w), encoding="utf-8") as f:
                    records.append(json.load(f))
                preds.append(pd.read_csv(self._csv(w)))
        return records, (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def build_prediction_frame(test_df: pd.DataFrame, y_pred) -> pd.DataFrame:
    """Same schema as the original LOWO prediction files (all four features kept)."""
    out = test_df[["DEPTH", "Well_Name"]].copy()
    out["DT_real"] = test_df[TARGET].values
    out["DT_pred"] = np.asarray(y_pred, dtype=float)
    for f in FEATURES:
        out[f] = test_df[f].values
    return out


def compare_with_baseline(new_results: pd.DataFrame, baseline_csv: Path, label: str) -> None:
    """Print paired comparison (per-well R2) between a new run and the original run."""
    from scipy.stats import wilcoxon

    if not Path(baseline_csv).exists():
        print(f"[info] baseline not found: {baseline_csv}")
        return
    base = pd.read_csv(baseline_csv)[["Well_Name", "R2", "RMSE", "MAE"]]
    m = new_results[["Well_Name", "R2", "RMSE", "MAE"]].merge(base, on="Well_Name", suffixes=("_new", "_old"))
    if len(m) < 3:
        return
    d = m["R2_new"] - m["R2_old"]
    try:
        p = wilcoxon(m["R2_new"], m["R2_old"]).pvalue
    except ValueError:  # all differences zero
        p = float("nan")
    print("=" * 78)
    print(f"{label}: new vs original (n wells = {len(m)})")
    print(f"  mean R2 new = {m['R2_new'].mean():.4f} | original = {m['R2_old'].mean():.4f} | diff = {d.mean():+.4f}")
    print(f"  median R2 new = {m['R2_new'].median():.4f} | original = {m['R2_old'].median():.4f}")
    print(f"  mean RMSE new = {m['RMSE_new'].mean():.3f} | original = {m['RMSE_old'].mean():.3f}")
    print(f"  paired Wilcoxon p = {p:.4f}")
    print("=" * 78)


def fmt_eta(done: int, total: int, t0: float) -> str:
    el = time.time() - t0
    if done == 0:
        return "ETA n/a"
    rem = el / done * (total - done)
    return f"elapsed {el/60:.1f} min | ETA {rem/60:.1f} min"
