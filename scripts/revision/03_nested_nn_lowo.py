"""Neural networks (MLP, 1D-CNN) under LOWO with nested hyperparameter search.

Addresses R1 #1, R2 #3, R2 #4 and R2 #20.

Why this script exists
  * In the original run (notebook 09) the networks used fixed architectures while the tree
    models were tuned with RandomizedSearchCV. The performance gap (Delta R2 ~ 0.10) may
    therefore partly reflect tuning effort. Here the networks receive a comparable search.
  * Scalers are fitted ONLY on training wells (outer) / inner-training wells (inner).
  * 1D-CNN windows are built PER WELL (edge padding at the well ends). In notebook 09
    the windows were built over the concatenated training table, so windows near a well
    boundary mixed samples from two different wells. This is a (small) methodological fix
    that must be reported in the revised manuscript.

Procedure per held-out well (mode=nested)
  1. candidate configurations are sampled once (same set for every outer well, config 0 =
     the architecture used in the manuscript);
  2. each configuration is scored by inner GroupKFold on the remaining 26 wells
     (early stopping uses a GroupShuffleSplit of wells inside the inner-training set);
     the search may subsample training depth samples (--search-stride) because adjacent
     samples (0.10-0.15 m) are almost redundant;
  3. the best configuration is retrained on all 26 wells with the full protocol of notebook 09
     (GroupShuffleSplit 15% for early stopping) and used to predict the held-out well.

Modes
  --mode nested : search + final fit (default)
  --mode fixed  : no search. For the CNN, --windows 5,11,21,41 runs one LOWO per window
                  (window sensitivity, R2 #3). For the MLP the manuscript configuration is used.

Examples
  python 03_nested_nn_lowo.py --arch mlp --smoke
  python 03_nested_nn_lowo.py --arch cnn --n-configs 6 --inner-splits 3 --search-stride 5
  python 03_nested_nn_lowo.py --arch cnn --mode fixed --windows 5,11,21,41
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from common import (BASELINE_RESULTS, FEATURES, RANDOM_STATE, REV, TARGET, WellCheckpoint,
                    build_prediction_frame, compare_with_baseline, fmt_eta, load_data,
                    regression_metrics)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Standardise the TARGET (DT) with training-set statistics. Notebook 09 trained on raw
# DT (~60-130 us/ft), which makes optimisation slow and sensitive to batch size / epochs.
# Set with --target-scaling off to reproduce the notebook-09 behaviour.
SCALE_Y = True

# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, n_feat: int, hidden: list[int], dropout: float):
        super().__init__()
        layers, d = [], n_feat
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, n_feat: int, window: int, filters: list[int], kernel: int,
                 dropout: float, fc: list[int]):
        super().__init__()
        convs, c = [], n_feat
        for f in filters:
            convs += [nn.Conv1d(c, f, kernel_size=kernel, padding=kernel // 2),
                      nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2)]
            c = f
        self.conv = nn.Sequential(*convs)
        with torch.no_grad():
            flat = self.conv(torch.zeros(2, n_feat, window)).flatten(1).shape[1]
        layers, d = [], flat
        for h in fc:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):                      # x: (batch, window, features)
        x = self.conv(x.transpose(1, 2))
        return self.fc(x.flatten(1))


def build_model(arch: str, cfg: dict, n_feat: int) -> nn.Module:
    if arch == "mlp":
        return MLP(n_feat, cfg["hidden"], cfg["dropout"])
    return CNN1D(n_feat, cfg["window"], cfg["filters"], cfg["kernel"], cfg["dropout"], cfg["fc"])


# Configuration used in the manuscript (notebook 09); batch size raised to 1024 for speed
PAPER_CFG = {
    "mlp": {"name": "paper_cfg", "hidden": [64, 32, 16], "dropout": 0.2, "lr": 1e-3,
            "weight_decay": 1e-5, "batch_size": 1024},
    "cnn": {"name": "paper_cfg", "window": 11, "filters": [64, 128], "kernel": 3, "fc": [64, 32],
            "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-5, "batch_size": 1024},
}


def sample_configs(arch: str, n: int, seed: int) -> list[dict]:
    rng = np.random.RandomState(seed)
    cfgs = [dict(PAPER_CFG[arch])]
    for i in range(1, n):
        lr = float(10 ** rng.uniform(-3.5, -2.5))
        wd = float(rng.choice([0.0, 1e-5, 1e-4]))
        if arch == "mlp":
            hidden = [[64, 32, 16], [128, 64, 32], [128, 64, 32, 16], [256, 128, 64]][rng.randint(4)]
            cfgs.append({"name": f"mlp_{i}", "hidden": hidden, "dropout": float(rng.choice([0.1, 0.2, 0.3])),
                         "lr": lr, "weight_decay": wd, "batch_size": 1024})
        else:
            filters = [[32, 64], [64, 128], [128, 256]][rng.randint(3)]
            cfgs.append({"name": f"cnn_{i}", "window": int(rng.choice([7, 11, 17, 25, 41])),
                         "filters": filters, "kernel": int(rng.choice([3, 5])), "fc": [64, 32],
                         "dropout": float(rng.choice([0.2, 0.3, 0.4])), "lr": lr,
                         "weight_decay": wd, "batch_size": 1024})
    return cfgs


# ---------------------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------------------


def windows_per_well(X: np.ndarray, well_ids: np.ndarray, window: int) -> np.ndarray:
    """Sliding depth windows built independently inside each well (edge padding at well ends).

    Requires rows of each well to be contiguous and depth-ordered (guaranteed by load_data).
    """
    assert window % 2 == 1, "window must be odd"
    half = window // 2
    out = np.empty((len(X), window, X.shape[1]), dtype=np.float32)
    for w in pd.unique(well_ids):
        idx = np.flatnonzero(well_ids == w)
        Xw = X[idx]
        Xp = np.pad(Xw, ((half, half), (0, 0)), mode="edge")
        sw = np.lib.stride_tricks.sliding_window_view(Xp, (window, Xw.shape[1]))
        out[idx] = sw[:, 0]
    return out


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, chunk: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), chunk):
        xb = torch.as_tensor(X[i:i + chunk], dtype=torch.float32, device=DEVICE)
        out.append(model(xb).squeeze(-1).cpu().numpy())
    # undo the target standardisation applied during training (identity if scaling is off)
    return np.concatenate(out) * getattr(model, "y_sd", 1.0) + getattr(model, "y_mu", 0.0)


def fit_nn(arch: str, cfg: dict, X_fit, y_fit, X_es, y_es, n_feat: int, seed: int,
           max_epochs: int, patience: int) -> tuple[nn.Module, int]:
    """Adam + ReduceLROnPlateau + early stopping on validation MSE (as in notebook 09)."""
    set_seed(seed)
    model = build_model(arch, cfg, n_feat).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
    mu = float(np.mean(y_fit)) if SCALE_Y else 0.0
    sd = float(np.std(y_fit)) if SCALE_Y else 1.0
    model.y_mu, model.y_sd = mu, sd
    Xf = torch.as_tensor(X_fit, dtype=torch.float32, device=DEVICE)
    yf = torch.as_tensor((np.asarray(y_fit) - mu) / sd, dtype=torch.float32, device=DEVICE)
    Xe = torch.as_tensor(X_es, dtype=torch.float32, device=DEVICE)
    ye = torch.as_tensor((np.asarray(y_es) - mu) / sd, dtype=torch.float32, device=DEVICE)
    n, bs = len(Xf), min(cfg["batch_size"], len(Xf))
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(Xf[idx]).squeeze(-1) - yf[idx]) ** 2)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(np.mean([torch.mean((model(Xe[j:j + 65536]).squeeze(-1) - ye[j:j + 65536]) ** 2).item()
                                 for j in range(0, len(Xe), 65536)]))
        sched.step(val)
        if val < best:
            best, bad, best_ep = val, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return 1.0 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def score_config(arch, cfg, X_raw, y, wells_tr, inner_k, stride, seed, max_epochs, patience):
    """Mean R2 over inner GroupKFold folds (validation = unseen wells)."""
    scores = []
    gkf = GroupKFold(n_splits=min(inner_k, len(np.unique(wells_tr))))
    for f, (a, b) in enumerate(gkf.split(X_raw, y, wells_tr)):
        sc = StandardScaler().fit(X_raw[a])
        Xa, Xb = sc.transform(X_raw[a]), sc.transform(X_raw[b])
        wa, wb = wells_tr[a], wells_tr[b]
        if arch == "cnn":
            Xa, Xb = windows_per_well(Xa, wa, cfg["window"]), windows_per_well(Xb, wb, cfg["window"])
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + f)
        fit_i, es_i = next(gss.split(Xa, y[a], wa))
        fit_i, es_i = fit_i[::stride], es_i[::stride]
        model, _ = fit_nn(arch, cfg, Xa[fit_i], y[a][fit_i], Xa[es_i], y[a][es_i],
                          X_raw.shape[1], seed + f, max_epochs, patience)
        scores.append(r2(y[b], predict(model, Xb)))
    return float(np.mean(scores)), scores


def run_lowo(arch, df, wells, out_dir, mode, cfgs, args, fixed_cfg=None):
    ckpt = WellCheckpoint(out_dir)
    n_todo = sum(not ckpt.done(w) for w in wells)
    t0, n_now = time.time(), 0
    feats = [f.strip() for f in args.features.split(",")]
    for idx, test_well in enumerate(wells, 1):
        if ckpt.done(test_well):
            print(f"[{idx:2d}/{len(wells)}] {test_well:22s} cached")
            continue
        t_w = time.time()
        tr, te = df[df["Well_Name"] != test_well], df[df["Well_Name"] == test_well]
        X_raw, y = tr[feats].values.astype(np.float64), tr[TARGET].values.astype(np.float64)
        w_tr = tr["Well_Name"].values
        seed = RANDOM_STATE + idx + 1000 * args.seed_offset
        record = {"Well_Name": test_well, "N_samples_train": len(tr), "N_samples_test": len(te)}

        if mode == "nested":
            table = []
            for ci, cfg in enumerate(cfgs):
                m, sc_list = score_config(arch, cfg, X_raw, y, w_tr, args.inner_splits, args.search_stride,
                                          seed * 100 + ci, args.search_max_epochs, args.search_patience)
                table.append({"config": cfg["name"], "inner_r2": m, "folds": sc_list})
                print(f"    cfg {ci} {cfg['name']:10s} inner R2 = {m:.4f}")
            best_i = int(np.argmax([t["inner_r2"] for t in table]))
            cfg = cfgs[best_i]
            record["config_scores"] = table
            record["best_config_index"] = best_i
        else:
            cfg = fixed_cfg
        record["chosen_config"] = cfg

        sc = StandardScaler().fit(X_raw)
        Xs, Xt = sc.transform(X_raw), sc.transform(te[feats].values.astype(np.float64))
        if arch == "cnn":
            Xs = windows_per_well(Xs, w_tr, cfg["window"])
            Xt = windows_per_well(Xt, te["Well_Name"].values, cfg["window"])
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=idx)
        fit_i, es_i = next(gss.split(Xs, y, w_tr))
        model, best_ep = fit_nn(arch, cfg, Xs[fit_i], y[fit_i], Xs[es_i], y[es_i], len(feats), seed,
                                args.max_epochs, args.patience)
        pred = predict(model, Xt)
        record.update(regression_metrics(te[TARGET].values, pred))
        record["best_epoch"] = best_ep
        record["Time_seconds"] = time.time() - t_w
        ckpt.save(test_well, record, build_prediction_frame(te, pred))
        n_now += 1
        print(f"[{idx:2d}/{len(wells)}] {test_well:22s} R2={record['R2']:.4f} RMSE={record['RMSE']:.2f} "
              f"cfg={cfg['name']} | {record['Time_seconds']:.0f}s | {fmt_eta(n_now, n_todo, t0)}")

    records, preds = ckpt.load_all(wells)
    if not records:
        return None
    res = pd.DataFrame([{k: v for k, v in r.items()
                         if k not in ("config_scores", "chosen_config", "best_config_index")} for r in records])
    res["chosen_config"] = [r["chosen_config"]["name"] for r in records]
    res.to_csv(Path(out_dir) / f"lowo_{arch}_{mode}_results.csv", index=False)
    preds.to_csv(Path(out_dir) / f"lowo_{arch}_{mode}_predictions.csv", index=False)
    if mode == "nested":
        print("\nConfiguration selected across outer folds:")
        print(res["chosen_config"].value_counts().to_string())
    print(f"\nWells completed: {len(records)}/{len(wells)} | mean R2 = {res['R2'].mean():.4f} "
          f"| median = {res['R2'].median():.4f} | mean RMSE = {res['RMSE'].mean():.3f}")
    compare_with_baseline(res, BASELINE_RESULTS[arch], f"{arch} [{mode}]")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=["mlp", "cnn"])
    ap.add_argument("--mode", default="nested", choices=["nested", "fixed"])
    ap.add_argument("--features", default=",".join(FEATURES))
    ap.add_argument("--n-configs", type=int, default=6, help="candidate configs incl. the manuscript one")
    ap.add_argument("--inner-splits", type=int, default=3)
    ap.add_argument("--search-stride", type=int, default=5, help="use every k-th sample while searching")
    ap.add_argument("--search-max-epochs", type=int, default=100)
    ap.add_argument("--search-patience", type=int, default=10)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--windows", default="11", help="fixed mode (CNN): comma separated odd window sizes")
    ap.add_argument("--wells", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--target-scaling", default="on", choices=["on", "off"],
                    help="standardise DT with training statistics (off = notebook-09 behaviour)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="shifts the training seeds (candidate configs stay fixed); use 1, 2 with --tag seedN")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global SCALE_Y
    SCALE_Y = args.target_scaling == "on"

    if args.smoke:
        args.n_configs, args.inner_splits, args.search_stride = 3, 2, 20
        args.search_max_epochs, args.search_patience, args.max_epochs, args.patience = 5, 3, 8, 3

    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    df = load_data()
    all_wells = sorted(df["Well_Name"].unique())
    wells = args.wells.split(",") if args.wells else (all_wells[:3] if args.smoke else all_wells)
    tag = f"_{args.tag}" if args.tag else ""
    base_out = Path(args.out) if args.out else REV / f"{args.mode}_{args.arch}{tag}{'_smoke' if args.smoke else ''}"

    if args.mode == "nested":
        cfgs = sample_configs(args.arch, args.n_configs, RANDOM_STATE)
        base_out.mkdir(parents=True, exist_ok=True)
        with open(base_out / "candidate_configs.json", "w", encoding="utf-8") as f:
            json.dump(cfgs, f, indent=2)
        run_lowo(args.arch, df, wells, base_out, "nested", cfgs, args)
    else:
        windows = [int(w) for w in args.windows.split(",")] if args.arch == "cnn" else [None]
        for w in windows:
            cfg = dict(PAPER_CFG[args.arch])
            if w is not None:
                cfg["window"], cfg["name"] = w, f"paper_cfg_w{w}"
            out = base_out if w is None else Path(str(base_out) + f"_w{w}")
            out.mkdir(parents=True, exist_ok=True)
            print(f"\n##### fixed configuration: {cfg['name']}")
            run_lowo(args.arch, df, wells, out, "fixed", None, args, fixed_cfg=cfg)


if __name__ == "__main__":
    main()
