# Notebooks

Execute in numerical order. Each notebook saves its results to `../results/`.

Notebooks `00`–`14` implement the original pipeline (hyperparameters chosen once on all 27 wells, i.e. the first submission). Notebooks `13b`, `15` and `16` belong to the revision and use the **nested** protocol (hyperparameters re-selected inside each held-out well); the nested LOWO runs themselves are produced by the scripts in `../scripts/revision/` (see its README), not by notebooks.

## Execution Order

**`00_well_metadata.ipynb`** — Well inventory: names, depth ranges, sample counts, lithology distribution.

**`01_exploratory_analysis.ipynb`** — Descriptive statistics, log distributions, cross-plots, outlier detection (IQR), and generation of the main processed dataset.

**`02_lazypredict_screening.ipynb`** — Rapid multi-algorithm screening with LazyPredict to identify the most promising candidates.

**`03_lithology_integration.ipynb`** — Lithology classification integration and quality control; produces `wells_iqr_with_lithology.csv`.

**`04_xgboost_lowo.ipynb`** — XGBoost with LOWO validation. Hyperparameter tuning via RandomizedSearch + GroupKFold(10).

**`05_lightgbm_lowo.ipynb`** — LightGBM with LOWO validation.

**`06_histgb_lowo.ipynb`** — HistGradientBoosting (scikit-learn) with LOWO validation.

**`07_randomforest_lowo.ipynb`** — Random Forest with LOWO validation.

**`08_algorithms_comparison.ipynb`** — Statistical comparison of the four ML models: boxplots, Wilcoxon tests, ranking.

**`09_neural_networks_lowo.ipynb`** — MLP and CNN-1D (PyTorch) with LOWO validation and learning curve analysis.

**`10_all_methods_comparison_V1.ipynb`** — Full benchmark: all 9 methods (4 ML + 2 NN + 3 empirical), summary table, and statistical tests.

**`11_xgboost_sensitivity_analysis.ipynb`** — Sensitivity analysis of XGBoost hyperparameters and feature importance.

**`12_directional_data.ipynb`** — Analysis of directional surveys and well trajectory effects on prediction performance.

**`13_geological_hypotheses.ipynb`** — Original (single-search) version of the geological analysis. Tests hypotheses H1–H8 linking geological factors to prediction error. Superseded by `13b` for the revised manuscript.

**`14_well_atlas.ipynb`** — Visual reference atlas for all 27 wells: petrophysical logs, formation columns, and error profiles.

**`99_ridge_lowo.ipynb`** — Ridge regression with LOWO validation (linear baseline). Writes to `../results/ridge/`; the results are added to the benchmark comparison in the last cells of notebook `10`. Not part of the first manuscript, but part of the doctoral research.

## Revision notebooks (nested protocol)

**`13b_geological_hypotheses_nested.ipynb`** — Revised version of notebook 13. Tests hypotheses H1–H8 on the nested XGBoost predictions (seed-mean of three seeds, `results/revision/final/nested_xgb_3seeds/`) and writes the manuscript figures of the geological analysis to `results/revision/final/figures_nested/`. The hypotheses were formulated after the low-performing wells were identified, so the analysis is exploratory.

**`15_revision_consolidation.ipynb`** — Consolidation of the revision results. Reads only the saved outputs in `results/revision/` (no model is trained) and writes the final tables (`results/revision/final/`) and the benchmark figures of the revised manuscript (`results/revision/final/figures_manuscript/`): nested performance table, per-well heatmap, pairwise comparisons with equivalence margins, nested versus single search, neural-network decomposition, CNN window sweep, low-performing-well sensitivity, mixed models, multiple-testing adjustment and NPHI ablation.

**`16_exploratory_low_performing_baseline.ipynb`** — Exploratory test of the definition of "low-performing well" using simple baselines, Tukey fences and MAD instead of a hand-picked threshold. Not used in the manuscript.

## Scripts used by the revision

The heavy computations (nested LOWO for the six algorithms, mixed models, statistics, DT-interpolation audit, diagnostics of wells 1069 and 1013) are in `../scripts/revision/` and write to `../results/revision/`. Run them before notebooks `13b` and `15`.

## Requirements

```bash
conda activate geo
# or
pip install -r ../requirements.txt
pip install -e ..
```

## Common Issues

**`ModuleNotFoundError: No module named 'sonic_ml_utils'`** — Run `pip install -e .` from the project root.

**`FileNotFoundError: data/processed/wells_iqr_with_lithology.csv`** — Run notebooks 01–03 first, or unzip `wells_iqr_with_lithology.zip`.
