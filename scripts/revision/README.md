# Revision experiments (nested validation and supporting analyses)

Scripts written to answer the peer-review requests that need new computation. They only
**add** files to `results/revision/`; existing notebooks and results are untouched.

| Script | Purpose | Reviewer items | Hardware |
|---|---|---|---|
| `01_dt_interpolation_audit.py` | Rebuild the DT-interpolation flag from the raw LAS files; metrics on measured DT only | R2 #2 | CPU, seconds |
| `02_nested_tree_lowo.py` | Nested tuning inside LOWO for XGBoost / LightGBM / HistGB / Random Forest; also fixed-parameter ablations (e.g. without NPHI) | R2 #1, #12, #20; R1 #1 | GPU/CPU, hours |
| `03_nested_nn_lowo.py` | MLP / 1D-CNN with a comparable hyperparameter search; per-well CNN windows; window sensitivity | R1 #1; R2 #3, #4 | GPU, hours |
| `04_stats_existing.py` | 15 pairwise comparisons + bootstrap CIs + equivalence + Holm; robustness of the low-performing-well definition; strata; H7 with all wells; BH correction | R2 #5, #7, #13, #14; R1 #2 | CPU, seconds |
| `05_mixed_models.py` | Mixed-effects models (random intercept per well); normalised k-NN; formation x lithology interaction | R2 #10, #11, #13, #14 | CPU, minutes |
| `11_hypothesis_tests_nested.py` | Recomputes from data every p-value of Table S8 (H1 bins, partial, well level; H3 well 1069; H6; H7), applies Holm/BH and checks the results against the values printed by notebook 13b | R1 #2; R2 #5 | CPU, seconds |
| `06_bsf_water_column.py` | Depth below seabed instead of measured depth in the mixed model of H1 (water-column check) | R2 #10 | CPU, seconds |
| `07_well_effects.py` | Which wells are not explained by the covariates of Model A (random effects, leave-one-well-out expected MAE) | R2 #6, #10 | CPU, seconds |
| `08_well1069_diagnostics.py` | Exploratory diagnostics of 3-BRSA-1069-SES (caliper, zones, conditional bias, comparison at the same depth below seabed) | R2 #15 | CPU, seconds |
| `09_make_nested_mean_predictions.py` | Builds the XGBoost reference files (mean of three seeds) used by notebook 13b, in `results/revision/final/nested_xgb_3seeds/` | all | CPU, seconds |
| `10_well1013_sandstone_by_pag_interval.py` | Bias and MAE of the sandstone of 1-BRSA-1013-SES by depth interval against the lithological description of the geological follow-up log | R1 #3; R2 #16 | CPU, seconds |

## Environment

```
pip install -r requirements.txt
pip install statsmodels lasio
```

## Suggested order

1. **Smoke tests (5-15 min each, on the desktop).** They validate the whole pipeline on 3-4 wells:
   ```
   cd scripts/revision
   python 02_nested_tree_lowo.py --model xgboost --smoke --device cuda
   python 02_nested_tree_lowo.py --model randomforest --smoke
   python 03_nested_nn_lowo.py --arch mlp --smoke
   python 03_nested_nn_lowo.py --arch cnn --smoke
   python 01_dt_interpolation_audit.py
   python 04_stats_existing.py
   python 05_mixed_models.py
   ```
2. **Time one real outer iteration** (`--wells 3-BRSA-1069-SES`) to size the full runs.
3. **Full runs on the server** (all scripts are resumable: finished wells are cached in
   `<out>/wells/`; just re-run the same command after an interruption).

### Full-run commands

```
# Trees (original search budget: 50 trials x 10 inner folds)
python 02_nested_tree_lowo.py --model xgboost  --device cuda
python 02_nested_tree_lowo.py --model lightgbm
python 02_nested_tree_lowo.py --model histgb
# Random Forest is ~10x slower: reduced, justified budget
python 02_nested_tree_lowo.py --model randomforest --n-iter 20 --inner-splits 5 --n-jobs 16

# Neural networks (6 candidate configs incl. the manuscript one, 3 inner folds, stride 5)
python 03_nested_nn_lowo.py --arch mlp
python 03_nested_nn_lowo.py --arch cnn

# CNN window sensitivity (fixed configuration, no search)
python 03_nested_nn_lowo.py --arch cnn --mode fixed --windows 5,11,21,41

# Ablation without NPHI (original hyperparameters)
python 02_nested_tree_lowo.py --model xgboost --mode fixed --features GR,RT90,RHOB --tag noNPHI

# Statistics on the nested results
python 04_stats_existing.py --source nested
python 05_mixed_models.py   --source nested
```

## Estimated cost (from the fit times stored in `results/*/models/cv_results.csv`)

Per model, full nested search = 27 outer wells x 50 trials x 10 inner folds = 13,500 fits.

| Model | s / fit | Full budget | 30 trials x 5 folds |
|---|---|---|---|
| XGBoost (GPU) | 0.73 | ~2.7 h | ~0.8 h |
| LightGBM | 1.66 | ~6.2 h | ~1.9 h |
| HistGB | 1.50 | ~5.6 h | ~1.7 h |
| Random Forest | 24 | ~90 h | ~27 h (20 trials x 5 folds: ~18 h) |

These are rough estimates (they depend on the machine and the number of CPU threads).
The notebook-09 networks took ~150-180 s per outer well; the search uses a sample stride and larger
batches to keep each outer well in the order of minutes (benchmark first).

## Methodological notes to report in the revised manuscript

* Original hyperparameters were tuned once on all 27 wells (leakage of the held-out well into
  model selection). The nested results quantify the effect.
* Notebook 09 built CNN windows over the concatenated training table (windows could straddle two
  wells); `03_nested_nn_lowo.py` builds them per well. Report both and the effect on R2.
* Sampling interval is 0.1524 m in 14 wells and 0.10 m in 13 wells: an 11-sample window covers
  ~1.68 m or ~1.10 m, respectively.
* H1-H8 were formulated after the low-performing wells (three robust, two borderline) had been identified:
  the framework is exploratory/diagnostic, not pre-registered.
* The six wells without a directional survey were assumed vertical; three wells with 5-20 degrees
  of inclination are not part of the vertical-vs-directional comparison in the manuscript.
