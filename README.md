# Sonic Log Prediction using Machine Learning

> PhD research — Geology | Universidade Federal do Paraná (PPGEOL / LABAP)  
> Prediction of the compressional sonic log (DT) from conventional well logs in the Sergipe-Alagoas Basin, Brazil, validated well by well, and diagnosis of where and why the models fail

## About this repository

This repository accompanies a **doctoral research project**, not a single article. It holds the data, code and results of the successive stages of the thesis, so that each stage can be reproduced and extended:

| Stage | Content | Where |
|---|---|---|
| 1. Benchmark (original protocol) | Six ML/DL methods (+ Ridge and empirical baselines) under Leave-One-Well-Out (LOWO) validation; hyperparameters chosen once on all 27 wells | notebooks `00`–`12`, `99`; `results/<model>/`, `results/comparison/`, `results/ridge/` |
| 2. Geological diagnosis | Eight hypotheses (H1–H8) linking prediction error to geological and petrophysical factors; analysis of the low-performing wells | notebooks `13`, `14` |
| 3. Revision with nested validation | Hyperparameter search repeated inside every held-out well; statistical comparison with equivalence margins; mixed-effects models; sensitivity analyses | `scripts/revision/`, notebooks `13b`, `15`, `16`; `results/revision/` |

Part of this work is published in *Applied Computing and Geosciences* (Brunetta and Aquino, 2027; [doi:10.1016/j.acags.2026.100440](https://doi.org/10.1016/j.acags.2026.100440)). Further studies of the thesis will be added to the same repository. Each stage keeps its own results folder, and the original (single-search) results are preserved next to the revised ones.

**Related repository (first article of the thesis):** [`rbrunetta/sonic-log-prediction`](https://github.com/rbrunetta/sonic-log-prediction) holds the code, data and results of the first article, which compares XGBoost, Random Forest and Ridge Regression under LOWO validation. That repository uses a different well selection (28 wells, summarized by the median R²), so its numbers are not directly comparable with the ones reported here (27 wells, mean R²). Ridge results in this repository are an additional baseline under the 27-well protocol.

## Overview

The project benchmarks methods for predicting DT (µs/ft) from standard petrophysical curves (GR, RT90, RHOB, NPHI) in 27 offshore wells (231,815 depth samples). Models are evaluated under **LOWO** validation, and the wells where they fail are then studied with an exploratory hypothesis framework (H1–H8).

**Mean LOWO R² under the two protocols (27 wells):**

| Method | Category | Original protocol (single search) | Nested protocol (revision) |
|---|---|---|---|
| XGBoost | Machine learning | 0.7973 | 0.7930 |
| HistGradientBoosting | Machine learning | 0.7971 | 0.7907 |
| LightGBM | Machine learning | 0.7944 | 0.7880 |
| Random Forest | Machine learning | 0.7930 | 0.7926 |
| 1D-CNN | Neural network | 0.6764 | 0.7915 |
| MLP | Neural network | 0.6956 | 0.7685 |
| Ridge | Linear baseline | 0.5794 | — |

In the **original protocol**, hyperparameters were tuned once on all 27 wells, so the held-out well could influence model selection. In the **nested protocol**, the search is repeated without the held-out well. XGBoost, MLP and CNN are the mean of three training seeds. The networks improved mainly because DT is now standardized with training-well statistics and the CNN windows are built within each well (decomposition in `results/revision/final/table_nn_decomposition.csv`). Differences among XGBoost, Random Forest, HistGradientBoosting, LightGBM and the CNN are small (at most 0.005 in mean R²) and none is significant after Holm correction; XGBoost is used as the reference model for its stability and low cost, not because it is superior.

Three wells (3-BRSA-1069-SES, 3-BRSA-1207-SES, 1-BRSA-930D-SES) are robustly low-performing under a grid of screening rules, and two (1-BRSA-1013-SES, 3-BRSA-1178D-SES) are borderline. The hypotheses were formulated after these wells were identified, so the analysis is exploratory and its statistics are descriptive.

## Repository Structure

```
sonic_log_prediction/
├── notebooks/                      # Analysis notebooks (see notebooks/README.md)
│   ├── 00–03                       # Inventory, exploration, screening, lithology integration
│   ├── 04–09                       # XGBoost, LightGBM, HistGB, Random Forest, MLP and CNN (original protocol)
│   ├── 10–12                       # Full comparison, XGBoost sensitivity, directional wells
│   ├── 13, 14                      # Geological hypotheses (original) and well atlas
│   ├── 13b                         # Geological hypotheses on the nested predictions (revision)
│   ├── 15, 16                      # Consolidation of the revision results; exploratory baseline test
│   └── 99_ridge_lowo.ipynb         # Ridge regression baseline
│
├── scripts/revision/               # Nested LOWO, statistics, mixed models, audits (see its README)
│
├── sonic_ml_utils/                 # Custom Python library
│   ├── plotting.py                 # Well visualization (English and Portuguese labels)
│   ├── statistics.py               # Metrics and statistical tests
│   └── configs/config_curves.json  # Log curve display configuration
│
├── data/
│   ├── raw/                        # LAS files (ANP), directional surveys, well coordinates
│   ├── processed/                  # Main dataset (27 wells, ~232k samples) and directional table
│   ├── formations.csv              # Stratigraphic intervals per well
│   └── annotations/                # Per-well lithological descriptions (JSON)
│
├── results/
│   ├── xgboost/, lightgbm/, histgb/, randomforest/, mlp/, cnn/   # Original protocol
│   ├── ridge/                      # Linear baseline
│   ├── comparison/                 # Cross-method metrics and tables (original protocol)
│   ├── figures/                    # Quality-control figures
│   └── revision/                   # Nested protocol: per-algorithm runs, statistics, final tables and figures
│
├── environment.yml                 # Conda environment (name: geo)
├── requirements.txt
├── setup.py
└── CITATION.cff
```

Large intermediate files (per-sample predictions of every run, per-well figures) are not versioned; the per-sample predictions of the XGBoost reference model (mean of three seeds) are in `results/revision/final/nested_xgb_3seeds/`, and everything else can be regenerated with the scripts and notebooks.

## Dataset

The processed dataset (`data/processed/wells_iqr_with_lithology.csv`) was built from LAS files of the [ANP public well database](https://reate.cprm.gov.br/anp/). The raw LAS files are in `data/raw/LAS/`; a compressed copy of the processed dataset (`.zip`) is also provided.

| Field | Description |
|---|---|
| `Well_Name` | Well identifier (27 wells) |
| `DEPTH` | Measured depth (m) |
| `GR` | Gamma ray (API) |
| `RT90` | Deep resistivity (ohm·m) |
| `RHOB` | Bulk density (g/cm³) |
| `NPHI` | Neutron porosity (pu) |
| `DT` | Sonic log — target variable (µs/ft) |
| `Lithology`, `Formation` | Lithology of the cuttings description and formation of the depth interval |

Dominant lithology: 81.6% shale, 12.9% sandstone and 5.5% other classes; depth range ~2,000–6,000 m. Five formations are sampled, with the Calumbi Formation holding 89.8% of the samples.

## Getting Started

### 1. Environment setup

```bash
git clone https://github.com/rbrunetta/sonic-log-prediction-geological-analysis.git
cd sonic-log-prediction-geological-analysis

# Conda environment (recommended)
conda env create -f environment.yml
conda activate geo

# Or pip
pip install -r requirements.txt

# Install the custom library
pip install -e .
```

The revision scripts were run with the frozen environment in `scripts/revision/environment_geo_exact.yml` and `requirements_geo_freeze.txt`.

### 2. Run the notebooks and scripts

Notebooks `00`–`14` are run in numerical order and save their outputs to `results/`; they implement the original protocol. The nested protocol is produced by the scripts in `scripts/revision/` (hours of computation; see its README for commands, resumable runs and estimated costs), after which notebooks `13b`, `15` and `16` read the saved results.

### 3. Use the custom library

```python
from sonic_ml_utils import (
    plot_well_profile_and_scatter,
    plot_well_petrophysical_log,
    plot_petrophysical_diagnosis_panel,
    calculate_metrics,
    LITHO_COLORS,
    FORMATION_COLORS,
)

plot_well_petrophysical_log('3-BRSA-1069-SES', df, df_form, lang='pt')   # lang='en' (default) or 'pt'
```

## Geological Hypotheses (exploratory)

Eight hypotheses link prediction error to geological factors. They were formulated after the low-performing wells were identified; "supported" means that an association was detected in this dataset, and "not supported" means that none was detected, which is not evidence of absence given the number of wells.

| # | Hypothesis | Driver | Result |
|---|---|---|---|
| H1 | Depth | Compaction and burial | Supported at the depth-bin level |
| H2 | Response shift | DT outside the training P5–P95 | Supported |
| H3 | Feature-space shift | Input logs outside the training domain | Supported |
| H4 | Geological formation | Stratigraphic unit | Not supported |
| H5 | Lithology | Rock type | Supported (confounded with formation) |
| H6 | Layer thickness | Thin-bed effects | Not supported |
| H7 | Well directionality | Deviated wells | Not supported (low power) |
| H8 | Petrophysical regime | Where errors concentrate | Supported (complementary) |

Mineralogical and compaction mechanisms are treated as hypotheses: no X-ray diffraction, calcimetry, pressure or seismic data are available for the wells analysed.

## Validation Strategy

All models use **Leave-One-Well-Out (LOWO)**: each well is held out as the test set while the other 26 wells form the training set, which simulates the prediction of a new well. Under the nested protocol, hyperparameters (and the standardization of inputs and DT) are obtained from the 26 training wells only: tree-based methods use `RandomizedSearchCV` with `GroupKFold` grouped by well, and the neural networks a search over six configurations with grouped inner splits. Algorithms are compared on the 27 per-well R² values with bootstrap intervals of the paired differences, Wilcoxon tests with Holm correction and equivalence margins.

## Citation

If you use this code or data, please cite the repository (see also `CITATION.cff`):

```bibtex
@software{brunetta2026sonic,
  author = {Brunetta, Rodrigo and Aquino, Carolina Danielski},
  title  = {Sonic Log Prediction and Geological Diagnosis of Model Failure in the Sergipe-Alagoas Basin: code and data of a doctoral research},
  year   = {2026},
  url    = {https://github.com/rbrunetta/sonic-log-prediction-geological-analysis}
}
```

The first article of the thesis has its own repository ([`rbrunetta/sonic-log-prediction`](https://github.com/rbrunetta/sonic-log-prediction)); cite it when using the 28-well XGBoost/Random Forest/Ridge benchmark. The nested-validation benchmark and the geological diagnosis (stages 2 and 3) are described in the following article, which should be cited when using these results:

```bibtex
@article{brunetta2027multialgorithm,
  author  = {Brunetta, Rodrigo and Aquino, Carolina Danielski},
  title   = {Multi-algorithm benchmark for compressional sonic log prediction in the Sergipe-Alagoas Basin: A hypothesis-driven diagnosis of model failure},
  journal = {Applied Computing and Geosciences},
  volume  = {33},
  pages   = {100440},
  year    = {2027},
  doi     = {10.1016/j.acags.2026.100440}
}
```

Brunetta, R., Aquino, C.D., 2027. Multi-algorithm benchmark for compressional sonic log prediction in the Sergipe-Alagoas Basin: A hypothesis-driven diagnosis of model failure. Applied Computing and Geosciences 33, 100440. https://doi.org/10.1016/j.acags.2026.100440

The article is open access (CC BY-NC-ND 4.0). Notes on the sonic curves of the LAS files are in [`data/raw/LAS/README.md`](data/raw/LAS/README.md).

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Rodrigo Brunetta**  
PhD candidate in Geology | Universidade Federal do Paraná  
rodrigobrunetta@ufpr.br
