# Data

## Structure

```
data/
├── raw/
│   ├── LAS/                        # Original LAS files (27 wells) — source: ANP public database
│   ├── directionals/
│   │   └── directional_wells.csv   # Directional survey data (measured depth, inclination, azimuth)
│   ├── well_coordinates.csv        # Surface coordinates (latitude, longitude) for each well
│   └── well_coordinates.qmd        # QGIS project file for spatial visualization
│
├── processed/
│   ├── wells_iqr_with_lithology.csv   # Main dataset — 27 wells, ~232k samples (IQR-filtered + lithology)
│   └── wells_iqr_with_lithology.zip   # Compressed version of the main dataset
│
├── formations.csv                  # Stratigraphic intervals (top/base depth) per well
└── annotations/                    # Per-well interpretive notes in JSON format
```

## Main Dataset — `wells_iqr_with_lithology.csv`

| Field | Unit | Description |
|---|---|---|
| `Well_Name` | — | Well identifier |
| `DEPTH` | m | Measured depth |
| `GR` | API | Gamma Ray |
| `RT90` | ohm·m | Deep resistivity |
| `RHOB` | g/cm³ | Bulk density |
| `NPHI` | pu | Neutron porosity |
| `DT` | µs/ft | Compressional sonic log — **target variable** |
| `Lithology` | — | Interpreted lithology class |

Depth range: ~2,000–6,000 m. Dominant lithology: 83% shale.

## Raw LAS Files

Source: [ANP public well database](https://reate.cprm.gov.br/anp/) (Agência Nacional do Petróleo, Gás Natural e Biocombustíveis). Files follow the LAS 2.0 standard. Do not modify these files.

## Processing Pipeline

Raw LAS → processed dataset is reproduced by running notebooks in order:

```
01_exploratory_analysis.ipynb   → IQR filtering, curve standardization
03_lithology_integration.ipynb  → lithology classification integration
```

Output: `processed/wells_iqr_with_lithology.csv`

## Notes

- `processed/bkp/` and `raw/bkp/` are excluded from version control (see `.gitignore`)
- Intermediate files (`wells_data.csv`, `wells_no_iqr.csv`, `wells_iqr.csv`) are also excluded — reproducible from notebooks
