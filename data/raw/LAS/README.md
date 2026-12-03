# Notes on the original LAS files

The LAS files in this folder are the files obtained from the ANP public database. They were not edited. Some metadata in the headers of three files do not describe the data correctly. The values were checked against the original DLIS logging records (script `scripts/revision/12_dlis_sonic_audit.py`; output in `scripts/revision/dlis_audit_out/`).

## Sonic curve (target, DT)

The target of all models is **compressional slowness in µs/ft** in every well. The values were not converted at any step of the pipeline.

| Well | LAS curve | Header in the LAS file | Source channel in the DLIS | Match with the dataset DT |
|---|---|---|---|---|
| 1-BRSA-1013-SES | `DT24.I` | µs/ft; curve type "ShearSonic" | `DT24.I`, "Slowness over 24-inch interval" (`1-brsa-1013-ses_raw.dlis`, logical file 0) | r = 0.997; median difference 0.2-0.4 µs/ft per 50-m window (see note) |
| 3-BRSA-1251-SES | `DT` | µs/ft; curve type "ShearSonic" | `DT24QI`, "Slowness over 24-inch interval" (`3-brsa-1251-ses_12_xmac-7137.dlis`, logical file 0) | r = 0.9998; 96% of the samples within 0.5 µs/ft |
| 3-BRSA-1244-SES | `DTC` | **µs/m** (wrong) | `DTC` (`3-brsa-1244-ses_12_quadstac.dlis`, logical file 0); unit empty in the DLIS | r = 1.0000; 100% of the samples within 0.05 µs/ft, with no unit conversion |

Findings:

- The "ShearSonic" label in the LAS files of 1-BRSA-1013-SES and 3-BRSA-1251-SES is a metadata error. The values (medians 91-93 and 82-83 µs/ft) are in the compressional range, and the DLIS channels are not described as shear slowness.
- The "µs/m" unit in the header of 3-BRSA-1244-SES is a metadata error. The values (median about 93 µs/ft) are in µs/ft, and the dataset DT is equal to the DLIS channel without any factor.
- Note on 1-BRSA-1013-SES: the dataset DT is identical to the LAS `DT24.I` (including the linear interpolation of gaps; 15.3% of the samples). Compared by 50-m windows with all logical files and frames of `1-brsa-1013-ses_raw.dlis`, the best match is always logical file 0, with depth offsets of at most 0.1 m (below the sample spacing of 0.15 m) and a median absolute difference of 0.2-0.4 µs/ft in every window (about 0.3% of the median DT). The residual differences are uniform along the well and are consistent with resampling in the LAS export, not with a different curve (`scripts/revision/13_dlis_1013_segment_match.py`).

## Other headers

The headers of RHOB and NPHI in `3-BRSA-1244-SES.las` also differ from the values (kg/m3 and decimal in the header; g/cc and pu in the data). The data used in the models follow the units of the other wells (RHOB in g/cc, NPHI in pu).

## Method

Every `.dlis` file of the three wells was opened, including all logical files and frames. The channels named as sonic were compared with the dataset DT after interpolation to the dataset depths, allowing a depth shift of up to ±5 m and a unit factor (as-is, µs/m to µs/ft, µs/ft to µs/m). The full report is `scripts/revision/dlis_audit_out/dlis_report.txt`. The DLIS files are not distributed in this repository.
