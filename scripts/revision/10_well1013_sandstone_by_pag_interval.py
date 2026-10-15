"""Table S10: bias/MAE of sandstone in 1-BRSA-1013-SES by depth interval, set against the lithological description
of the geological follow-up log (PAG). Tests whether the kaolin description ("CAO") singles out the high-error interval.

Inputs : results/revision/final/nested_xgb_3seeds/lowo_xgboost_predictions.csv (nested XGBoost, mean of 3 seeds)
         data/processed/wells_iqr_with_lithology.csv (Lithology, Formation)
Output : results/revision/exploratory/1013_sandstone_by_PAG_interval.csv
Run    : python 10_well1013_sandstone_by_pag_interval.py

PAG descriptions were READ VISUALLY from Z:/SERGIPE/POCOS/1-BRSA-1013-SES/Perfil de Acompanhamento Geologico/
1-BRSA-1013-SES_PAG.pdf (single 1000 x 7410 pt page, no text layer). Depth conversion used the printed depth axis
(3100 m and 3300 m ticks): depth = 3100 + (y - y3100) / scale. The text boxes are placed at the middle of each
described interval, so the depths below are approximate (a few tens of metres) and PAG (cuttings) depths may be offset
from log depths. Check them against the PAG before citing.
Descriptions (PT abbreviations): ARN = sandstone, CAO = kaolin ("MUI" = very, "LOC" = locally), CAL = calcite/calcareous
("LEV" = slightly), FLH = shale, POR-F/POR-R = poor/regular visual porosity.
  ~3499 m  ARN ... LOC CAO, LEV CAL, POR-R          (not used for a bin: sandstone below 3560 m only)
  ~3625 m  ARN ... MUI CAO, LEV CAL, POR-R
  ~3685 m  ARN ... MUI CAO, LEV CAL, POR-R
  3615 m   top of Muribeca (PAG, provisional);  3914 m top of Maceio (PAG, provisional; formations.csv: Coqueiro Seco 3917 m)
  ~3750 m, ~3826 m  FLH ... CAL (shale; no sandstone description between ~3718 and ~3936 m)
  ~3936 m  ARN ... MUI CAO, LEV CAL, POR-F
  ~4056 m  ARN ... MUI CAO, LEV CAL, POR-F
  ~4195 m  ARN COMO ACIMA ("as above")
Every sandstone description in this well contains kaolin, so there is no kaolin-free sandstone for a within-well contrast.
"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
WELL = "1-BRSA-1013-SES"

# interval (m) -> description read from the PAG
DESC = {
    (3560, 3700): "MUI CAO (≈3625, 3685); LEV CAL",
    (3700, 3917): "no sandstone description in PAG (shale 'CAL' at ≈3750, 3826)",
    (3917, 4100): "MUI CAO, LEV CAL (≈3936, 4056)",
    (4100, 4250): "'ARN COMO ACIMA' (≈4195)",
}

p = pd.read_csv(ROOT / "results/revision/final/nested_xgb_3seeds/lowo_xgboost_predictions.csv")
l = pd.read_csv(ROOT / "data/processed/wells_iqr_with_lithology.csv")
d = p.merge(l[["Well_Name", "DEPTH", "Lithology", "Formation"]], on=["Well_Name", "DEPTH"], how="left")
d["err"] = d.DT_pred - d.DT_real                       # + = DT overestimated
s = d[(d.Well_Name == WELL) & (d.Lithology == "sandstone")]

rows = []
for (a, b), text in DESC.items():
    x = s[(s.DEPTH > a) & (s.DEPTH <= b)]
    rows.append(dict(
        depth_m=f"{a}-{b}", PAG_description_read_visually=text,
        formations=",".join(sorted(x.Formation.dropna().unique())), n=len(x),
        bias=x.err.mean(), MAE=x.err.abs().mean(), DT_median=x.DT_real.median(),
        NPHI_median=x.NPHI.median(), RHOB_median=x.RHOB.median()))
out = pd.DataFrame(rows).round(2)
dst = ROOT / "results/revision/exploratory/1013_sandstone_by_PAG_interval.csv"
dst.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dst, index=False)
print(out.to_string())
print("saved:", dst)
