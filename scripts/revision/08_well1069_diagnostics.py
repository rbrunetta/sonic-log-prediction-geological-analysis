"""Exploratory diagnostics for 3-BRSA-1069-SES (caliper, zones/lithology, conditional bias, same-BSF comparison). Not for manuscript without review. Paths via ROOT; run: python 08_well1069_diagnostics.py"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
# --- part 1: error diagnostics (steps 1-3)
import pandas as pd,numpy as np
R=str(ROOT)+"/"
df=pd.read_csv(R+"data/processed/wells_iqr_with_lithology.csv")
W="3-BRSA-1069-SES"
for src,p in [("original","results/xgboost/predictions/lowo_xgboost_predictions.csv"),("nested","results/revision/nested_xgboost/lowo_xgboost_nested_predictions.csv")]:
    pr=pd.read_csv(R+p)
    t=pr.merge(df,on=["Well_Name","DEPTH"],how="left",suffixes=("","_d"))
    t["err"]=t.DT_pred-t.DT_real; t["ae"]=t.err.abs()
    a=t[t.Well_Name==W].copy(); o=t[t.Well_Name!=W]
    print("=====",src,len(a),"R2",1-(a.err**2).sum()/((a.DT_real-a.DT_real.mean())**2).sum(),"bias",a.err.mean(),"MAE",a.ae.mean())
    print(a.DEPTH.min(),a.DEPTH.max(),a.Lithology.value_counts().to_dict())
    # step1 caliper
    a["bit"]=np.where(a.DEPTH<4284,17.5,12.25); a["cx"]=a.CALI-a.bit
    print("CALI-bit: ",a.cx.describe()[["min","25%","50%","75%","max"]].round(2).to_dict())
    a["cxb"]=pd.cut(a.cx,[-5,0.5,1,2,4,20])
    print(a.groupby("cxb",observed=True).agg(n=("err","size"),bias=("err","mean"),mae=("ae","mean"),rhob=("RHOB","mean"),nphi=("NPHI","mean")).round(2))
    print("rank corr (abs err vs CALI excess):",a[["ae","cx"]].rank().corr().iloc[0,1].round(3)," signed err:",a[["err","cx"]].rank().corr().iloc[0,1].round(3))
    # step2 zones & lithology
    a["zone"]=pd.cut(a.DEPTH,[0,4284,4860,4935,5818,9999],labels=["<4284 (17.5in)","4284-4860","4860-4935 (oil/cores)","4935-5818","Cotinguiba>5818"])
    sse=(a.err**2).sum()
    g=a.groupby("zone",observed=True).agg(n=("err","size"),bias=("err","mean"),mae=("ae","mean"),dt=("DT_real","mean"),rhob=("RHOB","mean"),nphi=("NPHI","mean"),cali=("CALI","mean"))
    g["SSE%"]=a.groupby("zone",observed=True).err.apply(lambda x:(x**2).sum()/sse*100); print(g.round(2))
    g=a.groupby(["zone","Lithology"],observed=True).agg(n=("err","size"),bias=("err","mean"),mae=("ae","mean"),dt=("DT_real","mean")); g=g[g.n>50]; print(g.round(2))
    # step3 conditional bias by NPHI bin and lithology: 1069 vs others
    bins=[0,20,25,30,35,40,60]
    for L in ["shale","sandstone"]:
        x=a[a.Lithology==L]; y=o[o.Lithology==L]
        c=pd.DataFrame({"n1069":x.groupby(pd.cut(x.NPHI,bins),observed=True).err.size(),"bias1069":x.groupby(pd.cut(x.NPHI,bins),observed=True).err.mean(),
          "n_oth":y.groupby(pd.cut(y.NPHI,bins),observed=True).err.size(),"bias_oth":y.groupby(pd.cut(y.NPHI,bins),observed=True).err.mean(),
          "DTreal1069":x.groupby(pd.cut(x.NPHI,bins),observed=True).DT_real.mean(),"DTreal_oth":y.groupby(pd.cut(y.NPHI,bins),observed=True).DT_real.mean()})
        print(L);print(c.round(2))

# --- part 2: same-BSF comparison of shale DT/RHOB/NPHI
import pandas as pd,numpy as np
R=str(ROOT)+"/"
df=pd.read_csv(R+"data/processed/wells_iqr_with_lithology.csv")
wc=pd.read_csv(R+"data/raw/well_coordinates.csv").set_index("Well_Name")
df["bsf"]=df.DEPTH-(wc.water_depth_m+wc.KB).reindex(df.Well_Name).values
s=df[(df.Lithology=="shale")].copy()
s["bb"]=pd.cut(s.bsf,[0,1500,1750,2000,2250,2500,3000,4000])
s["w"]=np.where(s.Well_Name=="3-BRSA-1069-SES","1069","others")
g=s.groupby(["bb","w"],observed=True)[["DT","RHOB","NPHI","GR"]].median().round(2).unstack("w")
n=s.groupby(["bb","w"],observed=True).size().unstack("w");print(n);print(g)
# which other wells have shale in BSF 1750-2500 and their medians
x=s[(s.bsf>1750)&(s.bsf<2500)]
print(x.groupby("Well_Name")[["DT","RHOB","NPHI"]].agg(["median"]).round(1).assign(n=x.groupby("Well_Name").size()).sort_values(("DT","median")))

# --- part 3: same diagnostics for 1013, 930D, 1207 (shale vs other wells at same BSF; conditional bias by NPHI)
import pandas as pd,numpy as np
R=str(ROOT)+"/"
df=pd.read_csv(R+"data/processed/wells_iqr_with_lithology.csv")
wc=pd.read_csv(R+"data/raw/well_coordinates.csv").set_index("Well_Name")
df["bsf"]=df.DEPTH-(wc.water_depth_m+wc.KB).reindex(df.Well_Name).values
pr=pd.read_csv(R+"results/xgboost/predictions/lowo_xgboost_predictions.csv")
t=pr.merge(df,on=["Well_Name","DEPTH"],suffixes=("","_d")); t["err"]=t.DT_pred-t.DT_real
BAD=["1-BRSA-1013-SES","3-BRSA-1069-SES","1-BRSA-930D-SES","3-BRSA-1207-SES"]
sh=t[t.Lithology=="shale"].copy()
sh["bb"]=pd.cut(sh.bsf,[0,1000,1500,2000,2500,3000,4500])
for W in BAD[:1]+BAD[2:]:
    print("=====",W)
    a=sh[sh.Well_Name==W]; o=sh[~sh.Well_Name.isin(BAD)]
    print("well range BSF",round(t[t.Well_Name==W].bsf.min()),round(t[t.Well_Name==W].bsf.max()),"lith",t[t.Well_Name==W].Lithology.value_counts().to_dict())
    c=pd.concat([a.groupby("bb",observed=True).agg(n=("DT","size"),DT=("DT","median"),RHOB=("RHOB","median"),NPHI=("NPHI","median"),bias=("err","mean")),
                 o.groupby("bb",observed=True).agg(DT_o=("DT","median"),RHOB_o=("RHOB","median"),NPHI_o=("NPHI","median"),bias_o=("err","mean"))],axis=1).dropna(subset=["n"])
    print(c.round(2))
    bins=[0,25,30,35,40,45,70]; x=a.groupby(pd.cut(a.NPHI,bins),observed=True); y=o.groupby(pd.cut(o.NPHI,bins),observed=True)
    print(pd.DataFrame({"n":x.size(),"bias":x.err.mean(),"DT":x.DT.mean(),"bias_o":y.err.mean(),"DT_o":y.DT.mean()}).round(2))
    s=t[t.Well_Name==W]; print("overall bias",round(s.err.mean(),2),"CALI med",round(s.CALI.median(),2))
    # CALI
    bit={"1-BRSA-1013-SES":None}
    print("CALI quantiles",s.CALI.quantile([.05,.5,.95]).round(2).tolist())
    s=s.assign(cb=pd.cut(s.CALI,[0,12.6,13,14,16,19,30])); print(s.groupby("cb",observed=True).agg(n=("err","size"),bias=("err","mean"),NPHI=("NPHI","mean"),DT=("DT","mean")).round(2))

# --- part 4: neutron/tool family and shale offsets vs common BSF trend, all 27 wells (writes results/revision/exploratory/neutron_offsets_by_well.csv)
import pandas as pd,numpy as np,re,glob,os
R=str(ROOT)+"/";P="Z:/SERGIPE/POCOS/"
df=pd.read_csv(R+"data/processed/wells_iqr_with_lithology.csv")
wc=pd.read_csv(R+"data/raw/well_coordinates.csv").set_index("Well_Name")
df["bsf"]=df.DEPTH-(wc.water_depth_m+wc.KB).reindex(df.Well_Name).values
s=df[df.Lithology=="shale"].copy()
s["bb"]=(s.bsf//250)*250
for v in ["NPHI","RHOB","DT","GR"]:
    ref=s.groupby("bb")[v].median(); s[v+"_r"]=s[v]-s.bb.map(ref)
res=s.groupby("Well_Name").agg(n=("DT","size"),bsf0=("bsf","min"),bsf1=("bsf","max"),dNPHI=("NPHI_r","median"),dRHOB=("RHOB_r","median"),dDT=("DT_r","median"),dGR=("GR_r","median"))
rows=[]
for w in res.index:
    las=open(R+f"data/raw/LAS/{w}.las",encoding="latin1").read().splitlines()
    cur=[l for l in las if "Loaded from DLIS" in l]
    nph=[l for l in cur if re.search(r"Neutron",l)]; 
    nph=nph[0].split("Loaded from DLIS:")[1].strip() if nph else ""
    mn=[l.split()[0] for l in cur if re.search(r"Neutron",l)]
    unit=[l.split(".")[1].split()[0] for l in cur if "Neutron" in l]
    dts=[l for l in cur if re.search(r"Sonic",l)]; dtf=dts[0].split("Loaded from DLIS:")[1].strip() if dts else ""
    esq=sorted(os.listdir(P+w+"/Esquema de Ferramentas")) if os.path.isdir(P+w+"/Esquema de Ferramentas") else []
    rows.append(dict(Well=w,neut_mn=mn[0] if mn else "",neut_unit=unit[0] if unit else "",neut_file=nph,dt_file=dtf,n_esq=len(esq)))
t=res.join(pd.DataFrame(rows).set_index("Well")).round(2)
pd.set_option("display.width",250,"display.max_colwidth",60)
print(t.sort_values("dNPHI",ascending=False)[["n","bsf0","bsf1","dNPHI","dRHOB","dDT","dGR","neut_mn","neut_unit","neut_file"]].to_string())
t.to_csv(ROOT/"results"/"revision"/"exploratory"/"neutron_offsets_by_well.csv")
