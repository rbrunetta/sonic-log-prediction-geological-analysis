# -*- coding: utf-8 -*-
"""
13_dlis_1013_segment_match.py
============================
Compara, por janelas de profundidade, o canal DT24.I do DLIS de 1-BRSA-1013-SES com o DT24.I do LAS
(que o dataset reproduz exatamente), em TODOS os arquivos logicos e frames do DLIS.

Pergunta: por que apenas ~55% das amostras do dataset ficam a menos de 0,5 us/ft do DLIS (arquivo
logico 0) se a correlacao e 0,997? Possibilidades: (a) o LAS e uma composicao de trechos de arquivos
logicos/passagens diferentes; (b) ha deslocamentos de profundidade por trecho (calibracao); (c) o LAS foi
editado depois do DLIS.

Para cada janela (padrao 50 m) e cada candidato (arquivo, arquivo logico, frame), o script testa deslocamentos
de +-5 m (passo 0,05 m) e registra o melhor deslocamento e a fracao de amostras a menos de 0,05 e 0,5 us/ft.

Uso (ambiente 'geo', com dlisio):
  python 13_dlis_1013_segment_match.py --root Z:\\SERGIPE\\POCOS\\1-BRSA-1013-SES ^
      --las ..\\..\\data\\raw\\LAS\\1-BRSA-1013-SES.las --out dlis_1013_out

Saidas: segment_match.csv (todas as janelas x candidatos), best_by_window.csv (melhor por janela),
        report_1013.txt, errors.log
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

FT = 0.3048
DEPTH_TO_M = {"m": 1.0, "meter": 1.0, "metre": 1.0, "ft": FT, "feet": FT, "0.1in": 0.00254, "in": 0.0254}
NULLS = (-999.25, -999.0, -9999.0, -99999.0, 9999.0)
SHIFTS = np.round(np.arange(-5.0, 5.0 + 1e-9, 0.05), 3)


def s(x):
    if x is None:
        return ""
    return x.decode("latin1", "replace") if isinstance(x, bytes) else str(x)


def clean(a):
    a = np.asarray(a, dtype="float64")
    bad = ~np.isfinite(a)
    for n in NULLS:
        bad |= np.isclose(a, n)
    return np.where(bad, np.nan, a)


def read_las(path, curve):
    L = open(path, encoding="latin1").read().split("\n")
    i = next(k for k, l in enumerate(L) if l.startswith("~A"))
    cols = L[i].replace("~A", "").split()
    df = pd.DataFrame([r.split() for r in L[i + 1:] if r.strip()], columns=cols).astype(float)
    df[curve] = clean(df[curve])
    return df[["DEPTH", curve]].dropna().rename(columns={curve: "DT"})


def find_dlis(root, pattern):
    out = []
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".dlis") and re.search(pattern, f, re.I):
                out.append(os.path.join(dp, f))
    return sorted(out)


def candidates(path, channel, errlog):
    """gera (rotulo, profundidade_m, valores) para cada frame com o canal"""
    from dlisio import dlis
    try:
        pf = dlis.load(path)
    except Exception as e:
        errlog.write(f"[{path}] falha ao abrir: {e}\n")
        return
    for li, lf in enumerate(pf):
        for fi, fr in enumerate(getattr(lf, "frames", [])):
            chans = list(fr.channels)
            if not any(s(c.name) == channel for c in chans):
                continue
            try:
                try:
                    arr = fr.curves()
                except Exception:
                    arr = fr.curves(strict=False)
                names = list(arr.dtype.names)
                idx = s(chans[0].name)
                fld = idx if idx in names else (names[1] if names[0].upper() == "FRAMENO" else names[0])
                fac = DEPTH_TO_M.get(s(chans[0].units).lower().replace(" ", ""))
                if fac is None:
                    errlog.write(f"[{path}|LF{li}|{fr.name}] unidade de profundidade desconhecida: {chans[0].units}\n")
                    continue
                depth = clean(arr[fld]) * fac
                vname = channel if channel in names else next(n for n in names if n.split(".")[0] == channel)
                vals = clean(arr[vname])
                yield (f"{os.path.basename(path)}|LF{li}|{s(fr.name)}", depth, vals)
            except Exception as e:
                errlog.write(f"[{path}|LF{li}|frame {fi}] {e}\n")
    try:
        pf.close()
    except Exception:
        pass


def best_shift(d_depth, d_vals, w_depth, w_vals):
    ok = np.isfinite(d_depth) & np.isfinite(d_vals)
    if ok.sum() < 20:
        return None
    x, y = d_depth[ok], d_vals[ok]
    o = np.argsort(x)
    x, y = x[o], y[o]
    best = None
    for sh in SHIFTS:
        p = np.interp(w_depth + sh, x, y, left=np.nan, right=np.nan)
        m = np.isfinite(p)
        n = int(m.sum())
        if n < 20:
            continue
        diff = np.abs(p[m] - w_vals[m])
        r = (float((diff <= 0.05).mean()), -float(np.median(diff)))
        if best is None or r > best[0]:
            best = (r, float(sh), n, float((diff <= 0.5).mean()), float(np.median(diff)))
    if best is None:
        return None
    return dict(shift_m=best[1], n=best[2], frac_0p05=best[0][0], frac_0p5=best[3], med_abs_diff=best[4])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="pasta do poco 1013 com os DLIS")
    ap.add_argument("--las", required=True)
    ap.add_argument("--channel", default="DT24.I")
    ap.add_argument("--pattern", default=r"1013.*\.dlis$", help="regex do nome dos DLIS (padrao: todos os do poco)")
    ap.add_argument("--window", type=float, default=50.0)
    ap.add_argument("--out", default="dlis_1013_out")
    a = ap.parse_args()
    try:
        import dlisio  # noqa
    except ImportError:
        sys.exit("pip install dlisio")
    os.makedirs(a.out, exist_ok=True)
    las = read_las(a.las, a.channel)
    files = find_dlis(a.root, a.pattern)
    print(f"{len(files)} DLIS; LAS: {len(las)} amostras, {las.DEPTH.min():.1f}-{las.DEPTH.max():.1f} m")
    cands = []
    with open(os.path.join(a.out, "errors.log"), "w", encoding="utf-8") as err:
        for f in files:
            for lab, d, v in candidates(f, a.channel, err):
                n = int(np.isfinite(v).sum())
                if n:
                    print(f"  candidato {lab}: {n} valores, {np.nanmin(d):.1f}-{np.nanmax(d):.1f} m, mediana {np.nanmedian(v):.1f}")
                    cands.append((lab, d, v))
    rows = []
    lo, hi = np.floor(las.DEPTH.min() / a.window) * a.window, las.DEPTH.max()
    edges = np.arange(lo, hi + a.window, a.window)
    for w0, w1 in zip(edges[:-1], edges[1:]):
        w = las[(las.DEPTH >= w0) & (las.DEPTH < w1)]
        if len(w) < 20:
            continue
        for lab, d, v in cands:
            r = best_shift(d, v, w.DEPTH.values, w.DT.values)
            if r:
                rows.append(dict(window=f"{w0:.0f}-{w1:.0f}", candidate=lab, n_las=len(w), **r))
    if not rows:
        sys.exit("sem resultados (canal nao encontrado ou sem sobreposicao)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "segment_match.csv"), index=False)
    best = df.sort_values(["window", "frac_0p05", "med_abs_diff"], ascending=[True, False, True]).groupby("window").head(1)
    best.to_csv(os.path.join(a.out, "best_by_window.csv"), index=False)
    # resumo
    tot = (best.n * best.frac_0p05).sum() / best.n.sum()
    tot5 = (best.n * best.frac_0p5).sum() / best.n.sum()
    lines = ["MELHOR CANDIDATO POR JANELA (LAS x DLIS, canal %s)" % a.channel]
    for _, r in best.iterrows():
        lines.append(f"{r.window:>10} m | {r.candidate} | desloc {r.shift_m:+.2f} m | dentro de 0,05: {r.frac_0p05*100:5.1f}% | "
                     f"dentro de 0,5: {r.frac_0p5*100:5.1f}% | med|dif|={r.med_abs_diff:.3f} | n={r.n}")
    lines.append("")
    lines.append(f"TOTAL (melhor candidato e deslocamento por janela): dentro de 0,05 = {tot*100:.1f}%; dentro de 0,5 = {tot5*100:.1f}%")
    lines.append("Candidatos distintos usados: " + "; ".join(sorted(best.candidate.unique())))
    lines.append("Deslocamentos distintos: " + ", ".join(f"{x:+.2f}" for x in sorted(best.shift_m.unique())))
    txt = "\n".join(lines)
    open(os.path.join(a.out, "report_1013.txt"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
