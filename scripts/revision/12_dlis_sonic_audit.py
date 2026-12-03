# -*- coding: utf-8 -*-
"""
12_dlis_sonic_audit.py
======================
Auditoria dos arquivos DLIS originais dos poços (resposta ao Revisor 2, rodada 2, item 1).

O que o script faz (somente leitura; nada é modificado):
  1. Percorre uma pasta (recursivamente) e abre TODOS os arquivos .dlis / .DLIS.
  2. Para cada arquivo percorre TODOS os arquivos lógicos (logical files), inclusive os
     auxiliares (calibração/correção de profundidade, repeat sections, tempo, etc.).
  3. Para cada arquivo lógico lista: origem (poço, campo, produtor, produto, data),
     frames (tipo de índice, unidade, sentido, intervalo, número de linhas) e canais
     (mnemônico, descrição, unidade, dimensão, ferramenta de origem, estatísticas).
  4. Marca canais "candidatos a sônico" (por mnemônico, descrição ou unidade) e dá uma
     classificação heurística (faixa compressional x cisalhante) com base nos VALORES.
  5. Se o CSV processado do projeto for informado (--dataset), compara cada canal
     candidato com o DT do conjunto de dados, testando deslocamentos de profundidade
     (±5 m) e fatores de unidade (µs/ft, µs/m), e indica QUAL canal/arquivo/frame
     originou o DT usado nos modelos. É a evidência direta para responder
     "qual canal sônico foi realmente usado em cada poço".

Saídas (pasta --out):
  dlis_logical_files.csv       um registro por arquivo lógico
  dlis_frames.csv              um registro por frame
  dlis_channels.csv            um registro por canal (com estatísticas dos valores)
  dlis_parameters.csv          parâmetros dos arquivos lógicos (opcional, --parameters)
  dlis_sonic_match.csv         comparação canal x DT do conjunto de dados
  dlis_report.txt              resumo legível, incluindo os melhores casamentos e os erros
  dlis_errors.log              erros por arquivo/arquivo lógico/frame (o script não para)

Uso (no ambiente 'geo'; requer:  pip install dlisio):
  python 12_dlis_sonic_audit.py --root Z:\\SERGIPE\\POCOS ^
      --dataset ..\\..\\data\\processed\\wells_iqr_with_lithology.csv ^
      --wells 1013,1251,1244 --out dlis_audit_out

  --wells    filtra por trechos do nome do poço (caminho do arquivo ou poço da origem).
             Sem --wells, TODOS os arquivos DLIS da pasta são analisados.
  --no-stats só metadados (rápido; não lê as curvas).
  --selftest testa a lógica de comparação com dados sintéticos (não precisa de dlisio).
"""
import argparse
import os
import re
import sys
import traceback

import numpy as np
import pandas as pd

NULLS = (-999.25, -999.0, -9999.0, -99999.0, 9999.0, -32768.0)
FT = 0.3048

# --------------------------------------------------------------------------- utilidades


def s(x):
    """Converte qualquer valor de atributo do dlisio em texto seguro."""
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("latin1", "replace")
    return str(x)


def norm_key(txt):
    return re.sub(r"[^a-z0-9]", "", s(txt).lower())


def unit_norm(u):
    return s(u).lower().replace(" ", "").replace("µ", "u").replace("μ", "u")


def sonic_unit_kind(u):
    u = unit_norm(u)
    if re.fullmatch(r"u(s|sec)/?(ft|f)", u):
        return "us/ft"
    if re.fullmatch(r"u(s|sec)/?m", u):
        return "us/m"
    return ""


DEPTH_UNIT_TO_M = {"m": 1.0, "meter": 1.0, "metre": 1.0, "meters": 1.0, "metres": 1.0,
                   "ft": FT, "feet": FT, "foot": FT, "0.1in": 0.00254, "in": 0.0254,
                   "cm": 0.01, "mm": 0.001}

SONIC_NAME = re.compile(r"^(DT|AC|DELT|SLO|SLW|DTC|DTS)", re.I)
SONIC_DESC = re.compile(r"sonic|slowness|compress|shear|acoust|delta-?t|transit", re.I)


def clean_values(a):
    a = np.asarray(a, dtype="float64")
    bad = ~np.isfinite(a)
    for n in NULLS:
        bad |= np.isclose(a, n)
    return np.where(bad, np.nan, a)


def stats_1d(a):
    v = clean_values(a)
    ok = v[~np.isnan(v)]
    if ok.size == 0:
        return dict(n_rows=len(v), n_valid=0, vmin=np.nan, vmax=np.nan, median=np.nan, p5=np.nan, p95=np.nan)
    return dict(n_rows=len(v), n_valid=int(ok.size), vmin=float(ok.min()), vmax=float(ok.max()),
                median=float(np.median(ok)), p5=float(np.percentile(ok, 5)), p95=float(np.percentile(ok, 95)))


def sonic_guess(median_in_us_ft):
    if not np.isfinite(median_in_us_ft):
        return ""
    if median_in_us_ft < 150:
        return "faixa compressional (<150 us/ft)"
    return "faixa cisalhante ou formacao muito lenta (>=150 us/ft): verificar"


def is_sonic_candidate(name, long_name, units):
    base = re.sub(r"[\.\-_ ]\d+$", "", s(name))
    return bool(SONIC_NAME.match(base) or SONIC_DESC.search(s(long_name)) or sonic_unit_kind(units))


# --------------------------------------------------------------------------- casamento com o conjunto de dados

SHIFTS = np.round(np.arange(-5.0, 5.0 + 1e-9, 0.05), 3)
FACTORS = (("as-is", 1.0), ("x0.3048 (us/m->us/ft)", FT), ("x3.2808 (us/ft->us/m)", 1.0 / FT))


def match_channel(d_depth_m, d_vals, ds_depth, ds_vals, factors=FACTORS, shifts=SHIFTS):
    """Compara um canal do DLIS com a coluna do conjunto de dados.

    Para cada fator de unidade e cada deslocamento de profundidade, interpola o canal nas
    profundidades do conjunto e mede: mediana |dif|, fração com |dif|<=0.05 e <=0.5 e
    correlação. Retorna o melhor (maior fração <=0.05, depois menor mediana).
    """
    d_depth_m = np.asarray(d_depth_m, float)
    v = clean_values(d_vals)
    ok = np.isfinite(d_depth_m) & ~np.isnan(v)
    if ok.sum() < 20:
        return None
    x = d_depth_m[ok]
    y = v[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    best = None
    for fname, f in factors:
        yy = y * f
        for sh in shifts:
            pred = np.interp(ds_depth + sh, x, yy, left=np.nan, right=np.nan)
            m = ~np.isnan(pred) & ~np.isnan(ds_vals)
            n = int(m.sum())
            if n < 20:
                continue
            diff = np.abs(pred[m] - ds_vals[m])
            f05 = float((diff <= 0.05).mean())
            f50 = float((diff <= 0.5).mean())
            med = float(np.median(diff))
            key = (f05, -med)
            if best is None or key > best["key"]:
                corr = float(np.corrcoef(pred[m], ds_vals[m])[0, 1]) if n > 2 else np.nan
                best = dict(key=key, factor=fname, shift_m=float(sh), n_overlap=n, frac_within_0p05=f05,
                            frac_within_0p5=f50, median_abs_diff=med, corr=corr)
    if best is None:
        return None
    best.pop("key")
    # métrica sem deslocamento e sem fator, para comparação
    pred0 = np.interp(ds_depth, x, y, left=np.nan, right=np.nan)
    m0 = ~np.isnan(pred0) & ~np.isnan(ds_vals)
    best["frac_within_0p5_shift0_asis"] = float((np.abs(pred0[m0] - ds_vals[m0]) <= 0.5).mean()) if m0.sum() else np.nan
    return best


def selftest():
    rng = np.random.default_rng(0)
    depth = np.arange(3000, 3500, 0.1524)
    dt = 90 + 15 * np.sin(depth / 7) + rng.normal(0, 1, depth.size)
    # conjunto de dados: subamostra, com deslocamento de 0.9 m e valores iguais
    idx = np.arange(0, depth.size, 3)
    ds_depth = depth[idx] - 0.9
    ds_vals = dt[idx]
    # canal certo em us/m (x3.2808) e canal errado (cisalhante, 1.7x)
    good = match_channel(depth, dt / FT, ds_depth, ds_vals)
    bad = match_channel(depth, dt * 1.7, ds_depth, ds_vals)
    assert good["frac_within_0p05"] > 0.99 and abs(good["shift_m"] - 0.9) < 0.06, good
    assert good["factor"].startswith("x0.3048"), good
    assert bad["frac_within_0p5"] < 0.2 or bad["frac_within_0p05"] < 0.1, bad
    assert sonic_unit_kind("uSec/m") == "us/m" and sonic_unit_kind("us/ft") == "us/ft" and sonic_unit_kind("g/cc") == ""
    assert is_sonic_candidate("DT24.I", "", "us/ft") and is_sonic_candidate("XYZ", "Compressional slowness", "")
    st = stats_1d([100, 101, -999.25, np.nan, 99])
    assert st["n_valid"] == 3, st
    print("selftest OK:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in good.items()})


# --------------------------------------------------------------------------- leitura do DLIS


def import_dlisio():
    try:
        import dlisio
        from dlisio import dlis
    except ImportError:
        sys.exit("dlisio nao instalado. Rode:  pip install dlisio")
    for fn in (getattr(dlisio, "set_encodings", None),
               getattr(getattr(dlisio, "common", None), "set_encodings", None)):
        if fn:
            try:
                fn(["latin1"])
                break
            except Exception:
                pass
    return dlis


def find_dlis(root):
    out = []
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".dlis"):
                out.append(os.path.join(dp, f))
    return sorted(out)


def origin_info(lf):
    try:
        og = lf.origins[0]
    except Exception:
        return {}
    g = lambda a: s(getattr(og, a, ""))
    return dict(well_name=g("well_name"), field_name=g("field_name"), company=g("company"),
                producer_name=g("producer_name"), product=g("product"), file_id=g("file_id"),
                creation_time=g("creation_time"), namespace=g("namespace_name") or g("namespace"))


def frame_depth_info(fr, arr):
    """Retorna (kind, unidade, fator para metros, vetor de profundidade em m ou None)."""
    chans = list(fr.channels)
    idx_name = s(getattr(fr, "index", "")) or (s(chans[0].name) if chans else "")
    idx_type = s(getattr(fr, "index_type", ""))
    units = s(chans[0].units) if chans else ""
    kind = "other"
    if re.search(r"depth", idx_type, re.I):
        kind = "depth"
    elif re.search(r"time", idx_type, re.I):
        kind = "time"
    fac = DEPTH_UNIT_TO_M.get(unit_norm(units))
    depth_m = None
    if arr is not None and kind == "depth" and fac is not None:
        names = arr.dtype.names
        try:
            # curves() traz FRAMENO como 1o campo: usar o canal-indice pelo NOME
            nm0 = s(chans[0].name)
            fld = nm0 if nm0 in names else next((n for n in names if n.split(".")[0] == nm0), None)
            if fld is None:
                fld = names[1] if len(names) > 1 and names[0].upper() == "FRAMENO" else names[0]
            depth_m = clean_values(arr[fld]) * fac
        except Exception:
            depth_m = None
    return kind, units, fac, depth_m, idx_name, idx_type


def process_file(path, dlis, args, ds, rows, errlog):
    base_rec = dict(file=path)
    try:
        pf = dlis.load(path)
    except Exception as e:
        errlog.write(f"[{path}] falha ao abrir: {e}\n")
        rows["files_failed"].append(path)
        return
    try:
        lfs = list(pf)
        for li, lf in enumerate(lfs):
            try:
                oi = origin_info(lf)
                tokens = norm_key(path) + " " + norm_key(oi.get("well_name", ""))
                if args.wells and not any(norm_key(w) in tokens for w in args.wells):
                    rows["files_skipped_filter"].add(path)
                    continue
                try:
                    fh = lf.fileheader
                    fh_id, fh_seq = s(fh.id), s(fh.sequence_number)
                except Exception:
                    fh_id = fh_seq = ""
                frames = list(getattr(lf, "frames", []))
                channels = list(getattr(lf, "channels", []))
                rows["logical"].append(dict(file=path, logical_index=li, fileheader_id=fh_id, fileheader_seq=fh_seq,
                                            n_frames=len(frames), n_channels=len(channels), **oi))
                if args.parameters:
                    for p in getattr(lf, "parameters", []):
                        try:
                            vals = getattr(p, "values", None)
                            vv = "; ".join(s(v) for v in (list(vals)[:6] if vals is not None else []))
                            rows["parameters"].append(dict(file=path, logical_index=li, name=s(p.name),
                                                           long_name=s(getattr(p, "long_name", "")), values=vv))
                        except Exception as e:
                            errlog.write(f"[{path}|lf{li}] parametro: {e}\n")
                # canais que não pertencem a nenhum frame
                in_frames = set()
                for fr in frames:
                    for ch in fr.channels:
                        in_frames.add(id(ch))
                for fi, fr in enumerate(frames):
                    try:
                        process_frame(path, li, fi, fr, lf, oi, args, ds, rows, errlog)
                    except Exception as e:
                        errlog.write(f"[{path}|lf{li}|frame {fi}] {e}\n{traceback.format_exc()}\n")
                orphans = [ch for ch in channels if id(ch) not in in_frames]
                for ch in orphans:
                    rows["channels"].append(dict(file=path, logical_index=li, frame="(sem frame)", channel=s(ch.name),
                                                 long_name=s(getattr(ch, "long_name", "")), units=s(ch.units),
                                                 dimension=str(getattr(ch, "dimension", "")),
                                                 note="canal sem frame (sem dados de curva)"))
            except Exception as e:
                errlog.write(f"[{path}|lf{li}] {e}\n{traceback.format_exc()}\n")
    finally:
        try:
            pf.close()
        except Exception:
            pass


def process_frame(path, li, fi, fr, lf, oi, args, ds, rows, errlog):
    chans = list(fr.channels)
    arr = None
    err = ""
    if not args.no_stats:
        try:
            arr = fr.curves()
        except MemoryError:
            err = "MemoryError ao ler curvas"
        except Exception as e1:
            try:
                arr = fr.curves(strict=False)   # nomes duplicados (ex.: CHT.1.0)
                err = f"curves() strict falhou ({e1}); lido com strict=False"
            except Exception as e2:
                err = f"erro ao ler curvas: {e1} | {e2}"
    names = list(arr.dtype.names) if arr is not None else []
    kind, units, fac, depth_m, idx_name, idx_type = frame_depth_info(fr, arr)
    rng_lo = float(np.nanmin(depth_m)) if depth_m is not None and np.isfinite(depth_m).any() else np.nan
    rng_hi = float(np.nanmax(depth_m)) if depth_m is not None and np.isfinite(depth_m).any() else np.nan
    spacing = s(getattr(fr, "spacing", ""))
    rows["frames"].append(dict(file=path, logical_index=li, frame_index=fi, frame=s(fr.name), file_id=oi.get("file_id", ""),
                               index_type=idx_type, index_channel=idx_name, index_units=units, kind=kind,
                               direction=s(getattr(fr, "direction", "")), spacing=spacing,
                               n_channels=len(chans), n_rows=(len(arr) if arr is not None else ""),
                               depth_min_m=rng_lo, depth_max_m=rng_hi, error=err))
    aligned = (arr is not None and len(names) == len(chans))

    def field_for(ci, ch):
        nm = s(ch.name)
        if nm in names:
            return nm
        pref = [n for n in names if n.split(".")[0] == nm]
        if pref:
            return pref[0]
        if len(names) == len(chans):
            return names[ci]
        if len(names) == len(chans) + 1 and names[0].upper() == "FRAMENO":
            return names[ci + 1]
        return None

    for ci, ch in enumerate(chans):
        name = s(ch.name)
        long_name = s(getattr(ch, "long_name", ""))
        cunits = s(ch.units)
        dim = getattr(ch, "dimension", None)
        try:
            dim_t = tuple(int(d) for d in dim) if dim is not None else ()
        except Exception:
            dim_t = ()
        src = ""
        try:
            sc = getattr(ch, "source", None)
            src = s(getattr(sc, "name", "")) if sc is not None else ""
        except Exception:
            pass
        rec = dict(file=path, logical_index=li, frame=s(fr.name), frame_kind=kind, channel=name, long_name=long_name,
                   units=cunits, dimension=str(dim_t), reprc=s(getattr(ch, "reprc", "")), source_tool=src,
                   copy=s(getattr(ch, "copynumber", "")))
        cand = is_sonic_candidate(name, long_name, cunits)
        rec["sonic_candidate"] = cand
        one_d = (len(dim_t) == 0) or (len(dim_t) == 1 and dim_t[0] == 1)
        data = None
        if arr is not None:
            try:
                fn_ = field_for(ci, ch)
                data = arr[fn_] if fn_ else None
            except Exception as e:
                errlog.write(f"[{path}|lf{li}|{name}] campo: {e}\n")
                data = None
        if data is None and arr is not None and cand:
            errlog.write(f"[{path}|lf{li}|{name}] SEM DADOS (campo nao encontrado)\n")
        if data is not None and one_d and np.asarray(data).ndim == 1:
            st = stats_1d(data)
            rec.update(st)
            kind_u = sonic_unit_kind(cunits)
            med_ft = st["median"] * (FT if kind_u == "us/m" else 1.0)
            if cand:
                rec["sonic_guess_by_values"] = sonic_guess(med_ft)
            # casamento com o conjunto de dados
            if cand and ds is not None and depth_m is not None and kind == "depth":
                for well_key, (wname, ds_depth, ds_dt) in ds.items():
                    if args.wells and not any(norm_key(w) in well_key for w in args.wells):
                        continue
                    tokens = norm_key(path) + " " + norm_key(oi.get("well_name", ""))
                    if well_key not in tokens and not well_tail_in(well_key, tokens):
                        continue
                    if (rng_hi < ds_depth.min() - 6) or (rng_lo > ds_depth.max() + 6):
                        continue
                    m = match_channel(depth_m, data, ds_depth, ds_dt)
                    if m:
                        rows["match"].append(dict(well=wname, file=path, logical_index=li, frame=s(fr.name),
                                                  channel=name, long_name=long_name, units=cunits,
                                                  median_value=st["median"], **m))
        elif data is not None and not one_d:
            rec["note"] = "canal multidimensional (nao resumido)"
        rows["channels"].append(rec)


def well_tail_in(well_key, tokens):
    """Casamento mais frouxo: 'brsa1013' (sem prefixo e sufixo) dentro do caminho."""
    m = re.search(r"(brsa\d+[a-z]?)", well_key)
    return bool(m and m.group(1) in tokens)


# --------------------------------------------------------------------------- principal


def load_dataset(path, dt_col):
    df = pd.read_csv(path, usecols=lambda c: c in ("Well_Name", "DEPTH", dt_col))
    out = {}
    for w, g in df.groupby("Well_Name"):
        g = g.dropna(subset=["DEPTH", dt_col]).sort_values("DEPTH")
        out[norm_key(w)] = (w, g["DEPTH"].to_numpy(float), g[dt_col].to_numpy(float))
    return out


def write_report(path, rows, out_dir):
    lines = []
    L = lines.append
    L("RELATORIO DA AUDITORIA DLIS")
    L(f"arquivos abertos: {len(set(r['file'] for r in rows['logical']))} | arquivos logicos: {len(rows['logical'])} "
      f"| frames: {len(rows['frames'])} | canais: {len(rows['channels'])}")
    if rows["files_failed"]:
        L(f"ARQUIVOS COM FALHA ({len(rows['files_failed'])}): " + "; ".join(rows["files_failed"][:20]))
    L("")
    L("== ARQUIVOS LOGICOS E FRAMES (use para identificar os auxiliares/calibracao) ==")
    fr = pd.DataFrame(rows["frames"])
    lg = pd.DataFrame(rows["logical"])
    for (f, li), g in (fr.groupby(["file", "logical_index"]) if len(fr) else []):
        o = lg[(lg.file == f) & (lg.logical_index == li)]
        og = o.iloc[0].to_dict() if len(o) else {}
        L(f"- {os.path.basename(f)} | LF{li} | file_id={og.get('file_id','')} | poco={og.get('well_name','')} | "
          f"produto={og.get('product','')} | produtor={og.get('producer_name','')} | {og.get('creation_time','')}")
        for _, r in g.iterrows():
            L(f"    frame {r['frame']}: indice={r['index_type']} ({r['index_units']}) tipo={r['kind']} "
              f"canais={r['n_channels']} linhas={r['n_rows']} prof=[{r['depth_min_m']:.1f}, {r['depth_max_m']:.1f}] m"
              + (f"  ERRO: {r['error']}" if r['error'] else ""))
    L("")
    L("== CANDIDATOS A SONICO (todos) ==")
    ch = pd.DataFrame(rows["channels"])
    if len(ch) and "sonic_candidate" in ch:
        c = ch[ch.sonic_candidate == True]
        for _, r in c.iterrows():
            L(f"- {os.path.basename(r['file'])} | LF{r['logical_index']} | {r['frame']} | {r['channel']} [{r['units']}] "
              f"'{r['long_name']}' | mediana={r.get('median', np.nan):.1f} faixa=[{r.get('vmin', np.nan):.1f}, {r.get('vmax', np.nan):.1f}] "
              f"| {r.get('sonic_guess_by_values','')}")
    L("")
    L("== CASAMENTO COM O DT DO CONJUNTO DE DADOS (melhores por poco) ==")
    mt = pd.DataFrame(rows["match"])
    if len(mt):
        mt = mt.sort_values(["well", "frac_within_0p05", "median_abs_diff"], ascending=[True, False, True])
        for w, g in mt.groupby("well"):
            L(f"* {w}")
            for _, r in g.head(5).iterrows():
                L(f"    {os.path.basename(r['file'])} | LF{r['logical_index']} | {r['frame']} | {r['channel']} [{r['units']}] "
                  f"fator={r['factor']} desloc={r['shift_m']:+.2f} m | dentro de 0.05: {r['frac_within_0p05']*100:.1f}% | "
                  f"dentro de 0.5: {r['frac_within_0p5']*100:.1f}% | med|dif|={r['median_abs_diff']:.3f} | corr={r['corr']:.4f}")
    else:
        L("(sem casamentos: informe --dataset e verifique se os nomes dos arquivos/pastas contem o nome do poco)")
    with open(os.path.join(out_dir, "dlis_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[:60]))
    print(f"\n[relatorio completo em {os.path.join(out_dir, 'dlis_report.txt')}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"Z:\SERGIPE\POCOS")
    ap.add_argument("--dataset", default=None, help="CSV processado (Well_Name, DEPTH, DT)")
    ap.add_argument("--dt-col", default="DT")
    ap.add_argument("--wells", default="", help="trechos de nomes de poco separados por virgula (ex.: 1013,1251,1244)")
    ap.add_argument("--out", default="dlis_audit_out")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--parameters", action="store_true", help="exporta tambem os parametros dos arquivos logicos")
    ap.add_argument("--max-file-gb", type=float, default=4.0)
    ap.add_argument("--filter-by-origin", action="store_true",
                    help="abre todos os DLIS e filtra pelo nome do poco na origem (lento; use se o caminho nao contem o poco)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    args.wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    dlis = import_dlisio()
    os.makedirs(args.out, exist_ok=True)
    ds = load_dataset(args.dataset, args.dt_col) if args.dataset else None
    files = find_dlis(args.root)
    print(f"{len(files)} arquivos .dlis encontrados em {args.root}")
    if args.wells and not args.filter_by_origin:
        # filtra pelo caminho ANTES de abrir (evita indexar os DLIS dos outros pocos)
        files = [p for p in files if any(norm_key(w) in norm_key(p) for w in args.wells)]
        print(f"{len(files)} arquivos cujo caminho contem {args.wells}")
        if not files:
            print("Nenhum caminho casou. Rode com --filter-by-origin (abre todos e filtra pelo nome do poco na origem).")
    rows = dict(logical=[], frames=[], channels=[], parameters=[], match=[], files_failed=[],
                files_skipped_filter=set())
    with open(os.path.join(args.out, "dlis_errors.log"), "w", encoding="utf-8") as errlog:
        for i, p in enumerate(files, 1):
            gb = os.path.getsize(p) / 1e9
            if gb > args.max_file_gb and not args.no_stats:
                errlog.write(f"[{p}] {gb:.1f} GB > --max-file-gb: pulado (use --no-stats ou aumente o limite)\n")
                print(f"[{i}/{len(files)}] PULADO (grande): {p}")
                continue
            print(f"[{i}/{len(files)}] {p}")
            process_file(p, dlis, args, ds, rows, errlog)
    for key, fname in (("logical", "dlis_logical_files.csv"), ("frames", "dlis_frames.csv"),
                       ("channels", "dlis_channels.csv"), ("parameters", "dlis_parameters.csv"),
                       ("match", "dlis_sonic_match.csv")):
        if rows[key]:
            pd.DataFrame(rows[key]).to_csv(os.path.join(args.out, fname), index=False, encoding="utf-8-sig")
    write_report(args.out, rows, args.out)


if __name__ == "__main__":
    main()
