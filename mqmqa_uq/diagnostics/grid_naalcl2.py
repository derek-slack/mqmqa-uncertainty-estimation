#!/usr/bin/env python3
"""
grid_naalcl2.py - deterministic grid over three Na-Al-F-Cl energy terms (Al(V) coordination set from Ref 10), scored on the reliable NaCl-NaF-AlF3 data:
    Na-Al(IV)//F,Cl reciprocal (coefficient a; adopted -63855)  x  Al/F-Cl (new term; adopted: absent = 0)
other terms held at their adopted values. Every composition gets a floor (0.002) on each salt, so edge points with an
exact zero (NaCl-AlF3 without NaF, NaF-NaCl without AlF3) can be evaluated.

Data: Ref 4 Fig 6 (cryolite-NaCl join, both sides), Ref 4 Fig 8 (NaCl-AlF3 edge, both sides), Kuvakin 1959 invariants.
Per grid point and dataset: points evaluated, RMS and mean error (model - data, K), chi2 with each point's T_unc.

    $PY -u -m mqmqa_uq.diagnostics.grid_naalcl2 --workers 8
"""
import argparse
import copy
import csv
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

P = None  # data folder, set from --data-dir
FILES = ["multi_ref4_fig6_cryolite.csv", "multi_ref4_fig6_naclside.csv", "multi_ref4_fig8_naclside.csv",
         "multi_ref4_fig8_alf3.csv", "multi_ref4_fig10_liquidus.csv", "multi_ref4_fig11_liquidus.csv"]
SALTS = ["NaCl", "NaF", "AlF3"]
R4 = [-63855.0, -43855.0, -23855.0, -3855.0]              # Na-Al(IV)//F,Cl reciprocal a
R5 = [-103855.0, -83855.0, -63855.0, -43855.0, -23855.0]   # Na-Al(V)//F,Cl reciprocal a (untied)
TERN = [-26225.0, -11225.0, 3775.0]                       # NaF-NaCl with Al (and Al1), exps [0,0,1,0], a
AL1_COORD = ["Na", "Al1", "F", "Cl", 3, 6, 2.4, 2.4,
             "Na-Al1//F-Cl; cation Z from Ref 10 [NaAl(V)F2] (3, 6), anion Z by charge balance (grid_naalcl2)"]


def load():
    pts = []
    for f in FILES:
        for r in csv.DictReader(l for l in open(P + f) if not l.startswith("#")):
            n = {s: max(float(r.get(s) or 0.0), 0.002) for s in SALTS}; t = sum(n.values())
            pts.append((f.replace("multi_", "").replace(".csv", ""), {s: v / t for s, v in n.items()}, float(r["T_C"]),
                        float(r.get("T_unc_K") or 10.0)))
    return pts


def variant(d0, r4, r5, tern):
    d = copy.deepcopy(d0); ex = d["liquid"]["excess"]
    rec = d["liquid"]["coordination"]["reciprocal"]
    if not any(r[:4] == ["Na", "Al1", "F", "Cl"] for r in rec):
        rec.append(list(AL1_COORD))
    def one(A, B, third, exps):
        h = [t for t in ex if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, "F", "Cl") and t.get("third_cation") == third
             and list(t.get("exps", [0, 0, 0, 0])) == exps]
        assert len(h) == 1, f"expected one {A}-{B} F-Cl term (third {third}, exps {exps}), found {len(h)}"
        return h[0]
    for B, val in (("Al", r4), ("Al1", r5)):
        t = one("Na", B, None, [0, 0, 0, 0]); t["coeffs"] = {**t["coeffs"], "a": val}
    for third in ("Al", "Al1"):
        t = one("Na", "Na", third, [0, 0, 1, 0]); t["coeffs"] = {**t["coeffs"], "a": tern}
    return d


def run(task):
    recip, alfcl, d, pts = task          # (recip, alfcl) carry (r4, (r5, tern)) here
    from mqmqa_uq.diagnostics.solid_paths import build
    fd, p = tempfile.mkstemp(suffix=".yaml"); os.close(fd)
    yaml.safe_dump(d, open(p, "w"), sort_keys=False, width=10 ** 9); t0 = time.time(); res = []
    try:
        bo, m = build(p, SALTS); bo.PDENS = None
        for ds, n, T, u in pts:
            try:
                Tm = m.liquidus(n, 673.15, 1573.15) - 273.15
            except Exception:
                Tm = float("nan")
            res.append((ds, T, u, Tm))
        return recip, alfcl, res, time.time() - t0, None
    except Exception as e:
        return recip, alfcl, res, time.time() - t0, repr(e)
    finally:
        os.remove(p)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--data-dir", required=True, help="folder with the digitized literature data files")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(workdir() / "logs/grid_naalcl2.csv"))
    return ap


def _run(a):
    global P
    P = str(a.data_dir).rstrip("/") + "/"
    d0 = yaml.safe_load(open(a.yaml)); pts = load()
    dsets = list(dict.fromkeys(p[0] for p in pts))
    print(f"{len(R4) * len(R5) * len(TERN)} grid points x {len(pts)} data points ({', '.join(f'{ds} {sum(p[0] == ds for p in pts)}' for ds in dsets)})", flush=True)
    tasks = [(r4, (r5, tn), variant(d0, r4, r5, tn), pts) for r4 in R4 for r5 in R5 for tn in TERN]
    rows, summ = [], []
    with Pool(a.workers) as pool:
        for recip, alfcl, res, dt, err in pool.imap_unordered(run, tasks):
            if err:
                print(f"[{dt:4.0f} s] R4 {recip:8.0f} R5 {alfcl[0]:8.0f} tern {alfcl[1]:7.0f}: FAILED {err}", flush=True); continue
            line, chi = [], 0.0
            for ds in dsets:
                e = np.array([Tm - T for d_, T, u, Tm in res if d_ == ds]); uu = np.array([u for d_, T, u, Tm in res if d_ == ds])
                ok = np.isfinite(e); c2 = float(np.sum((e[ok] / uu[ok]) ** 2)); chi += c2
                line.append(f"{ds[:14]} {ok.sum()}/{len(e)} rms {np.sqrt(np.mean(e[ok] ** 2)) if ok.any() else np.nan:5.1f} mean {np.mean(e[ok]) if ok.any() else np.nan:+6.1f}")
            nfail = sum(1 for r in res if not np.isfinite(r[3]))
            summ.append((chi, recip, alfcl, nfail))
            print(f"[{dt:4.0f} s] R4 {recip:8.0f} R5 {alfcl[0]:8.0f} tern {alfcl[1]:7.0f} | chi2 {chi:8.1f} failed {nfail:2d} | " + " | ".join(line), flush=True)
            rows += [[recip, alfcl[0], alfcl[1], d_, T, u, round(Tm, 1)] for d_, T, u, Tm in res]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["R4_a", "R5_a", "tern_a", "dataset", "T_data", "T_unc", "T_model"]); w.writerows(rows)
    print("\nbest grid points by total chi2 (lower is better; compare 'failed' too):")
    for chi, r, c, nf in sorted(summ)[:6]:
        print(f"   R4 {r:8.0f}  R5 {c[0]:8.0f}  tern {c[1]:7.0f}  chi2 {chi:8.1f}  failed {nf}")
    print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()