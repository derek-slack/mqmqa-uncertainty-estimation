#!/usr/bin/env python3
"""
scan_nacl_terms.py - which Na-Al-F-Cl liquid terms can fix the NaCl-NaF-AlF3 system (Kuvakin & Kusakin 1959, via
USBM IC 9069 Fig 29) without breaking Ref 4's cryolite-NaCl join, which the model already fits?

One term at a time, each shifted down and up (existing terms: coefficient a shifted; missing terms: added).
Evaluated at: the literature invariant points (674, 714, 650, 626 C) and three Ref 4 join points (two on the cryolite
side, one on the NaCl side). Reports liquidus, error and first solid for each.

    python -u -m mqmqa_uq.diagnostics.scan_nacl_terms --workers 6
"""
import argparse
import copy
import csv
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

P = None  # data folder, set from --data-dir
SALTS = ["NaCl", "NaF", "AlF3"]
LIT = [("674 eutectic", {"NaCl": 0.444, "NaF": 0.474, "AlF3": 0.082}, 674.0),
       ("714 NaCl-AlF3", {"NaCl": 0.760, "NaF": 0.002, "AlF3": 0.238}, 714.0),
       ("650 acid", {"NaCl": 0.193, "NaF": 0.461, "AlF3": 0.346}, 650.0),
       ("626 acid eut", {"NaCl": 0.178, "NaF": 0.449, "AlF3": 0.374}, 626.0)]
# (label, A, B, X, Y, third_cation, exps, delta)
CANDIDATES = [
    ("Na-Al//F,Cl reciprocal", "Na", "Al", "F", "Cl", None, [0, 0, 0, 0], 20000),
    ("Na-Al1//F,Cl reciprocal", "Na", "Al1", "F", "Cl", None, [0, 0, 0, 0], 20000),
    ("Na-Al2//F,Cl reciprocal", "Na", "Al2", "F", "Cl", None, [0, 0, 0, 0], 20000),
    ("Al/F-Cl", "Al", "Al", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("Al1/F-Cl", "Al1", "Al1", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("Al2/F-Cl", "Al2", "Al2", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("Na2/F-Cl with Al", "Na", "Na", "F", "Cl", "Al", [0, 0, 1, 0], 15000),
    ("Na2/F-Cl with Al1", "Na", "Na", "F", "Cl", "Al1", [0, 0, 1, 0], 15000),
]


def join_points():
    pts = []
    rows = list(csv.DictReader(open(P + "multi_ref4_fig6_cryolite.csv")))
    for target in (0.25, 0.45):
        r = min(rows, key=lambda r: abs(float(r["NaCl"]) - target))
        pts.append((f"Ref4 cryo-side x(NaCl) {float(r['NaCl']):.2f}", {k: max(float(r[k]), 0.002) for k in SALTS}, float(r["T_C"])))
    r = list(csv.DictReader(open(P + "multi_ref4_fig6_naclside.csv")))[0]
    pts.append((f"Ref4 NaCl-side x(NaCl) {float(r['NaCl']):.2f}", {k: max(float(r[k]), 0.002) for k in SALTS}, float(r["T_C"])))
    return pts


def variant(d0, cand, sign):
    lab, A, B, X, Y, third, exps, dv = cand
    d = copy.deepcopy(d0); ex = d["liquid"]["excess"]
    idx = [i for i, t in enumerate(ex) if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, X, Y)
           and t.get("third_cation") == third and list(t.get("exps", [0, 0, 0, 0])) == exps]
    if idx:
        i = idx[0]; a0 = float(ex[i]["coeffs"].get("a", 0.0))
        ex[i]["coeffs"] = {**ex[i]["coeffs"], "a": a0 + sign * dv}; how = f"existing a={a0:.0f} {sign * dv:+d}"
    else:
        same = [t for t in ex if (t["A"] == t["B"]) == (A == B) and t["X"] != t["Y"]]
        t = copy.deepcopy(same[0]) if same else {"code": "G"}
        for k in ("third_cation", "third_anion", "check"):
            t.pop(k, None)
        t.update(A=A, B=B, X=X, Y=Y, exps=exps, coeffs={"a": float(sign * dv)}, ref="scan_nacl_terms")
        if third:
            t["third_cation"] = third
        ex.append(t); how = f"added at {sign * dv:+d}"
    return d, how


def run(task):
    name, how, d, pts = task
    from mqmqa_uq.diagnostics.solid_paths import build
    fd, p = tempfile.mkstemp(suffix=".yaml"); os.close(fd)
    yaml.safe_dump(d, open(p, "w"), sort_keys=False, width=10 ** 9)
    t0 = time.time(); out = []
    try:
        bo, m = build(p, SALTS); bo.PDENS = None
        for lab, n, Tlit in pts:
            t = sum(n.values()); n = {k: v / t for k, v in n.items()}
            try:
                T = m.liquidus(n, 673.15, 1273.15) - 273.15; s = str(m.gmax(n, T + 273.15 - 0.5)[1])
            except Exception:
                T, s = float("nan"), "failed"
            out.append((lab, Tlit, T, s))
        return name, how, out, time.time() - t0, None
    except Exception as e:
        return name, how, out, time.time() - t0, repr(e)
    finally:
        os.remove(p)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--data-dir", required=True, help="folder with the digitized literature data files")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(workdir() / "logs/scan_nacl_terms.csv"))
    return ap


def _run(a):
    global P
    P = str(a.data_dir).rstrip("/") + "/"
    d0 = yaml.safe_load(open(a.yaml)); pts = LIT + join_points()
    tasks = [("base", "adopted", d0, pts)] + [(c[0], h, d, pts) for c in CANDIDATES for s in (-1, 1) for d, h in [variant(d0, c, s)]]
    print(f"{len(tasks)} variants, {len(pts)} points each; points: " + "; ".join(f"{l} ({T:.0f} C)" for l, _, T in pts), flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for name, how, out, dt, err in pool.imap_unordered(run, tasks):
            if err:
                print(f"[{dt:4.0f} s] {name} ({how}): FAILED {err}", flush=True); continue
            lit = [T - Tl for l, Tl, T, s in out[:len(LIT)] if T == T]
            jn = [T - Tl for l, Tl, T, s in out[len(LIT):] if T == T]
            print(f"[{dt:4.0f} s] {name:26s} {how:22s} | literature pts mean err {sum(lit) / max(len(lit), 1):+6.1f} K | "
                  f"Ref4 join mean err {sum(jn) / max(len(jn), 1):+6.1f} K | " +
                  "  ".join(f"{l.split()[0]}:{T - Tl:+.0f}({s.replace('_S(S)', '')[:9]})" for l, Tl, T, s in out), flush=True)
            rows += [[name, how, l, Tl, round(T, 1), s] for l, Tl, T, s in out]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["term", "variant", "point", "T_lit", "T_model", "first_solid"]); w.writerows(rows)
    print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
