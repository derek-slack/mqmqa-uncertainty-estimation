#!/usr/bin/env python3
"""
scan_cl_terms.py - which chloride liquid terms control what KCl does to a bath's liquidus and AlF3-depletion window?

One term at a time, each moved down and up by a plausible amount (existing terms: coefficient a shifted; missing terms:
added with that value), on the adopted database. For each variant, the bath (--bath) with 0, 5 and 10 mol% KCl:
  - liquidus (and first solid),
  - window W at T_op: mol AlF3 removable per mol starting bath before any solid has a positive driving force
    (AlF3 removed, the other salts' amounts fixed; steps of --step then bisection), and the solid that ends it.
Variants run in parallel (one chloride model per process; ~5 GB each).

    PYTHONPATH=$PWD $PY -u scan_cl_terms.py --workers 4 --out logs/scan_cl_terms.csv
"""
import argparse
import copy
import csv
import sys
import time
from multiprocessing import Pool

import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


SALTS = ["KF", "NaF", "LiF", "AlF3", "KCl"]
BATH = {}  # mole fractions, from --bath
# (label, A, B, X, Y, third_cation, exps, delta J/mol)
CANDIDATES = [
    ("K-Al//F,Cl reciprocal", "K", "Al", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("K-Al1//F,Cl reciprocal", "K", "Al1", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("Na-Al//F,Cl reciprocal", "Na", "Al", "F", "Cl", None, [0, 0, 0, 0], 15000),
    ("Al/F-Cl (Cl next to Al; now ideal)", "Al", "Al", "F", "Cl", None, [0, 0, 0, 0], 10000),
    ("Al1/F-Cl", "Al1", "Al1", "F", "Cl", None, [0, 0, 0, 0], 10000),
    ("K2/F-Cl with Al", "K", "K", "F", "Cl", "Al", [0, 0, 1, 0], 10000),
    ("K/F-Cl (KF-KCl, assessed)", "K", "K", "F", "Cl", None, [0, 0, 0, 0], 3000),
]


def find(ex, A, B, X, Y, third, exps):
    return [i for i, t in enumerate(ex) if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, X, Y)
            and t.get("third_cation") == third and list(t.get("exps", [0, 0, 0, 0])) == exps]


def variant(d0, cand, sign):
    lab, A, B, X, Y, third, exps, dv = cand
    d = copy.deepcopy(d0); ex = d["liquid"]["excess"]; idx = find(ex, A, B, X, Y, third, exps)
    if idx:
        i = idx[0]; ex[i]["coeffs"] = {**ex[i]["coeffs"], "a": float(ex[i]["coeffs"].get("a", 0.0)) + sign * dv}
        how = f"existing (a = {float(ex[i]['coeffs']['a']) - sign * dv:.0f}) {'+' if sign > 0 else '-'}{dv}"
    else:
        tmpl = next((t for t in ex if t["X"] != t["Y"] and t["A"] != t["B"] and t["A"] in ("Na", "K") and t["B"] in ("Al", "Al1")), None) \
            if A != B else next(t for t in ex if t["A"] == t["B"] and t["X"] != t["Y"])
        t = copy.deepcopy(tmpl)
        for k in ("third_cation", "third_anion", "check"):
            t.pop(k, None)
        t.update(A=A, B=B, X=X, Y=Y, exps=exps, coeffs={"a": float(sign * dv)}, ref="scan_cl_terms")
        if third:
            t["third_cation"] = third
        ex.append(t); how = f"added at {sign * dv:+d}"
    return d, how


def window(m, n, T, step=0.005, nbis=6):
    """mol AlF3 removed per mol of starting bath before a solid appears; (W, solid)"""
    def comp(dl):
        x = dict(n); x["AlF3"] -= dl; t = sum(x.values())
        return {k: max(v / t, 1e-7) for k, v in x.items()}
    g, s = m.gmax(comp(0.0), T)
    if g > 0:
        return 0.0, str(s)
    lo, hi, dmax = 0.0, None, n["AlF3"] - 0.02
    dl = step
    while dl <= dmax:
        g, s = m.gmax(comp(dl), T)
        if g > 0:
            hi, last = dl, s; break
        lo = dl; dl += step
    if hi is None:
        return dmax, "liquid to the end"
    for _ in range(nbis):
        mid = 0.5 * (lo + hi); g, s = m.gmax(comp(mid), T)
        if g > 0:
            hi, last = mid, s
        else:
            lo = mid
    return lo, str(last)


def run(task):
    name, how, d, Top = task
    from mqmqa_uq.diagnostics.solid_paths import build
    import tempfile, os
    fd, p = tempfile.mkstemp(suffix=".yaml"); os.close(fd)
    yaml.safe_dump(d, open(p, "w"), sort_keys=False, width=10 ** 9)
    t0 = time.time()
    try:
        bo, m = build(p, SALTS); bo.PDENS = None
        rows = []
        for y in (0.0, 0.05, 0.10):
            n = {k: (1 - y) * v for k, v in BATH.items()}; n["KCl"] = max(y, 1e-6); t = sum(n.values()); n = {k: v / t for k, v in n.items()}
            TL = m.liquidus(n, 773.15, 1073.15); fs = m.gmax(n, TL - 0.5)[1]
            W, ws = window(m, n, Top + 273.15)
            rows.append((y, TL - 273.15, str(fs), W, ws))
        return name, how, rows, time.time() - t0, None
    except Exception as e:
        return name, how, [], time.time() - t0, repr(e)
    finally:
        os.remove(p)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--bath", required=True, help="bath, mole fractions, e.g. KF=0.30,NaF=0.10,LiF=0.15,AlF3=0.45")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top", type=float, default=640.0)
    ap.add_argument("--out", default=str(workdir() / "logs/scan_cl_terms.csv"))
    return ap


def _run(a):
    BATH.clear(); BATH.update({k: float(v) for k, v in (kv.split("=") for kv in a.bath.split(","))})
    d0 = yaml.safe_load(open(a.yaml))
    tasks = [("base", "adopted database", d0, a.top)]
    for c in CANDIDATES:
        for sign in (-1, 1):
            d, how = variant(d0, c, sign)
            tasks.append((c[0], how, d, a.top))
    print(f"{len(tasks)} variants on {a.workers} workers; bath + 0/5/10 mol% KCl; window at {a.top} C", flush=True)
    out = []
    with Pool(a.workers) as pool:
        for name, how, rows, dt, err in pool.imap_unordered(run, tasks):
            if err:
                print(f"[{dt:5.0f} s] {name} ({how}): FAILED {err}", flush=True); continue
            print(f"[{dt:5.0f} s] {name:36s} {how:28s} | " + " | ".join(
                f"{int(100 * y):2d}% KCl: TL {TL:6.1f} ({fs.replace('_S(S)', '')[:14]}), W {W:.3f} ({ws.replace('_S(S)', '')[:14]})"
                for y, TL, fs, W, ws in rows), flush=True)
            out += [[name, how, y, round(TL, 1), fs, round(W, 4), ws] for y, TL, fs, W, ws in rows]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["term", "variant", "KCl", "liquidus_C", "first_solid", "W", "window_ends_on"]); w.writerows(out)
    print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()