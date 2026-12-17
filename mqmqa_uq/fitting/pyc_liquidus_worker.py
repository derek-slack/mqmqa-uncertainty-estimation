#!/usr/bin/env python3
"""
pyc_liquidus_worker.py - liquidus (pycalphad / salt_window_bo Melt, full database) of every row of one or more
multicomponent CSVs, for one database file; prints one JSON line {"T_C": [...], "solid": [...], "sec": ...}.
Used by jax_fit_naalcl.py --pyc-data to add points the JAX export cannot represent (e.g. Li/K-bearing DTAs).
Usage:

    python -m mqmqa_uq.fitting.pyc_liquidus_worker --yaml x.yaml --data logs/multi_points.csv
"""
import argparse
import csv
import json
import sys
import time
from mqmqa_uq._cli import api

KNOWN = ["KF", "NaF", "LiF", "AlF3", "MgF2", "NaCl", "KCl", "LiCl", "MgCl2"]


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--range", type=float, nargs=2, default=[573.15, 1273.15])
    return ap


def _run(a):
    t0 = time.time()
    rows = [r for f in a.data for r in csv.DictReader(l for l in open(f) if not l.startswith("#"))]
    salts = [s for s in KNOWN if any(float(r.get(s) or 0) > 0 for r in rows)]
    from mqmqa_uq.diagnostics.solid_paths import build
    bo, m = build(a.yaml, salts); bo.PDENS = None
    T, sol = [], []
    for r in rows:
        n = {s: max(float(r.get(s) or 0.0), 1e-6) for s in salts}; t = sum(n.values()); n = {s: v / t for s, v in n.items()}
        try:
            TL = m.liquidus(n, *a.range); s = str(m.gmax(n, TL - 0.5)[1]); T.append(TL - 273.15); sol.append(s)
        except Exception as e:
            T.append(None); sol.append(f"failed: {e}")
    print(json.dumps({"T_C": T, "solid": sol, "sec": time.time() - t0}), flush=True)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
