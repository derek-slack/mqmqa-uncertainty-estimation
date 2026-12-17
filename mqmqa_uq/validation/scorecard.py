#!/usr/bin/env python3
"""
scorecard.py - compare databases REGION BY REGION over the composition domain, so a candidate is only called better if
no region of the domain gets meaningfully worse.

Every liquidus point of every dataset is evaluated on every database (true liquidus, fit_cef_liquidus.py --eval-only),
then binned by
    acidity    CR = (KF + NaF + LiF) / AlF3 :  <1.6 | 1.6-2.4 | >=2.4      ('binary' if only one alkali and no Li)
    alkali mix K, Na, Li fractions of the alkali: K-rich (K >= 0.6) | Na-rich (Na >= 0.6) | mixed
    Li content Li / alkali:  none (< 0.01) | low (0.01-0.10) | high (>= 0.10)
For each region: n, mean and RMS of (model - data) for each database; a region is FLAGGED for a candidate when its RMS
exceeds the reference's by more than --tol K (default 5) and the region has at least --min-n points (default 3).

    python -m mqmqa_uq.validation.scorecard --db current=my_db.yaml kna18=test_kna18.yaml \\
        --data $P/multi_yan2019_fig3.csv $P/multi_chen2020_KLi.csv ... --workers 16
    (first --db is the reference; --reuse skips evaluations whose CSV already exists in logs/scorecard/)
"""
import argparse
import collections
import csv
import math
import os
from mqmqa_uq.paths import workdir
import re
import subprocess
import sys
from mqmqa_uq._cli import api



def evaluate(name, yaml_path, data, workers, reuse, py):
    os.makedirs(workdir() / "logs/scorecard", exist_ok=True)
    out = str(workdir() / f"logs/scorecard/{name}.csv")
    if reuse and os.path.exists(out):
        return out
    cmd = [py, "-u", "mqmqa_uq/fitting/fit_cef_liquidus.py", "--yaml", yaml_path, "--eval-only", "--workers", str(workers),
           "--out-csv", out, "--data"] + data
    print(f"evaluating {name} ...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    fin = [l for l in r.stdout.splitlines() if "[final]" in l]
    print("   " + (fin[-1][:160] if fin else "no [final] line; stderr tail:\n" + r.stderr[-800:]), flush=True)
    return out


def region(comp):
    x = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", comp))
    k, na, li, al = (x.get(s, 0.0) for s in ("KF", "NaF", "LiF", "AlF3"))
    alk = k + na + li
    if alk <= 0 or al <= 0:
        return None
    cr = alk / al
    fk, fna, fli = k / alk, na / alk, li / alk
    if fli < 0.01 and (fk > 0.99 or fna > 0.99):
        acid = "binary"
    else:
        acid = "CR<1.6" if cr < 1.6 else ("CR1.6-2.4" if cr < 2.4 else "CR>=2.4")
    mix = "K-rich" if fk >= 0.6 else ("Na-rich" if fna >= 0.6 else "mixed")
    lib = "Li none" if fli < 0.01 else ("Li low" if fli < 0.10 else "Li high")
    return acid, mix, lib


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", nargs="+", required=True, help="name=yaml; the first is the reference")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--reuse", action="store_true")
    return ap


def _run(a):
    dbs = [s.split("=", 1) for s in a.db]
    res = {}
    for name, y in dbs:
        path = evaluate(name, y, a.data, a.workers, a.reuse, sys.executable)
        g = collections.defaultdict(list)
        for r in csv.DictReader(open(path)):
            reg = region(r["composition"])
            if reg is None:
                continue
            try:
                d = float(r["diff"])
            except ValueError:
                d = float("nan")
            g[reg].append(d)
        res[name] = g
    ref = dbs[0][0]
    regions = sorted(set().union(*[set(g) for g in res.values()]))
    print(f"\nregion (acidity, alkali mix, Li)          n   " + "   ".join(f"{n:>16s}" for n, _ in dbs) + "   (mean / RMS, K)")
    flags = collections.defaultdict(list)
    for reg in regions:
        cells, rms = [], {}
        n = len(res[ref].get(reg, [])) or max(len(res[nm].get(reg, [])) for nm, _ in dbs)
        for name, _ in dbs:
            v = [d for d in res[name].get(reg, []) if math.isfinite(d)]
            nf = len(res[name].get(reg, [])) - len(v)
            if v:
                m = sum(v) / len(v); r = math.sqrt(sum(d * d for d in v) / len(v)); rms[name] = r
                cells.append(f"{m:+6.1f} /{r:5.1f}" + (f" ({nf}f)" if nf else "    "))
            else:
                cells.append(f"{'-':>16s}")
        mark = ""
        for name, _ in dbs[1:]:
            if n >= a.min_n and name in rms and ref in rms and rms[name] > rms[ref] + a.tol:
                flags[name].append((reg, rms[ref], rms[name], n)); mark += f"  <- {name} worse"
        print(f"{' '.join(reg):40s} {n:4d}   " + "   ".join(cells) + mark)
    for name, _ in dbs[1:]:
        print(f"\n{name}: {len(flags[name])} region(s) worse than {ref} by more than {a.tol} K (n >= {a.min_n})")
        for reg, r0, r1, n in flags[name]:
            print(f"   {' '.join(reg):40s} n={n:3d}  RMS {r0:5.1f} -> {r1:5.1f} K")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
