#!/usr/bin/env python3
"""
calibrate_regional.py - a REGIONAL model-discrepancy description of a database, from its scorecard evaluation
(logs/scorecard/<name>.csv: file, row, composition, T_data, T_model, diff = model - data, first_solid).

Why: data conflicts (e.g. Yan vs Apisarov in K-rich acidic K-Na melts, ~50 K) should widen the model's uncertainty
where they occur instead of being fitted away, and regions without data should be honestly uncertain. bo_pool can
then draw a composition-dependent liquidus offset per ensemble member, and the spread of those draws tells which
experiments are worth doing.

Regions: the scorecard's bins (acidity CR = alkali/AlF3: <1.6 | 1.6-2.4 | >=2.4 or 'binary'; alkali mix K-rich |
Na-rich | mixed; Li none | low | high). Every region of the full grid is reported, with or without data.
Per region, with d = data - model (K):
    mean_shrunk = n * mean / (n + k)                         (k = --shrink, default 5 points)
    sources     = laboratories (files grouped by author+year: Yan's Fig. 3 and Table 1 are one lab)
    mean        = average of the lab means (--mean-by lab, default), so a lab with more points does not outvote another
    within      = scatter of d about each source's own mean (pooled; lab offsets excluded)
    between     = population SD of the per-source means (sources with >= 2 points); two labs 50 K apart -> 25 K
    sd          = sqrt( (n * (within^2 + between^2) + k * sd0^2) / (n + k) )   (sd0 = --sd0, default 25 K)
so a well-measured, internally consistent region gets a narrow band, a conflicted one a wide band, an empty one sd0.
Writes a YAML block `regional_uq` (for bo_pool) and prints the table plus the data gaps.

    python -m mqmqa_uq.validation.calibrate_regional --eval logs/scorecard/kna18.csv --out regional_uq_kna18.yaml
"""
import argparse
import collections
import csv
import math
import sys

import yaml
from mqmqa_uq._cli import api

try:
    from mqmqa_uq.validation.scorecard import region
except ImportError:                                            # standalone use: same definition as scorecard.py
    import re

    def region(comp):
        x = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", comp))
        k, na, li, al = (x.get(s, 0.0) for s in ("KF", "NaF", "LiF", "AlF3"))
        alk = k + na + li
        if alk <= 0 or al <= 0:
            return None
        cr, fk, fna, fli = alk / al, k / alk, na / alk, li / alk
        acid = "binary" if fli < 0.01 and (fk > 0.99 or fna > 0.99) else (
            "CR<1.6" if cr < 1.6 else ("CR1.6-2.4" if cr < 2.4 else "CR>=2.4"))
        return acid, ("K-rich" if fk >= 0.6 else ("Na-rich" if fna >= 0.6 else "mixed")), (
            "Li none" if fli < 0.01 else ("Li low" if fli < 0.10 else "Li high"))

ACID = ["CR<1.6", "CR1.6-2.4", "CR>=2.4"]
MIX = ["K-rich", "Na-rich", "mixed"]
LI = ["Li none", "Li low", "Li high"]
CENTER = {"CR<1.6": 1.4, "CR1.6-2.4": 2.0, "CR>=2.4": 2.9, "binary": None,          # descriptor centres (for
          "K-rich": (0.8, 0.2), "Na-rich": (0.2, 0.8), "mixed": (0.5, 0.5),        # smoothing in bo_pool):
          "Li none": 0.0, "Li low": 0.05, "Li high": 0.2}                         # CR; (K, Na) share; Li share


def lab_of(fname):
    """laboratory / study behind a data file: author+year if present (multi_yan2019_fig3 and multi_yan2019_table1 -> yan2019),
    else the file stem; --lab file=lab overrides"""
    import re
    stem = fname.rsplit("/", 1)[-1].replace(".csv", "").replace("multi_", "").lower()
    m = re.search(r"([a-z]+)(\d{4})", stem)
    return m.group(1) + m.group(2) if m else stem


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="scorecard evaluation CSV of the database (logs/scorecard/<name>.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shrink", type=float, default=5.0, help="pseudo-points pulling mean -> 0 and sd -> sd0")
    ap.add_argument("--sd0", type=float, default=25.0, help="spread (K) assumed where there are no data")
    ap.add_argument("--exclude-files", nargs="*", default=[], help="datasets to leave out (e.g. held-out sets)")
    ap.add_argument("--lab", nargs="*", default=[], help="file=lab overrides of the automatic grouping")
    ap.add_argument("--mean-by", choices=["lab", "point"], default="lab",
                    help="region mean as the average over labs (each lab once; default) or over points")
    ap.add_argument("--lab-k", type=float, default=3.0,
                    help="lab weight n/(n + lab_k) in the lab average: a 1-point lab counts ~1/4, two well-sampled labs equally")
    return ap


def _run(a):
    pts = collections.defaultdict(list)                      # region -> [(source file, d = data - model)]
    for r in csv.DictReader(open(a.eval)):
        if any(x in r["file"] for x in a.exclude_files):
            continue
        reg = region(r["composition"])
        try:
            d = -float(r["diff"])
        except ValueError:
            continue
        if reg is not None and math.isfinite(d):
            ov = dict(x.split("=", 1) for x in a.lab)
            pts[reg].append((ov.get(r["file"], lab_of(r["file"])), d))

    grid = [(ac, mx, li) for ac in ACID for mx in MIX for li in LI] + [("binary", mx, "Li none") for mx in ("K-rich", "Na-rich")]
    out, gaps = [], []
    k, s0 = a.shrink, a.sd0
    print(f"{'region':34s} {'n':>4s} {'mean':>7s} {'shrunk':>7s} {'within':>7s} {'between':>8s} {'sd':>6s}  sources")
    for reg in grid:
        v = pts.get(reg, [])
        n = len(v)
        ds = [d for _, d in v]
        mean = sum(ds) / n if n else 0.0
        by = collections.defaultdict(list)
        for f, d in v:
            by[f].append(d)
        # within: scatter about each SOURCE's own mean (single-point sources: about the region mean), so lab offsets
        # are not counted here; between: population SD of the source means (two labs 50 K apart -> 25 K)
        ss, dof = 0.0, 0
        for x in by.values():
            c = sum(x) / len(x) if len(x) >= 2 else mean
            ss += sum((d - c) ** 2 for d in x); dof += len(x) - (1 if len(x) >= 2 else 0)
        within = math.sqrt(ss / dof) if dof > 0 else 0.0
        smeans = [sum(x) / len(x) for x in by.values() if len(x) >= 2]
        between = math.sqrt(sum((m - sum(smeans) / len(smeans)) ** 2 for m in smeans) / len(smeans)) if len(smeans) > 1 else 0.0
        if a.mean_by == "lab" and by:                       # labs weighted n/(n + lab_k): no lab outvotes another by
            w = {f: len(x) / (len(x) + a.lab_k) for f, x in by.items()}  # sheer point count, but one point is not a lab
            mean = sum(w[f] * sum(x) / len(x) for f, x in by.items()) / sum(w.values())
        mshr = n * mean / (n + k)
        sd = math.sqrt((n * (within ** 2 + between ** 2) + k * s0 ** 2) / (n + k))
        srcs = ", ".join(f"{f.replace('.csv', '')[:20]}:{len(x)}" for f, x in sorted(by.items(), key=lambda t: -len(t[1])))
        print(f"{' '.join(reg):34s} {n:4d} {mean:+7.1f} {mshr:+7.1f} {within:7.1f} {between:8.1f} {sd:6.1f}  {srcs}")
        if n < 3:
            gaps.append((reg, n))
        cen = CENTER[reg[0]], CENTER[reg[1]], CENTER[reg[2]]
        out.append({"region": list(reg), "n": n, "dT_mean": round(mshr, 2), "dT_sd": round(sd, 2),
                    "within_sd": round(within, 2), "between_sd": round(between, 2),
                    "center": {"CR": cen[0], "K": cen[1][0], "Na": cen[1][1], "Li": cen[2]},
                    "sources": {f: len(x) for f, x in by.items()}})
    block = {"regional_uq": {"from": a.eval, "shrink": k, "sd0": s0,
                             "note": "dT = data - model liquidus (K); regions as in scorecard.py; per draw dT_r ~ N(dT_mean, dT_sd)",
                             "regions": out}}
    yaml.safe_dump(block, open(a.out, "w"), sort_keys=False, width=200)
    print(f"\nwrote {a.out}")
    print(f"\ndata gaps (fewer than 3 points; band = sd0 {s0:.0f} K, shrunk toward it):")
    for reg, n in gaps:
        print(f"   {' '.join(reg):34s} n={n}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()