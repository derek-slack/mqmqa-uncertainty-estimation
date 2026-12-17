#!/usr/bin/env python3
"""
cl_evolution_window.py - how far can electrolysis go before a solid forms, for two anode reactions:

  path F  (fluorine leaves): the bath loses AlF3            (Al -1, F -3 per Al)       -- the window used so far
  path Cl (chlorine leaves): the bath loses Al + 3 Cl       (Al -1, Cl -3; F stays)    -- chloride oxidised at the anode
          in salt terms: AlF3 -d, and 3d of the alkali chlorides become the same alkali fluorides
          (split over NaCl / KCl / LiCl in proportion to their current amounts), so the fluoride released by Al
          stays in the bath as alkali fluoride.

For each bath and temperature: liquidus, and the window on each path (mol Al removed per mol of starting bath,
before any solid has a positive driving force), with the solid that ends it. Nominal database (no draws).

    python -u -m mqmqa_uq.diagnostics.cl_evolution_window --baths logs/clrich_baths.csv --T 640 620
"""
import argparse
import csv
import sys
from mqmqa_uq._cli import api

SALTS = ["KF", "NaF", "LiF", "AlF3", "NaCl", "KCl", "LiCl"]
PAIR = {"NaCl": "NaF", "KCl": "KF", "LiCl": "LiF"}


def path_comp(n0, d, mode):
    """composition after removing d mol Al per mol of starting bath (renormalised); None if impossible"""
    x = dict(n0)
    x["AlF3"] -= d
    if x["AlF3"] < 0.005:
        return None
    if mode == "Cl":
        cl = {c: x[c] for c in PAIR if x[c] > 0}
        tot = sum(cl.values())
        if tot < 3 * d:
            return None
        for c, v in cl.items():
            take = 3 * d * v / tot
            x[c] -= take
            x[PAIR[c]] += take
    t = sum(x.values())
    return {k: max(v / t, 1e-7) for k, v in x.items()}


def window(m, n0, T, mode, step=0.004, nbis=7):
    r = m.gmax(path_comp(n0, 0.0, mode), T)
    if r[0] > 0:
        return 0.0, f"not liquid at start ({r[1]})"
    lo, hi, d, last = 0.0, None, step, ""
    while True:
        c = path_comp(n0, d, mode)
        if c is None:
            return lo, "liquid until AlF3 (or chloride) runs out"
        r = m.gmax(c, T)
        if r[0] > 0:
            hi, last = d, str(r[1]); break
        lo = d; d += step
    for _ in range(nbis):
        mid = 0.5 * (lo + hi); c = path_comp(n0, mid, mode); r = m.gmax(c, T)
        if r[0] > 0:
            hi, last = mid, str(r[1])
        else:
            lo = mid
    return lo, last


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baths", required=True, help="CSV: name + salt mole fractions (missing salts = 0)")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--T", type=float, nargs="+", default=[640.0])
    return ap


def _run(a):
    from mqmqa_uq.diagnostics.solid_paths import build
    bo, m = build(a.yaml, SALTS); bo.PDENS = None
    for r in csv.DictReader(open(a.baths)):
        n0 = {s: float(r.get(s) or 0.0) for s in SALTS}; t = sum(n0.values()); n0 = {s: v / t for s, v in n0.items()}
        nn = {s: max(v, 1e-7) for s, v in n0.items()}
        TL = m.liquidus(nn, 573.15, 1173.15) - 273.15
        print(f"\n{r['name']}: " + ", ".join(f"{s} {v:.3f}" for s, v in n0.items() if v > 0) + f"   liquidus {TL:.1f} C", flush=True)
        for Tc in a.T:
            for mode in ("F", "Cl"):
                W, s = window(m, n0, Tc + 273.15, mode)
                print(f"   {Tc:.0f} C, {'AlF3 removed (F2 at anode)   ' if mode == 'F' else 'Al + Cl removed (Cl2 at anode)'}: "
                      f"W {W:.3f} ({100 * W / n0['AlF3']:.0f}% of the AlF3)  ends on {s}", flush=True)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()