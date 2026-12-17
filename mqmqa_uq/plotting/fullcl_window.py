#!/usr/bin/env python3
"""
fullcl_window.py - AlCl3-depletion window of fluoride-free chloride baths (LiCl-NaCl-KCl-AlCl3), nominal database.

For each base alkali-chloride ratio on a ternary grid (step --step) and each starting AlCl3 fraction (--alcl3), remove
AlCl3 (other salts fixed, renormalised) until any solid has a positive driving force at --T, or until AlCl3 reaches
--floor. W = mol AlCl3 removed per mol starting bath. Also reports the liquidus of the base salt (AlCl3 at the floor),
which decides whether the bath can be depleted completely.

    python -u -m mqmqa_uq.plotting.fullcl_window --T 640 --alcl3 0.05 0.10 --step 0.1 --workers 4 --out logs/fullcl_window.csv
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

SALTS = ["LiCl", "NaCl", "KCl", "AlCl3"]
_M = {}


def comp(base, a0, d, floor):
    x = {s: (1 - a0) * base[s] for s in ("LiCl", "NaCl", "KCl")}; x["AlCl3"] = a0 - d
    t = sum(x.values())
    return {k: max(v / t, floor if k == "AlCl3" else 1e-7) for k, v in x.items()}


def window(m, base, a0, T, floor, step=0.005, nbis=6):
    g, s = m.gmax(comp(base, a0, 0.0, floor), T)[:2]
    if g > 0:
        return 0.0, f"not liquid at start ({s})"
    lo, d = 0.0, step
    while d <= a0 - floor + 1e-12:
        g, s = m.gmax(comp(base, a0, d, floor), T)[:2]
        if g > 0:
            hi, last = d, str(s)
            for _ in range(nbis):
                mid = 0.5 * (lo + hi); g, s = m.gmax(comp(base, a0, mid, floor), T)[:2]
                if g > 0:
                    hi, last = mid, str(s)
                else:
                    lo = mid
            return lo, last
        lo = d; d += step
    return a0 - floor, "liquid until AlCl3 is used up"


def run(task):
    yml, chunk, a0s, T, floor = task
    if "m" not in _M:
        from mqmqa_uq.diagnostics.solid_paths import build
        bo, m = build(yml, SALTS); bo.PDENS = None; _M["m"] = m
    m = _M["m"]; out = []
    for base in chunk:
        try:
            TLb = m.liquidus(comp(base, 0.0, 0.0, floor), 473.15, 1273.15) - 273.15
        except Exception:
            TLb = float("nan")
        for a0 in a0s:
            try:
                TL0 = m.liquidus(comp(base, a0, 0.0, floor), 373.15, 1273.15) - 273.15
                W, s = window(m, base, a0, T + 273.15, floor)
            except Exception as e:
                TL0, W, s = float("nan"), float("nan"), f"failed: {e}"
            out.append((base, a0, TLb, TL0, W, s))
            print(f"LiCl {base['LiCl']:.2f} NaCl {base['NaCl']:.2f} KCl {base['KCl']:.2f} | AlCl3 start {a0:.2f}: "
                  f"TL start {TL0:6.1f} C, base TL {TLb:6.1f} C, W {W:.3f} ({s})", flush=True)
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--T", type=float, default=640.0)
    ap.add_argument("--alcl3", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--floor", type=float, default=0.002)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(workdir() / "logs/fullcl_window.csv"))
    return ap


def _run(a):
    n = int(round(1 / a.step))
    bases = [{"LiCl": i / n, "NaCl": j / n, "KCl": (n - i - j) / n} for i in range(n + 1) for j in range(n + 1 - i)]
    k = max(1, min(a.workers, len(bases)))
    print(f"{len(bases)} base ratios x {len(a.alcl3)} AlCl3 starts on {k} workers, T {a.T:.0f} C, {a.yaml}", flush=True)
    t0 = time.time()
    with Pool(k) as p:
        res = [r for part in p.map(run, [(a.yaml, bases[i::k], a.alcl3, a.T, a.floor) for i in range(k)]) for r in part]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["LiCl_base", "NaCl_base", "KCl_base", "AlCl3_start", "base_liquidus_C", "start_liquidus_C", "W", "ends_on"])
        for b, a0, TLb, TL0, W, s in res:
            w.writerow([round(b["LiCl"], 3), round(b["NaCl"], 3), round(b["KCl"], 3), a0, round(TLb, 1), round(TL0, 1), round(W, 4), s])
    print(f"\n[{time.time() - t0:.0f} s] wrote {a.out}\nbest per AlCl3 start (ties: lowest base liquidus):")
    for a0 in a.alcl3:
        rr = sorted([r for r in res if r[1] == a0 and r[4] == r[4]], key=lambda r: (-r[4], r[2]))[:5]
        for b, _, TLb, TL0, W, s in rr:
            print(f"   AlCl3 {a0:.2f}: LiCl {b['LiCl']:.2f} NaCl {b['NaCl']:.2f} KCl {b['KCl']:.2f}  W {W:.3f}  "
                  f"base TL {TLb:.0f} C, start TL {TL0:.0f} C  ({s})")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
