"""Tabulate one bath along its AlF3 line, once, for score_baths.py.

A bath is fixed alkali ratios plus AlF3 (x = salt-basis AlF3 mole fraction). Three steps, all writing into --out (.npz,
loaded and extended if it exists):

  1. --props: density, molar volume, conductivity on a grid of x at T (conductivity_predict, metastable=True so the
     window edges are covered), with each point's status, notes and density flags.
  2. --path-csv FILE: write the depletion path (x_b from --x-b0 down by --deplete, step --dx-path) as a bath CSV for
     nominal_windows.py --grade (columns name, KF, NaF, LiF, AlF3 as mole fractions). Check its expected columns.
  3. --windows FILE: merge the nominal_windows.py --grade output (needs columns x_b, x_lo, x_hi, dPhi_c, dPhi_a;
     solid_lo, solid_hi kept if present). Rows are matched to the path by x_b.

Usage:
  python -m mqmqa_uq.diagnostics.tabulate_bath --name bath_A --alkali KF=30,LiF=10,NaF=5 --T-C 640 \
      --props --x-b0 0.44 --deplete 0.04 --path-csv logs/path_bathA_640.csv --out logs/tab_bathA_640.npz
  (run nominal_windows.py --grade --baths logs/path_bathA_640.csv ... at 640 C, saving its CSV)
  python -m mqmqa_uq.diagnostics.tabulate_bath --name bath_A --windows <grade csv> --out logs/tab_bathA_640.npz
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from mqmqa_uq._cli import api

SALTS = ("KF", "NaF", "LiF", "NaCl")


def comp(alk, x):
    s = sum(alk.values())
    return {"AlF3": x, **{k: (1 - x) * v / s for k, v in alk.items()}}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--alkali", help="alkali (and NaCl) ratios, e.g. KF=30,LiF=10,NaF=5 (any units)")
    ap.add_argument("--T-C", type=float)
    ap.add_argument("--props", action="store_true", help="compute the property grid")
    ap.add_argument("--x-range", default="0.30,0.54")
    ap.add_argument("--dx", type=float, default=0.0025)
    ap.add_argument("--x-b0", type=float, help="starting bath AlF3 fraction")
    ap.add_argument("--deplete", type=float, default=0.04, help="depletion range in x below x_b0")
    ap.add_argument("--dx-path", type=float, default=0.005)
    ap.add_argument("--path-csv", help="write the depletion path for nominal_windows.py --grade")
    ap.add_argument("--windows", help="nominal_windows.py --grade output CSV to merge")
    ap.add_argument("--yaml", help="database YAML (needed with --props)")
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    D = dict(np.load(a.out, allow_pickle=True)) if os.path.exists(a.out) else {}
    if a.alkali:
        alk = {k: float(v) for k, v in (s.split("=") for s in a.alkali.split(","))}
        D["alkali"] = np.array(json.dumps(alk))
    alk = json.loads(str(D["alkali"])) if "alkali" in D else None
    if a.T_C is not None:
        D["T_K"] = np.array(a.T_C + 273.15)
    D["name"] = np.array(a.name)
    if alk is None or "T_K" not in D:
        raise SystemExit("--alkali and --T-C are needed the first time")
    T = float(D["T_K"])

    if a.props:
        from mqmqa_uq.properties import conductivity as C
        try:
            from mqmqa_uq.properties import density_eq as DE
            DE.set_database(a.yaml)
        except Exception:  # noqa: BLE001
            DE = None
        lo, hi = map(float, a.x_range.split(","))
        xs = np.round(np.arange(lo, hi + 1e-9, a.dx), 6)
        cols = {k: [] for k in ("rho", "V", "kappa", "kappa_Tc", "status", "notes", "dens_flags", "carriers")}
        t0 = time.time()
        for i, x in enumerate(xs):
            n = comp(alk, x)
            try:
                r = C.conductivity_predict(None, n, T, metastable=True)
                cols["rho"].append(r.get("rho", np.nan))
                cols["V"].append(r.get("V", np.nan))
                cols["kappa"].append(r.get("kappa", np.nan))
                cols["kappa_Tc"].append(r.get("kappa_Tclamped", np.nan))
                cols["status"].append(str(r.get("status", "")))
                cols["notes"].append(str(r.get("notes", "")))
                cols["carriers"].append(json.dumps(r.get("carriers", {}), default=str))
            except Exception as e:  # noqa: BLE001
                for k in ("rho", "V", "kappa", "kappa_Tc"):
                    cols[k].append(np.nan)
                cols["status"].append("error")
                cols["notes"].append(repr(e)[:200])
                cols["carriers"].append("{}")
            flags = ""
            if DE is not None:
                try:
                    d = DE.density_predict(None, n, T)
                    flags = ",".join(k for k in ("extrapolated", "low_confidence") if d.get(k)) + \
                        (f";missing={d.get('missing')}" if d.get("missing") else "")
                except Exception as e:  # noqa: BLE001
                    flags = "density_eq error: " + repr(e)[:80]
            cols["dens_flags"].append(flags)
            print(f"  x {x:.4f}: rho {cols['rho'][-1]:.4f} V {cols['V'][-1]:.4g} kappa {cols['kappa'][-1]:.4g} "
                  f"[{cols['status'][-1]}] {flags}  ({i+1}/{len(xs)}, {time.time()-t0:.0f} s)", flush=True)
        D["x"] = xs
        for k in ("rho", "V", "kappa", "kappa_Tc"):
            D[k] = np.array(cols[k], dtype=float)
        for k in ("status", "notes", "dens_flags", "carriers"):
            D[k] = np.array(cols[k], dtype=object)

    if a.path_csv:
        if a.x_b0 is None:
            raise SystemExit("--path-csv needs --x-b0")
        xb = np.round(np.arange(a.x_b0, a.x_b0 - a.deplete - 1e-9, -a.dx_path), 6)
        D["x_b0"] = np.array(a.x_b0)
        import csv
        with open(a.path_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "KF", "NaF", "LiF", "NaCl", "AlF3"])
            for x in xb:
                c = comp(alk, x)
                w.writerow([f"{a.name}_x{x:.4f}"] + [f"{c.get(s, 0.0):.6f}" for s in SALTS] + [f"{x:.6f}"])
        print(f"wrote {a.path_csv}: {len(xb)} compositions from x_b {xb[0]:.4f} to {xb[-1]:.4f} "
              f"(check nominal_windows.py's expected columns and units)")

    if a.windows:
        import pandas as pd
        W = pd.read_csv(a.windows)
        if "x_b" not in W and "AlF3" in W:
            W["x_b"] = W["AlF3"]
        need = ["x_b", "x_lo", "x_hi", "dPhi_c", "dPhi_a"]
        miss = [c for c in need if c not in W]
        if miss:
            raise SystemExit(f"{a.windows} lacks columns {miss}; has {list(W.columns)}")
        W = W.sort_values("x_b", ascending=False)
        for c in need:
            D["w_" + c] = W[c].to_numpy(float)
        for c in ("solid_lo", "solid_hi", "note"):
            if c in W:
                D["w_" + c] = W[c].astype(str).to_numpy(object)
        print(f"merged {len(W)} window rows: x_b {W.x_b.max():.4f} to {W.x_b.min():.4f}")

    np.savez(a.out, **D)
    print(f"wrote {a.out}: keys {sorted(D)}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
