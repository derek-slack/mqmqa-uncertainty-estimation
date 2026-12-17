#!/usr/bin/env python3
"""
calibrate_structural.py - data-based structural (model-form) uncertainty for the windows, per primary phase.

For every measured liquidus point in the given files: the model's TRUE liquidus and first solid (current database).
The misfits r = T_data - T_model are grouped by the model's first solid. For each solid:
    dT_mean = mean misfit (bias: > 0 means the model makes that solid too UNstable, i.e. windows too optimistic)
    dT_sd   = scatter of the misfits beyond the data's own uncertainty: sqrt(max(sd^2 - mean(unc^2), 0))
    slope   = d(driving force)/dT of that solid at the liquidus (J/mol-atoms per K), measured on the model
These go into the BO config as `structural_uq`; bo_pool then shifts each solid's stability by slope*dT, dT ~ N(mean, sd),
per draw (paired across compositions), and the fixed structural margin can be switched off (margin_mode: none).

    python -m mqmqa_uq.fitting.calibrate_structural --data FILE [FILE ...] --workers 16 \\
        --solids K2NAALF6 KAL4F13 K2LIALF6 LI3ALF6 CRYOLITE_BETA_SS NA5AL3F14 K3ALF6 ALF3
Points with |r| > --max-abs (default 120 K: failed searches, immiscible regions) are reported and left out.

Local calibration (recommended when the misfits are composition-dependent, e.g. elpasolite):
    --targets baths.csv          compositions you are evaluating (same salt columns as the data; T_C not needed;
                                 optional 'name' column), and/or
    --target "LiF=0.12 NaF=0.38 KF=0.25 AlF3=0.25"   (repeatable)
    --near 0.08                  keep only data points whose largest per-salt difference (in mole fraction, after
                                 normalising) from at least one target is <= 0.08
    --require LiF                keep only data points that contain these salts (e.g. drop Li-free points)
Filtering happens before the model runs, so it also saves time.

writes structural_uq.yaml (paste into the BO config) and structural_residuals.csv
"""
import argparse
import csv
import multiprocessing as mp

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

KNOWN = ["LiF", "NaF", "KF", "MgF2", "AlF3", "LiCl", "NaCl", "KCl", "MgCl2", "AlCl3"]
_G = {}


def melt_for(salts):
    key = tuple(sorted(salts))
    if key not in _G["melts"]:
        bo.SALTS = list(key)
        bo.PDENS = None if any("Cl" in s for s in key) else 10
        dbf, d = bo.build_database(_G["db"], [])
        _G["melts"][key] = bo.Melt(dbf, d, [], [])
    bo.SALTS = list(key)
    return _G["melts"][key]


def task(i):
    n, Tc = _G["pts"][i]
    try:
        m = melt_for(list(n))
        TL = m.liquidus(n, Tc + 273.15 - 160.0, Tc + 273.15 + 160.0)
        if not np.isfinite(TL):
            return i, np.nan, "", np.nan
        sol = m.gmax(n, TL - 0.5)[1] or ""
        g = m.gmax(n, TL - 5.0)[0]                       # driving force 5 K below the liquidus -> slope
        return i, TL - 273.15, sol.replace("_S(S)", ""), g / 5.0
    except Exception:
        return i, np.nan, "", np.nan


def normalise(n):
    t = sum(n.values())
    return {s: v / t for s, v in n.items()}


def comp_from_row(r):
    return {s: float(r[s]) for s in KNOWN if s in r and (r[s] or "").strip() and float(r[s]) > 0}


def parse_target(spec):
    n = {}
    for tok in spec.replace(",", " ").split():
        s, v = tok.split("=")
        if s not in KNOWN:
            raise SystemExit(f"--target: unknown salt '{s}' (known: {' '.join(KNOWN)})")
        if float(v) > 0:
            n[s] = float(v)
    if not n:
        raise SystemExit(f"--target: empty composition '{spec}'")
    return normalise(n)


def read_targets(files, inline):
    out = []
    for f in files or []:
        for k, r in enumerate(csv.DictReader(l for l in open(f) if not l.startswith("#")), 1):
            n = comp_from_row(r)
            if n:
                out.append((normalise(n), (r.get("name") or r.get("label") or f"{f.split('/')[-1]}#{k}").strip()))
    for k, spec in enumerate(inline or [], 1):
        out.append((parse_target(spec), f"target{k}"))
    return out


def dist(a, b):
    """largest per-salt difference in mole fraction (missing salt = 0)"""
    return max(abs(a.get(s, 0.0) - b.get(s, 0.0)) for s in KNOWN)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--solids", nargs="*", default=None, help="solid name prefixes to calibrate (default: all found)")
    ap.add_argument("--max-abs", type=float, default=120.0)
    ap.add_argument("--min-n", type=int, default=4, help="fewer points than this: solid reported but not calibrated")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--targets", nargs="*", default=None, help="CSV file(s) of target bath compositions")
    ap.add_argument("--target", action="append", default=None, help='inline target, e.g. "LiF=0.1 NaF=0.4 KF=0.25 AlF3=0.25"')
    ap.add_argument("--near", type=float, default=None,
                    help="keep data points within this max per-salt mole-fraction difference of any target")
    ap.add_argument("--require", nargs="*", default=None, help="keep only data points containing all of these salts")
    return ap


def _run(args):
    targets = read_targets(args.targets, args.target)
    if args.near is not None and not targets:
        ap.error("--near needs --targets and/or --target")
    if targets and args.near is None:
        ap.error("targets given but no --near distance")
    for s in args.require or []:
        if s not in KNOWN:
            ap.error(f"--require: unknown salt '{s}'")

    db = yaml.safe_load(open(args.yaml))
    pts, meta = [], []
    n_read, n_req, n_far = {}, {}, {}
    for f in args.data:
        fn = f.split("/")[-1]
        for r in csv.DictReader(l for l in open(f) if not l.startswith("#")):
            n = comp_from_row(r)
            if not n or not (r.get("T_C") or "").strip():
                continue
            n_read[fn] = n_read.get(fn, 0) + 1
            if args.require and not all(s in n for s in args.require):
                n_req[fn] = n_req.get(fn, 0) + 1
                continue
            n = normalise(n)
            d_near, t_near = np.nan, ""
            if targets:
                d_near, t_near = min((dist(n, t), lab) for t, lab in targets)
                if d_near > args.near:
                    n_far[fn] = n_far.get(fn, 0) + 1
                    continue
            pts.append((n, float(r["T_C"])))
            meta.append((fn, float(r.get("T_unc_K") or 10.0), r.get("source", ""), d_near, t_near))

    if targets or args.require:
        print("filter:" + (f" require {' '.join(args.require)}" if args.require else "")
              + (f" within {args.near:g} (max per-salt mole fraction) of {len(targets)} target(s)" if targets else ""))
        for fn in n_read:
            print(f"   {fn:30s} read {n_read[fn]:4d}   no required salt {n_req.get(fn, 0):4d}   too far {n_far.get(fn, 0):4d}"
                  f"   kept {n_read[fn] - n_req.get(fn, 0) - n_far.get(fn, 0):4d}")
    if not pts:
        raise SystemExit("no data points left after filtering")

    _G.update(db=db, melts={}, pts=pts)
    print(f"{len(pts)} points from {len(args.data)} files", flush=True)
    mp.set_start_method("fork", force=True)
    out = [None] * len(pts)
    with mp.Pool(args.workers) as p:
        for done, (i, TL, sol, slope) in enumerate(p.imap_unordered(task, range(len(pts)), chunksize=2), 1):
            out[i] = (TL, sol, slope)
            if done % 25 == 0 or done == len(pts):
                print(f"   {done}/{len(pts)}", flush=True)

    rows, by = [], {}
    n_failed = n_big = 0
    for (n, Tc), (f, unc, src, d_near, t_near), (TL, sol, slope) in zip(pts, meta, out):
        r = Tc - TL if np.isfinite(TL) else np.nan
        if not np.isfinite(r):
            n_failed += 1
        elif abs(r) > args.max_abs:
            n_big += 1
        rows.append([f, src, " ".join(f"{s}={v:.3f}" for s, v in n.items()), Tc, f"{TL:.1f}", sol, f"{r:+.1f}",
                     f"{slope:.2f}", unc, t_near, "" if not np.isfinite(d_near) else f"{d_near:.3f}"])
        if np.isfinite(r) and abs(r) <= args.max_abs and sol:
            by.setdefault(sol.upper(), []).append((r, unc, slope))
    with open("structural_residuals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "source", "composition (mole fractions)", "T_data_C", "T_model_C", "first_solid", "data_minus_model_K",
                    "slope_J_per_molatom_K", "T_unc_K", "nearest_target", "dist_to_target"])
        w.writerows(rows)
    print(f"\n{n_failed + n_big} points left out ({n_failed} failed, {n_big} with |misfit| > {args.max_abs:.0f} K)\n")

    print(f"  {'solid':22s} {'n':>4s} {'mean (data-model)':>18s} {'sd':>6s} {'sd beyond data':>15s} {'slope':>7s}")
    spec = []
    want = [s.upper() for s in args.solids] if args.solids else None
    for sol, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        r = np.array([x[0] for x in v]); u = np.array([x[1] for x in v]); sl = np.array([x[2] for x in v])
        sd = float(np.std(r, ddof=1)) if len(r) > 1 else float("nan")
        sd_x = float(np.sqrt(max(sd ** 2 - np.mean(u ** 2), 0.0))) if np.isfinite(sd) else float("nan")
        slope = float(np.nanmedian(sl[sl > 0])) if np.any(sl > 0) else float("nan")
        use = (want is None or any(sol.startswith(w) for w in want)) and len(r) >= args.min_n and np.isfinite(slope)
        print(f"  {sol:22s} {len(r):4d} {np.mean(r):+18.1f} {sd:6.1f} {sd_x:15.1f} {slope:7.2f}" + ("" if use else "   (not used)"))
        if use:
            spec.append({"solid": sol, "dT_mean": round(float(np.mean(r)), 1), "dT_sd": round(max(sd_x, 3.0), 1),
                         "slope": round(slope, 2), "n_points": int(len(r))})

    with open("structural_uq.yaml", "w") as fh:
        fh.write("# from calibrate_structural.py: per-solid liquidus misfits (data - model) of the current database\n"
                 "# paste into the BO config, and set margin_mode: none (this replaces the fixed structural margin)\n")
        if args.require:
            fh.write(f"# data restricted to points containing: {' '.join(args.require)}\n")
        if targets:
            fh.write(f"# data restricted to within {args.near:g} (max per-salt mole fraction) of these targets:\n")
            for t, lab in targets:
                fh.write(f"#   {lab}: " + " ".join(f"{s}={v:.3f}" for s, v in t.items()) + "\n")
        yaml.safe_dump({"structural_uq": spec}, fh, sort_keys=False, default_flow_style=None)
    print("\nwrote structural_uq.yaml and structural_residuals.csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()