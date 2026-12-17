#!/usr/bin/env python3
"""
predict_liquidus.py - model liquidus vs DTA results for multicomponent salt compositions.

Reads a DTA table (one row per composition: salt amounts + event temperatures per heating/cooling cycle),
converts the composition to mole fractions, sets aside anything the database cannot model (e.g. Al2O3)
and renormalizes the rest, computes the model liquidus with the DRIVING-FORCE method (liquid-only
calculations; pycalphad's multiphase solver is unreliable for AlF3-rich melts), and compares.

    python -m mqmqa_uq.validation.predict_liquidus dta/dta_first_pass.csv --units wt
    python -m mqmqa_uq.validation.predict_liquidus dta/dta_first_pass.csv --units mol --keep-trace

DTA interpretation (all adjustable):
  * the first heating cycle is dropped (powders not yet a homogeneous melt)
  * the liquidus of a cycle = its HIGHEST event; the measured liquidus = mean over cycles 2-3, heating
    and cooling, with uncertainty = half their range (at least --min-unc K). Lower events are listed
    separately (possible solidus/eutectic events).
  * cooling values can read low (undercooling): heating-only and cooling-only means are printed too.
Salts below --trace (mol fraction, default 0.02) are left out of the model unless --keep-trace: e.g.
0.8% NaCl adds chloride to the liquid, a much larger model, for a negligible effect.
Writes <table>_predictions.csv and, with --measurements, appends rows in salt_window_bo.py's format.

Model uncertainty (--posterior): draws parameter sets from the fits' traces (liquid terms and any fitted
compound corrections, e.g. Na5Al3F14 or Li3AlF6a+Li3AlF6b+Li3AlF6c), recomputes every liquidus per draw in
parallel, and reports the median and 95% range. The corrections REPLACE the YAML's add: {a, b} for each
draw, which is right when the fit started from add = 0 (as all fits here did, before adoption).
"""
import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

_P = {}


def parse_posterior(specs, db_yaml):
    """'SYSTEM=trace.npy[:GroupA,GroupB]' -> [(system, trace path, [compound groups], n_liquid_terms)]."""
    from mqmqa_uq.core.perturb_invariants import select_terms
    out = []
    for sp in specs:
        system, rest = sp.split("=", 1)
        path, _, groups = rest.partition(":")
        groups = [g for g in groups.split(",") if g]
        n_liq = len(select_terms(db_yaml, system))
        out.append((system, path, groups, n_liq))
    return out


def apply_draw(db_yaml, draw, specs):
    """A copy of the YAML with one posterior draw per system: liquid coefficients replaced, and each
    corrected compound's add: {a, b} REPLACED by the draw (the fits started from add = 0)."""
    import json
    from mqmqa_uq.core.perturb_invariants import select_terms
    d = json.loads(json.dumps(db_yaml))
    for system, _, groups, n_liq in specs:
        vals = draw[system]
        for (i, k, _), v in zip(select_terms(d, system), vals[:n_liq]):
            d["liquid"]["excess"][i]["coeffs"][k] = float(v)
        for g, label in enumerate(groups):
            a, b = float(vals[n_liq + 2 * g]), float(vals[n_liq + 2 * g + 1])
            for name in label.split("+"):
                d["compounds"][name]["solid"]["add"] = {"a": a, "b": b}
    return d


def _draw_task(task):
    k, draw = task
    d = apply_draw(_P["db_yaml"], draw, _P["specs"])
    cache, res, failed, sol = {}, [], 0, []
    for salts, n in _P["jobs"]:
        if salts not in cache:
            bo.SALTS = list(salts)
            dbf, dd = bo.build_database(d, [])
            cache[salts] = bo.Melt(dbf, dd, [], [])
        bo.SALTS = list(salts)
        m = cache[salts]
        TL = m.liquidus(n, _P["lo"], _P["hi"])
        res.append(TL - 273.15 if np.isfinite(TL) else np.nan)
        sol.append(m.gmax(n, TL - 0.5)[1] if np.isfinite(TL) else None)
    failed = sum(m.failed for m in cache.values())
    return k, res, failed, sol

MOLAR_MASS = {"NaF": 41.988, "NaCl": 58.443, "LiF": 25.939, "AlF3": 83.977, "KF": 58.097,
              "MgF2": 62.302, "Al2O3": 101.961, "LiCl": 42.394, "KCl": 74.551, "MgCl2": 95.211}
CYCLES_H = ["Heating-1", "Heating-2", "Heating-3"]
CYCLES_C = ["Cooling-1", "Cooling-2", "Cooling-3"]


def events(cell):
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?", cell or "")]


def measured_liquidus(row, min_unc):
    """Liquidus from cycles 2-3 (highest event per cycle), plus heating/cooling means and lower events."""
    use_h, use_c = CYCLES_H[1:], CYCLES_C[1:]
    hi_h = [max(events(row[c])) for c in use_h if events(row[c])]
    hi_c = [max(events(row[c])) for c in use_c if events(row[c])]
    allv = hi_h + hi_c
    low = sorted({e for c in use_h + use_c for e in events(row[c]) if len(events(row[c])) > 1 and e < max(events(row[c]))})
    if not allv:
        return None
    mean = float(np.mean(allv))
    unc = max(min_unc, (max(allv) - min(allv)) / 2)
    return {"T": mean, "unc": unc, "heat": float(np.mean(hi_h)) if hi_h else np.nan,
            "cool": float(np.mean(hi_c)) if hi_c else np.nan, "lower": low}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--units", choices=["wt", "mol"], required=True, help="composition units in the table")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--exclude", nargs="*", default=["Al2O3"], help="components the database cannot model")
    ap.add_argument("--trace", type=float, default=0.02, help="leave out salts below this mole fraction")
    ap.add_argument("--keep-trace", action="store_true")
    ap.add_argument("--tmin-c", type=float, default=450.0)
    ap.add_argument("--tmax-c", type=float, default=1100.0)
    ap.add_argument("--min-unc", type=float, default=5.0)
    ap.add_argument("--li-flag", type=float, default=0.25,
                    help="flag predictions with cryolite/Li3AlF6 first above this Li/(Li+Na) ratio (missing solids)")
    ap.add_argument("--measurements", help="append measured liquidus rows here (salt_window_bo.py format)")
    ap.add_argument("--posterior", nargs="*", default=[],
                    help="model uncertainty from fit posteriors, one per system: SYSTEM=trace.npy[:CompoundGroup,...] "
                         "e.g. NaF-AlF3=perturb_results/NaF-AlF3/fit_liquid_al3df5/trace.npy:Na5Al3F14")
    ap.add_argument("--n-draws", type=int, default=40)
    ap.add_argument("--burn-in", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def _run(args):
    rows = list(csv.DictReader(l for l in open(args.table) if not l.startswith("#")))
    comp_cols = [c for c in rows[0] if c in MOLAR_MASS]
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    modelable = [c for c in comp_cols if c not in args.exclude and c in db_yaml["compounds"]]

    # compositions -> mole fractions; excluded components set aside; trace salts dropped (unless kept)
    comps = []
    for r in rows:
        amt = {c: float(r[c] or 0) for c in comp_cols}
        mol = {c: amt[c] / MOLAR_MASS[c] for c in comp_cols} if args.units == "wt" else dict(amt)
        tot = sum(mol.values())
        x_all = {c: mol[c] / tot for c in comp_cols}
        removed = sum(x_all[c] for c in comp_cols if c not in modelable)
        x = {c: x_all[c] / (1 - removed) for c in modelable}
        trace = [c for c in modelable if 0 < x[c] < args.trace] if not args.keep_trace else []
        comps.append({"row": r, "x_all": x_all, "x": x, "removed": removed, "trace": trace})
    print(f"units: {args.units} | set aside: {args.exclude}" +
          (f" | trace salts left out (<{args.trace:.0%}): {sorted({t for k in comps for t in k['trace']})}" if not args.keep_trace else ""))

    # one model per distinct set of salts PRESENT: absent salts are not included at all (a trace placeholder
    # amount of a salt, e.g. 1e-6 KF or AlF3, can send the liquid calculation to a wrong solution or fail it)
    bo.T_SCAN_C = (args.tmin_c, args.tmax_c)
    melts = {}

    def model_for(salts):
        if salts not in melts:
            bo.SALTS = list(salts)
            t0 = time.time()
            dbf, d = bo.build_database(db_yaml, [])
            melts[salts] = bo.Melt(dbf, d, [], [])
            print(f"\nmodel for {'-'.join(salts)} ready in {time.time() - t0:.0f} s ({len(melts[salts].solids)} solids)")
        bo.SALTS = list(salts)
        return melts[salts]

    out, jobs = [], []
    for k in comps:
        r = k["row"]
        used = tuple(sorted(s for s in k["x"] if k["x"][s] > 0 and s not in k["trace"]))
        melt = model_for(used)
        tot = sum(k["x"][s] for s in used)
        n = {s: k["x"][s] / tot for s in used}
        jobs.append((used, n))
        t1 = time.time()
        TL = melt.liquidus(n, args.tmin_c + 273.15, args.tmax_c + 273.15)
        solid = melt.gmax(n, TL - 0.5)[1] if np.isfinite(TL) else None
        TLc = TL - 273.15 if np.isfinite(TL) else np.nan
        where = ""
        if not np.isfinite(TL):                # say which side of the searched range the liquidus is on
            g_lo, s_lo, _ = melt.gmax(n, args.tmin_c + 273.15)
            g_hi, s_hi, _ = melt.gmax(n, args.tmax_c + 273.15)
            if np.isfinite(g_lo) and g_lo < 0:
                where = f"BELOW {args.tmin_c:.0f} C (fully liquid over the whole range)"
            elif np.isfinite(g_hi) and g_hi >= 0:
                where = f"ABOVE {args.tmax_c:.0f} C ({s_hi} still stable there)"
            else:
                where = "not found (liquid calculations failed in the range)"
        m = measured_liquidus(r, args.min_unc)
        diff = TLc - m["T"] if m and np.isfinite(TLc) else np.nan
        out.append({"comp": r.get("Comp", ""), **{f"x_{s}": round(n.get(s, 0.0), 4) for s in modelable},
                    "set_aside_mol": round(k["removed"], 4), "model_liquidus_C": round(TLc, 1),
                    "model_solid": solid, "measured_liquidus_C": round(m["T"], 1) if m else "",
                    "measured_unc_K": round(m["unc"], 1) if m else "", "model_minus_measured": round(diff, 1),
                    "heating_mean_C": round(m["heat"], 1) if m else "", "cooling_mean_C": round(m["cool"], 1) if m else "",
                    "lower_events_C": ";".join(f"{e:g}" for e in m["lower"]) if m else "", "model_note": where,
                    "note": r.get("Note", "")})
        o = out[-1]
        print(f"\n{o['comp']}: " + ", ".join(f"{s} {n[s]:.3f}" for s in used) + f"  (set aside {k['removed']:.3f} mol)")
        li, na = n.get("LiF", 0.0), n.get("NaF", 0.0) + n.get("NaCl", 0.0)
        o["Li_over_LiNa"] = round(li / (li + na), 3) if li + na > 0 else ""
        o["flag"] = ""
        if li + na > 0 and li / (li + na) > args.li_flag and solid and solid.startswith(("NA3ALF6", "LI3ALF6")):
            o["flag"] = "Li-rich: missing Li-cryolite solid solution / cryolithionite; liquidus likely UNDERestimated"
            print(f"   FLAG: Li/(Li+Na) = {li / (li + na):.2f} > {args.li_flag} with {solid} first: the database lacks the "
                  "Li-cryolite solid solution and cryolithionite (Holm 1970), so this liquidus is likely too LOW "
                  "(by up to ~40-70 K on Holm's Na3AlF6-Li3AlF6 join)")
        print(f"   model liquidus {TLc:7.1f} C  (first solid: {solid}; {time.time() - t1:.0f} s)" if not where
              else f"   model liquidus {where}  ({time.time() - t1:.0f} s)")
        if m:
            print(f"   DTA liquidus   {m['T']:7.1f} +- {m['unc']:.1f} C  (heating {m['heat']:.1f}, cooling {m['cool']:.1f})"
                  + (f"; lower events {o['lower_events_C']}" if m["lower"] else ""))
            print(f"   model - DTA    {diff:+7.1f} K")
    failed = sum(m.failed for m in melts.values())
    if failed:
        print(f"\n{failed} liquid calculations failed (counted, never read as solid)")

    if args.posterior:
        import multiprocessing as mp
        from multiprocessing import Pool
        specs = parse_posterior(args.posterior, db_yaml)
        rng = np.random.default_rng(args.seed)
        draws = [dict() for _ in range(args.n_draws)]
        for system, tpath, groups, n_liq in specs:
            tr = np.load(tpath)
            if tr.shape[2] != n_liq + 2 * len(groups):
                raise SystemExit(f"{tpath}: {tr.shape[2]} parameters, but {system} has {n_liq} liquid terms + "
                                 f"{len(groups)} compound correction(s) = {n_liq + 2 * len(groups)}")
            post = tr[:, int(args.burn_in * tr.shape[1]):, :].reshape(-1, tr.shape[2])
            for k2, j in enumerate(rng.choice(len(post), args.n_draws, replace=len(post) < args.n_draws)):
                draws[k2][system] = post[j]
            print(f"posterior {system}: {post.shape[0]} samples after burn-in, {args.n_draws} drawn"
                  + (f"; corrections for {groups}" if groups else ""))
        _P.update(db_yaml=db_yaml, specs=specs, jobs=jobs, lo=args.tmin_c + 273.15, hi=args.tmax_c + 273.15)
        t0 = time.time()
        mp.set_start_method("fork", force=True)
        with Pool(args.workers) as pool:
            res = sorted(pool.imap_unordered(_draw_task, list(enumerate(draws))))
        TLs = np.array([r[1] for r in res], dtype=float)          # (draws, compositions)
        sols = [r[3] for r in res]
        failed = sum(r[2] for r in res)
        print(f"\nmodel uncertainty from {args.n_draws} posterior draws ({time.time() - t0:.0f} s, "
              f"{failed} failed liquid calculations):")
        print(f"   {'':8s} {'nominal':>8s} {'median':>8s}   {'95% range':>17s}   {'DTA':>13s}   {'median - DTA':>12s}")
        for ci, (o, col) in enumerate(zip(out, TLs.T)):
            ok = col[np.isfinite(col)]
            lo95, med, hi95 = (np.percentile(ok, [2.5, 50, 97.5]) if len(ok) else (np.nan,) * 3)
            o.update({"model_median_C": round(med, 1), "model_2.5_C": round(lo95, 1), "model_97.5_C": round(hi95, 1),
                      "draws_without_liquidus": int(len(col) - len(ok))})
            dta = o["measured_liquidus_C"]
            dd = f"{med - dta:+8.1f} K" if dta != "" and np.isfinite(med) else ""
            print(f"   {o['comp']:8s} {o['model_liquidus_C']:8.1f} {med:8.1f}   [{lo95:7.1f}, {hi95:7.1f}]   "
                  + (f"{dta:6.1f} +-{o['measured_unc_K']:4.1f}" if dta != "" else " " * 13) + f"   {dd}")
            # which solid sets the liquidus across the draws, with that solid's temperature range
            by = {}
            for r_s, t in zip((s_[ci] for s_ in sols), col):
                if np.isfinite(t):
                    by.setdefault(r_s, []).append(t)
            print("            first solid over the draws: " + "; ".join(
                f"{ph} {len(v)}x ({min(v):.0f}-{max(v):.0f} C)" for ph, v in sorted(by.items(), key=lambda kv: -len(kv[1]))))
            o["first_solids_over_draws"] = "; ".join(f"{ph}:{len(v)}" for ph, v in by.items())

    path = Path(args.table).with_name(Path(args.table).stem + f"_predictions_{args.units}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {path}")
    if args.measurements:
        p = Path(args.measurements)
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["KF", "NaF", "AlF3", "LiF", "NaCl", "MgF2", "T_liq_C", "T_unc_K", "source"])
            for k, o in zip(comps, out):
                if o["measured_liquidus_C"] == "":
                    continue
                x = k["x"]
                w.writerow([f"{x.get(s, 0.0):.5f}" for s in ["KF", "NaF", "AlF3", "LiF", "NaCl", "MgF2"]] +
                           [o["measured_liquidus_C"], o["measured_unc_K"], f"DTA {o['comp']} ({args.units}, Al2O3-free basis)"])
        print(f"appended measured liquidus rows to {p}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()