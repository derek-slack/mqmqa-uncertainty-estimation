#!/usr/bin/env python3
"""
holm_driver.py - score the processed Holm & Holm (1970) Na3AlF6-Li3AlF6 boundary points (T3) with solid_lp_scorer.

Run from the project directory (full_system), with pycalphad and the project modules on the path:

    python -m mqmqa_uq.core.holm_driver --csv data/holm1970_join_phase_boundaries.csv
    python -m mqmqa_uq.core.holm_driver --csv ... --dy 0.005 --cef-step 0.005 --check-liquidus      # finer grids
    python -m mqmqa_uq.core.holm_driver --csv ... --yaml test_licl.yaml --cl-phase CRYOLITHIONITE_SS

Pieces:
  * bulk_atoms(row): join composition (NaF, LiF, AlF3 mole fractions in the CSV) -> atom fractions over Melt.els.
  * solid_system(melt): the Melt's solid table (compounds plus CEF phases from cef_solids.install) as an LP
    SolidSystem; each phase's G(T) is interpolated from the Melt's 5 K grid, as Melt._solid_samples does.
    --cef-step densifies the CEF composition grid (cef_solids.LEVELS) for scoring only: boundary positions are
    resolved to about one grid step, and the default LEVELS spacing is 0.05 in the middle of the range.
  * liquid_table(melt): EQUILIBRIUM-RELAXED liquid (liquid-only equilibrium) on a (join fraction y) x (AlF3 offset)
    grid over a temperature array; failed (T, composition) pairs are dropped per temperature, not per composition.
    --dy / --offsets / --dT set the grid (the LP liquidus is biased low by roughly the curvature over one dy step).
  * scoring:
      solidus rows : temperature where liquid stops being needed, bracketed [--solidus-lo, T_data + --bracket-hi]
      solvus rows  : COMPOSITION of the named phase at the gap edge at the row's T, scored in x_Li3AlF6 against x_unc
                     (mol%). --gap-mode scan (default): edge from a bulk scan along the join; bulk: one bulk at --gap-x.
                     A row whose edge does not face the other gap phase is flagged WRONG PARTNER
      invariant    : skipped (not implemented yet)

Output: holm_residuals.csv (model - data: K for solidus, mol fraction for solvus) next to the input, or --out.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import solid_lp_scorer as lp
from mqmqa_uq._cli import api

SALTS = ["AlF3", "LiF", "NaF"]           # the Na3AlF6-Li3AlF6 join lives in this ternary (NOT the BO's six salts)
_L = {}


# ------------------------------------------------------------------------------------------------ composition
def bulk_atoms(row, db, els):
    """Atom fractions of a join point over the component list els (upper-case element symbols, e.g. Melt.els)."""
    moles = {"NaF": float(row["NaF"]), "LiF": float(row["LiF"]), "AlF3": float(row["AlF3"])}
    at = np.zeros(len(els))
    for comp, n in moles.items():
        for e, k in db["compounds"][comp]["stoich"].items():
            at[els.index(e.upper())] += n * float(k)
    return at / at.sum()


def join_row(x):
    """Join composition (salt mole fractions) at x_Li3AlF6 = x: Na3AlF6 + Li3AlF6 = 3 NaF/LiF + 1 AlF3."""
    return {"NaF": 0.75 * (1 - x), "LiF": 0.75 * x, "AlF3": 0.25}


def x_li(X, els):
    """x_Li3AlF6 of a phase point on the join = Li / (Li + Na) in atoms."""
    iL, iN = els.index("LI"), els.index("NA")
    return X[iL] / (X[iL] + X[iN]) if X[iL] + X[iN] > 0 else np.nan


def join_check(row):
    s = float(row["NaF"]) + float(row["LiF"]) + float(row["AlF3"])
    x = float(row["x_Li3AlF6"])
    ratio_ok = abs(float(row["LiF"]) / float(row["NaF"]) / (x / (1 - x)) - 1) < 2e-3 if x < 1 else True
    return abs(s - 1.0) < 1e-4 and ratio_ok


# ------------------------------------------------------------------------------------------------ solid side
def _interp(melt, gm_table, T):
    f = (T - melt.Tg[0]) / (melt.Tg[1] - melt.Tg[0])
    i = int(np.clip(np.floor(f), 0, len(melt.Tg) - 2))
    w = f - i
    return gm_table[i] * (1 - w) + gm_table[i + 1] * w


def solid_system(melt):
    """LP SolidSystem of every solid in the Melt. Components are mapped onto melt.els; VA is dropped."""
    els = melt.els
    phases = {}
    for name, gm, X, names in melt.tab:
        cols = [(j, els.index(n.upper())) for j, n in enumerate(names) if n.upper() != "VA"]
        Xfull = np.zeros((X.shape[0], len(els)))
        for j, k in cols:
            Xfull[:, k] = X[:, j]
        phases[name] = (lambda T, gm=gm, Xf=Xfull: (_interp(melt, gm, T), Xf))
    return lp.SolidSystem(phases, liquid=None, components=els)


# ------------------------------------------------------------------------------------------------ liquid side
def _liq_task(j):
    """liquid-only equilibrium at composition j over the whole T grid (one call)"""
    from pycalphad import equilibrium, variables as v
    m, n, Ts = _L["melt"], _L["comps"][j], _L["Ts"]
    c = m.conditions(n)
    c.update({v.T: Ts, v.P: 101325, v.N: 1})
    try:
        eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf, parameters=m.params,
                         calc_opts={"pdens": _L["pdens"]})
        G = np.asarray(eq.GM.values, float).reshape(len(Ts))
    except Exception:
        G = np.full(len(Ts), np.nan)
    return j, G


def liquid_table(melt, T_lo_K, T_hi_K, dT, dy, offsets, pdens, workers, cache=None, liquid_key=""):
    """Relaxed liquid on (T grid) x (join fraction y, AlF3 offset d): AlF3 = 0.25 + d, NaF = (0.75 - d)(1 - y),
    LiF = (0.75 - d) y. Returns liquid(T) -> (G per mole of atoms, X over melt.els), failed points dropped per T.
    cache: .npz path; reused when grid AND liquid_key (a fingerprint of the YAML's liquid description) match.
    CEF / solid parameters do not enter the liquid, so a solid-only fit can reuse one table throughout."""
    import multiprocessing as mp
    Ts = np.arange(T_lo_K, T_hi_K + dT / 2, dT)
    meta = json.dumps({"T": [round(float(Ts[0]), 3), round(float(Ts[-1]), 3), dT], "dy": dy,
                       "offsets": [float(o) for o in offsets], "pdens": pdens, "liquid": liquid_key}, sort_keys=True)
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["meta"]) == meta:
            G, X = z["G"], z["X"]
            print(f"liquid table loaded from {cache} ({G.shape[1]} compositions x {G.shape[0]} temperatures)")
            return _liquid_fn(G, X, Ts, dT)
        print(f"liquid cache {cache} does not match this grid / liquid description: recomputing")
    comps, Xs = [], []
    for d in offsets:
        for y in np.arange(0.0, 1.0 + dy / 2, dy):
            n = {"AlF3": 0.25 + d, "NaF": max((0.75 - d) * (1 - y), 0.0), "LiF": max((0.75 - d) * y, 0.0)}
            comps.append(n)
            at = np.zeros(len(melt.els))
            for s_, k in n.items():
                for e, nu in melt.st[s_].items():
                    at[melt.els.index(e)] += k * nu
            Xs.append(at / at.sum())
    _L.update(melt=melt, comps=comps, Ts=Ts, pdens=pdens)
    G = np.full((len(Ts), len(comps)), np.nan)
    mp.set_start_method("fork", force=True)
    with mp.Pool(workers) as p:
        for done, (j, g) in enumerate(p.imap_unordered(_liq_task, range(len(comps))), 1):
            G[:, j] = g
            if done % 50 == 0 or done == len(comps):
                print(f"   liquid table {done}/{len(comps)}", flush=True)
    X = np.array(Xs)
    bad = ~np.isfinite(G)
    print(f"liquid table: {len(comps)} compositions (dy {dy}, offsets {list(offsets)}) x {len(Ts)} temperatures "
          f"({Ts[0] - 273.15:.0f}-{Ts[-1] - 273.15:.0f} C, dT {dT}); failed (T, composition) pairs {bad.sum()} "
          f"({100 * bad.mean():.1f}%)")
    if bad.any():
        bt, bc = bad.mean(1), bad.mean(0)
        print("   worst temperatures: " + ", ".join(f"{Ts[i] - 273.15:.0f} C ({100 * bt[i]:.0f}%)"
                                                     for i in np.argsort(-bt)[:5]))
        print("   worst compositions: " + "; ".join(
            f"AlF3 {comps[j]['AlF3']:.2f} LiF {comps[j]['LiF']:.3f} ({100 * bc[j]:.0f}%)" for j in np.argsort(-bc)[:5]))
    if cache:
        np.savez(cache, G=G, X=X, meta=meta)
        print(f"liquid table saved to {cache}")
    return _liquid_fn(G, X, Ts, dT)


def _liquid_fn(G, X, Ts, dT):
    def liquid(T):
        f = np.clip((T - Ts[0]) / dT, 0, len(Ts) - 1.000001)
        i = int(np.floor(f)); w = f - i
        g = G[i] * (1 - w) + G[i + 1] * w
        ok = np.isfinite(g)                          # per temperature: drop only the failed points
        return g[ok], X[ok]
    return liquid


def liquid_fingerprint(db):
    """Fingerprint of everything that defines the liquid (excess terms, coordination, compounds' liquid data)."""
    import hashlib
    keep = {"liquid": db.get("liquid"), "compounds": {k: v.get("liquid") for k, v in db["compounds"].items()}}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ scoring
def load_rows(path):
    rows = list(csv.DictReader(open(path)))
    bad = [r["x_Li3AlF6"] for r in rows if not join_check(r)]
    if bad:
        raise SystemExit(f"join composition check failed for x_Li3AlF6 = {bad}")
    return rows


def score_solidus(sysm, db, els, rows, T_lo_K, bracket_hi):
    out = []
    for r in rows:
        x = bulk_atoms(r, db, els)
        T_data = float(r["T_C"]) + 273.15
        try:
            T_model = lp.solidus_T(sysm, x, T_lo_K, T_data + bracket_hi)
            out.append((r, T_model - 273.15, T_model - T_data, ""))
        except ValueError as e:
            out.append((r, np.nan, np.nan, "not bracketed"))
            print(f"  solidus not bracketed (x={float(r['x_Li3AlF6']):.4f}, T={r['T_C']} C, search "
                  f"{T_lo_K - 273.15:.0f}-{T_data + bracket_hi - 273.15:.0f} C): {e}")
    return out


def solvus_side(r):
    """'beta' for the Na-side limit (beta-C(ss) | beta-C(ss)+Cl(ss)), 'cl' for the Li-side limit."""
    left, right = r["phases_below_or_left"], r["phases_above_or_right"]
    if "+" not in left and left.strip().lower().startswith("beta"):
        return "beta"
    if "+" not in right and right.strip().lower().startswith("cl"):
        return "cl"
    raise SystemExit(f"cannot tell which gap limit row x={r['x_Li3AlF6']} T={r['T_C']} is ({left} | {right})")


def solvus_x(sysm, T_K, bulk, phase, side, els):
    """x_Li3AlF6 of `phase` at the gap edge at T (solid-only LP at a bulk point inside the gap).
    Returns (x, assemblage, note); x is None if the model has no two-phase assemblage containing `phase` there.
    The edge facing the gap is the Li-RICHEST beta point (Na-side limit) or the Li-POOREST Cl point (Li-side limit)."""
    solid_only = lp.SolidSystem(sysm.phases, liquid=None, components=sysm.components)
    a = lp.assemblage(solid_only, T_K, bulk, list(sysm.phases))
    if a is None:
        return None, None, "LP infeasible"
    if phase not in a:
        return None, a, f"{phase} not stable at the gap bulk ({', '.join(a)})"
    if len(a) < 2:
        return None, a, f"single phase {phase}: the model has no gap here"
    xs = [x_li(X, els) for X in a[phase][1]]
    return (max(xs) if side == "beta" else min(xs)), a, ""


def solvus_scan(sysm, T_K, db, els, phase, side, partner, xs=None):
    """Gap edge of `phase` at T from a scan of bulk compositions along the join (solid-only LP at each):
    beta side = Li-richest beta point coexisting with another phase; Cl side = Li-poorest Cl point likewise.
    Continuous in the parameters as long as the phase exists somewhere on the join at T (unlike a single gap bulk),
    so an optimizer can follow it back when the model's gap moves. Returns (x, partners at the edge, note)."""
    xs = np.arange(0.30, 0.985, 0.02) if xs is None else xs
    solid_only = lp.SolidSystem(sysm.phases, liquid=None, components=sysm.components)
    best, partners = None, None
    for xb in xs:
        a = lp.assemblage(solid_only, T_K, bulk_atoms(join_row(xb), db, els), list(sysm.phases))
        if not a or phase not in a or len(a) < 2:
            continue
        xp = [x_li(X, els) for X in a[phase][1]]
        e = max(xp) if side == "beta" else min(xp)
        if best is None or (e > best if side == "beta" else e < best):
            best, partners = e, sorted(k for k in a if k != phase)
    if best is None:
        return None, None, f"{phase} not in any two-phase assemblage on the join at this T"
    note = f"partners {', '.join(partners)}" + ("" if partner in partners else f"; WRONG PARTNER (expected {partner})")
    return best, partners, note


def score_solvus(sysm, db, els, rows, gap_x, beta_phase, cl_phase, mode="scan", verbose=True):
    out = []
    bulk = bulk_atoms(join_row(gap_x), db, els)
    for r in rows:
        side = solvus_side(r)
        phase = beta_phase if side == "beta" else cl_phase
        if phase not in sysm.phases:
            out.append((r, np.nan, np.nan, f"skipped: {phase} not in the database"))
            continue
        partner = cl_phase if side == "beta" else beta_phase
        T_K = float(r["T_C"]) + 273.15
        if mode == "scan":
            x_m, _, note = solvus_scan(sysm, T_K, db, els, phase, side, partner)
        else:
            x_m, a, note = solvus_x(sysm, T_K, bulk, phase, side, els)
            if x_m is not None:
                note = f"assemblage {', '.join(f'{k} {v[0]:.2f}' for k, v in a.items())}"
                if partner not in a:                  # a two-phase field, but not the beta-C(ss) + Cl(ss) gap
                    note = f"WRONG PARTNER (expected {partner}); " + note
        if x_m is None:
            out.append((r, np.nan, np.nan, note))
            if verbose:
                print(f"  solvus x={float(r['x_Li3AlF6']):.3f} T={r['T_C']} C: {note}")
            continue
        out.append((r, x_m, x_m - float(r["x_Li3AlF6"]), note))
    return out


def refresh_solids(sysm, melt):
    """After melt.set_cef(...): rebuild the LP solid phases from melt.tab and drop cached tables."""
    sysm.phases = solid_system(melt).phases
    sysm._cache.clear()


def add_common_args(ap):
    ap.add_argument("--csv", required=True, help="processed Holm boundary CSV")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dy", type=float, default=0.02, help="liquid table step along the join (Li/(Li+Na))")
    ap.add_argument("--offsets", type=float, nargs="+", default=[-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04],
                    help="liquid table AlF3 offsets from the join (mole fraction)")
    ap.add_argument("--dT", type=float, default=5.0, help="liquid table temperature step (K)")
    ap.add_argument("--pdens", type=int, default=10, help="pycalphad pdens for the liquid-only equilibria")
    ap.add_argument("--t-min", type=float, default=None, help="table bottom (C); default: lowest data T - 120")
    ap.add_argument("--t-max", type=float, default=None, help="table top (C); default: highest data T + 120")
    ap.add_argument("--liquid-cache", default=None, help=".npz to save/reuse the liquid table")
    ap.add_argument("--cef-step", type=float, default=None,
                    help="add a uniform grid of this step to cef_solids.LEVELS for scoring (e.g. 0.005)")
    ap.add_argument("--solidus-lo", type=float, default=None,
                    help="solidus search bottom (C); default: table bottom + 5 K")
    ap.add_argument("--bracket-hi", type=float, default=120.0, help="solidus search top: data T + this (K)")
    ap.add_argument("--gap-x", type=float, default=0.72, help="bulk x_Li3AlF6 inside the gap (--gap-mode bulk)")
    ap.add_argument("--gap-mode", choices=["scan", "bulk"], default="scan",
                    help="gap limits from a bulk scan along the join (default; continuous for fitting) or one gap bulk")
    ap.add_argument("--beta-phase", default="CRYOLITE_BETA_SS")
    ap.add_argument("--cl-phase", default="CRYOLITHIONITE_SS", help="name of the garnet Cl(ss) CEF phase")


def build(args):
    """(db, rows, melt, sysm with liquid, T_lo_K, T_hi_K, solidus_lo_K) from the parsed common arguments."""
    db = yaml.safe_load(open(args.yaml))
    rows = load_rows(args.csv)
    t_min = args.t_min if args.t_min is not None else min(float(r["T_C"]) for r in rows) - 120.0
    t_max = args.t_max if args.t_max is not None else max(float(r["T_C"]) for r in rows) + 120.0
    if args.cef_step:
        from mqmqa_uq.core import cef_solids
        cef_solids.LEVELS = np.unique(np.concatenate([cef_solids.LEVELS, np.arange(0.0, 1.0 + 1e-12, args.cef_step)]))
        print(f"cef_solids.LEVELS densified: {len(cef_solids.LEVELS)} levels (step {args.cef_step})")
    from mqmqa_uq.core import salt_window_bo as bo
    bo.SALTS = SALTS
    bo.EXTRA_TERMS = []
    bo.T_SCAN_C = (t_min - 10.0, t_max + 10.0)        # solid tables must cover every search window (no clipping)
    dbf, d = bo.build_database(db, [])
    unk = bo.unknowns(d)
    theta0 = np.array([u[4] for u in unk])
    syms = bo.symbolize_unknowns(dbf, unk)
    melt = bo.Melt(dbf, d, syms, theta0, pdens=None)
    print(f"melt components: {melt.els}; solid phases: {[t[0] for t in melt.tab]}")
    print("CEF phase grid sizes: " + ", ".join(f"{t[0]} {t[1].shape[1]}" for t in melt.tab if t[0] in getattr(melt, "cef", {})))
    sysm = solid_system(melt)
    T_lo_K, T_hi_K = t_min + 273.15, t_max + 273.15
    sysm.liquid = liquid_table(melt, T_lo_K, T_hi_K, args.dT, args.dy, args.offsets, args.pdens, args.workers,
                               cache=args.liquid_cache, liquid_key=liquid_fingerprint(db))
    solidus_lo_K = (args.solidus_lo + 273.15) if args.solidus_lo is not None else T_lo_K + 5.0
    return db, rows, melt, sysm, T_lo_K, T_hi_K, solidus_lo_K


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-liquidus", action="store_true",
                    help="consistency check first: LP liquidus vs Melt.liquidus at a few join compositions")
    return ap


def _run(args):
    db, rows, melt, sysm, T_lo_K, T_hi_K, solidus_lo_K = build(args)

    if args.check_liquidus:
        print("\nconsistency check: liquidus from the LP (all solids stop being needed) vs Melt.liquidus")
        solids = set(sysm.phases)
        for y in (0.1, 0.3, 0.5, 0.8):
            r = join_row(y)
            x = bulk_atoms(r, db, melt.els)
            TLm = melt.liquidus(r, T_lo_K, T_hi_K)
            try:
                TLlp = lp.boundary_T(sysm, x, solids, T_lo_K, T_hi_K)
            except ValueError as e:
                TLlp = np.nan
                print("   ", e)
            print(f"   x_Li3AlF6 {y:.1f}: Melt.liquidus {TLm - 273.15:7.1f} C   LP {TLlp - 273.15:7.1f} C   "
                  f"diff {TLlp - TLm:+.1f} K")
        print("   (LP is biased low by the liquid grid: about -8 K at dy 0.02, -2 K at dy 0.005)\n")

    res_sol = score_solidus(sysm, db, melt.els, [r for r in rows if r["type"] == "solidus"], solidus_lo_K, args.bracket_hi)
    res_svs = score_solvus(sysm, db, melt.els, [r for r in rows if r["type"] == "solvus"], args.gap_x,
                           args.beta_phase, args.cl_phase, mode=args.gap_mode)
    skipped = [r for r in rows if r["type"] not in ("solidus", "solvus")]

    out = Path(args.out or Path(args.csv).with_name("holm_residuals.csv"))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_Li3AlF6", "type", "T_data_C", "model", "resid", "resid_unit", "unc", "note"])
        for r, m, res, note in res_sol:
            w.writerow([r["x_Li3AlF6"], "solidus", r["T_C"], f"{m:.2f}", f"{res:.2f}", "K", r["T_unc_K"], note])
        for r, m, res, note in res_svs:
            unc = float(r["x_unc"]) / 100 if r.get("x_unc") else ""
            w.writerow([r["x_Li3AlF6"], "solvus", r["T_C"], f"{m:.4f}", f"{res:+.4f}", "x_Li3AlF6", unc, note])
        for r in skipped:
            w.writerow([r["x_Li3AlF6"], r["type"], r["T_C"], "", "", "", r["T_unc_K"], "skipped: not implemented"])
    ok = [abs(res) for _, _, res, _ in res_sol if np.isfinite(res)]
    print(f"\nsolidus rows scored: {len(ok)}/{len(res_sol)}" + (f"; RMS {np.sqrt(np.mean(np.square(ok))):.1f} K" if ok else ""))
    okx = [abs(res) for _, _, res, _ in res_svs if np.isfinite(res)]
    print(f"solvus rows scored: {len(okx)}/{len(res_svs)}" + (f"; RMS {np.sqrt(np.mean(np.square(okx))):.3f} in x" if okx else ""))
    print(f"skipped {len(skipped)} invariant rows; wrote {out}")
    print(f"liquid calculation failures (Melt): {melt.failed}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()