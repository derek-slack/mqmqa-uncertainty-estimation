#!/usr/bin/env python3
"""
realdata.py - experimental data in, two uses out.

1. Phase-diagram points (digitized liquidus / invariant points)
   -> ESPEI ZPF datasets at FULL precision (rounding breaks charge balance).
   Used by:  refit_uq.py --data real --pd-csv data/pd_*.csv

2. Thermochemical data (activities, enthalpies and Gibbs energies of mixing)
   -> model-vs-data check, per source, with a plot. Not fitted: ESPEI's activity
   type uses element activities, which are not well defined in a charge-neutral
   salt liquid. The check compares salt activities computed directly.

Commands (run from the folder with validate_database.py):
  python -m mqmqa_uq.core.realdata import --system NaF-MgF2 --files data/raw/NaF-MgF2/*.csv
        # plain (mole fraction, temperature) files -> data/pd_<system>.csv; one file per legend source
  python -m mqmqa_uq.core.realdata import-th --system LiCl-MgCl2 --quantity activity --salt LiCl --T-C 727 \
        --ref liquid --files data/raw/LiCl-MgCl2/act_LiCl_727/*.csv
        # plain (x, value) files -> appended to data/th_<system>.csv (one call per quantity/salt/T)
  python -m mqmqa_uq.core.realdata inspect --pd-csv data/pd_*.csv      # parse, map solids, count; no ESPEI
  python -m mqmqa_uq.core.realdata check   --th-csv data/th_*.csv      # model vs activity/enthalpy data
  python -m mqmqa_uq.core.realdata check   --th-csv data/th_*.csv --db other.dat   # e.g. after a refit

CSV formats: see data/templates/. Lines starting with # are comments.
Rows whose source starts with EXAMPLE are ignored.
"""
import argparse
import csv
import json
import re

from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.paths import workdir
from mqmqa_uq.core.validation_dat import TARGETS, C2K, salt_stoich, join_conditions
from mqmqa_uq._cli import api

R = 8.314462618


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def read_rows(paths):
    """Rows from one or more CSVs, skipping comment lines and EXAMPLE rows."""
    for p in paths:
        if not Path(p).exists():
            raise SystemExit(f"Input file not found: {p}\n(working folder: {Path.cwd()}). "
                             f"Check the path, or create it first (e.g. bash import_thermo_data.sh).")
        with open(p, newline="") as f:
            lines = [ln for ln in f if not ln.lstrip().startswith("#") and ln.strip()]
        for r in csv.DictReader(lines):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if r.get("source", "").upper().startswith("EXAMPLE"):
                continue
            r["_file"] = Path(p).name
            yield r


def molar_mass(db_yaml, salt):
    m = {str(e).upper(): float(w) for e, w in db_yaml["elements"]}
    return sum(m[el] * n for el, n in salt_stoich(db_yaml, salt).items())


def to_y(db_yaml, system, x, x_salt, x_unit):
    """Composition as written in the CSV -> y = mole fraction of the SECOND salt in
    TARGETS[system] (the basis used everywhere else in the pipeline)."""
    s1, s2 = TARGETS[system]["salts"]
    if x_salt not in (s1, s2):
        raise ValueError(f"{system}: x_salt '{x_salt}' must be {s1} or {s2}")
    unit = (x_unit or "mol_frac").lower()
    if unit == "mol_pct":
        x = x / 100.0
    elif unit == "wt_pct":
        other = s2 if x_salt == s1 else s1
        w = x / 100.0
        mx, mo = molar_mass(db_yaml, x_salt), molar_mass(db_yaml, other)
        x = (w / mx) / (w / mx + (1 - w) / mo)
    elif unit != "mol_frac":
        raise ValueError(f"x_unit '{x_unit}' must be mol_frac, mol_pct or wt_pct")
    return x if x_salt == s2 else 1.0 - x


def solid_phase(dbf, name):
    """Map 'NaF', 'NaMgF3', ... (or an exact phase name) to the database's solid phase."""
    if name in dbf.phases:
        return name
    key = re.sub(r"[^A-Z0-9]", "", name.upper())
    cands = [p for p in dbf.phases
             if p != "LIQUID" and re.sub(r"[^A-Z0-9]", "", p.upper().split("_")[0]) == key]
    if len(cands) == 1:
        return cands[0]
    solids = sorted(p for p in dbf.phases if p != "LIQUID")
    if not cands:
        raise ValueError(f"no solid phase for '{name}'. Database solids: {solids}")
    raise ValueError(f"'{name}' matches several phases {cands}; write the exact phase name")



# ----------------------------------------------------------------------
# 0. Plain digitized (x, T) files -> standard phase-diagram CSV
# ----------------------------------------------------------------------
SKIP_WORDS = ("arrest", "solidus", "eutectic", "invariant")


def read_xy(path):
    """Two numbers per line (comma, tab, semicolon or space). Non-numeric lines are skipped."""
    pts = []
    for ln in Path(path).read_text().splitlines():
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln.replace(",", " ").replace(";", " "))
        if len(nums) >= 2:
            pts.append((float(nums[0]), float(nums[1])))
    return pts


def find_arrests(pts, tol_K=3.0, min_pts=3, min_span=0.08, above_K=10.0):
    """Indices of points forming horizontal rows (eutectic / peritectic arrests):
    >= min_pts points within +/- tol_K of each other, spread over >= min_span in x,
    AND lying below the liquidus: some other point inside the row's x-range must be at
    least above_K hotter. (A flat liquidus, as in LiCl-MgCl2, has no hotter points
    between its ends, so it is not mistaken for an arrest.)"""
    order = sorted(range(len(pts)), key=lambda i: pts[i][1])
    flagged, groups = set(), []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and pts[order[j + 1]][1] - pts[order[i]][1] <= 2 * tol_K:
            j += 1
        grp = order[i:j + 1]
        xs = [pts[k][0] for k in grp]
        T_row = np.mean([pts[k][1] for k in grp])
        hotter_inside = any(min(xs) < pts[k][0] < max(xs) and pts[k][1] > T_row + above_K
                            for k in range(len(pts)) if k not in grp)
        if len(grp) >= min_pts and max(xs) - min(xs) >= min_span and hotter_inside:
            flagged.update(grp)
            groups.append((float(np.mean([pts[k][1] for k in grp])), len(grp)))
            i = j + 1
        else:
            i += 1
    return flagged, groups


def manifest_row(system):
    for cand in (workdir() / "paper_figures" / "manifest.csv", workdir() / "manifest.csv"):
        if cand.exists():
            for r in csv.DictReader(open(cand, newline="")):
                if r["system"] == system:
                    return r
    return None


def model_liquidus(dbf, db_yaml, system, y, T_lo, T_hi, step=2.0):
    """Nominal-model liquidus temperature (K) and the solid just below it at composition y."""
    from pycalphad import equilibrium, variables as v
    from mqmqa_uq.core.refit_uq import phase_states, single_liquid, join_phases
    s1, s2 = (salt_stoich(db_yaml, s) for s in TARGETS[system]["salts"])
    els, xs = join_conditions(s1, s2, y)
    Ts = np.arange(T_lo, T_hi, step)
    conds = {v.X(e): xs[e] for e in els[1:]}
    conds.update({v.T: Ts, v.P: 101325, v.N: 1})
    states = phase_states(equilibrium(dbf, els + ["VA"], join_phases(dbf, db_yaml, system), conds), len(Ts))
    full = [single_liquid(st) for st in states]
    if not any(full) or full[0]:
        return np.nan, None
    i = int(np.argmax(full))
    n_liq, solids = states[i - 1]
    return float(Ts[i]), (next(iter(solids)) if n_liq == 1 and len(solids) == 1 else None)


def import_xy(files, system, dbf, db_yaml, out, x_salt=None, branches=None, figure=None,
              T_unc=10.0, T_unit="C", detect_arrests=False, source=None):
    s1, s2 = TARGETS[system]["salts"]
    row = manifest_row(system)
    x_salt = x_salt or (row["x_salt"] if row else s2)
    figure = figure or (f"{row['ref']} {row['figure']}" if row else "")
    br = None
    if branches:   # "0.22:NaF,0.56:NaMgF3,MgF2" -> x<0.22 NaF, x<0.56 NaMgF3, else MgF2
        br = []
        for part in branches.split(","):
            lim, _, sol = part.rpartition(":")
            br.append((float(lim) if lim else np.inf, solid_phase(dbf, sol.strip())))
    out_rows, report = [], []
    for f in files:
        src = source or Path(f).stem.replace("_", " ").strip()
        if any(w in Path(f).stem.lower() for w in SKIP_WORDS):
            print(f"  {Path(f).name}: skipped (file name marks it as arrest/solidus data)")
            continue
        pts = read_xy(f)
        if not pts:
            print(f"  {Path(f).name}: no numeric (x, T) pairs found"); continue
        if max(x for x, _ in pts) > 1.5:          # percent axis
            pts = [(x / 100.0, t) for x, t in pts]
        if T_unit.upper() == "K":
            pts = [(x, t - C2K) for x, t in pts]
        arrest_idx, arrests = find_arrests(pts) if detect_arrests else (set(), [])
        for T_a, n in arrests:
            print(f"  {src}: {n} points form a horizontal row at {T_a:.0f} C -> treated as an arrest, not used")
        for k, (x, T_C) in enumerate(pts):
            if k in arrest_idx:
                continue
            if x <= 0.005 or x >= 0.995:      # pure-salt end (or slightly outside 0-1 from digitizing)
                print(f"  {src}: point at x={x:.4f}, {T_C:.1f} C skipped (pure end: melting point, no mixing information)")
                continue
            y = to_y(db_yaml, system, x, x_salt, "mol_frac")
            T_liq, model_solid = model_liquidus(dbf, db_yaml, system, y, T_C + C2K - 250, T_C + C2K + 250)
            if br:
                solid, how = next(sol for lim, sol in br if x < lim), "branch"
            else:
                solid, how = model_solid, "model"
            dT = T_C + C2K - T_liq if np.isfinite(T_liq) else np.nan
            flag = "" if solid and np.isfinite(dT) and abs(dT) <= 100 else "CHECK"
            report.append((src, x, T_C, dT, solid, how, flag))
            if solid:
                out_rows.append([system, src, figure, "liquidus", f"{T_C:.2f}", f"{x:.5f}", x_salt,
                                 "mol_frac", solid, T_unc, f"solid from {how}"])
    with open(out, "w", newline="") as fh:
        fh.write("# Imported from plain (x, T) files by realdata.py import. Review the solids column.\n")
        w = csv.writer(fh)
        w.writerow(["system", "source", "figure", "point_type", "T_C", "x", "x_salt", "x_unit",
                    "solids", "T_unc_K", "notes"])
        w.writerows(out_rows)
    print(f"\n  {'source':24s} {'x':>7s} {'T_C':>7s} {'T-model':>8s}  solid ({'how'})")
    for src, x, T_C, dT, solid, how, flag in report:
        print(f"  {src[:24]:24s} {x:7.3f} {T_C:7.1f} {dT:+8.1f}  {solid} ({how}) {flag}")
    n_check = sum(1 for r in report if r[-1])
    print(f"\nwrote {out}: {len(out_rows)} liquidus points"
          + (f"; {n_check} marked CHECK (far from the model liquidus or no solid found)" if n_check else ""))


def import_th(files, system, db_yaml, out, quantity, salt, T_C, ref, unit="", unc="",
              x_salt=None, figure=None, source=None):
    """Plain (x, value) files -> rows appended to the thermochemical CSV. Everything the
    numbers cannot say (quantity, salt, temperature, reference state, unit) is given once."""
    s1, s2 = TARGETS[system]["salts"]
    if quantity not in ("activity", "dHmix", "dGmix"):
        raise SystemExit("--quantity must be activity, dHmix or dGmix")
    if quantity == "activity" and salt not in (s1, s2):
        raise SystemExit(f"--salt must be {s1} or {s2} for activity data")
    row = manifest_row(system)
    x_salt = x_salt or (row["x_salt"] if row else s2)
    new = not Path(out).exists()
    n = 0
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["system", "source", "figure", "quantity", "salt", "T_C", "x", "x_salt", "x_unit",
                        "value", "unit", "unc", "ref", "notes"])
        for f in files:
            src = source or Path(f).stem.replace("_", " ").strip()
            pts = read_xy(f)
            if pts and max(x for x, _ in pts) > 1.5:
                pts = [(x / 100.0, v) for x, v in pts]
            for x, val in pts:
                w.writerow([system, src, figure or "", quantity, salt if quantity == "activity" else "",
                            T_C, f"{x:.5f}", x_salt, "mol_frac", val, unit, unc, ref, "imported (x, value)"])
                n += 1
            print(f"  {src}: {len(pts)} points ({quantity} {salt}, {T_C} C, ref {ref})")
    print(f"appended {n} rows to {out}")

# ----------------------------------------------------------------------
# 1. Phase-diagram points -> ESPEI ZPF datasets
# ----------------------------------------------------------------------
def load_phase_points(paths, system, dbf, db_yaml, default_unc=10.0):
    """Liquidus and invariant points for one system. Each point: liquid composition
    (y), temperature, and the solid(s) coexisting with that liquid."""
    pts, skipped = [], defaultdict(int)
    for r in read_rows(paths):
        if r.get("system") != system:
            continue
        kind = r.get("point_type", "liquidus").lower()
        if kind not in ("liquidus", "invariant"):
            skipped[kind] += 1                  # e.g. solidus: belongs to a solid solution
            continue
        solids = [solid_phase(dbf, s.strip()) for s in r["solids"].split(";") if s.strip()]
        if kind == "liquidus" and len(solids) != 1:
            raise ValueError(f"{r['_file']}: liquidus point needs exactly one solid, got {solids}")
        if kind == "invariant" and len(solids) != 2:
            raise ValueError(f"{r['_file']}: invariant point needs two solids, got {solids}")
        pts.append(dict(source=r.get("source", "?"), figure=r.get("figure", ""), kind=kind,
                        y=to_y(db_yaml, system, float(r["x"]), r["x_salt"], r.get("x_unit")),
                        T_K=float(r["T_C"]) + C2K, solids=solids,
                        T_unc=float(r.get("T_unc_K") or default_unc)))
    for k, n in skipped.items():
        print(f"  skipped {n} '{k}' point(s) (only liquidus and invariant points are used)")
    return pts


def write_zpf_real(pts, system, db_yaml, ds_dir, include_va, ref_noise):
    """One ESPEI ZPF dataset per (source, figure). Liquid composition written at full
    precision. Dataset weight = ref_noise / mean T uncertainty, so a source with the
    reference uncertainty counts 1.0 and a sloppier one counts less."""
    ds_dir.mkdir(parents=True, exist_ok=True)
    for old in ds_dir.glob("*.json"):
        old.unlink()
    s1, s2 = (salt_stoich(db_yaml, s) for s in TARGETS[system]["salts"])
    groups = defaultdict(list)
    for p in pts:
        groups[(p["source"], p["figure"])].append(p)
    for k, ((src, fig), grp) in enumerate(sorted(groups.items())):
        values, Ts, phases = [], [], set()
        for p in grp:
            els, xs = join_conditions(s1, s2, p["y"])
            indep = els[1:]
            tie = [["LIQUID", indep, [float(xs[e]) for e in indep]]]
            tie += [[s, indep, [None] * len(indep)] for s in p["solids"]]
            values.append(tie)
            Ts.append(float(p["T_K"]))
            phases.update(["LIQUID", *p["solids"]])
        ds = {"components": els + (["VA"] if include_va else []),
              "phases": sorted(phases),
              "conditions": {"P": 101325, "T": Ts},
              "broadcast_conditions": False,
              "output": "ZPF",
              "values": values,
              "reference": src,
              "comment": f"{fig}; digitized",
              "weight": float(ref_noise / np.mean([p["T_unc"] for p in grp]))}
        name = re.sub(r"[^A-Za-z0-9]+", "_", src)[:40]
        (ds_dir / f"zpf_{k:02d}_{name}.json").write_text(json.dumps(ds, indent=1))
        print(f"  dataset {src} ({fig}): {len(grp)} points, weight {ds['weight']:.2f}")


# ----------------------------------------------------------------------
# 2. Thermochemical data -> model-vs-data check
# ----------------------------------------------------------------------
def _equil(dbf, els, phases, xs, T, output):
    from pycalphad import equilibrium, variables as v
    conds = {v.X(e): xs[e] for e in els[1:]}
    conds.update({v.T: T, v.P: 101325, v.N: 1})
    return equilibrium(dbf, els + ["VA"], phases, conds, output=output).squeeze()


def _pure_salt(dbf, db_yaml, salt, ref, T, output):
    """Molar property of a pure salt (per mole of formula) in its reference phase."""
    st = salt_stoich(db_yaml, salt)
    els = sorted(st)
    tot = sum(st.values())
    phase = "LIQUID" if ref.lower() == "liquid" else solid_phase(dbf, salt if ref.lower() == "solid" else ref)
    eq = _equil(dbf, els, [phase], {e: st[e] / tot for e in els}, T, output)
    return float(getattr(eq, output).values) * tot


def _liquid(dbf, db_yaml, system, y, T, output):
    s1, s2 = (salt_stoich(db_yaml, s) for s in TARGETS[system]["salts"])
    els, xs = join_conditions(s1, s2, y)
    eq = _equil(dbf, els, ["LIQUID"], xs, T, output)
    atoms = (1 - y) * sum(s1.values()) + y * sum(s2.values())   # atoms per mole of salts
    return eq, atoms


def model_value(dbf, db_yaml, system, quantity, salt, y, T, ref):
    """activity of `salt` (ref 'liquid' / 'solid' / phase name), or dHmix / dGmix in J per
    mole of salts with references like 'LiF=liquid;AlF3=solid' (or one word for both)."""
    salts = TARGETS[system]["salts"]
    if quantity == "activity":
        eq, _ = _liquid(dbf, db_yaml, system, y, T, "GM")
        comps = [str(c) for c in eq.component.values]
        mu = dict(zip(comps, np.atleast_1d(eq.MU.values)))
        mu_salt = sum(n * mu[el] for el, n in salt_stoich(db_yaml, salt).items())
        return float(np.exp((mu_salt - _pure_salt(dbf, db_yaml, salt, ref, T, "GM")) / (R * T)))
    out = {"dHmix": "HM", "dGmix": "GM"}[quantity]
    refs = dict(kv.split("=") for kv in ref.split(";")) if "=" in ref else {s: ref for s in salts}
    eq, atoms = _liquid(dbf, db_yaml, system, y, T, out)
    mix = float(getattr(eq, out).values) * atoms
    return mix - sum(f * _pure_salt(dbf, db_yaml, s, refs[s].strip(), T, out)
                     for f, s in zip((1 - y, y), salts))


def check_thermo(paths, dbf, db_yaml, out_dir):
    """Per source: model vs data, residual summary, CSV and one plot per group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in read_rows(paths):
        if r.get("system") not in TARGETS:
            print(f"  skip row: unknown system '{r.get('system')}' ({r['_file']})")
            continue
        missing = [s for s in TARGETS[r["system"]]["salts"] if s not in db_yaml["compounds"]]
        if missing:
            print(f"  skip {r['system']}: {missing} not in the database yet")
            continue
        scale = 1000.0 if r.get("unit", "").lower() == "kj" else 1.0
        y = to_y(db_yaml, r["system"], float(r["x"]), r["x_salt"], r.get("x_unit"))
        T = float(r["T_C"]) + C2K
        mv = model_value(dbf, db_yaml, r["system"], r["quantity"], r.get("salt", ""), y, T, r["ref"])
        groups[(r["system"], r["quantity"], r.get("salt", ""), r["ref"])].append(
            dict(r, y=y, T=T, data=float(r["value"]) * scale, model=mv))

    with open(out_dir / "thermo_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "quantity", "salt", "ref", "source", "T_C", "y", "data", "model", "diff"])
        for (sysn, q, salt, ref), rows in sorted(groups.items()):
            print(f"\n{sysn}  {q} {salt}  (reference: {ref})")
            by_src = defaultdict(list)
            for r in rows:
                by_src[r["source"]].append(r["model"] - r["data"])
                w.writerow([sysn, q, salt, ref, r["source"], round(r["T"] - C2K, 1), round(r["y"], 4),
                            r["data"], round(r["model"], 6), round(r["model"] - r["data"], 6)])
            for src, d in by_src.items():
                d = np.array(d)
                print(f"   {src:32s} n={len(d):3d}  mean(model-data) {d.mean():+10.4g}  rms {np.sqrt((d**2).mean()):9.4g}")

            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for src in by_src:
                pr = [r for r in rows if r["source"] == src]
                ax.plot([r["y"] for r in pr], [r["data"] for r in pr], "o", mfc="none", label=f"{src}")
            for T in sorted({round(r["T"], 1) for r in rows}):
                yg = np.linspace(0.02, 0.98, 25)
                try:
                    mv = [model_value(dbf, db_yaml, sysn, q, salt, yy, T, ref) for yy in yg]
                    ax.plot(yg, mv, "-", lw=1, label=f"model {T - C2K:.0f} °C")
                except Exception as e:
                    print(f"   (model curve at {T - C2K:.0f} °C failed: {e!r})")
            s2 = TARGETS[sysn]["salts"][1]
            ax.set_xlabel(f"mole fraction {s2}")
            ax.set_ylabel(q + (f" {salt}" if salt else "") + ("" if q == "activity" else " (J/mol)"))
            ax.set_title(f"{sysn}: {q} {salt} (ref {ref})", fontsize=10)
            ax.legend(fontsize=7)
            fig.tight_layout()
            name = re.sub(r"[^A-Za-z0-9]+", "_", f"{sysn}_{q}_{salt}")
            fig.savefig(out_dir / f"{name}.png", dpi=140)
            plt.close(fig)
    print(f"\nwrote {out_dir}/thermo_check.csv and plots")


# ----------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["import", "import-th", "inspect", "check"])
    ap.add_argument("--quantity", help="import-th: activity, dHmix or dGmix")
    ap.add_argument("--salt", default="", help="import-th: whose activity, e.g. LiCl")
    ap.add_argument("--T-C", type=float, help="import-th: temperature of these data (C)")
    ap.add_argument("--ref", help="import-th: reference state, e.g. liquid, or KF=liquid;MgF2=solid")
    ap.add_argument("--unit", default="", help="import-th: J or kJ for energies")
    ap.add_argument("--unc", default="", help="import-th: uncertainty, same units as the values")
    ap.add_argument("--source", help="source name (default: the file name)")
    ap.add_argument("--system", help="import: TARGETS key, e.g. NaF-MgF2")
    ap.add_argument("--files", nargs="*", default=[], help="import: plain (x, T) files, one per source")
    ap.add_argument("--x-salt", help="import: salt on the x-axis (default: from the figure manifest)")
    ap.add_argument("--branches", help='import: e.g. "0.22:NaF,0.56:NaMgF3,MgF2" (x below each limit)')
    ap.add_argument("--figure", help="import: figure label (default: from the figure manifest)")
    ap.add_argument("--T-unc", type=float, default=10.0, help="import: temperature uncertainty (K)")
    ap.add_argument("--T-unit", default="C", choices=["C", "K"])
    ap.add_argument("--out", help="import: output CSV (default data/pd_<system>.csv)")
    ap.add_argument("--arrests", action="store_true",
                    help="import: look for arrest rows (eutectic/peritectic lines) and drop them. Off by "
                         "default: with liquidus-only files it can misread a flat liquidus or a dome")
    ap.add_argument("--no-arrests", action="store_true", help=argparse.SUPPRESS)   # old flag, now the default
    ap.add_argument("--pd-csv", nargs="*", default=[])
    ap.add_argument("--th-csv", nargs="*", default=[])
    ap.add_argument("--db", required=True, help="ChemSage .dat database")
    ap.add_argument("--yaml", required=True, help="database YAML")
    return ap


def _run(args):
    from pycalphad import Database
    dbf = Database(args.db)
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())

    if args.cmd == "import-th":
        if args.system not in TARGETS or args.T_C is None or not args.ref or not args.quantity:
            raise SystemExit("import-th needs --system (TARGETS key), --quantity, --T-C and --ref")
        out = Path(args.out or workdir() / "data" / f"th_{args.system}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        import_th(args.files, args.system, db_yaml, out, args.quantity, args.salt, args.T_C,
                  args.ref, args.unit, args.unc, args.x_salt, args.figure, args.source)
        return
    if args.cmd == "import":
        if args.system not in TARGETS:
            raise SystemExit(f"--system must be a TARGETS key; got {args.system}")
        out = Path(args.out or workdir() / "data" / f"pd_{args.system}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        import_xy(args.files, args.system, dbf, db_yaml, out, args.x_salt, args.branches,
                  args.figure, args.T_unc, args.T_unit, args.arrests and not args.no_arrests, args.source)
    elif args.cmd == "inspect":
        systems = sorted({r["system"] for r in read_rows(args.pd_csv)})
        for s in systems:
            if s not in TARGETS:
                print(f"{s}: not in TARGETS (add it to validate_database.py first)")
                continue
            try:
                pts = load_phase_points(args.pd_csv, s, dbf, db_yaml)
            except ValueError as e:
                print(f"{s}: ERROR {e}")
                continue
            srcs = defaultdict(int)
            for p in pts:
                srcs[p["source"]] += 1
            print(f"{s}: {len(pts)} points; solids used {sorted({x for p in pts for x in p['solids']})}")
            for src, n in sorted(srcs.items()):
                print(f"   {src}: {n}")
    else:
        check_thermo(args.th_csv, dbf, db_yaml, workdir() / "thermo_checks")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()