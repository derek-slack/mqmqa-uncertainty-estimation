"""Fit or validate excess-volume pair terms against NIST binary density data.

One procedure for every pair:
  1. Read the NIST P1 rows for the binary (density-csv.csv), with their comments.
  2. Endpoints from the binary dataset's own pure-salt rows (cancels source offsets), else the
     single-salt fit; AlF3 always uses Robelin's pseudo-component volume.
  3. Build the melt from the two salts only (shown equivalent to the full build).
  4. Skip points where a solid is more stable (Melt.gmax) or the solver returns no liquid.
  5. Quadruplet fractions -> pair counts n_kl and composition variables v_kl, v_lk (database groups).
  6. Least squares of V_exp - V_ideal - (fixed table terms) on the requested basis functions.

Command line:
  python -m mqmqa_uq.fitting.density_fit KF-LiF
  python -m mqmqa_uq.fitting.density_fit AlF3-LiF --model "LI-AL:b0+b10+bT" --show "LI-AL:b0+b10+bT"
  python -m mqmqa_uq.fitting.density_fit AlF3-NaF --validate        # residuals of the current table

Basis functions per pair k-l (coefficients in J/mol/bar, volume = 10 * n_kl * dDg/dP):
  b0   constant           b10  v_kl            b01  v_lk           bT  (T - Tref)/100 K
"""
import argparse
import csv
import re

import numpy as np

from mqmqa_uq.properties import density as dens
from mqmqa_uq.properties import density_eq as h
from mqmqa_uq.properties import density_excess as dx
from mqmqa_uq._cli import api

TREF = 1225.0

# NIST system name -> salts (first salt = first composition number) and the cation pairs it constrains.
SYSTEMS = {
    "KF-NaF":   dict(salts=("KF", "NaF"),   pairs=[("NA", "K")],
                     exclude=["75.0-25.0", "88.0-12.0"],
                     note="KF-rich rows have implausible thermal expansion (D2 -2.9e-4, -1.0e-4 vs ~-6e-4)"),
    "KF-LiF":   dict(salts=("KF", "LiF"),   pairs=[("K", "LI")],
                     exclude=["30.0-70.0"],
                     note="30/70 row breaks the density series (1.667 g/cm3 at 1230 K, between 1.704 and 1.747); +3% vs ideal"),
    "LiF-NaF":  dict(salts=("LiF", "NaF"),  pairs=[("LI", "NA")]),
    "AlF3-LiF": dict(salts=("AlF3", "LiF"), pairs=[("LI", "AL"), ("LI", "AL1"), ("LI", "AL2")]),
    "AlF3-NaF": dict(salts=("AlF3", "NaF"), pairs=[("NA", "AL"), ("NA", "AL1"), ("NA", "AL2")]),
    "AlF3-KF":  dict(salts=("AlF3", "KF"),  pairs=[("K", "AL"), ("K", "AL1"), ("K", "AL2")]),
}


# ---------------------------------------------------------------- data
def load_nist(path, system):
    """P1 rows of one NIST system: list of dicts with x (first salt), tmin, tmax, d1, d2, comment."""
    lines = open(path, encoding="ascii", errors="replace").read().replace("\r", "").split("\n")
    hi = [i for i, l in enumerate(lines) if l.startswith("Salt,Composition")][0]
    out = []
    for l in lines[hi + 1:]:
        if not l.strip():
            if out:
                break
            continue
        r = next(csv.reader([l]))
        if r[0] != system or r[2] != "P1":
            continue
        parts = [float(t) for t in re.split("-", r[1])[:2]]
        if len(parts) != 2 or sum(parts) <= 0:
            continue
        out.append(dict(comp=r[1], x=parts[0] / sum(parts), tmin=float(r[3]), tmax=float(r[4]),
                        d1=float(r[6]), d2=float(r[7]),
                        comment=r[11] if len(r) > 11 else "", fmt=r[12] if len(r) > 12 else ""))
    return out


def endpoint_volumes(rows, salts):
    """{salt: callable V(T)} and a description of where each endpoint came from."""
    M = dens.MOLAR_MASS
    funcs, srcs = {}, {}
    for s, xe in ((salts[0], 1.0), (salts[1], 0.0)):
        if s == "AlF3":
            funcs[s], srcs[s] = dens.v_alf3, "Robelin AlF3 pseudo-component"
            continue
        row = [r for r in rows if abs(r["x"] - xe) < 1e-6]
        if row:
            d1, d2 = row[0]["d1"], row[0]["d2"]
            funcs[s] = (lambda T, d1=d1, d2=d2, Ms=M[s]: Ms / (d1 + d2 * T))
            srcs[s] = f"binary dataset row ({row[0]['comp']})"
        else:
            funcs[s] = (lambda T, s=s: dens.v_pure(s, T))
            srcs[s] = "NIST single-salt fit"
    return funcs, srcs


# ---------------------------------------------------------------- equilibrium
def build_melt(salts, yaml_path=None):
    import yaml
    from pathlib import Path
    from mqmqa_uq.core import salt_window_bo as sw
    sw.SALTS = list(salts)
    db_yaml = yaml.safe_load(Path(h.database_yaml(yaml_path)).read_text())
    dbf, dd = sw.build_database(db_yaml, list(sw.EXTRA_TERMS))
    unk = sw.unknowns(dd)
    m = sw.Melt(dbf, dd, sw.symbolize_unknowns(dbf, unk), [u[4] for u in unk], None)
    return m, dx.cation_groups_from_db(dbf)


def collect(system, csv_path, nT=3, verbose=True):
    """Points for the fit: dict of arrays x, T, Vexp, Vid, and per pair n, vkl, vlk."""
    from pycalphad import equilibrium, variables as v
    spec = SYSTEMS[system]
    salts, pairs = spec["salts"], spec["pairs"]
    rows = load_nist(csv_path, system)
    if verbose:
        print(f"NIST {system} rows ({salts[0]} mol% first):")
        for r in rows:
            tag = "  EXCLUDED" if r["comp"] in spec.get("exclude", []) else ""
            print(f"  {r['comp']:12s} T {r['tmin']:.0f}-{r['tmax']:.0f}  D1 {r['d1']} D2 {r['d2']}"
                  f"{tag}  | {r['comment'][:90]}")
        if spec.get("note"):
            print("  note:", spec["note"])
    Vend, srcs = endpoint_volumes(rows, salts)
    if verbose:
        print("endpoints:", "; ".join(f"{s}: {d}" for s, d in srcs.items()))
    m, G = build_melt(salts)
    if verbose:
        print("cation groups:", G)
    M = dens.MOLAR_MASS
    pts = []
    for r in rows:
        if r["x"] < 1e-6 or r["x"] > 1 - 1e-6 or r["comp"] in spec.get("exclude", []):
            continue
        for T in np.linspace(r["tmin"], r["tmax"], nT):
            n = {salts[0]: r["x"], salts[1]: 1.0 - r["x"]}
            dfor, who, nl = m.gmax(n, float(T))
            if not np.isfinite(dfor):
                if verbose: print(f"  skip x={r['x']:.3f} T={T:.0f}: solver returned no liquid")
                continue
            if dfor > 0:
                if verbose: print(f"  skip x={r['x']:.3f} T={T:.0f}: sub-liquidus ({who}, {dfor:+.0f} J/mol)")
                continue
            c = m.conditions(n)
            c.update({v.T: float(T), v.P: 101325, v.N: 1})
            eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models,
                             phase_records=m.prf, parameters=m.params).squeeze()
            q = h.quadruplet_pair_amounts(m, eq)
            cats = dx.cations_in(q)
            rho = r["d1"] + r["d2"] * T
            Vexp = (r["x"] * M[salts[0]] + (1 - r["x"]) * M[salts[1]]) / rho
            Vid = r["x"] * Vend[salts[0]](T) + (1 - r["x"]) * Vend[salts[1]](T)
            pp = {}
            for k, l in pairs:
                pp[(k, l)] = (dx.pair_count(q, k, l), dx.v_pair(q, k, l, cats, None, G),
                              dx.v_pair(q, l, k, cats, None, G))
            fixed, _ = dx.excess_volume(q, group_of=G, T=float(T),
                                        terms={p: t for p, t in dx.PAIR_TERMS.items() if p in pairs})
            pts.append(dict(x=r["x"], T=float(T), Vexp=Vexp, Vid=Vid, pairs=pp, fixed=fixed))
    return to_arrays(pts, pairs)


def to_arrays(pts, pairs):
    d = {k: np.array([p[k] for p in pts]) for k in ("x", "T", "Vexp", "Vid", "fixed")}
    d["pairs"] = {pr: {key: np.array([p["pairs"][pr][i] for p in pts]) for i, key in enumerate(("n", "vkl", "vlk"))}
                  for pr in pairs}
    return d


# ---------------------------------------------------------------- models
def parse_model(text):
    """'LI-AL:b0+b10+bT; LI-AL1:b0' -> [((LI, AL), [b0, b10, bT]), ((LI, AL1), [b0])]. Empty -> zero excess."""
    out = []
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        pair, basis = part.split(":")
        k, l = [s.strip().upper() for s in pair.split("-")]
        out.append(((k, l), [b.strip() for b in basis.split("+") if b.strip()]))
    return out


def design(d, model):
    cols, labels = [], []
    t = (d["T"] - TREF) / 100.0
    for pr, basis in model:
        n, vkl, vlk = d["pairs"][pr]["n"], d["pairs"][pr]["vkl"], d["pairs"][pr]["vlk"]
        f = {"b0": 10 * n, "b10": 10 * n * vkl, "b01": 10 * n * vlk, "bT": 10 * n * t}
        for b in basis:
            cols.append(f[b]); labels.append((pr, b))
    return (np.column_stack(cols) if cols else np.zeros((len(d["x"]), 0))), labels


def fit(d, model, use_table=True):
    """Fit the model's pairs; table terms for the system's other pairs stay fixed (use_table=False: none)."""
    fitted = {pr for pr, _ in model}
    if use_table:
        fixed = d["fixed"] if not fitted else _fixed_excluding(d, fitted)
    else:
        fixed = np.zeros_like(d["Vexp"])
    y = d["Vexp"] - d["Vid"] - fixed
    A, labels = design(d, model)
    b = np.linalg.lstsq(A, y, rcond=None)[0] if A.shape[1] else np.zeros(0)
    res = (y - A @ b) / d["Vexp"] * 100
    xs = np.unique(d["x"])
    trend = np.mean([res[(d["x"] == xx) & (d["T"] == d["T"][d["x"] == xx].max())][0]
                     - res[(d["x"] == xx) & (d["T"] == d["T"][d["x"] == xx].min())][0] for xx in xs])
    return dict(coeffs=dict(zip(labels, b)), res=res, rms=float(np.sqrt(np.mean(res ** 2))),
                max=float(np.max(np.abs(res))), trend=float(trend), npar=len(b))


def _fixed_excluding(d, fitted):
    # 'fixed' holds the table contribution of all system pairs; remove the fitted pairs' table terms.
    out = d["fixed"].copy()
    t = (d["T"] - TREF) / 100.0
    for pr in fitted:
        term = dx.PAIR_TERMS.get(pr)
        if not term:
            continue
        n, vkl, vlk = d["pairs"][pr]["n"], d["pairs"][pr]["vkl"], d["pairs"][pr]["vlk"]
        dg = (term["b0"] + sum(b * vkl ** (i + 1) for i, b in enumerate(term["bi0"]))
              + sum(b * vlk ** (j + 1) for j, b in enumerate(term["b0j"])))
        if term.get("bT"):
            dg = dg + term["bT"] * (d["T"] - term.get("Tref", TREF)) / 100.0
        out -= 10 * n * dg
    return out


def table_entry(system, result, d):
    """Paste-ready PAIR_TERMS entries for the fitted pairs."""
    lines, by_pair = [], {}
    for (pr, b), val in result["coeffs"].items():
        by_pair.setdefault(pr, {})[b] = float(val)
    for pr, c in by_pair.items():
        parts = [f"b0={c.get('b0', 0.0):.4f}", f"bi0=[{c['b10']:.4f}]" if "b10" in c else "bi0=[]",
                 f"b0j=[{c['b01']:.4f}]" if "b01" in c else "b0j=[]"]
        if "bT" in c:
            parts += [f"bT={c['bT']:.4f}", f"Tref={TREF}"]
        parts.append(f"valid=dict(x=({d['x'].min():.2f}, {d['x'].max():.2f}), T=({d['T'].min():.0f}, {d['T'].max():.0f}))")
        parts.append(f'source="fit to NIST {system}, this work (RMS {result["rms"]:.2f}%)"')
        lines.append(f'    {pr!r}: dict({", ".join(parts)}),')
    return "\n".join(lines)


def default_models(system):
    k, l = SYSTEMS[system]["pairs"][0]
    p = f"{k}-{l}"
    return ["", f"{p}:b0", f"{p}:b0+b10", f"{p}:b0+bT", f"{p}:b0+b10+bT", f"{p}:b0+b10+b01+bT"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system", choices=sorted(SYSTEMS))
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--csv", required=True, help="density data CSV")
    ap.add_argument("--nT", type=int, default=3)
    ap.add_argument("--model", action="append", help="model spec; repeatable (default: nested set)")
    ap.add_argument("--show", help="model spec whose per-point residuals and table entry are printed")
    ap.add_argument("--validate", "--validation", dest="validate", action="store_true", help="residuals of the current PAIR_TERMS only")
    return ap


def _run(a):
    h.set_database(a.yaml)
    d = collect(a.system, a.csv, a.nT)
    print(f"\n{len(d['x'])} points from {len(np.unique(d['x']))} compositions")
    if a.validate:
        r = fit(d, [])
        print(f"current table: RMS {r['rms']:.3f}%  max {r['max']:.3f}%  T-trend {r['trend']:+.2f}%")
        show = []
    else:
        for label, ut in (("zero excess (no terms)", False), ("current table", True)):
            r = fit(d, [], use_table=ut)
            print(f"{label:30s} RMS {r['rms']:.3f}%  max {r['max']:.3f}%  T-trend {r['trend']:+.2f}%")
        for spec in [m for m in (a.model or default_models(a.system)) if m]:
            r = fit(d, parse_model(spec))
            cs = {f"{p[0]}-{p[1]}:{b}": round(float(v), 4) for (p, b), v in r["coeffs"].items()}
            print(f"{spec or 'zero excess':30s} RMS {r['rms']:.3f}%  max {r['max']:.3f}%  "
                  f"T-trend {r['trend']:+.2f}%  {cs}")
        show = parse_model(a.show) if a.show else []
    r = fit(d, show)
    print(f"\nper point ({a.show or ('current table' if a.validate else 'zero excess')}):")
    print("    x       T     V_exp    V_id    res%   " + "  ".join(f"n_{k}{l}" for k, l in SYSTEMS[a.system]["pairs"]))
    for i in range(len(d["x"])):
        ns = "  ".join(f"{d['pairs'][pr]['n'][i]:.4f}" for pr in SYSTEMS[a.system]["pairs"])
        print(f"  {d['x'][i]:5.3f}  {d['T'][i]:6.0f}  {d['Vexp'][i]:7.3f} {d['Vid'][i]:7.3f}  {r['res'][i]:6.2f}   {ns}")
    if a.show:
        print("\nPAIR_TERMS entry (paste into density_excess.py after review):")
        print(table_entry(a.system, r, d))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()