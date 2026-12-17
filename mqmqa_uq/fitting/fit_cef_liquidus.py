#!/usr/bin/env python
"""fit_cef_liquidus.py - fit sublattice (CEF) solid-solution parameters to liquidus data on the TRUE liquidus.

Liquid fixed. Each worker keeps one Melt per salt system and pushes trial CEF parameters into it with
cef_solids.update (no database rebuild). Free parameters: every `params` entry of --phase with sd > 0 (after --set),
minus --fix. Objective: (T_model - T_data)/T_unc for every liquidus row (rows with no liquidus within data T +- --win
get --penalty) plus Gaussian priors (value, sd) from the YAML. scipy least_squares (trf) in prior-sd units; the
finite-difference Jacobian evaluates all perturbed parameter vectors x all points in one parallel map.
Rows kept: type empty or 'liquidus', primary_phase without '+'. Salts = salt columns in the file header (zeros floored).

  python -u -m mqmqa_uq.fitting.fit_cef_liquidus --yaml test_ce3.yaml --data A.csv B.csv \
      --set dR_K=-80000:40000 --workers 20 --out-yaml test_ce3_fit.yaml --out-csv logs/ce3_fit_points.csv
"""
import argparse, csv, io, os
from multiprocessing import Pool
import numpy as np
import yaml
from scipy.optimize import least_squares
from mqmqa_uq._cli import api

SALTS = ["AlF3", "KF", "LiF", "NaF", "MgF2", "NaCl", "KCl", "LiCl", "Al2O3"]
FLOOR = 1e-6
_W = {}

def check_salts_supported(pts, yaml_path):
    """Every salt column in the data must be a compound of the database, and its anion a liquid anion.
    Stops instead of silently dropping a component (e.g. Al2O3 data on an oxide-free database)."""
    db = yaml.safe_load(open(yaml_path))
    anions = {a[0] for a in db["liquid"]["anions"]}
    for s in sorted({s for p in pts for s in p["salts"]}):
        comp = db["compounds"].get(s)
        if comp is None:
            raise SystemExit(f"data column {s} has no compound in {yaml_path} (oxide-free database?)")
        missing = [e for e in comp["stoich"] if e in ("F", "Cl", "O") and e not in anions]
        if missing:
            raise SystemExit(f"data column {s} needs liquid anion(s) {missing}, not in {yaml_path}")

def read_points(paths, default_unc):
    pts = []
    for p in paths:
        rows = list(csv.DictReader(io.StringIO("".join(l for l in open(p) if not l.startswith("#")))))
        salts = tuple(sorted(s for s in SALTS if s in rows[0]))
        for k, r in enumerate(rows):
            typ = (r.get("type") or "").strip().lower()
            if (typ and typ != "liquidus") or "+" in (r.get("primary_phase") or ""):
                continue
            try:
                T = float(r["T_C"])
            except (KeyError, TypeError, ValueError):
                continue
            n = {s: max(float(r.get(s) or 0.0), FLOOR) for s in salts}
            tot = sum(n.values())
            u = (r.get("T_unc_K") or "").strip()
            pts.append(dict(file=os.path.basename(p), row=k, salts=salts, n={s: v / tot for s, v in n.items()},
                            T=T, unc=float(u) if u else default_unc))
    return pts


def _init(db, t_scan):
    try:
        from mqmqa_uq.core import salt_window_bo as bo
    except ImportError:
        from mqmqa_uq.core import salt_window_bo as bo
    bo.T_SCAN_C = t_scan; bo.PDENS = None; bo.EXTRA_TERMS = []
    _W.update(bo=bo, db=db, melts={}, last={})


def _melt(salts):
    bo = _W["bo"]; bo.SALTS = list(salts)            # set every time: cached melts may read the global
    m = _W["melts"].get(salts)
    if m is None:
        dbf, dd = bo.build_database(_W["db"], [])
        m = _W["melts"][salts] = bo.Melt(dbf, dd, [], [])
    return m


def _task(a):
    vi, ci, vals, pts, win, want_solid = a
    from mqmqa_uq.core import cef_solids
    salts = pts[0]["salts"]; m = _melt(salts)
    v = {k: x for k, x in vals.items() if k.split(".")[0] in getattr(m, "cef", {})}
    key = tuple(sorted(v.items()))
    if v and _W["last"].get(salts) != key:
        cef_solids.update(m, v); _W["last"][salts] = key
    Ts, Ss = [], []
    for pt in pts:
        try:
            t = float(m.liquidus(pt["n"], pt["T"] + 273.15 - win, pt["T"] + 273.15 + win)) - 273.15
        except Exception:
            t = float("nan")
        s = ""
        if want_solid and t == t:
            try:
                s = str(m.gmax(pt["n"], t + 273.15 - 0.5)[1])
            except Exception:
                pass
        Ts.append(t); Ss.append(s)
    return vi, ci, Ts, Ss


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--phase", default="CRYOLITE_BETA_SS")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="name=value[:sd] overrides of the phase params")
    ap.add_argument("--fix", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--win", type=float, default=150.0, help="liquidus search: data T +- this (K)")
    ap.add_argument("--penalty", type=float, default=5.0)
    ap.add_argument("--unc", type=float, default=10.0, help="T_unc_K when a row has none")
    ap.add_argument("--dz", type=float, default=0.1, help="finite-difference step (prior sd units)")
    ap.add_argument("--max-nfev", type=int, default=30)
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--t-scan", nargs=2, type=float, default=[450.0, 1350.0])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out-yaml"); ap.add_argument("--out-csv")
    return ap


def _run(a):
    db = yaml.safe_load(open(a.yaml)); par = db["cef_phases"][a.phase]["params"]
    for s in a.set:
        k, v = s.split("="); val, _, sd_ = v.partition(":")
        par[k]["value"] = float(val)
        if sd_:
            par[k]["sd"] = float(sd_)
    free = [k for k, v in par.items() if float(v.get("sd") or 0) > 0 and k not in a.fix]
    p0 = np.array([float(par[k]["value"]) for k in free]); sd = np.array([float(par[k]["sd"]) for k in free])
    pts = read_points(a.data, a.unc)
    check_salts_supported(pts, a.yaml)
    Td = np.array([p["T"] for p in pts]); U = np.array([p["unc"] for p in pts])
    groups = {}
    for i, p in enumerate(pts):
        groups.setdefault(p["salts"], []).append(i)
    chunks = [g[j:j + a.chunk] for g in groups.values() for j in range(0, len(g), a.chunk)]
    files = sorted({p["file"] for p in pts}); fidx = np.array([files.index(p["file"]) for p in pts])
    print(f"{len(pts)} points, {len(groups)} salt systems, {len(chunks)} chunks; free: "
          + ", ".join(f"{k} = {v:g} +- {s:g}" for k, v, s in zip(free, p0, sd)), flush=True)
    pool = Pool(a.workers, initializer=_init, initargs=(db, tuple(a.t_scan)))

    def run(Z, want_solid=False):
        tasks = []
        for vi, z in enumerate(Z):
            vals = {f"{a.phase}.{k}": float(x) for k, x in zip(free, p0 + np.asarray(z) * sd)}
            tasks += [(vi, ci, vals, [pts[i] for i in ch], a.win, want_solid) for ci, ch in enumerate(chunks)]
        T = np.full((len(Z), len(pts)), np.nan); S = [[""] * len(pts) for _ in Z]
        for vi, ci, Ts, Ss in pool.imap_unordered(_task, tasks):
            for i, t, s in zip(chunks[ci], Ts, Ss):
                T[vi, i] = t; S[vi][i] = s
        return T, S

    def resid(T, z):
        r = (T - Td) / U
        return np.concatenate([np.where(np.isfinite(r), r, a.penalty), np.asarray(z, float)])

    def report(T, z, tag):
        d = T - Td; parts = []
        for j, f in enumerate(files):
            h = d[fidx == j]; ok = np.isfinite(h)
            rms = np.sqrt(np.mean(h[ok] ** 2)) if ok.any() else np.nan
            parts.append(f"{f[:26]} {rms:5.1f}/{np.mean(h[ok]) if ok.any() else np.nan:+5.1f} ({ok.sum()}/{len(h)})")
        print(f"[{tag}] chi2 {np.sum(resid(T, z) ** 2):9.1f} | " + " | ".join(parts) + " | "
              + " ".join(f"{k}={v:.5g}" for k, v in zip(free, p0 + np.asarray(z) * sd)), flush=True)

    cache = {}

    def fun(z):
        key = tuple(np.round(z, 10))
        if key not in cache:
            T, _ = run([z]); cache[key] = T[0]; report(T[0], z, f"eval {len(cache)}")
        return resid(cache[key], z)

    def jac(z):
        f0 = fun(z); Z = [z + a.dz * e for e in np.eye(len(z))]
        T, _ = run(Z)
        J = np.column_stack([(resid(T[i], Z[i]) - f0) / a.dz for i in range(len(z))])
        print("  |dr/dz| " + " ".join(f"{k}={np.linalg.norm(J[:, i]):.3g}" for i, k in enumerate(free)), flush=True)
        return J

    zb = np.zeros(len(free))
    if free and not a.eval_only:
        res = least_squares(fun, zb, jac=jac, method="trf", max_nfev=a.max_nfev)
        zb = res.x; print(f"least_squares: {res.message} (nfev {res.nfev})", flush=True)
        try:
            J = jac(zb); c = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
            for k, v, s, ci in zip(free, p0 + zb * sd, sd, c):
                print(f"  {k:12s} {v:12.5g} +- {ci * s:.3g}   (prior sd {s:g})", flush=True)
        except np.linalg.LinAlgError:
            print("  covariance: singular J^T J", flush=True)
    T, S = run([zb], want_solid=True); report(T[0], zb, "final")
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "row", "composition", "T_data", "T_model", "diff", "first_solid"])
            for i, p in enumerate(pts):
                w.writerow([p["file"], p["row"], " ".join(f"{s}={x:.4f}" for s, x in p["n"].items() if x > 1e-4),
                            p["T"], round(T[0, i], 2), round(T[0, i] - p["T"], 2), S[0][i]])
    if a.out_yaml:
        for k, v in zip(free, p0 + zb * sd):
            par[k]["value"] = float(v)
        yaml.safe_dump(db, open(a.out_yaml, "w"), sort_keys=False, width=4096)
        print("wrote", a.out_yaml)
    pool.close()


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
