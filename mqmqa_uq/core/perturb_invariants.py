#!/usr/bin/env python3
"""
perturb_invariants.py - forward uncertainty propagation for one binary join,
built on salt_db_LiNaKMg_FCl.yaml, build_chemsage_dat.py and validate_database.py.

For each sample:
  1. copy the YAML and multiply every coefficient of the join's binary liquid
     excess terms by (1 + sigma * N(0,1))   (independent, relative noise),
  2. rebuild the .dat with build_chemsage_dat.py in a private temp folder,
  3. run scan_join / features from validate_database.py,
  4. record the liquidus curve and every invariant / congruent temperature.

sigma is calibrated so the 95 % liquidus band has a chosen half-width, i.e.
roughly the scatter of the experimental points in the paper figure.

This is calibrated uncertainty propagation, not a fit: sigma is chosen, and
parameters are perturbed independently (their real correlations are ignored).
End-member data, coordination numbers, ternary and reciprocal terms are NOT
perturbed. Supports common-anion and common-cation joins only.

Usage (put this file next to validate_database.py):
  python -m mqmqa_uq.core.perturb_invariants --system NaF-MgF2 --target-halfwidth 20 --n-samples 50 --workers 4
  python -m mqmqa_uq.core.perturb_invariants --system KF-MgF2 --rel-sigma 0.05
  python -m mqmqa_uq.core.perturb_invariants --system NaF-MgF2 --target-halfwidth 20 --dy 0.05   # faster, coarser

Outputs in perturb_results/<system>/: summary.csv, samples.csv, band.png
"""
import argparse
import copy
import csv
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from pycalphad import Database

from mqmqa_uq.paths import package_parent, workdir
from mqmqa_uq.core.yaml_paths import dat_path
from mqmqa_uq.core.validation_dat import (C2K, TARGETS,
                               PURE_MELTING, salt_stoich, scan_join, features, nearest)
from mqmqa_uq._cli import api

COEFF_KEYS = ("a", "b", "c", "d", "e", "f")
_W = {}  # per-worker state


# ----------------------------------------------------------------------
# Selecting and perturbing the join's binary excess terms
# ----------------------------------------------------------------------
def ions(db_yaml, salt):
    anions = {a[0] for a in db_yaml["liquid"]["anions"]}
    st = db_yaml["compounds"][salt]["stoich"]
    return ([el for el in st if el not in anions][0], [el for el in st if el in anions][0])


def _species_element(name):
    """Element of a liquid cation species name: 'Al1' -> 'Al', 'Al2' -> 'Al', 'Na' -> 'Na'."""
    import re
    m = re.match(r"[A-Z][a-z]?", name)
    return m.group(0) if m else name


def select_terms(db_yaml, system):
    s1, s2 = TARGETS[system]["salts"]
    (c1, a1), (c2, a2) = ions(db_yaml, s1), ions(db_yaml, s2)
    if c1 != c2 and a1 != a2:
        sys.exit(f"{system} is a reciprocal join; only common-ion binaries are supported.")
    idx = []
    for i, t in enumerate(db_yaml["liquid"]["excess"]):
        if t.get("code") != "G" or "third_cation" in t or "third_anion" in t:
            continue
        # cation species names may differ from element names (Ref 10's Al1 = Al(V), Al2 = dimer):
        # compare by element, the leading element symbol of the name, as pycalphad parses it
        eA, eB = _species_element(t["A"]), _species_element(t["B"])
        if a1 == a2 and t["X"] == t["Y"] == a1 and eA != eB and {eA, eB} == {c1, c2}:
            idx.append(i)
        elif c1 == c2 and t["A"] == t["B"] == c1 and {t["X"], t["Y"]} == {a1, a2}:
            idx.append(i)
    if not idx:
        sys.exit(f"No binary excess terms found for {system} in the YAML.")
    if db_yaml.get("fluoride_dataset") == "ref8":
        replaced = set(db_yaml["liquid"].get("alt_ref8_excess", {}).get("replaces", []))
        if any(db_yaml["liquid"]["excess"][i].get("ref") in replaced for i in idx):
            print("WARNING: fluoride_dataset is ref8 and some selected terms are replaced by "
                  "alt_ref8_excess, so perturbing them has no effect.")
    coeffs = []
    for i in idx:
        for k in COEFF_KEYS:
            v = db_yaml["liquid"]["excess"][i]["coeffs"].get(k)
            if v:
                coeffs.append((i, k, float(v)))
    return coeffs


def perturbed(db_yaml, coeffs, eps, sigma):
    new = copy.deepcopy(db_yaml)
    for (i, k, v), e in zip(coeffs, eps):
        new["liquid"]["excess"][i]["coeffs"][k] = float(v * (1.0 + sigma * e))
    return new


# ----------------------------------------------------------------------
# Build + evaluate one sample (runs in a worker process)
# ----------------------------------------------------------------------
def build_dat(db_yaml, workdir, args):
    stem = Path(args.yaml).stem
    ypath = Path(workdir) / f"{stem}.yaml"
    ypath.write_text(yaml.safe_dump(db_yaml, sort_keys=False))
    env = dict(os.environ, PYTHONPATH=str(package_parent()) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    # cwd = private temp dir, so a builder that writes next to cwd or next to the
    # YAML both land here and parallel samples never collide.
    r = subprocess.run([sys.executable, str(args.builder), str(ypath)], cwd=workdir,
                       env=env, capture_output=True, text=True)
    dat = Path(args.dat_template.format(yaml_dir=workdir, stem=stem))
    if r.returncode != 0 or not dat.exists():
        raise RuntimeError(f"build failed or .dat not at {dat}\n{r.stdout}\n{r.stderr}")
    return dat


def make_y_grid(args):
    """Salt-basis composition grid (mole fraction of the 2nd salt in TARGETS),
    optionally restricted to args.y_range = (lo, hi)."""
    lo, hi = getattr(args, "y_range", None) or (0.0, 1.0)
    return np.arange(lo + args.dy / 2, hi, args.dy)


def evaluate(dat, db_yaml, system, args):
    dbf = Database(str(dat))
    phases = list(dbf.phases)
    spec = TARGETS[system]
    s1, s2 = (salt_stoich(db_yaml, s) for s in spec["salts"])
    temps = [t for _, _, t in spec["targets"]] + [PURE_MELTING[s] for s in spec["salts"]]
    T_grid = np.arange(min(temps) - 150 + C2K, max(temps) + 60 + C2K, args.dT)
    y_grid = make_y_grid(args)
    liquidus, changes = scan_join(dbf, phases, s1, s2, y_grid, T_grid)
    inv, cong = features(liquidus, changes, y_grid, args.dT)
    vals = [nearest(t, cong if kind == "congruent" else inv) for _, kind, t in spec["targets"]]
    return liquidus, np.array(vals, dtype=float)


def _init(db_yaml, coeffs, system, args):
    _W.update(db_yaml=db_yaml, coeffs=coeffs, system=system, args=args)


def _run(task):
    sid, eps, sigma = task
    W = _W
    with tempfile.TemporaryDirectory(prefix="perturb_") as tmp:
        y = perturbed(W["db_yaml"], W["coeffs"], eps, sigma)
        try:
            dat = build_dat(y, tmp, W["args"])
            liq, vals = evaluate(dat, y, W["system"], W["args"])
        except Exception as e:
            print(f"  sample {sid} failed: {e}")
            n_y = len(make_y_grid(W["args"]))
            liq = np.full(n_y, np.nan)
            vals = np.full(len(TARGETS[W["system"]]["targets"]), np.nan)
    return sid, liq, vals


def run_batch(db_yaml, coeffs, system, args, eps_rows, sigma):
    tasks = [(i, e, sigma) for i, e in enumerate(eps_rows)]
    import time
    t0, res = time.time(), []
    with Pool(args.workers, initializer=_init, initargs=(db_yaml, coeffs, system, args)) as pool:
        for r in pool.imap_unordered(_run, tasks):
            res.append(r)
            el = time.time() - t0
            left = el / len(res) * (len(tasks) - len(res))
            print(f"    {len(res)}/{len(tasks)} samples done  "
                  f"({el / 60:.1f} min elapsed, ~{left / 60:.1f} min left)", flush=True)
    res.sort(key=lambda r: r[0])
    return np.array([r[1] for r in res]), np.array([r[2] for r in res])


def half_width(liq):
    lo, hi = np.nanpercentile(liq, 2.5, axis=0), np.nanpercentile(liq, 97.5, axis=0)
    return float(np.nanmedian((hi - lo) / 2)), lo, hi


# ----------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(TARGETS))
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat",
                    help="where the builder writes the .dat (yaml_dir = temp folder)")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--rel-sigma", type=float, help="fixed relative noise; skips calibration")
    ap.add_argument("--target-halfwidth", type=float, help="target 95%% liquidus half-width (K)")
    ap.add_argument("--pilot-sigma", type=float, default=0.05)
    ap.add_argument("--dy", type=float, default=0.025)
    ap.add_argument("--dT", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def _run(args):
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())

    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    coeffs = select_terms(db_yaml, args.system)
    spec = TARGETS[args.system]
    rng = np.random.default_rng(args.seed)
    out = workdir() / "perturb_results" / args.system
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.system}: perturbing {len(coeffs)} coefficients:")
    for i, k, v in coeffs:
        print(f"  {db_yaml['liquid']['excess'][i]['ref']:28s} {k} = {v}")

    # Baseline (no noise) + safety check that the real .dat is untouched
    real = dat_path(args.yaml)
    m0 = real.stat().st_mtime if real.exists() else None
    base_liq, base_vals = run_batch(db_yaml, coeffs, args.system, args, [np.zeros(len(coeffs))], 0.0)
    if m0 is not None and real.stat().st_mtime != m0:
        sys.exit(f"STOP: the builder overwrote {real}. It writes to a fixed path; "
                 "set --dat-template or change the builder before running samples.")
    base_liq, base_vals = base_liq[0], base_vals[0]
    print("baseline (should match validate_database.py):",
          ", ".join(f"{lbl} {m:.1f}" for (lbl, _, _), m in zip(spec["targets"], base_vals)))

    # Noise level
    if args.rel_sigma is not None:
        sigma = args.rel_sigma
    elif args.target_halfwidth is not None:
        n_pilot = max(16, args.n_samples // 3)
        pliq, _ = run_batch(db_yaml, coeffs, args.system, args,
                            rng.standard_normal((n_pilot, len(coeffs))), args.pilot_sigma)
        w0, _, _ = half_width(pliq)
        sigma = args.pilot_sigma * args.target_halfwidth / w0
        print(f"pilot sigma {args.pilot_sigma:.3f} -> +/-{w0:.1f} K; "
              f"calibrated sigma {sigma:.3f} for +/-{args.target_halfwidth:.1f} K")
        if sigma > 0.5:
            print("WARNING: calibrated noise > 50 %. The experimental scatter is larger than "
                  "parameter uncertainty alone explains (likely conflicting datasets). Flag this join.")
    else:
        sys.exit("Give --rel-sigma or --target-halfwidth.")

    # Final run
    eps = rng.standard_normal((args.n_samples, len(coeffs)))
    liq, vals = run_batch(db_yaml, coeffs, args.system, args, eps, sigma)
    w, lo, hi = half_width(liq)

    # Outputs
    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["feature", "paper_C", "baseline_C", "mean_C", "std_C", "p2.5_C", "p97.5_C",
                     "n_ok", "sigma", "liquidus_halfwidth_K"])
        for j, (lbl, _, t) in enumerate(spec["targets"]):
            col = vals[:, j]
            wr.writerow([lbl, t, round(base_vals[j], 1), round(np.nanmean(col), 1),
                         round(np.nanstd(col), 1), round(np.nanpercentile(col, 2.5), 1),
                         round(np.nanpercentile(col, 97.5), 1), int(np.isfinite(col).sum()),
                         round(sigma, 4), round(w, 1)])
    with open(out / "samples.csv", "w", newline="") as f:
        wr = csv.writer(f)
        names = [f"{db_yaml['liquid']['excess'][i]['ref']}|{k}" for i, k, _ in coeffs]
        wr.writerow(["sample", *names, *[lbl for lbl, _, _ in spec["targets"]]])
        for s in range(args.n_samples):
            wr.writerow([s, *[v * (1 + sigma * e) for (_, _, v), e in zip(coeffs, eps[s])],
                         *np.round(vals[s], 1)])

    print(f"\n{args.system}: sigma = {sigma:.3f}, liquidus 95% half-width = {w:.1f} K")
    for j, (lbl, _, t) in enumerate(spec["targets"]):
        col = vals[:, j]
        print(f"  {lbl:24s} paper {t:5.0f}  baseline {base_vals[j]:7.1f}  "
              f"{np.nanmean(col):7.1f} +/- {np.nanstd(col):4.1f} C")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y_grid = make_y_grid(args)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.fill_between(y_grid, lo, hi, alpha=0.3, label="95% band")
    ax.plot(y_grid, base_liq, "k-", label="literature parameters")
    for _, _, t in spec["targets"]:
        ax.axhline(t, color="tab:red", lw=0.8, ls="--")
    ax.plot([], [], color="tab:red", ls="--", label="paper targets")
    ax.set_xlabel(f"mole fraction {spec['salts'][1]} (salt basis)")
    ax.set_ylabel("T (C)")
    ax.set_title(f"{args.system}: sigma = {sigma:.3f}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "band.png", dpi=150)
    print(f"wrote {out}/summary.csv, samples.csv, band.png")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()