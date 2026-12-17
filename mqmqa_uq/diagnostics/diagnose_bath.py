#!/usr/bin/env python3
"""
diagnose_bath.py - why does bo_pool's ensemble call a bath solid when the plain YAML model calls it liquid?

Turns the ensemble's additions on ONE AT A TIME at one composition and T, using bo_pool's own machinery, and prints
the most stable solid's driving force (J/mol-atoms; > 0 = that solid forms, the bath is not fully liquid):

  A0  YAML only, pycalphad default pdens            (what predict_liquidus.py computes)
  A   YAML only, config pdens                       (solver setting)
  B   + extra terms at their trace medians          (yan_elpa4 Na-K-Al, li_tern2 Li terms; not in the YAML)
  C   + unadopted compound offsets at trace median  (K2NaAlF6)
  D   + binary liquid terms at their TRACE medians  (instead of the YAML values)
  E   every saved ensemble draw (ensemble.npz): how many make which solid form

Also prints, per binary trace, the YAML coefficient next to the trace median: a large mismatch means the YAML does not
hold that fit (or the term order changed since), and every draw puts wrong numbers into the liquid.

    python -m mqmqa_uq.diagnostics.diagnose_bath --config bo_config_v2.yaml --comp "AlF3=55,KF=30,LiF=10,NaF=5" --units wt
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import bo_pool as bp
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.core.perturb_invariants import select_terms
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

MOLAR_MASS = {"NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "KF": 58.097, "NaCl": 58.443, "MgF2": 62.302}


def post_of(path, burn):
    tr = np.load(path)
    return tr[:, int(burn * tr.shape[1]):, :].reshape(-1, tr.shape[2])


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--comp", required=True)
    ap.add_argument("--units", choices=["wt", "mol"], required=True)
    ap.add_argument("--T-C", type=float, default=None, help="default: the config's T_op")
    return ap


def _run(args):
    cfg = bp.load_config(args.config)
    T = (args.T_C if args.T_C is not None else cfg["T_op_C"]) + 273.15
    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    salts = list(cfg["salts"])
    amt = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in args.comp.split(",")}
    mol = {s: amt.get(s, 0.0) / (MOLAR_MASS[s] if args.units == "wt" else 1.0) for s in salts}
    tot = sum(mol.values())
    n = {s: mol[s] / tot for s in salts if mol[s] > 0}
    print("composition (mole fractions): " + ", ".join(f"{s} {v:.3f}" for s, v in n.items()) + f";  T = {T - 273.15:.0f} C")

    bo.T_SCAN_C = (T - 273.15 - 60.0, T - 273.15 + 60.0)
    extra, unk, offs, tspecs, extra_unk = bp.build_unknowns(cfg, db_yaml)
    melt = list(fm.setup_melts(db_yaml, extra, [{"n": n}], unk, offs).values())[0]
    bo.SALTS = list(melt.salts)

    def state(theta, offv, pdens):
        bo.PDENS = pdens
        melt.set_params(theta)
        d = fm.driving_forces(melt, n, T)
        if d is None:
            return "liquid calculation FAILED", None, None
        vals = {ph: v for ph, (v, _) in d.items()}
        for ph, (k, n_at) in melt.offset_phases.items():
            if ph in vals:
                vals[ph] -= (offv[2 * k] + offv[2 * k + 1] * T) / n_at
        top = max(vals, key=vals.get)
        li = {ph: v for ph, v in vals.items() if ph.startswith("LI3ALF6")}
        lit = max(li, key=li.get) if li else None
        return top, vals[top], (lit, li[lit]) if lit else None

    def show(tag, desc, st):
        top, g, li = st
        if g is None:
            print(f"  {tag:3s} {desc:58s} {top}")
            return
        print(f"  {tag:3s} {desc:58s} {top:18s} {g:+8.0f}  {'SOLID FORMS' if g > 0 else 'liquid':11s}"
              + (f"  ({li[0]} {li[1]:+.0f})" if li else ""))

    # ---- binary YAML values vs trace medians ----
    print("\nbinary terms: YAML value vs trace median (same order bo_pool uses)")
    theta_D_bin = {}
    for ts in tspecs:
        t = ts["spec"]
        post = post_of(t["trace"], cfg["burn_in"])
        med = np.median(post, axis=0)
        sd = post.std(axis=0)
        a, b = ts["unk"]
        print(f"  {t['system']}  (trace {post.shape[1]} columns, {ts['n_liq']} liquid terms + {len(t.get('groups', []))} groups)")
        for j in range(ts["n_liq"]):
            u = unk[a + j]
            z = (u[2] - med[j]) / sd[j] if sd[j] > 0 else np.nan
            print(f"     {u[6]:28s} YAML {u[2]:+12.2f}  trace median {med[j]:+12.2f}  ({z:+6.1f} sd)"
                  + ("   <- MISMATCH" if abs(z) > 3 else ""))
            theta_D_bin[a + j] = med[j]
        for g, grp in enumerate(t.get("groups", [])):
            nm = grp.split("+")[0]
            add = (db_yaml["compounds"][nm]["solid"].get("add") or {})
            c = ts["n_liq"] + 2 * g
            print(f"     group {grp:22s} YAML add a {float(add.get('a', 0)):+10.1f} b {float(add.get('b', 0)):+8.3f} | "
                  f"trace median a {med[c]:+10.1f} b {med[c + 1]:+8.3f}  (bo_pool applies draw - median on top of YAML)")

    # ---- step by step ----
    th = np.array([u[2] for u in unk], float)
    for j in extra_unk:
        th[j] = 0.0                                           # extra terms OFF
    off0 = np.zeros(2 * len(offs))
    print(f"\nmost stable solid at the bath, driving force J/mol-atoms (> 0 = forms)")
    show("A0", "YAML only, pdens default", state(th, off0, None))
    show("A", f"YAML only, pdens {cfg['pdens']}", state(th, off0, cfg["pdens"]))
    thB = th.copy()
    for j, e in zip(extra_unk, cfg.get("extra_terms", [])):
        if e.get("trace"):
            thB[j] = float(np.median(post_of(e["trace"], cfg["burn_in"])[:, int(e["trace_col"])]))
        else:
            thB[j] = float(e.get("mean", 0.0))
        thB_one = th.copy()
        thB_one[j] = thB[j]
        show("B1", f"+ only '{e['label'][:30]}' = {thB[j]:+.0f}", state(thB_one, off0, cfg["pdens"]))
    show("B", "+ all extra terms at trace medians", state(thB, off0, cfg["pdens"]))
    offC = off0.copy()
    eo = cfg.get("extra_compound_offsets", [])
    n_bin = len(offs) - len(eo)
    for k, g in enumerate(eo):
        med = np.median(post_of(g["trace"], cfg["burn_in"]), axis=0)
        offC[2 * (n_bin + k)] = med[int(g["trace_col"])]
        offC[2 * (n_bin + k) + 1] = med[int(g["trace_col"]) + 1]
    show("C", "+ unadopted compound offsets at trace medians", state(thB, offC, cfg["pdens"]))
    thD = thB.copy()
    for j, v in theta_D_bin.items():
        thD[j] = v
    show("D", "+ binary liquid terms at trace medians", state(thD, offC, cfg["pdens"]))

    z = (workdir() / "bo_runs") / cfg["tag"] / "ensemble.npz"
    if z.exists():
        e = np.load(z, allow_pickle=True)
        if e["theta"].shape[1] == len(unk):
            tops = {}
            for k in range(e["theta"].shape[0]):
                top, g, _ = state(e["theta"][k], e["offv"][k], cfg["pdens"])
                key = top if (g is not None and g > 0) else "liquid"
                tops[key] = tops.get(key, 0) + 1
            print(f"  E   saved ensemble draws ({e['theta'].shape[0]}): " + ", ".join(f"{k} {v}" for k, v in tops.items()))
    print("\nThe first step where 'SOLID FORMS' appears is the culprit. A MISMATCH line above means bo_pool's draws are "
          "not centred on the YAML for that binary.")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()