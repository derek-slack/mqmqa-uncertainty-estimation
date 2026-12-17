#!/usr/bin/env python3
"""
compare_windows.py - window W of your CURRENT bath vs the BO proposals, with the SAME parameter draws.

Uses the draws saved in bo_runs/<tag>/ensemble.npz (theta, offv) and bo_pool.py's own window calculation, so the
numbers are directly comparable with the proposal. The comparison is PAIRED: for each draw, W(proposal) - W(current).
Uncertainty shared by nearby compositions cancels, so the difference is much tighter than the two +- bands.

    python -m mqmqa_uq.optimization.compare_windows --config bo_config_v2.yaml --current "AlF3=55,KF=30,LiF=10,NaF=5" --units wt
Proposals are read from bo_runs/<tag>/proposal.csv (or --proposal FILE). Same structural margin as the ensemble.
"""
import argparse
import csv
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import bo_pool as bp
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

MOLAR_MASS = {"NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "KF": 58.097, "NaCl": 58.443, "MgF2": 62.302}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--current", required=True, help='e.g. "AlF3=55,KF=30,LiF=10,NaF=5"')
    ap.add_argument("--units", choices=["wt", "mol"], required=True)
    ap.add_argument("--proposal", help="default: bo_runs/<tag>/proposal.csv")
    ap.add_argument("--workers", type=int, default=8)
    return ap


def _run(args):
    cfg = bp.load_config(args.config)
    out = (workdir() / "bo_runs") / cfg["tag"]
    z = np.load(out / "ensemble.npz", allow_pickle=True)
    salts = [str(s) for s in z["salts"]]
    theta, offv = z["theta"], z["offv"]

    amt = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in args.current.split(",")}
    extra_salts = [s for s, v in amt.items() if s not in salts and v > 0]
    if extra_salts:
        raise SystemExit(f"current bath contains {extra_salts}, not in this ensemble's salts {salts}")
    mol = {s: amt.get(s, 0.0) / (MOLAR_MASS[s] if args.units == "wt" else 1.0) for s in salts}
    tot = sum(mol.values())
    cur = np.array([mol[s] / tot for s in salts])
    print(f"current bath ({args.units} -> mole fractions): " + ", ".join(f"{s} {v:.3f}" for s, v in zip(salts, cur)))

    rows = list(csv.DictReader(open(args.proposal or out / "proposal.csv")))
    props = [np.array([float(r[s]) for s in salts]) for r in rows]
    names = ["CURRENT"] + [str(r.get("how") or f"P{i + 1}") for i, r in enumerate(rows)]
    comps = np.array([cur] + props)
    for c, nm in zip(comps, names):
        for s, v in zip(salts, c):
            lo, hi = cfg["salts"][s]
            if not (lo - 1e-6 <= v <= hi + 1e-6):
                print(f"   note: {nm} has {s} {v:.3f} outside the BO bounds [{lo}, {hi}] (fine for scoring)")

    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (cfg["T_op_C"] - 60.0, cfg["T_op_C"] + 60.0)
    bo.PDENS = cfg["pdens"]
    extra, unk, offs, _, _ = bp.build_unknowns(cfg, db_yaml)
    if theta.shape[1] != len(unk) or offv.shape[1] != 2 * len(offs):
        raise SystemExit("ensemble.npz does not match this config's unknowns: use the config the ensemble was built with")
    melts = fm.setup_melts(db_yaml, extra, [{"n": {s: float(v) for s, v in zip(salts, comps[0])}}], unk, offs)
    melt = list(melts.values())[0]
    struct = [(t.split("|")[0], float(t.split("|")[1])) for t in z["struct"]] if "struct" in z.files else []
    sdT = z["sdT"] if ("sdT" in z.files and z["sdT"].size) else None
    if not struct and cfg.get("structural_uq"):            # ensemble made before structural UQ: draw it from the config
        st, sd = bp.structural_draws(cfg, theta.shape[0])
        struct, sdT = st, sd
    bp._E.update(melt=melt, theta=theta, offv=offv, pool=comps, salts=salts, T=cfg["T_op_C"] + 273.15,
                 step=cfg["delta_step"], bisect=cfg["bisect"], struct=struct or None, sdT=sdT)
    if struct:
        print("structural UQ (same draws as the ensemble): " + ", ".join(p for p, _ in struct))
    t0 = time.time()
    mp.set_start_method("fork", force=True)
    nd = theta.shape[0]
    W = np.full((nd, len(comps)), np.nan)
    xend = np.full((nd, len(comps)), np.nan)
    lim = np.empty((nd, len(comps)), dtype=object)
    with Pool(min(args.workers, nd), maxtasksperchild=1) as p:    # one draw per worker process: bounded memory
        for k, res in p.imap_unordered(bp._draw_task, range(nd)):
            for j, (w, xe, s) in enumerate(res):
                W[k, j], xend[k, j], lim[k, j] = w, xe, s
    unrel = tuple(s.upper() for s in cfg["unreliable_solids"])
    flag = np.vectorize(lambda s: bool(s) and str(s).upper().startswith(unrel) if unrel else False)(lim)
    Wa = bp.apply_margin(W, flag, cfg)
    Wraw = W.copy()
    print(f"\n{nd} draws x {len(comps)} compositions in {time.time() - t0:.0f} s; T_op {cfg['T_op_C']} C; "
          f"W = mol AlF3 removable per mol bath (structural margin applied)\n")
    print(f"  margin mode: {cfg.get('margin_mode', 'fixed')} (structural_margin {cfg['structural_margin']}); "
          f"'raw' = thermodynamic window, no margin")
    print(f"  {'':24s} {'W mean':>7s} {'sd':>6s}   {'95% interval':>15s}   {'AlF3 start->end':>16s}   first solid at the window's end (draws)")
    table = []
    for j, nm in enumerate(names):
        vals, ends = Wa[:, j], [str(s) for s in lim[:, j]]
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        raw = np.nanmean(Wraw[:, j])
        counts = sorted(((ends.count(e), e) for e in set(ends)), reverse=True)
        sol = ", ".join(f"{e.replace('_S(S)', '')} {c}/{nd}" for c, e in counts[:3])
        print(f"  {nm:24s} {np.nanmean(vals):7.3f} {np.nanstd(vals):6.3f}   [{lo:6.3f}, {hi:6.3f}]   {comps[j][salts.index('AlF3')]:.3f} -> "
              f"{np.nanmedian(xend[:, j]):.3f}     {sol}   (raw {raw:.3f})")
        table.append([nm] + [f"{v:.4f}" for v in comps[j]] + [f"{raw:.4f}", f"{np.nanmean(vals):.4f}", f"{np.nanstd(vals):.4f}",
                     f"{lo:.4f}", f"{hi:.4f}", f"{np.nanmedian(xend[:, j]):.4f}", sol])
    import csv as _csv
    tab = out / "comparison_table.csv"
    with open(tab, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["bath"] + [f"x_{s}" for s in salts] + ["W_raw_mean", "W_mean", "W_sd", "W_2.5%", "W_97.5%", "AlF3_end", "first_solid"])
        w.writerows(table)
    print(f"\n  table written to {tab}")
    print(f"\n  paired vs CURRENT (same draw):   {'mean diff':>9s}   {'95% range':>17s}   P(larger window)")
    for j in range(1, len(comps)):
        d = Wa[:, j] - Wa[:, 0]
        ok = np.isfinite(d)
        lo95, hi95 = np.percentile(d[ok], [2.5, 97.5])
        print(f"  {names[j]:30s} {np.mean(d[ok]):+9.3f}   [{lo95:+7.3f}, {hi95:+7.3f}]   {np.mean(d[ok] > 0):.2f}")
    if np.isnan(W).any():
        print(f"\n  {int(np.isnan(W).sum())} failed calculations (left out of the paired comparison)")
    print(f"\nWith {nd} draws, P = 1.00 or 0.00 means 'in every draw', not certainty. Model caveats unchanged: fluoride-only,"
          " no Al2O3, optimistic where windows end on cryolite/elpasolite-type solids.")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()