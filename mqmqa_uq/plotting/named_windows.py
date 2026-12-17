#!/usr/bin/env python3
"""
named_windows.py - the AlF3-depletion window W for NAMED baths (not the random pool) over every parameter draw of an
existing bo_pool ensemble, with bo_pool's own window function, so the numbers are directly comparable with the
ensemble and its proposals. Weighted by the run's weights.npy (reweight step), if present.

Baths CSV (mole fractions; any salt the config does not have must be zero):
    name,KF,NaF,LiF,AlF3,NaCl
    P1,0.382,0.011,0.133,0.474,0

    python -u -m mqmqa_uq.plotting.named_windows --config bo_config_bo11_phys.yaml --baths logs/named_fluoride.csv \
        --out logs/named_windows_bo11.csv
Writes per bath: weighted mean W, sd, 2.5 / 50 / 97.5 % quantiles, P(molten at T_op), most common limiting solid, and
the per-draw values in <out>.npz.
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import bo_pool as bp
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]); c = (c - 0.5 * w[o]) / c[-1]
    return float(np.interp(q, c, v[o]))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--baths", required=True)
    ap.add_argument("--weights", default=None, help="default: bo_runs/<tag>/weights.npy if it exists, else equal")
    ap.add_argument("--floor", type=float, default=1e-6, help="mole fraction given to a config salt absent from a bath")
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    t0 = time.time()
    cfg = bp.load_config(a.config)
    db = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (cfg["T_op_C"] - 60.0, cfg["T_op_C"] + 60.0)
    bo.PDENS = cfg["pdens"]
    run = (workdir() / "bo_runs") / cfg["tag"]
    z = np.load(run / "ensemble.npz", allow_pickle=True)
    salts = [str(s) for s in z["salts"]]
    theta, offv = z["theta"], z["offv"]
    nd = theta.shape[0]
    if z["rdT"].size or ("struct" in z.files and z["struct"].size):
        raise SystemExit("this ensemble has regional/structural draws: not supported here (physical-only runs)")
    wfile = Path(a.weights) if a.weights else run / "weights.npy"
    w = np.load(wfile).astype(float) if wfile.exists() else np.ones(nd)
    w = w / w.sum()
    print(f"weights: {wfile if wfile.exists() else 'equal'} (effective draws {1 / np.sum(w ** 2):.1f} of {nd})", flush=True)

    rows = list(csv.DictReader(l for l in open(a.baths) if not l.startswith("#")))
    baths = []
    for r in rows:
        extra_salts = [k for k in r if k not in ("name", *salts) and (r[k] or "").strip() and float(r[k]) > 0]
        if extra_salts:
            raise SystemExit(f"{r['name']}: salts {extra_salts} not in this config's {salts}")
        x = np.array([max(float(r.get(s) or 0.0), a.floor) for s in salts]); x /= x.sum()
        baths.append((r["name"], x))

    extra, unk, offs, _, _ = bp.build_unknowns(cfg, db)
    melts = fm.setup_melts(db, extra, [{"n": {s: float(v) for s, v in zip(salts, baths[0][1])}}], unk, offs)
    m = list(melts.values())[0]
    reg, _ = bp.regional_draws(cfg, nd)
    T = cfg["T_op_C"] + 273.15
    bp._E.update(melt=m, struct=None, sdT=None, reg=reg, rdT=None, salts=salts, T=T)
    ia = salts.index("AlF3")
    print(f"[{time.time() - t0:5.0f} s] model ready: {len(unk)} liquid terms, {nd} draws, {len(baths)} baths, T_op {cfg['T_op_C']} C",
          flush=True)

    out_rows, per = [], {}
    for name, x in baths:
        W, lim = np.full(nd, np.nan), []
        for k in range(nd):
            bo.SALTS = list(m.salts); m.set_params(theta[k]); bp._E["sdT_now"] = None; bp._E["rdT_now"] = None
            dmax = max(float(x[ia]) - 0.02, 0.0)
            try:
                wv, xe, s = bp.window(m, x, salts, T, offv[k], cfg["delta_step"], cfg["bisect"], dmax)
            except Exception as e:                                   # a failed draw is reported, not hidden
                wv, s = np.nan, f"failed: {e}"
            W[k] = wv; lim.append(str(s))
        ok = np.isfinite(W)
        ww = np.where(ok, w, 0.0); ww = ww / ww.sum() if ww.sum() > 0 else ww
        mean = float(np.sum(ww * np.nan_to_num(W))); sd = float(np.sqrt(np.sum(ww * (np.nan_to_num(W) - mean) ** 2)))
        q = [wq(W[ok], ww[ok], p) for p in (0.025, 0.5, 0.975)] if ok.any() else [np.nan] * 3
        pm = float(np.sum(ww * (np.nan_to_num(W) > 0)))
        cnt = Counter()
        for k in np.flatnonzero(ok):
            cnt[lim[k]] += ww[k]
        top = cnt.most_common(1)[0][0] if cnt else ""
        per[name] = (W, np.array(lim))
        out_rows.append([name, *np.round(x, 5), round(mean, 4), round(sd, 4), *[round(v, 4) for v in q], round(pm, 3), top,
                         int((~ok).sum())])
        print(f"[{time.time() - t0:5.0f} s] {name:24s} W {mean:.3f} +- {sd:.3f}  95% [{q[0]:.3f}, {q[2]:.3f}]  "
              f"P(molten) {pm:.2f}  ends on {top}" + (f"  ({(~ok).sum()} failed)" if (~ok).any() else ""), flush=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", *salts, "W_mean", "W_sd", "W_p2.5", "W_p50", "W_p97.5", "P_molten", "limiting_solid", "n_failed"])
        wr.writerows(out_rows)
    np.savez(Path(a.out).with_suffix(".npz"), names=np.array([r[0] for r in out_rows]), salts=np.array(salts),
             W=np.array([per[r[0]][0] for r in out_rows]), lim=np.array([per[r[0]][1] for r in out_rows]), weights=w,
             config=a.config)
    print(f"wrote {a.out} and {Path(a.out).with_suffix('.npz')}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
