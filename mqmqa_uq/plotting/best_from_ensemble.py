#!/usr/bin/env python3
"""
best_from_ensemble.py - the best pool composition of one or more finished bo_pool ensembles (e.g. map1_F, map2_Cl),
with its window uncertainty taken directly from the ensemble's draws (weighted by bo_runs/<tag>/weights.npy if present).
No recomputation. Writes the named_windows.py column layout, so plot_window_comparison.py can draw it.

    python -m mqmqa_uq.plotting.best_from_ensemble --pick "Best fluoride=bo_config_map1_F.yaml" \
        "Best chloride=bo_config_map2_Cl.yaml:chloride" --out logs/meeting_best.csv

':chloride' restricts that pick to pool points containing NaCl/KCl/LiCl; ':chloride>=0.05' to points with at least
5 mol% total chloride; ':idx=211' takes that pool point explicitly (otherwise the best "chloride" point can be a fluoride bath with a trace of chloride). Ranking is by weighted mean W; the top 5
of each ensemble are printed (mole and weight %) so the choice can be checked.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

MW = {"LiF": 25.939, "NaF": 41.988, "KF": 58.097, "AlF3": 83.977, "MgF2": 62.302,
      "LiCl": 42.394, "NaCl": 58.443, "KCl": 74.551, "MgCl2": 95.211}


def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]); c = (c - 0.5 * w[o]) / c[-1]
    return float(np.interp(q, c, v[o]))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", nargs="+", required=True, help='"Label=config.yaml[:chloride]"')
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    rows, allsalts = [], []
    for spec in a.pick:
        label, rest = spec.split("=", 1)
        cfgp, _, flt = rest.partition(":")
        tag = yaml.safe_load(open(cfgp)).get("tag", "bo1")
        run = (workdir() / "bo_runs") / tag
        z = np.load(run / "ensemble.npz", allow_pickle=True)
        salts = [str(s) for s in z["salts"]]; pool, W, lim = z["pool"], z["W"], z["limiting"]
        nd = W.shape[0]
        w = np.load(run / "weights.npy").astype(float) if (run / "weights.npy").exists() else np.ones(nd)
        w = w / w.sum()
        ok = np.isfinite(W)
        ww = np.where(ok, w[:, None], 0.0); ws = ww.sum(0)
        mean = np.where(ws > 0, (ww * np.nan_to_num(W)).sum(0) / np.where(ws > 0, ws, 1), -1.0)
        cand = np.ones(len(pool), bool)
        opts = [o for o in flt.split(":") if o]
        idx = next((int(o.split("=", 1)[1]) for o in opts if o.startswith("idx=")), None)
        clopt = next((o for o in opts if o.startswith("chloride")), None)
        if clopt:
            cmin = float(clopt.split(">=", 1)[1]) if ">=" in clopt else 1e-3
            ci = [salts.index(c) for c in ("NaCl", "KCl", "LiCl") if c in salts]
            cl = pool[:, ci].sum(1) if ci else np.zeros(len(pool))
            cand = cl >= cmin
            print(f"\n{label}: chloride mole fraction in pool: min {cl.min():.3f}, median {np.median(cl):.3f}, max {cl.max():.3f}; "
                  f"{cand.sum()} points with >= {cmin}")
        cand &= ok.mean(0) >= 0.8
        order = [j for j in np.argsort(-mean) if cand[j]]
        print(f"\n{label}: {cfgp} (tag {tag}), {nd} draws, {len(pool)} pool points"
              f"{' (weights.npy)' if (run / 'weights.npy').exists() else ''}; top 5 by mean W:")
        for j in order[:5]:
            m = pool[j] * np.array([MW.get(s, 1.0) for s in salts]); wt = 100 * m / m.sum()
            q = [wq(W[ok[:, j], j], w[ok[:, j]], p) for p in (0.025, 0.975)]
            print(f"   #{j:5d} W {mean[j]:.3f} [{q[0]:.3f}, {q[1]:.3f}]  mol: " +
                  ", ".join(f"{s} {v:.3f}" for s, v in zip(salts, pool[j]) if v > 1e-4) +
                  "   wt%: " + ", ".join(f"{s} {v:.1f}" for s, v in zip(salts, wt) if v > 0.05))
        if idx is not None:
            j = idx; print(f"   using pool point #{j} (idx=): W {mean[j]:.3f}")
        elif not order:
            print("   no pool point passes the filter: skipped"); continue
        else:
            j = order[0]
        okj = ok[:, j]; wj = w[okj] / w[okj].sum()
        q = [wq(W[okj, j], wj, p) for p in (0.025, 0.5, 0.975)]
        cnt = Counter()
        for k in np.flatnonzero(okj):
            cnt[str(lim[k, j])] += w[k]
        sd = float(np.sqrt(np.sum(wj * (W[okj, j] - mean[j]) ** 2)))
        rows.append((label, dict(zip(salts, pool[j])), mean[j], sd, q, cnt.most_common(1)[0][0], int((~okj).sum())))
        allsalts += [s for s in salts if s not in allsalts]
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", *allsalts, "W_mean", "W_sd", "W_p2.5", "W_p50", "W_p97.5", "limiting_solid", "n_failed"])
        for label, x, m, sd, q, top, nf in rows:
            wr.writerow([label, *(round(float(x.get(s, 0.0)), 5) for s in allsalts), round(m, 4), round(sd, 4),
                         *(round(v, 4) for v in q), top, nf])
    print(f"\nwrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()