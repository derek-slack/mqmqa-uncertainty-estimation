"""Exploration-heavier batch proposal from a bo_pool ensemble (post-hoc; does not modify bo_pool.py).

Three knobs, each attacking one reason the default batch clusters:
  --temper  tau in (0,1]: weights w**tau, which raises the ESS and spreads the posterior (1 = off)
  --sig-struct, --ell : structural-error sd (in W units) that grows with distance from measured
                        compositions: s_struct(x) = sig * sqrt(1 - exp(-d^2 / ell^2)).
                        Captures model error the theta/offv draws don't (DTA residuals, Cl side).
  --dmin    hard minimum composition distance between batch members (and from measured points)
Batch: n_ts Thompson slots (tempered draw, argmax over the eligible set), then greedy UCB slots
where each chosen point is added to the 'measured' set, so later picks are pushed away from it.

usage:
  python -m mqmqa_uq.optimization.explore_propose --run bo_runs/bo13_clK_phys --measured logs/multi_our_dta_all.csv [--wt] \
      --temper 0.5 --sig-struct 0.03 --ell 0.06 --beta 2 --dmin 0.05 --n-ts 2 --n-ucb 3
"""
import argparse, numpy as np
from mqmqa_uq._cli import api

MW = {"KF": 58.097, "NaF": 41.988, "AlF3": 83.977, "LiF": 25.939, "NaCl": 58.443, "MgF2": 62.302}






def dist_to(Y):
    if len(Y) == 0: return np.full(len(P), np.inf)
    return np.sqrt(((P[:, None, :] - Y[None]) ** 2).sum(-1)).min(1)

def s_eff(Y):
    d = dist_to(Y); fs = 1 - np.exp(-np.where(np.isinf(d), np.inf, d) ** 2 / a.ell ** 2)
    return np.sqrt(s_par ** 2 + a.sig_struct ** 2 * fs), d

def ok(Y):  # eligible and at least dmin from Y
    return eligible & (dist_to(Y) >= a.dmin) & ~np.isin(np.arange(len(P)), chosen)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--measured", help="CSV with one column per salt (mole fractions, or wt with --wt)")
    ap.add_argument("--wt", action="store_true", help="measured CSV is in wt%% / mass fractions")
    ap.add_argument("--temper", type=float, default=0.5)
    ap.add_argument("--sig-struct", type=float, default=0.03)
    ap.add_argument("--ell", type=float, default=0.06)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--dmin", type=float, default=0.05)
    ap.add_argument("--pmin", type=float, default=0.7, help="min weighted P(molten at T_op)")
    ap.add_argument("--n-ts", type=int, default=2)
    ap.add_argument("--n-ucb", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def _run(_args):
    global P, Y, a, chosen, eligible, s_par
    a = _args
    rng = np.random.default_rng(a.seed)
    z = np.load(f"{a.run}/ensemble.npz", allow_pickle=True)
    w = np.load(f"{a.run}/weights.npy").astype(float); w /= w.sum()
    salts = [str(s) for s in z["salts"]]; P = np.asarray(z["pool"], float)
    W = np.asarray(z["W_adj"] if "W_adj" in z else z["W"], float)       # (n_draws, n_pool)
    molten = np.isfinite(W) & (W > 0); W0 = np.nan_to_num(W, nan=0.0)
    ess = lambda v: 1.0 / np.sum(v ** 2)
    wt = w ** a.temper; wt /= wt.sum()
    print(f"draws {len(w)} | ESS {ess(w):.1f} -> {ess(wt):.1f} with temper {a.temper}")
    m = wt @ W0; s_par = np.sqrt(np.maximum(wt @ (W0 - m) ** 2, 0)); pm = wt @ molten
    eligible = pm >= a.pmin
    print(f"pool {len(P)} | eligible (P(molten) >= {a.pmin}) {eligible.sum()}")
    X = np.zeros((0, len(salts)))
    if a.measured:
        import csv
        with open(a.measured) as f:
            rows = list(csv.DictReader(f))
        miss = [s for s in salts if s not in rows[0]]
        if miss: print(f"WARNING: measured CSV lacks {miss}; treated as 0")
        X = np.array([[float(r.get(s) or 0) for s in salts] for r in rows])
        if a.wt: X = X / np.array([MW.get(s, np.nan) for s in salts])
        X = X[X.sum(1) > 0]; X /= X.sum(1, keepdims=True)
        print(f"measured compositions: {len(X)}")
    chosen, tags = [], []
    for _ in range(a.n_ts):
        j = rng.choice(len(wt), p=wt); mask = ok(np.vstack([X, P[chosen]]) if chosen else X)
        if not mask.any(): break
        i = int(np.argmax(np.where(mask, W0[j], -np.inf))); chosen.append(i); tags.append(f"Thompson draw {j}")
    for _ in range(a.n_ucb):
        Y = np.vstack([X, P[chosen]]) if chosen else X
        se, _ = s_eff(Y); mask = ok(Y)
        if not mask.any(): break
        sc = np.where(mask, m + a.beta * se, -np.inf); i = int(np.argmax(sc))
        chosen.append(i); tags.append(f"UCB (mean {m[i]:.3f}, sd_eff {se[i]:.3f})")
    se, dmeas = s_eff(X)
    print("\nproposed batch:")
    for k, (i, t) in enumerate(zip(chosen, tags)):
        others = [c for c in chosen if c != i]
        dbat = dist_to(P[others])[i] if others else np.nan
        print("   " + " ".join(f"{s} {P[i, j]:.3f}" for j, s in enumerate(salts))
              + f" | W {m[i]:.3f} sd_par {s_par[i]:.3f} sd_eff {se[i]:.3f} P(molten) {pm[i]:.2f}"
              + f" | d_meas {dmeas[i]:.3f} d_batch {dbat:.3f}  [{t}]")
    B = P[chosen]
    if len(B) > 1:
        dd = np.sqrt(((B[:, None] - B[None]) ** 2).sum(-1)); print(f"\nbatch spread: min pairwise d {dd[np.triu_indices(len(B), 1)].min():.3f}")
    print("ranges in batch: " + ", ".join(f"{s} {B[:, j].min():.3f}-{B[:, j].max():.3f}" for j, s in enumerate(salts)))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
