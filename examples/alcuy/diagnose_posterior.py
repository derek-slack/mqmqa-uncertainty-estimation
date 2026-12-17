"""
Diagnostic: is the posterior lopsided?

Hypothesis being tested
    The best fit (posterior mode) is near the truth, but most posterior samples
    sit on a tolerant "plateau" to one side. So the posterior MEAN and the 95%
    band are biased toward a narrower window, even though the best fit is right.

Uses only files saved by bo_showcase.py -- no refitting:
    OUT/trace_<TAG>.npy, OUT/lnprob_<TAG>.npy   MCMC chains
    OUT/data_<TAG>/                               the data that fit used
    OUT/start.tdb                                 start database (VV0000, VV0001)
    OUT/summary.json                              the pruned phase list

What it reports
    1. log-likelihood of: truth, best fit, posterior mean   (data only, no prior)
    2. where the truth falls inside the posterior samples  (percentiles, lnlike rank)
    3. W(c) from: truth, best fit, posterior mean, and the 95% band of samples
Figures (in OUT/figures):
    diag_window.png       W(c): truth vs best fit vs posterior mean/band
    diag_parameters.png   posterior samples, colored by log-likelihood, with truth/best

Expected if the hypothesis is right:
    * lnlike(truth) ~= lnlike(best) >> lnlike(posterior mean)
    * truth sits near an edge of the sample cloud (extreme percentile)
    * W from the best fit ~ truth, while the posterior mean lies below it

Runtime: ~N_DIAG x 11 equilibrium solves, serial. A few minutes.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycalphad import Database, Model, equilibrium, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from espei.utils import optimal_parameters
from espei.analysis import truncate_arrays
from espei.error_functions.context import setup_context
from espei.datasets import load_datasets, recursive_glob

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Settings -- must match bo_showcase.py
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TRUTH_TDB = BASE_DIR.parent / "espei_ternary" / "Al-Cu-Y.tdb"
OUT = BASE_DIR / "ESPEI_data" / "alcuy_bo_showcase"
FIG = OUT / "figures"

TAG = "bo06"                       # which fit to diagnose ("bo00".."bo06", "factorial")
ZPF_WEIGHT = 20.0                  # the weight that fit used
N_DIAG = 24                        # posterior samples pushed through W(c)
STUCK_TOL = 50.0

COMPS = ["AL", "CU", "Y", "VA"]
SYMS = ["VV0000", "VV0001"]
TRUE = np.array([-192571.2, -46742.9])
T_OP = 900.0
C_GRID = np.linspace(0.0, 0.25, 11)
XY_GRID = np.linspace(0.0005, 0.035, 50)

RNG = np.random.default_rng(1)


def cu(c):
    return max(c, 1e-5)


# ----------------------------------------------------------------------
# Load saved results
# ----------------------------------------------------------------------
t_start = time.time()
FIG.mkdir(parents=True, exist_ok=True)
PHASES = json.loads((OUT / "summary.json").read_text())["phases"]
trace, lnprob = truncate_arrays(np.load(OUT / f"trace_{TAG}.npy"),
                                np.load(OUT / f"lnprob_{TAG}.npy"))
best = optimal_parameters(trace, lnprob)

final = lnprob[:, -1]
good = final > final.max() - STUCK_TOL
if good.sum() < 3:
    good[:] = True
burn = trace.shape[1] // 2
samples = trace[good, burn::5, :].reshape(-1, 2)
post_mean = samples.mean(axis=0)
print(f"[{TAG}] {trace.shape[0]} walkers x {trace.shape[1]} iterations | "
      f"{len(samples)} posterior samples | phases: {PHASES}")

# ----------------------------------------------------------------------
# 1. Likelihood (data only) at truth, best fit, posterior mean
# ----------------------------------------------------------------------
start = Database(OUT / "start.tdb")
datasets = load_datasets(sorted(recursive_glob(str(OUT / f"data_{TAG}"), "*.json")))
assert len(datasets) > 0, f"no datasets found in {OUT / f'data_{TAG}'}"
ctx = setup_context(start, datasets, data_weights={"ZPF": ZPF_WEIGHT})


def lnlike(p):
    return float(sum(r.get_likelihood(np.asarray(p, dtype=float)) for r in ctx["residual_objs"]))


ll_truth, ll_best, ll_mean = lnlike(TRUE), lnlike(best), lnlike(post_mean)
print("\n1. log-likelihood (data only, higher is better)")
print(f"   truth           {ll_truth:10.2f}   at L0={TRUE[0]:.0f}, L1={TRUE[1]:.0f}")
print(f"   best fit        {ll_best:10.2f}   at L0={best[0]:.0f}, L1={best[1]:.0f}")
print(f"   posterior mean  {ll_mean:10.2f}   at L0={post_mean[0]:.0f}, L1={post_mean[1]:.0f}")

# ----------------------------------------------------------------------
# 2. Where does the truth sit inside the posterior?
# ----------------------------------------------------------------------
pick = samples[RNG.choice(len(samples), min(N_DIAG, len(samples)), replace=False)]
ll_samples = np.array([lnlike(s) for s in pick])
pct_L0 = 100 * np.mean(samples[:, 0] < TRUE[0])
pct_L1 = 100 * np.mean(samples[:, 1] < TRUE[1])
rank = 100 * np.mean(ll_samples < ll_truth)
print("\n2. truth relative to the posterior samples")
print(f"   truth L0 is at the {pct_L0:5.1f}th percentile of samples")
print(f"   truth L1 is at the {pct_L1:5.1f}th percentile of samples")
print(f"   truth fits better than {rank:5.1f}% of the samples")
print(f"   sample lnlike range: {ll_samples.min():.2f} .. {ll_samples.max():.2f} "
      f"(median {np.median(ll_samples):.2f})")

# ----------------------------------------------------------------------
# 3. W(c) from truth, best fit, posterior mean, and posterior samples
# ----------------------------------------------------------------------
STATE_VARS = sorted([v.N, v.P, v.T], key=str)
truth = Database(TRUTH_TDB)
TRUTH_MODELS = {ph: Model(truth, COMPS, ph) for ph in PHASES}
TRUTH_PRF = PhaseRecordFactory(truth, COMPS, STATE_VARS, TRUTH_MODELS)
START_MODELS = {ph: Model(start, COMPS, ph, parameters=SYMS) for ph in PHASES}
START_PRF = PhaseRecordFactory(start, COMPS, STATE_VARS, START_MODELS,
                               parameters={s: 0.0 for s in SYMS})


def window_width(params=None):
    W = np.zeros(len(C_GRID))
    for i, c in enumerate(C_GRID):
        conds = {v.P: 101325, v.T: T_OP, v.X("CU"): cu(c), v.X("Y"): XY_GRID}
        if params is None:
            e = equilibrium(truth, COMPS, PHASES, conds,
                            model=TRUTH_MODELS, phase_records=TRUTH_PRF).squeeze()
        else:
            e = equilibrium(start, COMPS, PHASES, conds, model=START_MODELS,
                            phase_records=START_PRF,
                            parameters=dict(zip(SYMS, params))).squeeze()
        ph = e.Phase.values
        liq = ((ph != "").sum(axis=-1) == 1) & (ph[:, 0] == "LIQUID")
        W[i] = liq.sum() * (XY_GRID[1] - XY_GRID[0])
    return W


print("\n3. computing W(c) ...")
W_true = window_width()
W_best = window_width(best)
W_meanpar = window_width(post_mean)
W_samples = np.array([window_width(s) for s in pick])
lo, hi = np.percentile(W_samples, [2.5, 97.5], axis=0)
W_postmean = W_samples.mean(axis=0)
i_opt = int(np.argmax(W_true))
W_true_via_start = window_width(TRUE)
e_plain = equilibrium(start, COMPS, PHASES,
                      {v.P: 101325, v.T: T_OP, v.X("CU"): cu(C_GRID[i_opt]), v.X("Y"): XY_GRID},
                      parameters=dict(zip(SYMS, TRUE))).squeeze()
ph = e_plain.Phase.values
W_plain = (((ph != "").sum(-1) == 1) & (ph[:, 0] == "LIQUID")).sum() * (XY_GRID[1] - XY_GRID[0])
print(f"W at optimum: truth db {W_true[i_opt]:.4f} | start db @ true params, "
      f"compiled once {W_true_via_start[i_opt]:.4f} | start db @ true params, plain {W_plain:.4f}")
print(f"   at the true optimum (Cu = {C_GRID[i_opt]:.3f}):")
print(f"     truth                      W = {W_true[i_opt]:.4f}")
print(f"     best fit                   W = {W_best[i_opt]:.4f}")
print(f"     posterior mean of W        W = {W_postmean[i_opt]:.4f}   (what the BO plots show)")
print(f"     W at mean parameters       W = {W_meanpar[i_opt]:.4f}")
print(f"     95% band                   {lo[i_opt]:.4f} .. {hi[i_opt]:.4f}")

# ----------------------------------------------------------------------
# Verdict
# ----------------------------------------------------------------------
print("\nVERDICT")
near_mode = abs(ll_truth - ll_best) < 2.0
best_ok = abs(W_best[i_opt] - W_true[i_opt]) < abs(W_postmean[i_opt] - W_true[i_opt])
edge = min(pct_L0, 100 - pct_L0) < 10 or min(pct_L1, 100 - pct_L1) < 10
print(f"   truth fits about as well as the best fit:   {near_mode}")
print(f"   best-fit W closer to truth than mean W:     {best_ok}")
print(f"   truth near an edge of the sample cloud:     {edge}")
if near_mode and best_ok and edge:
    print("   -> Lopsided posterior. Best fit is right; samples sit on a plateau.")
    print("      Fix: raise ZPF_WEIGHT (tighter tolerance) for noise-free data.")
elif ll_truth > ll_best + 2.0:
    print("   -> Truth fits clearly better than anything the sampler found.")
    print("      Sampling problem: run longer / start fresh / spread walkers wider.")
else:
    print("   -> Mixed result; look at the two figures.")

# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.fill_between(C_GRID, lo, hi, color="tab:blue", alpha=0.25, label="95% band (samples)")
ax.plot(C_GRID, W_postmean, color="tab:blue", label="posterior mean of W")
ax.plot(C_GRID, W_best, "--", color="tab:green", lw=2, label="best fit (mode)")
ax.plot(C_GRID, W_true, "k-", lw=2, label="truth")
ax.set_xlabel("Cu fraction"); ax.set_ylabel(f"liquid window width at {T_OP:.0f} K")
ax.set_title(f"{TAG}: best fit vs. posterior mean")
ax.set_ylim(bottom=0); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "diag_window.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5))
bg = samples[RNG.choice(len(samples), min(600, len(samples)), replace=False)]
ax.scatter(bg[:, 0], bg[:, 1], s=5, color="0.7", alpha=0.5, label="posterior samples")
sc = ax.scatter(pick[:, 0], pick[:, 1], c=ll_samples, cmap="viridis", s=40,
                edgecolors="k", label="scored samples")
fig.colorbar(sc, ax=ax, label="log-likelihood (data only)")
ax.plot(*TRUE, "*", color="red", ms=18, mec="k", label=f"truth ({ll_truth:.1f})")
ax.plot(*best, "X", color="lime", ms=12, mec="k", label=f"best fit ({ll_best:.1f})")
ax.plot(*post_mean, "o", color="orange", ms=10, mec="k", label=f"posterior mean ({ll_mean:.1f})")
ax.set_xlabel("L0 (Al-Y liquid)"); ax.set_ylabel("L1 (Al-Y liquid)")
ax.set_title(f"{TAG}: where the truth sits in the posterior")
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "diag_parameters.png", dpi=150); plt.close(fig)

print(f"\nfigures: {FIG / 'diag_window.png'}, {FIG / 'diag_parameters.png'}"
      f"  |  {(time.time() - t_start) / 60:.1f} min")