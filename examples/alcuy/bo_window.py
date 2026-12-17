"""
One round of Bayesian optimization for the liquid operating window, Al-Cu-Y toy.

Framing (salt analog in brackets):
    fixed component   : Cu fraction c                [NaCl fraction]
    across the line   : Al <-> Y at fixed c           [the other salts]
    window axis       : X(Y)                          [AlF3 content]
    operating temp    : T_OP                          [620-651 C; the lowest T is the binding one]
    objective         : W(c) = width in X(Y) of the fully-liquid region at T_OP
    hidden parameters : Al-Y liquid L0, L1 constants  [unknown interactions]

Loop:
    1. start from a SPARSE set of liquidus measurements
    2. fit with ESPEI MCMC                    -> posterior samples of (L0, L1)
    3. push each sample through W(c)          -> W(c) with a 95% credible band
    4. acquisition:
         c_next : argmax of UCB on W(c)         (most promising, or most uncertain, c)
         x_next : at c_next, the X(Y) where samples disagree most about liquid vs solid
    5. "run the experiment" with the truth database: measure the liquidus there
    6. refit and compare before vs after
"""
import json, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycalphad import Database, equilibrium, variables as v
from pycalphad.core.utils import filter_phases, unpack_species
from espei import run_espei
from espei.utils import optimal_parameters
from espei.analysis import truncate_arrays

warnings.filterwarnings("ignore")
import logging
logging.getLogger("espei").setLevel(logging.WARNING)

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TRUTH_TDB = BASE_DIR / "Al-Cu-Y.tdb"
OUT = Path("ESPEI_data/alcuy_bo")
OUT.mkdir(parents=True, exist_ok=True)

COMPS = ["AL", "CU", "Y", "VA"]
truth = Database(TRUTH_TDB)
PHASES = sorted(set(filter_phases(truth, unpack_species(truth, COMPS))) - {"CU6Y"})

T_OP = 900.0                                   # operating temperature (K)
C_GRID = np.linspace(0.0, 0.25, 11)            # fixed-component (Cu) fractions to evaluate
XY_GRID = np.linspace(0.0005, 0.035, 70)       # window axis X(Y)
T_SCAN = np.arange(820, 1251, 2)               # temperature scan used to "measure" a liquidus

# Sparse starting design: 2 x 2 corners of the region, 4 experiments.
INITIAL_EXPERIMENTS = [(0.05, 0.010), (0.05, 0.030), (0.20, 0.010), (0.20, 0.030)]

SYMS = ["VV0000", "VV0001"]
TRUE_L0, TRUE_L1 = -192571.2, -46742.9
GUESS_L0, GUESS_L1 = -150000.0, -20000.0

MCMC_ITERATIONS = 600
N_POSTERIOR = 20                               # samples pushed through W(c) per round
KAPPA = 2.0                                    # UCB exploration weight
STUCK_TOL = 50.0                               # drop walkers this far below the best lnprob


def cu(c):
    """pycalphad dislikes an exactly-zero mole fraction condition."""
    return max(c, 1e-5)


# ------------------------------------------------------------------
# The "experiment": measure the liquidus of one bulk composition
# ------------------------------------------------------------------
def measure_liquidus(c, x_y):
    """Cool a melt of (c, x_y) and report where solid first appears.
    Returns one ESPEI ZPF point (liquid + primary solid(s)) and its T, or None."""
    e = equilibrium(truth, COMPS, PHASES,
                    {v.P: 101325, v.T: T_SCAN, v.X("CU"): cu(c), v.X("Y"): x_y}).squeeze()
    phase_sets = [[str(p) for p in e.sel(T=T).Phase.values if p] for T in T_SCAN]
    liquid_only = [ps == ["LIQUID"] for ps in phase_sets]
    if not any(liquid_only) or liquid_only[0]:
        return None                            # liquidus outside the scan range
    i = int(np.argmax(liquid_only)) - 1        # last T with a solid present
    s = e.sel(T=T_SCAN[i])
    names = phase_sets[i]
    j = names.index("LIQUID")
    comp = [round(float(s.X.sel(component=el).values[j]), 5) for el in ["CU", "Y"]]
    point = [["LIQUID", ["CU", "Y"], comp]]
    point += [[p, ["CU", "Y"], [None, None]] for p in names if p != "LIQUID"]
    return point, float(T_SCAN[i])


# ------------------------------------------------------------------
# Fit: ESPEI MCMC on the current data
# ------------------------------------------------------------------
def write_start_db():
    text = TRUTH_TDB.read_text()
    old0, old1 = "-192571.2+29.03622*T", "-46742.9-.46159*T"
    assert old0 in text and old1 in text, "parameter text not found -- check the TDB"
    text = text.replace(old0, "VV0000+29.03622*T").replace(old1, "VV0001-.46159*T")
    text += f"\nFUNCTION VV0000 298.15 {GUESS_L0}; 6000 N !\nFUNCTION VV0001 298.15 {GUESS_L1}; 6000 N !\n"
    path = OUT / "start.tdb"
    path.write_text(text)
    return path


def write_phase_models():
    pm = {"components": ["AL", "CU", "Y", "VA"], "phases": {}}
    for name in PHASES:
        ph = truth.phases[name]
        pm["phases"][name] = {
            "sublattice_model": [sorted(sp.name for sp in sub) for sub in ph.constituents],
            "sublattice_site_ratios": [float(x) for x in ph.sublattices]}
    path = OUT / "phase_models.json"
    path.write_text(json.dumps(pm, indent=1))
    return path


def fit(points, temps, tag, start_db, phase_models):
    data_dir = OUT / f"data_{tag}"
    data_dir.mkdir(exist_ok=True)
    phases_used = sorted({p[0] for pt in points for p in pt})
    (data_dir / "liquidus_zpf.json").write_text(json.dumps(
        {"components": ["AL", "CU", "Y", "VA"], "phases": phases_used,
         "conditions": {"P": 101325, "T": temps}, "output": "ZPF", "values": points,
         "reference": "synthetic", "comment": ""}, indent=1))
    trace_f, prob_f = OUT / f"trace_{tag}.npy", OUT / f"lnprob_{tag}.npy"
    for f in (trace_f, prob_f):
        if f.exists():
            f.unlink()
    run_espei({
        "system": {"phase_models": str(phase_models), "datasets": str(data_dir)},
        "output": {"output_db": str(OUT / f"fitted_{tag}.tdb"), "verbosity": 1,
                   "tracefile": str(trace_f), "probfile": str(prob_f)},
        "mcmc": {"iterations": MCMC_ITERATIONS, "input_db": str(start_db),
                 "chains_per_parameter": 8, "scheduler": None,
                 "data_weights": {"ZPF": 5.0},
                 "chain_std_deviation":0.5,
                 "prior": {"name": "normal", "loc_relative": 1.0, "scale_relative": 2.0}}})
    trace, lnprob = truncate_arrays(np.load(trace_f), np.load(prob_f))
    best = optimal_parameters(trace, lnprob)

    # posterior samples: second half, thinned, stuck walkers dropped
    final = lnprob[:, -1]
    print(f"[{tag}] final lnprob per walker: {np.round(final, 1)}")
    good = final > final.max() - STUCK_TOL
    if good.sum() < 3:                        # too few left: keep everything, but say so
        print(f"[{tag}] warning: only {good.sum()} walkers near the best -- chains may not have converged")
        good[:] = True
    burn = trace.shape[1] // 2
    samples = trace[good, burn::5, :].reshape(-1, 2)
    print(f"[{tag}] kept {good.sum()}/{len(good)} walkers, {len(samples)} samples; "
          f"best L0={best[0]:.0f} L1={best[1]:.0f}  (true {TRUE_L0:.0f}, {TRUE_L1:.0f})")
    return best, samples


# ------------------------------------------------------------------
# Objective: liquid window W(c) at T_OP
# ------------------------------------------------------------------
def liquid_masks(dbf, params=None):
    """(len(C_GRID), len(XY_GRID)) boolean: fully liquid at T_OP?"""
    masks = np.zeros((len(C_GRID), len(XY_GRID)), dtype=bool)
    for i, c in enumerate(C_GRID):
        e = equilibrium(dbf, COMPS, PHASES,
                        {v.P: 101325, v.T: T_OP, v.X("CU"): cu(c), v.X("Y"): XY_GRID},
                        parameters=params).squeeze()
        ph = e.Phase.values                              # (X_Y, vertex)
        n_phases = (ph != "").sum(axis=-1)
        masks[i] = (n_phases == 1) & (ph[:, 0] == "LIQUID")
    return masks


def widths(masks):
    return masks.sum(axis=-1) * (XY_GRID[1] - XY_GRID[0])


def posterior_windows(start_db, samples, rng):
    pick = rng.choice(len(samples), min(N_POSTERIOR, len(samples)), replace=False)
    return np.array([liquid_masks(start_db, dict(zip(SYMS, samples[k]))) for k in pick])


# ------------------------------------------------------------------
# Acquisition
# ------------------------------------------------------------------
def choose_next(masks_post):
    W = widths(masks_post)                               # (n_samples, n_c)
    ucb = W.mean(0) + KAPPA * W.std(0)
    ic = int(np.argmax(ucb))
    p_liq = masks_post[:, ic, :].mean(0)                 # fraction of samples saying "liquid"
    disagreement = p_liq * (1 - p_liq)                   # peaks at a 50/50 split
    ix = int(np.argmax(disagreement))
    return C_GRID[ic], XY_GRID[ix], ucb, disagreement


# ------------------------------------------------------------------
# Run: round 0 (sparse data) -> one BO step -> round 1
# ------------------------------------------------------------------
rng = np.random.default_rng(0)
start_db_path = write_start_db()
pm_path = write_phase_models()
start_db = Database(start_db_path)

points, temps, experiments = [], [], []
for c, x_y in INITIAL_EXPERIMENTS:
    m = measure_liquidus(c, x_y)
    if m:
        points.append(m[0]); temps.append(m[1]); experiments.append((c, x_y))
print(f"Initial design: {len(points)} experiments")

W_true = widths(liquid_masks(truth))
rounds = []
for rnd in range(2):                                     # round 0, then round 1 after one BO step
    best, samples = fit(points, temps, f"r{rnd}", start_db_path, pm_path)
    masks_post = posterior_windows(start_db, samples, rng)
    W_post = widths(masks_post)
    W_best = widths(liquid_masks(start_db, dict(zip(SYMS, best))))
    rounds.append({"W_post": W_post, "W_best": W_best, "experiments": list(experiments)})
    print(f"[r{rnd}] mean 95% band width of W(c): "
          f"{np.mean(np.diff(np.percentile(W_post, [2.5, 97.5], axis=0), axis=0)):.4f}")

    if rnd == 0:
        c_next, x_next, ucb, dis = choose_next(masks_post)
        rounds[-1].update({"ucb": ucb, "next": (c_next, x_next)})
        print(f"BO picks next experiment: Cu = {c_next:.3f}, X(Y) = {x_next:.4f}")
        m = measure_liquidus(c_next, x_next)
        if m is None:
            raise RuntimeError("chosen experiment has no liquidus in scan range")
        points.append(m[0]); temps.append(m[1]); experiments.append((c_next, x_next))
        print(f"  measured liquidus at {m[1]:.0f} K with {[p[0] for p in m[0][1:]]}")

# ------------------------------------------------------------------
# Plot: W(c) before and after the BO experiment
# ------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, rd, title in zip(axs, rounds, ["Round 0: 4 sparse experiments", "Round 1: + 1 BO experiment"]):
    lo, hi = np.percentile(rd["W_post"], [2.5, 97.5], axis=0)
    ax.fill_between(C_GRID, lo, hi, color="tab:blue", alpha=0.2, label="95% credible band")
    ax.plot(C_GRID, rd["W_post"].mean(0), color="tab:blue", label="posterior mean")
    ax.plot(C_GRID, W_true, "k-", lw=2, label="truth")
    if "ucb" in rd:
        ax.plot(C_GRID, rd["ucb"], ":", color="tab:orange", label=f"UCB (kappa={KAPPA})")
        ax.axvline(rd["next"][0], color="tab:orange", lw=1)
    for c, _ in rd["experiments"]:
        ax.plot(c, 0, "kx", ms=8, clip_on=False)
    ax.set_title(title); ax.set_xlabel("Cu fraction (fixed component)")
axs[0].set_ylabel(f"liquid window width in X(Y) at {T_OP:.0f} K")
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "window_bo.png", dpi=150)
print(f"saved {OUT / 'window_bo.png'}")
