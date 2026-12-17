"""
Ternary ESPEI toy problem: Al-Cu-Y.

Same idea as the LiCl-KCl binary: treat Al-Cu-Y.tdb as "nature", hide two
liquid parameters, generate fake liquidus measurements from the real database,
and let ESPEI's MCMC rediscover the hidden parameters.

Mapping to the salt problem:
    window axis   : X(Y)                  (stand-in for AlF3 content)
    design ratio  : r = Cu / (Al + Cu)    (stand-in for the other salts' ratios)
    known pieces  : Al-Cu, Cu-Y, ternary  (stand-in for FactSage subsystems)
    hidden pieces : Al-Y liquid L0, L1    (the interactions we fit)

Metals, not salts: no charge balance, so any composition is valid and the
solver is well behaved.
"""
import json, os, warnings
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pycalphad import Database, equilibrium, variables as v
from pycalphad.core.utils import filter_phases, unpack_species
from espei import run_espei
from espei.utils import optimal_parameters
from espei.analysis import truncate_arrays

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent
TRUTH_TDB = BASE_DIR / "Al-Cu-Y.tdb"

OUT = Path("ESPEI_data/alcuy")
OUT.mkdir(parents=True, exist_ok=True)

COMPS = ["AL", "CU", "Y", "VA"]
truth = Database(TRUTH_TDB)
# Every phase that can form from these elements, minus CU6Y (uses a CU2 species).
PHASES = sorted(set(filter_phases(truth, unpack_species(truth, COMPS))) - {"CU6Y"})

R_DATA = [0.1, 0.2]                        # Cu/(Al+Cu) sections used for fake data
Y_DATA = np.linspace(0.002, 0.04, 8)       # X(Y) values used for fake data
T_DATA = np.arange(850, 1151, 50)          # K

SYMS = ["VV0000", "VV0001"]
TRUE_L0, TRUE_L1 = -192571.2, -46742.9     # constant parts of Al-Y liquid L0, L1
GUESS_L0, GUESS_L1 = -150000.0, -20000.0   # deliberately wrong start (never 0)


def section_conditions(r, x_y, T):
    """Point on the section Cu/(Al+Cu) = r at yttrium fraction x_y."""
    return {v.P: 101325, v.T: T, v.X("Y"): x_y, v.X("CU"): r * (1 - x_y)}


# ------------------------------------------------------------------
# Step 1: fake experiments. Liquidus points from the "true" database.
# ------------------------------------------------------------------
zpf_values, zpf_T = [], []
for r in R_DATA:
    for x_y in Y_DATA:
        eq = equilibrium(truth, COMPS, PHASES, section_conditions(r, x_y, T_DATA)).squeeze()
        for T in T_DATA:
            s = eq.sel(T=T)
            names = [str(p) for p in s.Phase.values if p]
            if "LIQUID" in names and len(names) > 1:          # liquid + some solid
                i = names.index("LIQUID")
                comp = [round(float(s.X.sel(component=c).values[i]), 4) for c in ["CU", "Y"]]
                point = [["LIQUID", ["CU", "Y"], comp]]
                point += [[p, ["CU", "Y"], [None, None]] for p in names if p != "LIQUID"]
                zpf_values.append(point)
                zpf_T.append(float(T))

phases_used = sorted({p[0] for point in zpf_values for p in point})
(OUT / "input-data").mkdir(exist_ok=True)
with open(OUT / "input-data" / "liquidus_zpf.json", "w") as f:
    json.dump({"components": ["AL", "CU", "Y", "VA"], "phases": phases_used,
               "conditions": {"P": 101325, "T": zpf_T},
               "output": "ZPF", "values": zpf_values,
               "reference": "synthetic from Al-Cu-Y.tdb", "comment": ""}, f, indent=1)
print(f"Step 1: wrote {len(zpf_values)} liquidus points involving {phases_used}")

# ------------------------------------------------------------------
# Step 2: starting database. Hide the Al-Y liquid L0 and L1 constants.
# ------------------------------------------------------------------
text = TRUTH_TDB.read_text()
old0, old1 = "-192571.2+29.03622*T", "-46742.9-.46159*T"
assert old0 in text and old1 in text, "parameter text not found -- check the TDB"
text = text.replace(old0, "VV0000+29.03622*T").replace(old1, "VV0001-.46159*T")
text += f"\nFUNCTION VV0000 298.15 {GUESS_L0}; 6000 N !\nFUNCTION VV0001 298.15 {GUESS_L1}; 6000 N !\n"
START_TDB = OUT / "start.tdb"
START_TDB.write_text(text)
print("Step 2: start.tdb written with unknowns VV0000, VV0001")

# ------------------------------------------------------------------
# Step 3: phase models, generated straight from the database.
# ------------------------------------------------------------------
phase_models = {"components": ["AL", "CU", "Y", "VA"], "phases": {}}
for name in PHASES:
    ph = truth.phases[name]
    phase_models["phases"][name] = {
        "sublattice_model": [sorted(sp.name for sp in sub) for sub in ph.constituents],
        "sublattice_site_ratios": [float(x) for x in ph.sublattices],
    }
with open(OUT / "phase_models.json", "w") as f:
    json.dump(phase_models, f, indent=1)

# ------------------------------------------------------------------
# Step 4: fit with MCMC.
# ------------------------------------------------------------------
TRACE, LNPROB = OUT / "trace.npy", OUT / "lnprob.npy"
for p in (TRACE, LNPROB):                  # ESPEI refuses to overwrite old runs
    if p.exists():
        p.unlink()

settings = {
    "system": {"phase_models": str(OUT / "phase_models.json"),
               "datasets": str(OUT / "input-data")},
    "output": {"output_db": str(OUT / "fitted.tdb"), "verbosity": 1,
               "tracefile": str(TRACE), "probfile": str(LNPROB)},
    "mcmc": {"iterations": 500, "input_db": str(START_TDB),
             "chains_per_parameter": 4, "scheduler": None,
             "data_weights": {"ZPF": 20.0},
             "prior": {"name": "normal", "loc_relative": 1.0, "scale_relative": 2.0}},
}
print("Step 4: running MCMC ...")
run_espei(settings)

trace, lnprob = truncate_arrays(np.load(TRACE), np.load(LNPROB))
best = optimal_parameters(trace, lnprob)
print(f"  L0: start {GUESS_L0:10.1f}  fitted {best[0]:10.1f}  true {TRUE_L0:10.1f}")
print(f"  L1: start {GUESS_L1:10.1f}  fitted {best[1]:10.1f}  true {TRUE_L1:10.1f}")

# ------------------------------------------------------------------
# Step 5: liquidus along one section, with a 95% credible band.
# ------------------------------------------------------------------
R_PLOT = 0.1
y_grid = np.linspace(0.002, 0.04, 15)
T_grid = np.arange(800, 1201, 5)

def liquidus_curve(dbf, params=None):
    """Lowest fully-liquid T at each X(Y) along the section."""
    T_liq = np.full(len(y_grid), np.nan)
    for j, x_y in enumerate(y_grid):
        e = equilibrium(dbf, COMPS, PHASES, section_conditions(R_PLOT, x_y, T_grid),
                        parameters=params).squeeze()
        only_liq = [[str(p) for p in e.sel(T=T).Phase.values if p] == ["LIQUID"] for T in T_grid]
        idx = np.where(only_liq)[0]
        if idx.size:
            T_liq[j] = T_grid[idx[0]]
    return T_liq

start = Database(START_TDB)
n_iter = trace.shape[1]
burn = n_iter // 2                          # discard first half as burn-in
samples = trace[:, burn::7, :].reshape(-1, 2)
pick = np.random.default_rng(0).choice(len(samples), min(20, len(samples)), replace=False)
T_samples = np.array([liquidus_curve(start, dict(zip(SYMS, samples[i]))) for i in pick])
lo, hi = np.nanpercentile(T_samples, [2.5, 97.5], axis=0)

fig, ax = plt.subplots()
ax.fill_between(y_grid, lo, hi, color="tab:blue", alpha=0.15)
ax.plot(y_grid, lo, "k--", lw=1)
ax.plot(y_grid, hi, "k--", lw=1, label="95% credible band")
ax.plot(y_grid, liquidus_curve(truth), "k-", label="truth")
ax.plot(y_grid, liquidus_curve(start), color="tab:red", label="start guess")
ax.plot(y_grid, liquidus_curve(start, dict(zip(SYMS, best))), color="tab:blue", label="ESPEI fit")

# data points that came from this section (liquid composition, so near but not exactly on it)
on_section = [(pt[0][2][1], T) for pt, T in zip(zpf_values, zpf_T)
              if abs(pt[0][2][0] / (1 - pt[0][2][1]) - R_PLOT) < 0.03]
if on_section:
    ax.scatter(*zip(*on_section), c="k", marker="x", label="fake data (near section)")

ax.set_xlabel("X(Y)"); ax.set_ylabel("Liquidus T (K)")
ax.set_title(f"Al-Cu-Y liquidus, section Cu/(Al+Cu) = {R_PLOT}")
ax.legend(fontsize=8)
fig.savefig(OUT / "liquidus_fit.png", dpi=150)
print(f"Step 5: saved {OUT / 'liquidus_fit.png'}")
