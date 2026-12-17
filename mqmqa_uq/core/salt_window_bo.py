#!/usr/bin/env python3
"""
salt_window_bo.py - Bayesian optimization of the liquid window of the six-salt mixture
KF-NaF-AlF3-LiF-NaCl-MgF2, with uncertainty, using the salt database (MQMQA liquid).

Built from the Al-Cu-Y showcase (bo_showcase), with these changes:
    * liquid / solid decisions use DRIVING FORCES with liquid-only calculations: a composition is fully
      liquid at T when no solid has a positive driving force against the liquid. pycalphad's multiphase
      solver fails silently in the AlF3-rich region, so it is never used here.
    * failed calculations are COUNTED and reported (never silently read as "solid")
    * 120 posterior samples by default (95% bands from 24 samples are just min/max)
    * no walkers are dropped (the posterior is not reshaped by hand)
    * liquidus temperatures are interpolated to the zero crossing (no grid bias)
    * the "experiment" is a real measurement: you add it to measurements.csv

Composition: the five other salts in fixed RATIOS c (the operating composition) and the AlF3 fraction x
(the depletion axis, X_RANGE). Bounds (BOUNDS) apply to the whole mixture, e.g. KF <= 0.22.
Objective: W(c) = width of the AlF3 range that is fully liquid at T_OP.

Unknowns theta: coefficients with priors. By default the unassessed MgF2-AlF3 liquid interaction
(EXTRA_TERMS, inserted into the model with wide priors), like L0/L1 in the showcase. Fitted binaries
can be added with their fitted uncertainties (UNCERTAIN_BINARIES) once those fits have converged.

Usage (dev pycalphad):
    python -m mqmqa_uq.core.salt_window_bo simulate --rounds 4          # dry run against a hidden "truth"
    python -m mqmqa_uq.core.salt_window_bo simulate --rounds 2 --quick  # tiny settings: test the pipeline
    python -m mqmqa_uq.core.salt_window_bo propose                      # real use: fit measurements.csv, predict, propose

measurements.csv (in <workdir>/BO_salt_window): KF,NaF,AlF3,LiF,NaCl,MgF2,T_liq_C,T_unc_K,source
    (mole fractions of the whole mixture; T_liq_C = measured liquidus, e.g. first solid on cooling)
"""
import argparse
import csv
import multiprocessing as mp
import json
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

warnings.filterwarnings("ignore")

from mqmqa_uq.core import build_chemsage_dat as bcd                                   # noqa: E402
from mqmqa_uq.core.perturb_invariants import select_terms                        # noqa: E402
from mqmqa_uq.core.refit_uq import _coeff_terms, _param_elements                  # noqa: E402
from mqmqa_uq._cli import api

# ======================================================================
# Settings
# ======================================================================
from mqmqa_uq.paths import workdir


def out_dir():
    """Results folder of this tool: <workdir>/BO_salt_window."""
    return workdir() / "BO_salt_window"

SALTS = ["KF", "NaF", "AlF3", "LiF", "NaCl"]#, "MgF2"]
WINDOW_SALT = "AlF3"
BOUNDS = {"KF": (0.0, 0.22), "NaF": (0.0, 0.20), "AlF3": (0.30, 0.60),
          "LiF": (0.0, 0.20), "NaCl": (0.0, 0.20)}#, "MgF2": (0.0, 0.20)}
X_RANGE = (0.30, 0.60)
T_OP_C = 640.0                                # operating temperature (625-651 C range)
N_X = 25                                      # AlF3 grid for the window
N_CAND = 40                                   # candidate operating compositions c
FLOOR = 1e-6                                  # smallest salt fraction (pycalphad dislikes exact zeros)

# Unknowns
UNCERTAIN_BINARIES = []                       # e.g. ["KF-AlF3", "LiF-AlF3"] (uses unc_1sd / prior_sd)
EXTRA_TERMS = [                               # unassessed interactions inserted with wide priors
    # {"term": {"code": "G", "A": "Mg", "B": "Al", "X": "F", "Y": "F", "exps": [0, 0, 0, 0]},
    #  "coeff": "a", "mean": 0.0, "sd": 20000.0, "label": "MgF2-AlF3 Mg-Al(IV) constant"},
    # {"term": {"code": "G", "A": "Mg", "B": "Al", "X": "F", "Y": "F", "exps": [1, 0, 0, 0]},
    #  "coeff": "a", "mean": 0.0, "sd": 20000.0, "label": "MgF2-AlF3 Mg-Al(IV) chi_MgAl"},
]
DEFAULT_SD = {"a": 5000.0, "b": 5.0}          # for fitted terms without unc_1sd / prior_sd

# Liquidus search (driving force)
T_SCAN_C = (450.0, 1200.0)
T_STEP = 10.0
N_BISECT = 6
LIQUIDUS_METHOD = "fast"     # "fast": search down from the top with growing steps + Brent (~10-15 equilibria per point);
                             # "scan": the original fixed-step scan + bisection (~70 for a 650 K window). Same definition.
LIQ_FIRST_STEP = 10.0        # K, first downward step of the fast search (then doubled)
LIQ_XTOL = 0.05              # K, Brent tolerance

# MCMC / BO
N_POST = 120
WALKERS_PER_PARAM = 6
ITER_FRESH, ITER_WARM = 400, 200
KAPPA = 2.0
SIG_MEAS = 5.0
N_ACQ_X = 13
INITIAL_DESIGN = 4                            # simulate: initial random experiments
N_WORKERS = 21
SEED = 0


# ======================================================================
# Model: liquid-only calculations + driving forces of every solid
# ======================================================================
def build_database(db_yaml, extra_terms):
    """Database with the EXTRA_TERMS inserted (each at a unique placeholder value, so it can be found
    and turned into a fit variable)."""
    from pycalphad import Database
    d = json.loads(json.dumps(db_yaml))
    for k, e in enumerate(extra_terms):
        t = dict(e["term"])
        t["coeffs"] = {e["coeff"]: 0.1234567 + 0.0101 * k}
        t["ref"] = "BO unknown: " + e["label"]
        d["liquid"]["excess"].append(t)
    with tempfile.TemporaryDirectory(prefix="bo_") as tmp:
        p = Path(tmp) / "bo.dat"
        p.write_text(bcd.build(d))
        dbf = Database(str(p))
    return dbf, d


def unknowns(db_ext):
    """[(excess index, coeff, value, elements, mean, sd, label)] for the uncertain coefficients."""
    out = []
    for system in UNCERTAIN_BINARIES:
        for i, k, v in select_terms(db_ext, system):
            t = db_ext["liquid"]["excess"][i]
            sd = (t.get("unc_1sd") or {}).get(k) or (t.get("prior_sd") or {}).get(k) or DEFAULT_SD.get(k, abs(v) * 0.1)
            els = {e.upper() for s in system.split("-") for e in db_ext["compounds"][s]["stoich"]}
            out.append((i, k, v, els, v, float(sd), f"{system}: {t['ref'][:40]} {k}"))
    n0 = len(db_ext["liquid"]["excess"]) - len(EXTRA_TERMS)
    for k, e in enumerate(EXTRA_TERMS):
        i = n0 + k
        t = db_ext["liquid"]["excess"][i]
        els = {t["A"].upper().rstrip("12"), t["B"].upper().rstrip("12"), t["X"].upper(), t["Y"].upper()}
        out.append((i, e["coeff"], t["coeffs"][e["coeff"]], els, e["mean"], e["sd"], e["label"]))
    return out


def symbolize_unknowns(dbf, unk):
    """Replace each unknown's value in the LIQUID parameters by a symbol U000, U001, ..."""
    import symengine as se
    names = []
    liq = [p for p in dbf._parameters.all() if p["phase_name"] == "LIQUID" and p.get("parameter") is not None]
    for j, (i, k, v, els, mean, sd, label) in enumerate(unk):
        hits = []
        for p in liq:
            pe = _param_elements(p)
            if not pe or not pe <= els:
                continue
            terms = _coeff_terms(dbf._parameters.get(doc_id=p.doc_id)["parameter"])
            for mono, c in terms or []:
                if abs(float(c) - v) <= 1e-6 * max(1.0, abs(v)):
                    hits.append((p.doc_id, mono, float(c)))
        if len(hits) != 1:
            raise SystemExit(f"unknown '{label}' (value {v}) matched {len(hits)} places in the database (need 1)")
        doc, mono, c = hits[0]
        cur = dbf._parameters.get(doc_id=doc)["parameter"]
        name = f"U{j:03d}"
        dbf._parameters.update({"parameter": cur - c * mono + se.Symbol(name) * mono}, doc_ids=[doc])
        dbf.symbols[name] = se.Float(mean)
        names.append(name)
    return names



STABILITY_CHECK = True      # tangent-plane test of the liquid (finds missed liquid splits)
STAB_TOL = 1.0             # J/mol-atoms


STABILITY_CHECK = True      # tangent-plane test of the liquid (finds missed liquid splits)
STAB_TOL = 1.0             # J/mol-atoms


class Melt:
    """Liquid-only equilibria (compiled) and solid driving forces for the six-salt mixture."""

    def __init__(self, dbf, db_yaml, symbols, theta, pdens=None):
        from pycalphad import variables as v
        from pycalphad.core.utils import instantiate_models, filter_phases, unpack_species
        from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
        self.dbf, self.symbols = dbf, list(symbols)
        self.st = {s: {e.upper(): float(n) for e, n in db_yaml["compounds"][s]["stoich"].items()} for s in SALTS}
        self.els = sorted({e for s in SALTS for e in self.st[s]})
        self.comps = self.els + ["VA"]
        # dependent element: an anion that is present (F, else Cl); a pure chloride mixture has no F, and
        # conditions on every element would over-determine the system ("degrees of freedom is not zero")
        self.dep = "F" if "F" in self.els else ("CL" if "CL" in self.els else self.els[-1])
        self.set_params(theta)
        self.models = instantiate_models(dbf, self.comps, ["LIQUID"], parameters=self.params)
        self.prf = PhaseRecordFactory(dbf, self.comps, {v.N, v.P, v.T}, self.models, parameters=self.params)
        self.solids = [p for p in filter_phases(dbf, unpack_species(dbf, self.comps)) if p != "LIQUID"]
        self.failed = 0
        self.db_yaml = db_yaml
        self._tabulate_solids()
        self.pdens = pdens
        from mqmqa_uq.core import cef_solids                                   # sublattice solid solutions (cef_phases in the YAML)
        cef_solids.install(self)

    def set_cef(self, values):
        """values {'PHASE.param': value} for cef_phases parameters; recomputes those phases' tables."""
        from mqmqa_uq.core import cef_solids
        cef_solids.update(self, values)

    def _tabulate_solids(self, dT=5.0):
        """Every solid's Gibbs energy on a 5 K grid over the whole scan range, ONE calculate() call per
        phase (pycalphad rebuilds the model on each call, so per-temperature calls are very slow).
        Solid energies depend on neither the composition nor the fitted parameters; between grid points
        they are interpolated linearly (error well below 1 J/mol-atoms)."""
        from pycalphad import calculate
        self.Tg = np.arange(T_SCAN_C[0] + 273.15 - 2 * dT, T_SCAN_C[1] + 273.15 + 2 * dT, dT)
        self.tab = []
        for ph in self.solids:
            res = calculate(self.dbf, self.comps, ph, T=self.Tg, P=101325, N=1, output="GM")
            names = [str(c) for c in res.component.values]
            gm = np.asarray(res.GM.values, dtype=float).reshape(len(self.Tg), -1)
            X = np.asarray(res.X.values, dtype=float).reshape(len(self.Tg), -1, len(names))[0]
            ok = np.all(np.isfinite(gm), axis=0) & np.all(np.isfinite(X), axis=1)
            self.tab.append((ph, gm[:, ok], X[ok], names))

    def set_params(self, theta):
        self.params = dict(zip(self.symbols, map(float, theta)))
        if hasattr(self, "prf") and self.prf is not None:
            if hasattr(self.prf, "update_parameters"):
                try:
                    self.prf.update_parameters(self.params)
                except ValueError:            # this melt's model lacks some unknowns (e.g. Cl terms in a Cl-free melt)
                    if not hasattr(self, "_present"):
                        fs = {str(x) for x in self.models["LIQUID"].ast.free_symbols}
                        self._present = [k for k in self.params if str(k) in fs]
                    self.prf.update_parameters({k: self.params[k] for k in self._present})
            else:
                import numpy as np
                new_params = np.array(theta, dtype=np.float64)
                for pr in self.prf.values():
                    if hasattr(pr, "parameters") and pr.parameters is not None:
                        pr.parameters[:] = new_params

    def conditions(self, n):
        n = {s: max(float(n[s]), FLOOR) for s in SALTS}
        tot = sum(n.values())
        mol = {e: sum(n[s] / tot * self.st[s].get(e, 0.0) for s in SALTS) for e in self.els}
        at = sum(mol.values())
        from pycalphad import variables as v
        return {v.X(e): mol[e] / at for e in self.els if e != self.dep}

    def _solid_samples(self, T):
        f = (float(T) - self.Tg[0]) / (self.Tg[1] - self.Tg[0])
        i = int(np.clip(np.floor(f), 0, len(self.Tg) - 2))
        w = f - i
        return [(ph, (gm[i] * (1 - w) + gm[i + 1] * w, X, names)) for ph, gm, X, names in self.tab]

    def gmax(self, n, T):
        """(largest solid driving force in J/mol-atoms, that solid, number of liquids); NaN if the liquid
        calculation failed (counted in self.failed)."""
        from pycalphad import equilibrium, variables as v
        conds = self.conditions(n)
        conds.update({v.T: float(T), v.P: 101325, v.N: 1})
        try:
            eq = equilibrium(self.dbf, self.comps, ["LIQUID"], conds, model=self.models, phase_records=self.prf,
                             parameters=self.params, **({"calc_opts": {"pdens": self.pdens}} if self.pdens else {})).squeeze()
            nl = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values))
                     if str(p) == "LIQUID" and a > 1e-6)
            mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
            if nl == 0 or not np.all(np.isfinite(list(mu.values()))):
                raise ValueError("empty")
            if STABILITY_CHECK:
                eq, mu, nl = self._stabilize(eq, mu, nl, conds, T, n)
            if STABILITY_CHECK:
                eq, mu, nl = self._stabilize(eq, mu, nl, conds, T, n)
        except Exception:
            self.failed += 1
            return np.nan, None, 0
        best, who = -np.inf, None
        for name, (gm, X, names) in self._solid_samples(T):
            if len(gm):
                d = float(np.max(X @ np.array([mu[c] for c in names]) - gm))
                if d > best:
                    best, who = d, name
        return best, who, nl

    # ---- liquid stability: tangent-plane test, reseeded equilibrium if the liquid should split ----
    def _liq_points(self):
        if getattr(self, "_lp", None) is None:
            prx = self.prf["LIQUID"]; nsf = prx.phase_dof
            rng = np.random.default_rng(12345)
            P = np.vstack([np.eye(nsf), rng.dirichlet(np.full(nsf, 0.2), 3000), rng.dirichlet(np.ones(nsf), 2000)])
            P = np.clip(P, 1e-12, None); P /= P.sum(1, keepdims=True)
            els = [str(e) for e in prx.nonvacant_elements]
            sv0 = np.array([{"N": 1.0, "P": 101325.0, "T": 1000.0}[str(s)] for s in prx.state_variables])
            def fm(y, k):
                o = np.zeros(1); prx.formulamole_obj(o, np.r_[sv0, y], k); return o[0]
            A = np.array([[fm(np.eye(nsf)[j], k) for j in range(nsf)] for k in range(len(els))])
            M = P @ A.T
            self._lp = (np.ascontiguousarray(P), M / M.sum(1, keepdims=True), els)
        return self._lp

    def _liq_unstable(self, mu, T):
        P, X, els = self._liq_points(); prx = self.prf["LIQUID"]
        svv = np.array([{"N": 1.0, "P": 101325.0, "T": float(T)}[str(s)] for s in prx.state_variables])
        dof = np.ascontiguousarray(np.c_[np.tile(svv, (len(P), 1)), P])
        g = np.zeros(len(P)); prx.obj_2d(g, dof)
        return X @ np.array([mu[e] for e in els]) - g, P

    def _stabilize(self, eq, mu, nl, conds, T, n=None):
        """If the tangent-plane test fails, seed a new equilibrium with RELAXED single-liquid states at probe
        compositions toward each pure salt (both sides of a possible miscibility gap); accept if GM is lower."""
        from pycalphad import equilibrium, variables as v
        d, P = self._liq_unstable(mu, T)
        if n is None or not np.isfinite(d).any() or np.nanmax(d) <= STAB_TOL:
            return eq, mu, nl
        nsf = P.shape[1]; seeds = []
        Yv = np.asarray(eq.Y.values, float); Y0 = Yv.reshape(-1, Yv.shape[-1])[:, :nsf]; seeds += list(Y0[np.all(np.isfinite(Y0), axis=1)])
        tot = sum(max(float(n[s]), 0.0) for s in SALTS)
        for s in SALTS:
            for lam in (0.3, 0.6, 0.9):
                npb = {k: (1 - lam) * max(float(n[k]), 0.0) / tot + lam * (k == s) for k in SALTS}
                c = self.conditions(npb); c.update({v.T: float(T), v.P: 101325, v.N: 1})
                try:
                    e = equilibrium(self.dbf, self.comps, ["LIQUID"], c, model=self.models, phase_records=self.prf, parameters=self.params).squeeze()
                    yv = np.asarray(e.Y.values, float); yy = yv.reshape(-1, yv.shape[-1])[:, :nsf]
                    seeds += list(yy[np.all(np.isfinite(yy), axis=1)])
                except Exception:
                    pass
        pts = np.ascontiguousarray(np.clip(np.array(seeds), 1e-14, None))
        try:
            eq2 = equilibrium(self.dbf, self.comps, ["LIQUID"], conds, model=self.models, phase_records=self.prf,
                              parameters=self.params, calc_opts={"points": {"LIQUID": pts}}).squeeze()
        except Exception:
            return eq, mu, nl
        mu2 = dict(zip([str(c) for c in eq2.component.values], np.atleast_1d(eq2.MU.values)))
        nl2 = sum(1 for p, a in zip(np.atleast_1d(eq2.Phase.values), np.atleast_1d(eq2.NP.values)) if str(p) == "LIQUID" and a > 1e-6)
        if nl2 > 0 and np.all(np.isfinite(list(mu2.values()))) and float(eq2.GM) < float(eq.GM) - 1e-3:
            self.restabilized = getattr(self, "restabilized", 0) + 1
            return eq2, mu2, nl2
        return eq, mu, nl

    def liquidus(self, n, lo_K, hi_K):
        """Highest T where some solid has a non-negative driving force (K); NaN if none in range.
        LIQUIDUS_METHOD selects the search ("fast" by default, "scan" as reference); both use this definition."""
        if LIQUIDUS_METHOD == "scan":
            return self.liquidus_scan(n, lo_K, hi_K)
        return self.liquidus_fast(n, lo_K, hi_K)

    def liquidus_fast(self, n, lo_K, hi_K):
        """Highest T in [lo_K, hi_K] where some solid has a non-negative driving force, found WITHOUT a full scan.
        Searches downward from hi_K with steps LIQ_FIRST_STEP, x2, x4, ... until a solid is stable, then refines the
        bracket with Brent's method. Same answer as the scan whenever g(T) = max solid driving force decreases with T
        (each solid's driving force falls as T rises), and it can only differ if a solid were stable in a band narrower
        than the steps above the true liquidus. Any failed liquid calculation (NaN) hands the point to the scan."""
        from scipy.optimize import brentq
        self.n_liq_fast = getattr(self, "n_liq_fast", 0) + 1
        def g(T):
            v = self.gmax(n, T)[0]
            if not np.isfinite(v):
                raise FloatingPointError
            return v
        try:
            g_hi = g(hi_K)
            if g_hi >= 0:
                return np.nan                                # a solid is stable even at the top: no liquidus in range
            b, gb, step = hi_K, g_hi, LIQ_FIRST_STEP
            while True:                                      # walk down until a solid becomes stable
                a = max(b - step, lo_K)
                ga = g(a)
                if ga >= 0:
                    break
                if a <= lo_K:
                    return np.nan                            # liquid over the whole range
                b, gb, step = a, ga, step * 2
            return float(brentq(g, a, b, xtol=LIQ_XTOL))
        except (FloatingPointError, ValueError, RuntimeError):
            self.n_liq_fallback = getattr(self, "n_liq_fallback", 0) + 1
            return self.liquidus_scan(n, lo_K, hi_K)

    def liquidus_scan(self, n, lo_K, hi_K):
        """The original search: fixed T_STEP scan of the whole range, then N_BISECT bisections of the highest
        sign change. Kept as the reference and as the fallback of liquidus_fast."""
        Ts = np.arange(lo_K, hi_K + T_STEP / 2, T_STEP)
        gs = np.array([self.gmax(n, T)[0] for T in Ts])
        for i in range(len(Ts) - 1, 0, -1):
            if np.isfinite(gs[i]) and np.isfinite(gs[i - 1]) and gs[i] < 0 <= gs[i - 1]:
                a, b, ga, gb = Ts[i - 1], Ts[i], gs[i - 1], gs[i]
                for _ in range(N_BISECT):
                    m = 0.5 * (a + b)
                    gm = self.gmax(n, m)[0]
                    if not np.isfinite(gm):
                        break
                    a, ga, b, gb = (m, gm, b, gb) if gm >= 0 else (a, ga, m, gm)
                return a + (b - a) * ga / (ga - gb) if ga != gb else a
        return np.nan


# ======================================================================
# Compositions
# ======================================================================
OTHERS = [s for s in SALTS if s != WINDOW_SALT]
XG = np.linspace(*X_RANGE, N_X)


def mixture(c, x):
    """Full composition from ratios c (dict over OTHERS, sums to 1) and AlF3 fraction x."""
    n = {s: (1 - x) * c[s] for s in OTHERS}
    n[WINDOW_SALT] = x
    return n


def allowed(c, x):
    n = mixture(c, x)
    return all(BOUNDS[s][0] - 1e-12 <= n[s] <= BOUNDS[s][1] + 1e-12 for s in SALTS)


def candidates(rng, n_cand):
    """Operating compositions c inside the bounds over the whole AlF3 range."""
    out, tries = [], 0
    while len(out) < n_cand and tries < 200000:
        tries += 1
        w = rng.dirichlet(np.ones(len(OTHERS)))
        c = dict(zip(OTHERS, w))
        if allowed(c, X_RANGE[0]) and allowed(c, X_RANGE[1]):
            out.append(c)
    if len(out) < n_cand:
        raise SystemExit(f"only {len(out)} candidate compositions satisfy the bounds")
    return out


# ======================================================================
# Workers
# ======================================================================
_W = {}


def _winit(db_yaml, theta0, pdens):
    dbf, d = build_database(db_yaml, EXTRA_TERMS)
    unk = unknowns(d)
    syms = symbolize_unknowns(dbf, unk)
    _W.update(melt=Melt(dbf, d, syms, theta0, pdens), unk=unk)


def _window_task(task):
    """W mask over (candidates x XG) at T_OP for one theta."""
    k, theta, cands = task
    m = _W["melt"]
    m.set_params(theta)
    f0 = m.failed
    T = T_OP_C + 273.15
    mask = np.zeros((len(cands), len(XG)), dtype=float)
    for i, c in enumerate(cands):
        for j, x in enumerate(XG):
            g = m.gmax(mixture(c, x), T)[0]
            mask[i, j] = np.nan if not np.isfinite(g) else float(g < 0)
    return k, mask, m.failed - f0


def _liquidus_task(task):
    k, theta, c, xs = task
    m = _W["melt"]
    m.set_params(theta)
    f0 = m.failed
    lo, hi = T_SCAN_C[0] + 273.15, T_SCAN_C[1] + 273.15
    return k, np.array([m.liquidus(mixture(c, x), lo, hi) for x in xs]) - 273.15, m.failed - f0


_F = {}


def _log_prob(theta):
    lp = -0.5 * np.sum(((theta - _F["means"]) / _F["sds"]) ** 2)
    m = _W["melt"]
    m.set_params(theta)
    for r, s in zip(_F["meas"], _F["slopes"]):
        g = m.gmax(r["n"], r["T_K"])[0]
        dT = g / s if np.isfinite(g) else 100.0          # failed: a large but finite misfit
        lp -= 0.5 * (dT / r["T_unc"]) ** 2
    return lp


# ======================================================================
# Steps
# ======================================================================
def predict(pool, samples, cands, rng):
    pick = samples[rng.choice(len(samples), min(N_POST, len(samples)), replace=False)]
    res = sorted(pool.imap_unordered(_window_task, [(k, th, cands) for k, th in enumerate(pick)]))
    masks = np.array([r[1] for r in res])
    failed = sum(r[2] for r in res)
    dx = XG[1] - XG[0]
    W = np.nansum(masks, axis=-1) * dx
    return {"pick": pick, "masks": masks, "W": W, "failed": failed}


def choose_next(pool, pred, cands, done):
    W = pred["W"]
    ucb = W.mean(0) + KAPPA * W.std(0)
    ic = int(np.argmax(ucb))
    xs = np.linspace(*X_RANGE, N_ACQ_X)
    res = sorted(pool.imap_unordered(_liquidus_task, [(k, th, cands[ic], xs) for k, th in enumerate(pred["pick"])]))
    curves = np.array([r[1] for r in res])
    Wc = W[:, ic]
    score = np.full(len(xs), -1.0)
    for j in range(len(xs)):
        ok = np.isfinite(curves[:, j])
        if ok.sum() >= 5 and np.std(Wc[ok]) > 0:
            cov = np.cov(curves[ok, j], Wc[ok])
            score[j] = cov[0, 1] ** 2 / (cov[0, 0] + SIG_MEAS ** 2)   # expected Var(W) reduction
    for (ci, x) in done:
        if ci == ic:
            score[np.abs(xs - x) < 1e-9] = -1
    j = int(np.argmax(score))
    return {"ic": ic, "x": float(xs[j]), "ucb": ucb, "curves": curves, "xs": xs, "score": score,
            "failed": sum(r[2] for r in res)}


def slopes_for(melt, meas):
    out = []
    for r in meas:
        g0, g1 = melt.gmax(r["n"], r["T_K"])[0], melt.gmax(r["n"], r["T_K"] + 4.0)[0]
        s = abs((g1 - g0) / 4.0) if np.isfinite(g0) and np.isfinite(g1) else np.nan
        out.append(s if np.isfinite(s) and s > 1.0 else 5.0)
    return out


def fit(db_yaml, meas, means, sds, theta_start, rng, iterations, workers):
    import emcee
    ndim = len(means)
    melt = _W["melt"]                                  # compiled once in the main process
    melt.set_params(means)
    slopes = slopes_for(melt, meas)
    nw = max(2 * ndim, WALKERS_PER_PARAM * ndim)
    nw += nw % 2
    p0 = (theta_start[rng.integers(0, len(theta_start), nw)] if theta_start is not None
          else means + 0.5 * sds * rng.standard_normal((nw, ndim)))
    p0 = p0 + 1e-3 * sds * rng.standard_normal(p0.shape)
    _F.update(meas=meas, slopes=slopes, means=means, sds=sds)          # workers inherit (fork)
    with Pool(workers) as pool:
        sampler = emcee.EnsembleSampler(nw, ndim, _log_prob, pool=pool)
        sampler.run_mcmc(p0, iterations, progress=False)
    chain = sampler.get_chain()                      # (iterations, walkers, ndim)
    lnp = sampler.get_log_prob()
    burn = chain.shape[0] // 2
    samples = chain[burn::2].reshape(-1, ndim)
    final = lnp[-1]
    stuck = int(np.sum(final < final.max() - 50))
    print(f"    MCMC: {nw} walkers x {iterations} iterations, acceptance {np.mean(sampler.acceptance_fraction):.2f}, "
          f"{stuck} walkers far below the best (kept; not dropped)")
    return samples, chain[-1]


def plot_round(k, pred, nxt, cands, meas, unk, truth=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = pred["W"]
    lo, hi = np.percentile(W, [2.5, 97.5], axis=0)
    order = np.argsort(-W.mean(0))
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    ax = axs[0]
    xi = np.arange(len(cands))
    ax.fill_between(xi, lo[order], hi[order], color="tab:blue", alpha=0.25, label="95% band")
    ax.plot(xi, W.mean(0)[order], "o-", color="tab:blue", ms=3, label="posterior mean")
    if truth is not None:
        ax.plot(xi, truth["W"][order], "k.", label="truth")
    if nxt is not None:
        ax.axvline(int(np.where(order == nxt["ic"])[0][0]), color="tab:orange", lw=1, label="chosen c")
    ax.set_xlabel("operating compositions, ranked by predicted window")
    ax.set_ylabel(f"liquid window (AlF3 range) at {T_OP_C:.0f} C")
    ax.set_title("Objective W(c)")
    ax.legend(fontsize=8)
    ax = axs[1]
    if nxt is not None:
        for cv in nxt["curves"]:
            ax.plot(nxt["xs"], cv, color="tab:blue", alpha=0.15, lw=1)
        ax.axhline(T_OP_C, color="k", ls=":", lw=1, label="T_OP")
        ax.axvline(nxt["x"], color="red", lw=1.5, label="next experiment")
        ax.set_xlabel("AlF3 fraction"); ax.set_ylabel("liquidus (C)")
        ax.set_title("Liquidus at the chosen composition (posterior samples)")
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
    ax = axs[2]
    if len(unk) >= 2:
        s = pred["pick"]
        ax.scatter(s[:, 0], s[:, 1], s=8, alpha=0.5)
        if truth is not None:
            ax.plot(truth["theta"][0], truth["theta"][1], "r*", ms=14, label="truth")
            ax.legend(fontsize=8)
        ax.set_xlabel(unk[0][6]); ax.set_ylabel(unk[1][6])
        ax.set_title(f"Posterior samples ({len(meas)} measurements)")
    else:
        ax.hist(pred["pick"][:, 0], bins=20)
        ax.set_xlabel(unk[0][6])
    fig.suptitle(f"Round {k}: {len(meas)} measurements", fontsize=13)
    fig.tight_layout()
    (out_dir() / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir() / "figures" / f"round_{k:02d}.png", dpi=150)
    plt.close(fig)


def read_measurements(path):
    meas = []
    if path.exists():
        for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
            n = {s: float(r[s]) for s in SALTS}
            tot = sum(n.values())
            meas.append({"n": {s: n[s] / tot for s in SALTS}, "T_K": float(r["T_liq_C"]) + 273.15,
                         "T_unc": float(r.get("T_unc_K") or SIG_MEAS), "source": r.get("source", "")})
    return meas


def write_measurement(path, n, T_C, source):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(SALTS + ["T_liq_C", "T_unc_K", "source"])
        w.writerow([f"{n[s]:.5f}" for s in SALTS] + [f"{T_C:.2f}", SIG_MEAS, source])


# ======================================================================
# Main
# ======================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["simulate", "propose"])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--quick", action="store_true", help="tiny settings to test the pipeline")
    ap.add_argument("--pdens", type=int, default=None)
    return ap


def _run(args):
    global N_POST, N_CAND, N_X, XG, ITER_FRESH, ITER_WARM, N_ACQ_X
    if args.quick:
        N_POST, N_CAND, N_X, ITER_FRESH, ITER_WARM, N_ACQ_X = 8, 4, 7, 6, 4, 5
        XG = np.linspace(*X_RANGE, N_X)
    out_dir().mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    _, d = build_database(db_yaml, EXTRA_TERMS)
    unk = unknowns(d)
    means = np.array([u[4] for u in unk])
    sds = np.array([u[5] for u in unk])
    print(f"{len(unk)} unknowns:")
    for u, m, s in zip(unk, means, sds):
        print(f"   {u[6]:45s} prior {m:10.1f} +- {s:.1f}")
    cands = candidates(rng, N_CAND)
    t_all = time.time()
    print("compiling the six-salt liquid once (workers inherit it; this can take several minutes) ...", flush=True)
    t0 = time.time()
    _winit(db_yaml, means, args.pdens)
    _W["melt"].gmax(mixture(cands[0], X_RANGE[0]), T_OP_C + 273.15)      # forces the compilation now
    print(f"  ready in {(time.time() - t0) / 60:.1f} min", flush=True)

    truth, meas_path = None, out_dir() / ("measurements_simulated.csv" if args.mode == "simulate" else "measurements.csv")
    if args.mode == "simulate":
        if meas_path.exists():
            meas_path.unlink()
        th_true = means + sds * rng.standard_normal(len(means))
        print(f"hidden truth (simulation only): {np.round(th_true, 1)}")
        with Pool(args.workers) as pool:
            _, tmask, tf = pool.apply(_window_task, ((0, th_true, cands),))
            truth = {"theta": th_true, "W": np.nansum(tmask, -1) * (XG[1] - XG[0])}
            print(f"true best window {truth['W'].max():.3f} at candidate {int(np.argmax(truth['W']))} ({tf} failed)")
            for _ in range(INITIAL_DESIGN):
                c, x = cands[rng.integers(len(cands))], float(rng.uniform(*X_RANGE))
                _, T, _ = pool.apply(_liquidus_task, ((0, th_true, c, [x]),))
                if np.isfinite(T[0]):
                    write_measurement(meas_path, mixture(c, x), T[0] + rng.normal(0, SIG_MEAS), "simulated")

    rounds = args.rounds if args.mode == "simulate" else 1
    state = out_dir() / "walkers.npy"
    history, done = [], []
    for k in range(rounds):
        print(f"\n=== Round {k} ===")
        meas = read_measurements(meas_path)
        start = np.load(state) if state.exists() and k > 0 else None
        if meas:
            samples, last = fit(db_yaml, meas, means, sds, start, rng, ITER_WARM if start is not None else ITER_FRESH,
                                args.workers)
            np.save(state, last)
        else:
            print("    no measurements yet: predicting from the priors")
            samples = means + sds * rng.standard_normal((4 * N_POST, len(means)))
        with Pool(args.workers) as pool:
            t0 = time.time()
            pred = predict(pool, samples, cands, rng)
            lo, hi = np.percentile(pred["W"], [2.5, 97.5], axis=0)
            best = int(np.argmax(pred["W"].mean(0)))
            print(f"    window: best candidate {best}, W = {pred['W'].mean(0)[best]:.3f} "
                  f"[{lo[best]:.3f}, {hi[best]:.3f}], {len(pred['pick'])} samples, "
                  f"{pred['failed']} failed liquid calculations, {time.time() - t0:.0f}s")
            nxt = choose_next(pool, pred, cands, done)
            n_next = mixture(cands[nxt["ic"]], nxt["x"])
            print("    next experiment: " + ", ".join(f"{s} {n_next[s]:.3f}" for s in SALTS) +
                  f"  ({nxt['failed']} failed)")
            plot_round(k, pred, nxt, cands, meas, unk, truth)
            history.append({"round": k, "n_meas": len(meas), "best": best,
                            "W_best_mean": float(pred["W"].mean(0)[best]),
                            "band_at_best": float(hi[best] - lo[best]), "failed": int(pred["failed"])})
            done.append((nxt["ic"], nxt["x"]))
            with open(out_dir() / "proposal.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(SALTS + ["note"])
                w.writerow([f"{n_next[s]:.4f}" for s in SALTS] + [f"round {k}: measure the liquidus"])
            if args.mode == "simulate":
                _, T, _ = pool.apply(_liquidus_task, ((0, truth["theta"], cands[nxt["ic"]], [nxt["x"]]),))
                if np.isfinite(T[0]):
                    write_measurement(meas_path, n_next, T[0] + rng.normal(0, SIG_MEAS), "simulated")
                    print(f"    simulated measurement: liquidus {T[0]:.1f} C")
    (out_dir() / "summary.json").write_text(json.dumps({"history": history, "candidates": cands}, indent=1))
    print(f"\nfigures in {out_dir() / 'figures'}, proposal in {out_dir() / 'proposal.csv'}  |  {(time.time() - t_all) / 60:.1f} min")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)            # workers inherit the compiled model (Linux)
    main()