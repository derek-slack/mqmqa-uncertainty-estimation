#!/usr/bin/env python3
"""
fit_liquid.py - fit one binary's LIQUID parameters to data that do not depend on the
solids (enthalpies, Gibbs energies and activities of mixing), plus liquidus points on
branches where the database's solid is right. Uncertainty from MCMC (emcee, the sampler
ESPEI uses), with the same plots as refit_uq.py.

Why: when the database lacks a solid solution (LiCl-MgCl2, LiF-MgF2), fitting the liquid
to the whole phase diagram makes the liquid compensate for the missing solid. Liquid-only
data and the liquidus where the solid is nearly pure avoid that.

Example (LiCl-MgCl2):
  python -m mqmqa_uq.core.fit_liquid --system LiCl-MgCl2 \
      --th-csv data/th_LiCl-MgCl2.csv \
      --pd-csv data/pd_LiCl-MgCl2.csv --use-solids MgCl2 \
      --iterations 300 --workers 24 --tag thermo
  add --check for a 2-iteration test run.

Likelihood: Gaussian per point. Uncertainties from the CSV 'unc' / 'T_unc_K' columns, else
--sigma-act (activity), --sigma-E (J, enthalpy/Gibbs energy), --sigma-T (K, liquidus).
Prior: normal around the literature value, width max(prior_scale*|value|, floor).

Outputs in perturb_results/<system>/fit_liquid_<tag>/:
  posterior.csv, trace.npy, lnprob.npy, convergence.png, posterior_<system>.yaml (median values)
  and in perturb_results/<system>/: <system>_fit_<tag>_diagram.png, <system>_fit_<tag>_thermo.png
"""
import argparse
import copy
import csv
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import re
import numpy as np
import yaml
from pycalphad import Database

from mqmqa_uq.paths import workdir
from mqmqa_uq.core.validation_dat import TARGETS, C2K, PURE_MELTING, salt_stoich, join_conditions
from mqmqa_uq.core.perturb_invariants import select_terms, build_dat, make_y_grid
from mqmqa_uq.core.refit_uq import (symbolize, LiquidusCalc, join_phases, self_test, prior_widths,
                      convergence_report)
from mqmqa_uq.core import realdata as rd
from mqmqa_uq._cli import api

R = 8.314462618


# ----------------------------------------------------------------------
# Liquid-only thermochemistry with the compiled model (parameters plugged in)
# ----------------------------------------------------------------------
class ThermoModel:
    def __init__(self, dbf, db_yaml, system, symbols, lit, fast=True, dT=1.0):
        from pycalphad import variables as v
        self.dbf, self.db_yaml, self.system, self.symbols, self.dT = dbf, db_yaml, system, list(symbols), dT
        self.st = [salt_stoich(db_yaml, s) for s in TARGETS[system]["salts"]]
        self.atoms = [sum(s.values()) for s in self.st]
        els, _ = join_conditions(*self.st, 0.5)
        self.comps = els + ["VA"]
        self.param_dict = dict(zip(self.symbols, map(float, lit)))
        self.ref_cache = {}
        self.fast = False
        if fast:
            try:
                from pycalphad.core.utils import instantiate_models
                from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
                self.models = instantiate_models(dbf, self.comps, ["LIQUID"], parameters=self.param_dict)
                self.prf = PhaseRecordFactory(dbf, self.comps, {v.N, v.P, v.T}, self.models,
                                              parameters=self.param_dict)
                self.fast = True
            except Exception as e:
                print(f"  thermo: compiled path unavailable ({e!r}); using plain equilibrium()")

    def set_params(self, theta):
        self.param_dict = dict(zip(self.symbols, map(float, theta)))

    def _liq(self, y, T):
        from pycalphad import equilibrium, variables as v
        els, xs = join_conditions(*self.st, y)
        conds = {v.X(e): xs[e] for e in els[1:]}
        conds.update({v.T: T, v.P: 101325, v.N: 1})
        kw = dict(model=self.models, phase_records=self.prf) if self.fast else {}
        if PDENS:
            kw["calc_opts"] = {"pdens": PDENS}
        eq = equilibrium(self.dbf, self.comps, ["LIQUID"], conds, parameters=self.param_dict, **kw).squeeze()
        mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
        return float(eq.GM.values), mu, (1 - y) * self.atoms[0] + y * self.atoms[1]

    def _ref(self, salt, ref, T):
        key = (salt, ref, round(T, 4))
        if key not in self.ref_cache:      # pure salts: independent of the mixing parameters
            self.ref_cache[key] = rd._pure_salt(self.dbf, self.db_yaml, salt, ref, T, "GM")
        return self.ref_cache[key]

    def _gmix(self, y, T, ref):
        salts = TARGETS[self.system]["salts"]
        refs = dict(kv.split("=") for kv in ref.split(";")) if "=" in ref else {s: ref for s in salts}
        gm, _, atoms = self._liq(y, T)
        return gm * atoms - sum(f * self._ref(s, refs[s].strip(), T) for f, s in zip((1 - y, y), salts))

    def value(self, quantity, salt, ref, y, T):
        if quantity == "activity":
            _, mu, _ = self._liq(y, T)
            mu_salt = sum(n * mu[el] for el, n in salt_stoich(self.db_yaml, salt).items())
            return float(np.exp((mu_salt - self._ref(salt, ref, T)) / (R * T)))
        if quantity == "dGmix":
            return self._gmix(y, T, ref)
        # dHmix = G - T dG/dT (equilibrium configuration re-solved at T +/- dT)
        gp, g0, gm = (self._gmix(y, T + d, ref) for d in (self.dT, 0.0, -self.dT))
        return g0 - T * (gp - gm) / (2 * self.dT)



def chain_and_lnprob(sampler):
    """(walkers, iterations, params) and (walkers, iterations) for emcee 2.x and 3.x."""
    if hasattr(sampler, "get_chain"):                      # emcee 3
        return sampler.get_chain().transpose(1, 0, 2), sampler.get_log_prob().T
    return np.asarray(sampler.chain), np.asarray(sampler.lnprobability)   # emcee 2

# ----------------------------------------------------------------------
# Driving-force scoring of liquidus points
# ----------------------------------------------------------------------
def solid_samples(dbf, comps, phase, T):
    """Gibbs energy (per mole of atoms) and composition of a solid at T: a single point for a
    compound, a sample of compositions for a solid solution. Independent of the liquid's
    parameters, so computed once per data point."""
    from pycalphad import calculate
    res = calculate(dbf, comps, phase, T=T, P=101325, N=1, output="GM")
    names = [str(c) for c in res.component.values]
    gm = np.asarray(res.GM.values, dtype=float).reshape(-1)
    X = np.asarray(res.X.values, dtype=float).reshape(len(gm), len(names))
    ok = np.isfinite(gm) & np.all(np.isfinite(X), axis=1)
    return gm[ok], X[ok], names


def driving_force(th, y, T, sample):
    """Largest energy gain (J per mole of atoms) from forming the solid out of the liquid at
    (y, T): zero on the liquidus, positive below it, negative above it. Uses the liquid alone,
    so it varies smoothly with the parameters even where the liquid would separate."""
    gm, X, names = sample
    _, mu, _ = th._liq(y, T)
    m = np.array([mu[n] for n in names])
    return float(np.max(X @ m - gm))


def driving_forces(th, y, T, samples):
    """Driving forces (J/mol-atoms) of several solids against ONE liquid calculation at (y, T)."""
    _, mu, _ = th._liq(y, T)
    out = []
    for gm, X, names in samples:
        if len(gm) == 0:
            out.append(-np.inf)
            continue
        m = np.array([mu[n] for n in names])
        out.append(float(np.max(X @ m - gm)))
    return out


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_thermo(paths, system, db_yaml, args):
    rows = []
    defaults = {"activity": args.sigma_act, "dHmix": args.sigma_E, "dGmix": args.sigma_E}
    for r in rd.read_rows(paths):
        if r.get("system") != system:
            continue
        scale = 1000.0 if r.get("unit", "").lower() == "kj" else 1.0
        q = r["quantity"]
        rows.append(dict(source=r["source"], quantity=q, salt=r.get("salt", ""), ref=r["ref"],
                         y=rd.to_y(db_yaml, system, float(r["x"]), r["x_salt"], r.get("x_unit")),
                         T=float(r["T_C"]) + C2K, data=float(r["value"]) * scale,
                         sigma=float(r["unc"]) * scale if r.get("unc") else defaults[q]))
    return rows


# ----------------------------------------------------------------------
# Log-probability (runs in worker processes)
# ----------------------------------------------------------------------
_F = {}
PDENS = None          # --pdens: grid density of pycalphad's starting point for liquid-only calculations (None = default)


def compound_offsets(db_yaml, names):
    """Fitted energy corrections: [(label, [(compound, phase, n_atoms), ...], symA, symB), ...].
    Each entry of --fit-compounds is one correction G += A + B*T per formula unit (two fit variables,
    starting at 0). "A+B+C" ties several compounds to ONE shared correction, e.g. the solid forms of one
    compound (Li3AlF6a+Li3AlF6b+Li3AlF6c), so their mutual transitions stay where they are."""
    out = []
    for k, label in enumerate(names or []):
        members = []
        for name in label.split("+"):
            comp = db_yaml["compounds"].get(name)
            if comp is None or "solid" not in comp or not comp.get("use", True):
                raise SystemExit(f"--fit-compounds: '{name}' is not an active solid compound in the YAML")
            members.append((name, f"{name.upper()}_S(S)", sum(float(v) for v in comp["stoich"].values())))
        if len({m[2] for m in members}) > 1:
            raise SystemExit(f"--fit-compounds: '{label}' ties compounds with different formulas")
        out.append((label, members, f"VC{k:02d}A", f"VC{k:02d}B"))
    return out


def pair_offsets(db_yaml, names):
    """Fitted offsets on LIQUID end members (pairs): [(name, cation, anion, symA, symB), ...].
    Each entry of --fit-pair-offsets (e.g. Al1F3) adds G += A + B*T to that pair's end member, on top of
    any add: {a, b} it already has in the YAML (start 0). DIAGNOSTIC: these end members are shared by
    every binary containing that cation, so a fitted offset is not adoptable from a single-binary fit."""
    out = []
    pairs = {p["name"]: p for p in db_yaml["liquid"]["pairs"] if isinstance(p, dict)}
    for k, name in enumerate(names or []):
        if name not in pairs:
            raise SystemExit(f"--fit-pair-offsets: '{name}' is not a named liquid pair (dict entry) in the YAML; "
                             f"available: {sorted(pairs)}")
        out.append((name, pairs[name]["cation"], pairs[name]["anion"], f"VP{k:02d}A", f"VP{k:02d}B"))
    return out


def add_pair_offset_parameters(dbf, poffs):
    """Add A + B*T INTO the existing MQMG (pair end-member) parameter: pycalphad requires exactly one MQMG
    parameter per pair (it asserts this when reading zeta), so a second term cannot be added alongside."""
    from tinydb import where
    from symengine import Symbol
    from pycalphad import variables as v
    for name, cat, an, sa, sb in poffs:
        dbf.symbols[sa] = 0.0
        dbf.symbols[sb] = 0.0
        q = (where("phase_name") == "LIQUID") & (where("parameter_type") == "MQMG")
        hits = []
        for doc in dbf._parameters.search(q):
            ca = doc["constituent_array"]
            c_name = str(getattr(ca[0][0], "name", ca[0][0])).upper()      # e.g. AL1_POS3.0 -> AL1
            a_name = str(getattr(ca[1][0], "name", ca[1][0])).upper()      # e.g. F_NEG1.0 -> F
            base = lambda x: re.split(r"[_+\-]", x)[0]                       # AL1+3.0 / AL1_POS3.0 -> AL1
            if base(c_name) == cat.upper() and base(a_name) == an.upper():
                hits.append(doc)
        if len(hits) != 1:
            seen = [(str(getattr(d["constituent_array"][0][0], "name", d["constituent_array"][0][0])),
                     str(getattr(d["constituent_array"][1][0], "name", d["constituent_array"][1][0])))
                    for d in dbf._parameters.search(q)]
            raise SystemExit(f"--fit-pair-offsets: expected one MQMG parameter for {cat}/{an}, found {len(hits)}; "
                             f"pairs in the database: {seen}")
        doc = hits[0]
        dbf._parameters.update({"parameter": doc["parameter"] + Symbol(sa) + Symbol(sb) * v.T}, doc_ids=[doc.doc_id])


def add_offset_parameters(dbf, offs):
    """Add each compound's correction as an extra G term (pycalphad sums G terms; checked)."""
    from tinydb import where
    from symengine import Symbol
    from pycalphad import variables as v
    for label, members, sa, sb in offs:
        dbf.symbols[sa] = 0.0
        dbf.symbols[sb] = 0.0
        for name, phase, _ in members:
            p = dbf._parameters.search((where("phase_name") == phase) & (where("parameter_type") == "G"))
            if not p:
                raise SystemExit(f"--fit-compounds: phase {phase} not found in the database")
            cons = [[str(sp.name) for sp in sub] for sub in p[0]["constituent_array"]]
            dbf.add_parameter("G", phase, cons, 0, Symbol(sa) + Symbol(sb) * v.T)


def _setup(db_yaml, system, coeffs, args, use_fast):
    import logging
    logging.getLogger("espei").setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="fitliq_") as tmp:
        dbf = Database(str(build_dat(db_yaml, tmp, args)))
    symbols = symbolize(dbf, db_yaml, system, coeffs)
    lit = np.array([v for _, _, v in coeffs])
    offs = compound_offsets(db_yaml, getattr(args, "fit_compounds", None))
    if offs:
        add_offset_parameters(dbf, offs)
        symbols = list(symbols) + [x for o in offs for x in (o[2], o[3])]
        lit = np.concatenate([lit, np.zeros(2 * len(offs))])
    poffs = pair_offsets(db_yaml, getattr(args, "fit_pair_offsets", None))
    if poffs:
        add_pair_offset_parameters(dbf, poffs)
        symbols = list(symbols) + [x for o in poffs for x in (o[3], o[4])]
        lit = np.concatenate([lit, np.zeros(2 * len(poffs))])
    th = ThermoModel(dbf, db_yaml, system, symbols, lit, fast=use_fast)
    lq = LiquidusCalc(dbf, db_yaml, system, symbols, lit, join_phases(dbf, db_yaml, system), fast=use_fast)
    return dbf, symbols, lit, th, lq


def _init(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs=(), Tref=0.0):
    global PDENS
    PDENS = getattr(args, "pdens", None)
    _, _, lit, th, lq = _setup(db_yaml, system, coeffs, args, use_fast)
    _F.update(th=th, lq=lq, rows=th_rows, pts=pd_pts, args=args, lit=lit, width=width, n_liq=len(coeffs),
              pairs=list(pairs), Tref=float(Tref))


def _log_prob(theta):
    F = _F
    lp = -0.5 * np.sum(((theta - F["lit"]) / F["width"]) ** 2)
    try:
        F["th"].set_params(theta)
        for r in F["rows"]:
            m = F["th"].value(r["quantity"], r["salt"], r["ref"], r["y"], r["T"])
            if not np.isfinite(m):
                return -np.inf
            lp -= 0.5 * ((m - r["data"]) / r["sigma"]) ** 2
        if F["pts"] and F["args"].liquidus_score == "driving-force":
            a = F["args"]
            dT, extra = [], []
            n_liq = F["n_liq"]
            for p in F["pts"]:
                try:
                    dfs = driving_forces(F["th"], p["y"], p["T_K"], [p["df_sample"]] + p["df_others"])
                    for j, (k_off, n_at) in enumerate(p["df_off"]):     # fitted compound corrections
                        if k_off is not None:
                            A, B = theta[n_liq + 2 * k_off], theta[n_liq + 2 * k_off + 1]
                            dfs[j] -= (A + B * p["T_K"]) / n_at
                    r = dfs[0] / p["df_slope"]
                    # no OTHER solid may be more stable than the liquid at a measured liquidus point
                    o = max([d for d in dfs[1:] if np.isfinite(d)], default=-np.inf)
                    e = max(0.0, o) / p["df_slope"]
                except Exception:
                    r, e = np.nan, 0.0
                # failed point: a full window off; and never MORE than a window off: the driving force is a linear proxy
                # valid near the liquidus, so far from it (or with a poor slope) it can reach thousands of "K" and one
                # point would outweigh all the data
                dT.append(float(np.clip(r, -a.window, a.window)) if np.isfinite(r) else a.window)
                extra.append(min(e, a.window) if np.isfinite(e) else a.window)
            unc = np.array([p["T_unc"] for p in F["pts"]])
            lp -= 0.5 * np.sum((np.array(dT) / unc) ** 2) + 0.5 * np.sum((np.array(extra) / unc) ** 2)
        elif F["pts"]:
            a = F["args"]
            F["lq"].set_params(theta)
            Tm = F["lq"].curve(np.array([p["y"] for p in F["pts"]]),
                               [(p["T_K"] - a.window, p["T_K"] + a.window) for p in F["pts"]],
                               a.coarse_dT, a.fine_dT) + C2K
            obs = np.array([p["T_K"] for p in F["pts"]])
            # no liquidus inside the search window: score it as a full window off (large but finite),
            # so walkers starting far from the data can still move toward it instead of being stuck at -inf
            Tm = np.where(np.isfinite(Tm), Tm, obs + a.window)
            lp -= 0.5 * np.sum(((Tm - obs) / np.array([p["T_unc"] for p in F["pts"]])) ** 2)
    except Exception:
        return -np.inf
    return lp


def _components(theta):
    """The pieces of _log_prob at theta (driving-force score), for diagnosis: prior, each thermochemical row and
    each liquidus point (residual r in K, other-solid excess e in K, both divided by T_unc in the score)."""
    F = _F
    out = dict(prior=-0.5 * float(np.sum(((theta - F["lit"]) / F["width"]) ** 2)), thermo=[], pts=[])
    F["th"].set_params(theta)
    for r in F["rows"]:
        m = F["th"].value(r["quantity"], r["salt"], r["ref"], r["y"], r["T"])
        out["thermo"].append((r, m, -0.5 * ((m - r["data"]) / r["sigma"]) ** 2 if np.isfinite(m) else -np.inf))
    a = F["args"]; n_liq = F["n_liq"]
    for p in F["pts"]:
        other = ""
        try:
            dfs = driving_forces(F["th"], p["y"], p["T_K"], [p["df_sample"]] + p["df_others"])
            for j, (k_off, n_at) in enumerate(p["df_off"]):
                if k_off is not None:
                    A, B = theta[n_liq + 2 * k_off], theta[n_liq + 2 * k_off + 1]
                    dfs[j] -= (A + B * p["T_K"]) / n_at
            r = dfs[0] / p["df_slope"]
            fin = [(d, k) for k, d in enumerate(dfs[1:]) if np.isfinite(d)]
            o, ko = max(fin) if fin else (-np.inf, None)
            e = max(0.0, o) / p["df_slope"]
            other = p["df_other_names"][ko] if ko is not None else ""
        except Exception:
            r, e = np.nan, 0.0
        rr = float(np.clip(r, -a.window, a.window)) if np.isfinite(r) else a.window
        ee = min(e, a.window) if np.isfinite(e) else a.window
        out["pts"].append(dict(p=p, r=r, e=e, other=other, failed=not np.isfinite(r),
                               c=-0.5 * ((rr / p["T_unc"]) ** 2 + (ee / p["T_unc"]) ** 2)))
    return out


def print_components(theta, title):
    c = _components(theta)
    th = sum(x[2] for x in c["thermo"]); lq = sum(x["c"] for x in c["pts"])
    res = [(x[1] - x[0]["data"]) / 1000.0 for x in c["thermo"] if np.isfinite(x[1])]
    print(f"\n  === {title}: log-prob {c['prior'] + th + lq:.1f} = prior {c['prior']:.1f} + thermo {th:.1f} "
          f"(RMS {np.sqrt(np.mean(np.square(res))) if res else float('nan'):.2f} kJ/mol) + liquidus {lq:.1f}", flush=True)
    by = {}
    for x in c["pts"]:
        b = by.setdefault(x["p"]["solids"][0], [0, 0.0, 0])
        b[0] += 1; b[1] += x["c"]; b[2] += x["failed"]
    for k, (n, v, nf) in sorted(by.items(), key=lambda t: t[1][1]):
        print(f"     {k:16s} {n:3d} points  log-prob {v:9.1f}  failed {nf}")
    print("     largest contributions:   y      T_C   expected solid    unc   slope      r(K)     e(K)  other  -> log-prob")
    for x in sorted(c["pts"], key=lambda x: x["c"])[:15]:
        p = x["p"]
        print(f"       {p['y']:.4f} {p['T_K'] - C2K:7.1f}  {p['solids'][0]:16s} {p['T_unc']:5.1f} {p['df_slope']:6.2f} "
              f"{x['r']:9.1f} {x['e']:8.1f}  {x['other'][:14]:14s} {x['c']:9.1f}{'  FAILED' if x['failed'] else ''}"
              f"{'  CAPPED' if (np.isfinite(x['r']) and abs(x['r']) > _F['args'].window) or x['e'] > _F['args'].window else ''}"
              f"{'  slope=fallback' if p.get('df_slope_fallback') else ''}", flush=True)


def _neg_phi(x):
    """objective for the global optimizer (picklable, runs in pool workers)"""
    v = _log_prob_phi(np.asarray(x, dtype=float))
    return -v if np.isfinite(v) else 1e12


def _tpairs(coeffs, n_offs, n_poffs=0):
    """(index of a, index of b) for every a + b*T pair being fitted: liquid terms and compound corrections."""
    by_term = {}
    for j, (i, k, _) in enumerate(coeffs):
        by_term.setdefault(i, {})[k] = j
    pairs = [(d["a"], d["b"]) for d in by_term.values() if "a" in d and "b" in d]
    n = len(coeffs)
    pairs += [(n + 2 * g, n + 2 * g + 1) for g in range(n_offs)]
    m = n + 2 * n_offs
    return pairs + [(m + 2 * g, m + 2 * g + 1) for g in range(n_poffs)]


def _to_orig(phi, pairs, Tref):
    """sampled parameters (a' = a + b*Tref, b) -> model parameters (a, b); works on (..., ndim) arrays."""
    th = np.array(phi, dtype=float, copy=True)
    for ia, ib in pairs:
        th[..., ia] = th[..., ia] - Tref * th[..., ib]
    return th


def _to_phi(theta, pairs, Tref):
    ph = np.array(theta, dtype=float, copy=True)
    for ia, ib in pairs:
        ph[..., ia] = ph[..., ia] + Tref * ph[..., ib]
    return ph


def _log_prob_phi(phi):
    """log-probability in the sampler's T-centred coordinates (the prior and model use the original a, b;
    the transformation is linear with unit Jacobian, so the posterior is unchanged)."""
    return _log_prob(_to_orig(np.asarray(phi, dtype=float), _F.get("pairs", []), _F.get("Tref", 0.0)))


def _safe(fn, *a):
    """pycalphad call that returns NaN instead of crashing (0.11.2's solver can divide by zero)."""
    try:
        v = fn(*a)
        return v if np.all(np.isfinite(v)) else np.nan
    except Exception:
        return np.nan


_B = {}


def _band_init(db_yaml, system, coeffs, args, y_grid, bounds, use_fast):
    _, _, _, _, lq = _setup(db_yaml, system, coeffs, args, use_fast)
    _B.update(lq=lq, args=args, y_grid=y_grid, bounds=bounds)


def _band_run(task):
    k, theta = task
    _B["lq"].set_params(theta)
    return k, _B["lq"].curve(_B["y_grid"], _B["bounds"], _B["args"].coarse_dT, _B["args"].fine_dT)


def _curves(task):
    """Model curves for every thermochemical group, for one parameter set."""
    theta, groups, yg = task
    th = _F["th"]
    th.set_params(theta)
    out = {}
    for key in groups:
        q, salt, ref, T = key
        vals = []
        for y in yg:
            try:
                vals.append(th.value(q, salt, ref, y, T))
            except Exception:
                vals.append(np.nan)
        out[key] = np.array(vals)
    return out


# ----------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--th-csv", nargs="*", default=[])
    ap.add_argument("--pd-csv", nargs="*", default=[])
    ap.add_argument("--use-solids", nargs="*", default=[],
                    help="only fit liquidus points whose solid is one of these (e.g. MgCl2)")
    ap.add_argument("--sigma-act", type=float, default=0.02)
    ap.add_argument("--sigma-E", type=float, default=200.0, help="J, for dHmix/dGmix")
    ap.add_argument("--sigma-T", type=float, default=10.0, help="K, if the CSV has no T_unc_K")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--walkers-per-param", type=int, default=3)
    ap.add_argument("--prior-scale", type=float, default=1.0)
    ap.add_argument("--burn-in", type=float, default=0.5)
    ap.add_argument("--n-draws", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--window", type=float, default=150.0)
    ap.add_argument("--liquidus-score", choices=["temperature", "driving-force"], default="temperature",
                    help="temperature: model liquidus vs data (default). driving-force: the solid's driving "
                         "force in the liquid at each data point, converted to kelvin (smooth even where "
                         "the model liquid separates; the approach ESPEI uses for phase boundaries)")
    ap.add_argument("--coarse-dT", type=float, default=10.0)
    ap.add_argument("--fine-dT", type=float, default=1.0)
    ap.add_argument("--dT", type=float, default=3.0)
    ap.add_argument("--dy", type=float, default=0.025)
    ap.add_argument("--resume", help="trace.npy of an earlier run: start the walkers where that run ended "
                                     "(continues a run that was still drifting, instead of restarting)")
    ap.add_argument("--fit-compounds", nargs="*", default=[],
                    help="compounds whose energy gets a fitted correction A + B*T (e.g. KAl4F13)")
    ap.add_argument("--compound-prior-a", type=float, default=20000.0, help="prior width of A (J/mol)")
    ap.add_argument("--compound-prior-b", type=float, default=20.0, help="prior width of B (J/mol/K)")
    ap.add_argument("--selftest-warn-only", action="store_true",
                    help="continue (with a warning) if the thermo self-test disagrees")
    ap.add_argument("--fit-pair-offsets", nargs="*", default=[], metavar="PAIR",
                    help="DIAGNOSTIC: fit an extra A + B*T on named liquid end members (e.g. Al1F3), on top of "
                         "their YAML add; shared by every binary with that cation, so not adoptable on its own")
    ap.add_argument("--pair-prior-a", type=float, default=20000.0)
    ap.add_argument("--pair-prior-b", type=float, default=20.0)
    ap.add_argument("--pdens", type=int, default=None,
                    help="starting-grid density for liquid-only calculations (pycalphad default if omitted); "
                         "10 matched the default exactly for the fluoride fits, 2 was too coarse")
    ap.add_argument("--tref", type=float, default=-1.0,
                    help="sample a + b*T terms as (a + b*Tref, b): -1 = mean data temperature (default), 0 = off")
    ap.add_argument("--diagnose", action="store_true",
                    help="print the log-probability at the starting parameters split by group and the largest per-point "
                         "contributions (driving-force score), then stop")
    ap.add_argument("--optimizer", choices=["powell", "de"], default="powell",
                    help="--optimize-first method: powell (local, one process; N = evaluations) or de (scipy "
                         "differential_evolution, global within start +- --de-span prior widths, parallel over --workers; "
                         "N = generations)")
    ap.add_argument("--de-span", type=float, default=2.0, help="de bounds: start +- this many prior widths")
    ap.add_argument("--de-popsize", type=int, default=10, help="de population per parameter")
    ap.add_argument("--optimize-first", type=int, default=0, metavar="N",
                    help="find the best fit first (Powell, up to N evaluations, one process), then start the "
                         "walkers around it; ignored with --resume")
    ap.add_argument("--moves", choices=["stretch", "de"], default="stretch",
                    help="sampler moves: stretch (emcee default) or de (differential evolution + snooker; "
                         "better for strongly correlated parameters, e.g. fits with compound corrections)")
    ap.add_argument("--check", action="store_true", help="2 iterations, few draws: test the pipeline")
    ap.add_argument("--no-compiled", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="thermo")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat")
    return ap


def _run(args):
    global PDENS
    PDENS = args.pdens
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())
    args.y_range = None
    if args.check:
        args.iterations, args.n_draws = 2, 3
    system = args.system
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    coeffs = select_terms(db_yaml, system)
    rng = np.random.default_rng(args.seed)
    out = workdir() / "perturb_results" / system
    work = out / f"fit_liquid_{args.tag}"
    work.mkdir(parents=True, exist_ok=True)

    dbf, symbols, lit, th, lq = _setup(db_yaml, system, coeffs, args, use_fast=False)
    offs = compound_offsets(db_yaml, args.fit_compounds)
    poffs = pair_offsets(db_yaml, args.fit_pair_offsets)
    for name, cat, an, sa, sb in poffs:
        print(f"   {sa}, {sb}  liquid end-member offset for {name} ({cat}/{an}): A + B*T on top of its YAML add "
              "(start 0; DIAGNOSTIC, shared by all binaries with this cation)")
    print(f"{system}: fitting {len(coeffs)} coefficients:")
    for (i, k, v), s in zip(coeffs, symbols):
        print(f"   {s}  {db_yaml['liquid']['excess'][i]['ref']:32s} {k} = {v}")
    for label, members, sa, sb in offs:
        tied = " (one correction shared by all)" if len(members) > 1 else ""
        print(f"   {sa}, {sb}  energy correction for {label}{tied} (A + B*T per formula unit, start 0)")

    # --- data ---
    th_rows = load_thermo(args.th_csv, system, db_yaml, args)
    pd_all = rd.load_phase_points(args.pd_csv, system, dbf, db_yaml) if args.pd_csv else []
    keep = {rd.solid_phase(dbf, s) for s in args.use_solids}
    pd_pts = [p for p in pd_all if p["kind"] == "liquidus" and (not keep or p["solids"][0] in keep)]
    for p in pd_pts:
        p["T_unc"] = p["T_unc"] or args.sigma_T
    print(f"  data: {len(th_rows)} thermochemical points, {len(pd_pts)} of {len(pd_all)} liquidus points used")
    if len(th_rows) + len(pd_pts) < len(coeffs) + 2 * len(offs) + 2 * len(poffs) + 2:
        raise SystemExit("not enough data for the number of parameters")

    # --- self-tests: compiled liquidus path, and thermo path vs the validated checker ---
    spec = TARGETS[system]
    temps = [t for _, _, t in spec["targets"]] + [PURE_MELTING[s] for s in spec["salts"]]
    T_full = np.arange(min(temps) - 150 + C2K, max(temps) + 60 + C2K, args.dT)
    phases = join_phases(dbf, db_yaml, system)
    use_fast = (not args.no_compiled) and self_test(dbf, db_yaml, system, symbols, lit, phases, T_full, args)
    thf = ThermoModel(dbf, db_yaml, system, symbols, lit, fast=use_fast)
    worst = 0.0
    for r in th_rows[:: max(1, len(th_rows) // 5)]:
        a = thf.value(r["quantity"], r["salt"], r["ref"], r["y"], r["T"])
        b = rd.model_value(dbf, db_yaml, system, r["quantity"], r["salt"], r["y"], r["T"], r["ref"])
        tol = 0.002 if r["quantity"] == "activity" else 20.0      # the two paths compute the same liquid
        worst = max(worst, abs(a - b) / tol)
        print(f"  thermo self-test {r['quantity']:8s} {r['salt']:6s} y={r['y']:.3f}: fit-path {a:.5g}  checker {b:.5g}")
    if worst > 1:
        msg = "thermo self-test FAILED: fit path disagrees with realdata.py check (same liquid, two paths)"
        if not args.selftest_warn_only:
            raise SystemExit(msg + "; rerun with --selftest-warn-only to continue anyway")
        print("  WARNING: " + msg + " -- continuing because of --selftest-warn-only")
    print("  thermo self-test passed")

    if args.liquidus_score == "driving-force" and pd_pts:
        s_els, _ = join_conditions(*(salt_stoich(db_yaml, s) for s in spec["salts"]), 0.5)
        comps = s_els + ["VA"]
        dT_probe = 4.0
        all_solids = [ph for ph in phases if ph != "LIQUID"]
        for p in pd_pts:
            p["df_sample"] = solid_samples(dbf, comps, p["solids"][0], p["T_K"])
            # other solids, EXCEPT other forms of the assigned compound (same composition, e.g. alpha/beta AlF3):
            # those describe the same misfit and would count it twice
            X0 = p["df_sample"][1][0] if len(p["df_sample"][1]) == 1 else None
            others = []
            for ph in all_solids:
                if ph == p["solids"][0]:
                    continue
                smp = solid_samples(dbf, comps, ph, p["T_K"])
                if X0 is not None and len(smp[1]) == 1 and np.allclose(smp[1][0], X0, atol=1e-9):
                    continue
                others.append((ph, smp))
            p["df_other_names"] = [ph for ph, _ in others]
            p["df_others"] = [smp for _, smp in others]
            # which samples belong to a compound with a fitted correction (solid samples are taken with the
            # corrections at zero; the scoring subtracts the current correction per mole of atoms)
            p["df_off"] = [(next((k for k, o in enumerate(offs) if any(m[1] == ph for m in o[1])), None),
                            next((m[2] for o in offs for m in o[1] if m[1] == ph), 1.0))
                           for ph in [p["solids"][0]] + p["df_other_names"]]
            try:     # slope d(DF)/dT at the starting parameters converts J/mol-atoms to kelvin
                d0 = driving_force(thf, p["y"], p["T_K"], p["df_sample"])
                d1 = driving_force(thf, p["y"], p["T_K"] + dT_probe, solid_samples(dbf, comps, p["solids"][0], p["T_K"] + dT_probe))
                slope = abs((d1 - d0) / dT_probe)
            except Exception:
                slope = np.nan
            ok_slope = bool(np.isfinite(slope) and slope > 1.0)
            p["df_slope"] = slope if ok_slope else np.nan
            p["df_slope_fallback"] = not ok_slope
        for p in pd_pts:                     # fallback: median slope of the points with the same solid (else 10)
            if p["df_slope_fallback"]:
                same = [q["df_slope"] for q in pd_pts if q["solids"][0] == p["solids"][0] and not q["df_slope_fallback"]]
                p["df_slope"] = float(np.median(same)) if same else 10.0
                print(f"  slope fallback at y={p['y']:.3f} {p['solids'][0]}: {p['df_slope']:.2f} J/mol-atom/K "
                      f"(median of {len(same)} points with the same solid)")
        # self-test: at the model's own liquidus the driving force must be ~0 K, and at the data
        # point the converted value should be close to (data T - model liquidus)
        lq0 = LiquidusCalc(dbf, db_yaml, system, symbols, lit, phases, fast=use_fast)
        print("  driving-force self-test (starting parameters):")
        for p in pd_pts[:: max(1, len(pd_pts) // 6)]:
            Tm = lq0.curve(np.array([p["y"]]), [(p["T_K"] - 200, p["T_K"] + 200)], args.coarse_dT, args.fine_dT)[0] + C2K
            if not np.isfinite(Tm):
                print(f"    y={p['y']:.3f} {p['solids'][0]:14s}: model liquidus not found nearby (skipped)")
                continue
            at_m = driving_force(thf, p["y"], Tm, solid_samples(dbf, comps, p["solids"][0], Tm)) / p["df_slope"]
            dfs = driving_forces(thf, p["y"], p["T_K"], [p["df_sample"]] + p["df_others"])
            at_d = dfs[0] / p["df_slope"]
            k = int(np.argmax(dfs[1:])) if len(dfs) > 1 else None
            other = (f"   most stable other solid: {p['df_other_names'][k]} {dfs[1 + k] / p['df_slope']:+.1f} K"
                     + (" <- MORE stable than the liquid here" if dfs[1 + k] > 0 else "")) if k is not None else ""
            print(f"    y={p['y']:.3f} {p['solids'][0]:14s}: at model liquidus {at_m:+6.1f} K (should be ~0)   "
                  f"at data point {at_d:+7.1f} K vs liquidus difference {p['T_K'] - Tm:+7.1f} K   "
                  f"(slope {p['df_slope']:.2f} J/mol-atom/K){other}")

    # --- MCMC ---
    import emcee
    moves = ([(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
             if args.moves == "de" else None)
    width = prior_widths(coeffs, args)
    for j, (i, k, _) in enumerate(coeffs):              # per-term prior width from the YAML (prior_sd: {a:, b:})
        sd = db_yaml["liquid"]["excess"][i].get("prior_sd", {}).get(k)
        if sd:
            width[j] = float(sd)
    if offs:
        width = np.concatenate([width, np.tile([args.compound_prior_a, args.compound_prior_b], len(offs))])
    if poffs:
        width = np.concatenate([width, np.tile([args.pair_prior_a, args.pair_prior_b], len(poffs))])
    print("  prior widths: " + ", ".join(f"{symbols[j]} {w:g}" for j, w in enumerate(width)))
    ndim = len(lit)
    nw = max(2 * ndim, args.walkers_per_param * ndim)
    nw += nw % 2
    p0 = lit + 0.1 * np.abs(lit) * rng.standard_normal((nw, ndim))
    if ndim > len(coeffs):     # corrections and offsets start at zero: spread them by 10% of their prior width
        p0[:, len(coeffs):] = 0.1 * width[len(coeffs):] * rng.standard_normal((nw, ndim - len(coeffs)))
    if args.resume:
        prev = np.load(args.resume)                    # (walkers, iterations, params)
        last = prev[:, -1, :]
        if prev.shape[2] == len(coeffs) and ndim > len(coeffs):      # earlier run without the corrections
            pad = 0.1 * width[len(coeffs):] * rng.standard_normal((len(last), ndim - len(coeffs)))
            last = np.hstack([last, pad])
            print("  --resume: earlier run had no compound corrections; they start at 0")
        elif prev.shape[2] != ndim:
            raise SystemExit(f"--resume: {args.resume} has {prev.shape[2]} parameters, this fit has {ndim}")
        if len(last) >= nw:
            p0 = last[:nw].copy()
        else:                                          # more walkers now: fill by jittering earlier ones
            extra = last[rng.integers(0, len(last), nw - len(last))]
            p0 = np.vstack([last, extra * (1 + 1e-3 * rng.standard_normal(extra.shape))])
        print(f"  resuming from the last positions in {args.resume} ({prev.shape[1]} earlier iterations)")
    # T-centred sampling: a' = a + b*Tref removes most of the a-b correlation of a + b*T terms
    pairs = _tpairs(coeffs, len(offs) if offs else 0, len(poffs))
    if args.tref is not None and args.tref < 0:            # auto: mean temperature of the data (K)
        temps = [float(p["T_K"]) for p in pd_pts] + [float(r["T"]) for r in th_rows]
        Tref = float(np.mean(temps)) if temps else 1000.0
    else:
        Tref = float(args.tref or 0.0)
    if not pairs:
        Tref = 0.0
    print(f"  T-centred sampling: Tref = {Tref:.0f} K for {len(pairs)} a + b*T pair(s)" if Tref
          else "  T-centring off")
    if args.diagnose:
        if args.liquidus_score != "driving-force":
            raise SystemExit("--diagnose needs --liquidus-score driving-force")
        _init(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs, Tref)
        print_components(np.asarray(lit, dtype=float), "starting parameters (database values, corrections 0)")
        return
    if args.optimize_first and not args.resume and args.optimizer == "de":
        from scipy.optimize import differential_evolution
        _init(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs, Tref)
        x0 = _to_phi(np.asarray(lit, dtype=float), pairs, Tref)
        wphi = np.array(width, dtype=float)
        for ia, ib in pairs:
            wphi[ia] = np.hypot(width[ia], Tref * width[ib])
        bounds = list(zip(x0 - args.de_span * wphi, x0 + args.de_span * wphi))
        print_components(np.asarray(lit, dtype=float), "start")
        print(f"  optimizer first: differential evolution, {args.optimize_first} generations, population "
              f"{args.de_popsize} x {ndim}, bounds start +- {args.de_span} prior widths, {args.workers} workers", flush=True)
        t_opt = time.time(); gen = [0]

        def cb(xk, convergence=None):
            gen[0] += 1
            if gen[0] % 5 == 0:
                print(f"    de generation {gen[0]}: best log-prob {-_neg_phi(xk):.1f} "
                      f"({(time.time() - t_opt) / 60:.1f} min)", flush=True)
        with Pool(args.workers, initializer=_init,
                  initargs=(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs, Tref)) as dpool:
            res = differential_evolution(_neg_phi, bounds, x0=x0, maxiter=args.optimize_first, popsize=args.de_popsize,
                                         workers=dpool.map, updating="deferred", polish=False, tol=1e-8,
                                         seed=args.seed, callback=cb, init="latinhypercube")
        best = _to_orig(res.x, pairs, Tref)
        print(f"  optimizer: log-prob {-_neg_phi(x0):.1f} -> {-res.fun:.1f} ({res.nfev} evaluations, "
              f"{(time.time() - t_opt) / 60:.1f} min); walkers start around the optimum", flush=True)
        print_components(best, "differential-evolution optimum")
        for j in range(ndim):
            at_edge = min(abs(res.x[j] - bounds[j][0]), abs(res.x[j] - bounds[j][1])) < 0.02 * (bounds[j][1] - bounds[j][0])
            print(f"     {symbols[j]:6s} start {lit[j]:12.5g}  optimum {best[j]:12.5g}{'   AT DE BOUND' if at_edge else ''}")
        p0 = _to_orig(res.x + 0.01 * wphi * rng.standard_normal((nw, ndim)), pairs, Tref)
    elif args.optimize_first and not args.resume:
        from scipy.optimize import minimize
        _init(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs, Tref)
        x0 = _to_phi(np.median(p0, axis=0), pairs, Tref)
        n_eval = [0]
        t_opt = time.time()

        def neg(x):
            n_eval[0] += 1
            v = _log_prob_phi(x)
            if n_eval[0] % 50 == 0:
                print(f"    optimizer: {n_eval[0]} evaluations, log-prob {v:.1f} ({(time.time() - t_opt) / 60:.1f} min)",
                      flush=True)
            return -v if np.isfinite(v) else 1e12
        print(f"  optimizer first: Powell, up to {args.optimize_first} evaluations (one process)", flush=True)
        res = minimize(neg, x0, method="Powell", options={"maxfev": args.optimize_first, "xtol": 1e-3, "ftol": 1e-6})
        print(f"  optimizer: log-prob {-neg(x0):.1f} -> {-res.fun:.1f} after {n_eval[0]} evaluations; "
              f"walkers start around the optimum", flush=True)
        wphi = np.array(width, dtype=float)
        for ia, ib in pairs:
            wphi[ia] = np.hypot(width[ia], Tref * width[ib])
        p0 = _to_orig(res.x + 0.02 * wphi * rng.standard_normal((nw, ndim)), pairs, Tref)
    p0_phi = _to_phi(p0, pairs, Tref)
    print(f"  MCMC: {nw} walkers, {args.iterations} iterations, {args.workers} workers", flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=_init,
              initargs=(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width, pairs, Tref)) as pool:
        sampler = emcee.EnsembleSampler(nw, ndim, _log_prob_phi, pool=pool, moves=moves)
        for k, _ in enumerate(sampler.sample(p0_phi, iterations=args.iterations), 1):
            if k == 1 or k % 10 == 0 or k == args.iterations:
                el = time.time() - t0
                print(f"    iteration {k}/{args.iterations} ({el/60:.1f} min, ~{el/k*(args.iterations-k)/60:.1f} min left)",
                      flush=True)
    trace, lnprob = chain_and_lnprob(sampler)
    trace = _to_orig(trace, pairs, Tref)                     # saved as the model's own a, b
    np.save(work / "trace.npy", trace)
    np.save(work / "lnprob.npy", lnprob)
    print(f"  mean acceptance {np.mean(sampler.acceptance_fraction):.2f} (healthy ~0.2-0.5)")
    convergence_report(lnprob, work, system, args)
    post = trace[:, int(args.burn_in * trace.shape[1]):, :].reshape(-1, ndim)
    med = np.median(post, axis=0)

    with open(work / "posterior.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "term", "coeff", "literature", "median", "std", "p2.5", "p97.5"])
        for j, (i, k, v) in enumerate(coeffs):
            s = post[:, j]
            w.writerow([symbols[j], db_yaml["liquid"]["excess"][i]["ref"], k, v, med[j], s.std(),
                        np.percentile(s, 2.5), np.percentile(s, 97.5)])
        for n, (name, *_r) in enumerate(offs):
            for kk, lab in ((0, "a"), (1, "b")):
                j = len(coeffs) + 2 * n + kk
                s = post[:, j]
                w.writerow([symbols[j], f"compound {name}", lab, 0.0, med[j], s.std(),
                            np.percentile(s, 2.5), np.percentile(s, 97.5)])
        for n, (name, *_r) in enumerate(poffs):
            for kk, lab in ((0, "a"), (1, "b")):
                j = len(coeffs) + 2 * len(offs) + 2 * n + kk
                s = post[:, j]
                w.writerow([symbols[j], f"pair {name}", lab, 0.0, med[j], s.std(),
                            np.percentile(s, 2.5), np.percentile(s, 97.5)])
    y_post = copy.deepcopy(db_yaml)
    for (i, k, _), m in zip(coeffs, med):
        y_post["liquid"]["excess"][i]["coeffs"][k] = float(m)
        y_post["liquid"]["excess"][i]["ref"] += f" | refit ({args.tag})"
    for n, (label, members, *_r) in enumerate(offs):   # fitted corrections -> solid add: {a, b}, each member
        for name, *_m in members:
            sol = y_post["compounds"][name]["solid"]
            old = sol.get("add") or {}
            sol["add"] = {"a": float(old.get("a", 0.0) + med[len(coeffs) + 2 * n]),
                          "b": float(old.get("b", 0.0) + med[len(coeffs) + 2 * n + 1])}
            sol["ref"] = str(sol.get("ref", "")) + f" | energy correction fitted ({args.tag})"
    for n, (name, *_r) in enumerate(poffs):              # fitted pair offsets -> that pair's add (DIAGNOSTIC)
        pr = next(p for p in y_post["liquid"]["pairs"] if isinstance(p, dict) and p["name"] == name)
        old = pr.get("add") or {}
        j = len(coeffs) + 2 * len(offs) + 2 * n
        pr["add"] = {"a": float(old.get("a", 0.0) + med[j]), "b": float(old.get("b", 0.0) + med[j + 1])}
    (work / f"posterior_{system}.yaml").write_text(yaml.safe_dump(y_post, sort_keys=False))
    print(f"  wrote posterior.csv and posterior_{system}.yaml (medians) in {work}")

    draws = post[rng.choice(len(post), size=min(args.n_draws, len(post)), replace=False)]

    # --- phase diagram band ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y_grid = make_y_grid(args)
    calc = LiquidusCalc(dbf, db_yaml, system, symbols, lit, phases, fast=use_fast)
    full = [(T_full[0], T_full[-1])] * len(y_grid)
    def _curve_or_nan():
        try:
            return calc.curve(y_grid, full, args.coarse_dT, args.fine_dT)
        except Exception as e:
            print(f"  (liquidus curve failed in the solver: {type(e).__name__}; plotted as a gap)")
            return np.full(len(y_grid), np.nan)
    base = _curve_or_nan()
    calc.set_params(med)
    medc = _curve_or_nan()
    bounds = [(b + C2K - args.window, b + C2K + args.window) if np.isfinite(b) else (T_full[0], T_full[-1])
              for b in medc]
    with Pool(args.workers, initializer=_band_init,
              initargs=(db_yaml, system, coeffs, args, y_grid, bounds, use_fast)) as pool:
        liq = [c for _, c in sorted(pool.imap_unordered(_band_run, list(enumerate(draws))))]
    liq = np.array(liq)
    lo, hi = np.nanpercentile(liq, 2.5, axis=0), np.nanpercentile(liq, 97.5, axis=0)
    s1, s2 = spec["salts"]
    row = rd.manifest_row(system)
    x_salt = row["x_salt"] if row else s2
    flip = x_salt == s1
    xg = 1 - y_grid if flip else y_grid
    o = np.argsort(xg)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.fill_between(xg[o], lo[o], hi[o], color="tab:blue", alpha=0.3, label="95% posterior band")
    ax.plot(xg[o], base[o], "k-", lw=1.5, label="literature (published parameters)")
    ax.plot(xg[o], medc[o], "--", color="tab:blue", lw=1.3, label="refit (posterior median)")
    used = {id(p) for p in pd_pts}
    for flag, style, lab in ((True, dict(color="tab:red"), "liquidus data, fitted"),
                             (False, dict(color="grey", mfc="none"), "liquidus data, not fitted")):
        sel = [p for p in pd_all if (id(p) in used) == flag and p["kind"] == "liquidus"]
        if sel:
            ax.plot([1 - p["y"] if flip else p["y"] for p in sel], [p["T_K"] - C2K for p in sel], "o",
                    ms=5, label=lab, **style)
    if row:
        ax.set_xlim(float(row["x_min"]), float(row["x_max"]))
        ax.set_ylim(float(row["T_min_C"]), float(row["T_max_C"]))
    ax.set_xlabel(f"Mole fraction {x_salt}")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{system}: liquid refit to thermochemical + selected liquidus data")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{system}_fit_{args.tag}_diagram.png", dpi=150)
    plt.close(fig)

    # --- thermochemical data vs literature / refit / band ---
    groups = sorted({(r["quantity"], r["salt"], r["ref"], round(r["T"], 2)) for r in th_rows})
    yg = np.linspace(0.03, 0.97, 15)
    with Pool(args.workers, initializer=_init,
              initargs=(db_yaml, system, coeffs, args, use_fast, th_rows, pd_pts, width)) as pool:
        res = pool.map(_curves, [(t, groups, yg) for t in [lit, med, *draws]])
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    print("\n  RMS(model - data) per group:  literature -> refit")
    for ax, key in zip(axes[0], groups):
        q, salt, ref, T = key
        band = np.array([r[key] for r in res[2:]])
        sc = 1e-3 if q != "activity" else 1.0
        ax.fill_between(yg, np.nanpercentile(band, 2.5, 0) * sc, np.nanpercentile(band, 97.5, 0) * sc,
                        color="tab:blue", alpha=0.3)
        ax.plot(yg, res[0][key] * sc, "k-", label="literature")
        ax.plot(yg, res[1][key] * sc, "--", color="tab:blue", label="refit (median)")
        rows = [r for r in th_rows if (r["quantity"], r["salt"], r["ref"], round(r["T"], 2)) == key]
        for src in sorted({r["source"] for r in rows}):
            sr = [r for r in rows if r["source"] == src]
            ax.plot([r["y"] for r in sr], [r["data"] * sc for r in sr], "o", mfc="none", label=src)
        thm = ThermoModel(dbf, db_yaml, system, symbols, lit, fast=use_fast)
        rl = np.array([_safe(thm.value, q, salt, ref, r["y"], r["T"]) - r["data"] for r in rows])
        thm.set_params(med)
        rm = np.array([_safe(thm.value, q, salt, ref, r["y"], r["T"]) - r["data"] for r in rows])
        unit = "" if q == "activity" else " (kJ/mol)"
        nfail = int(np.isnan(rl).sum() + np.isnan(rm).sum())
        print(f"   {q} {salt} {T - C2K:.0f} C: {np.sqrt(np.nanmean(np.square(rl))) * sc:.3g} -> "
              f"{np.sqrt(np.nanmean(np.square(rm))) * sc:.3g}{unit}"
              + (f"   ({nfail} point evaluations failed in the solver and were skipped)" if nfail else ""))
        ax.set_title(f"{q} {salt} {T - C2K:.0f} °C (ref {ref})", fontsize=9)
        ax.set_xlabel(f"mole fraction {s2}")
        ax.set_ylabel(q + unit)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{system}_fit_{args.tag}_thermo.png", dpi=140)
    plt.close(fig)
    print(f"\n  wrote {out}/{system}_fit_{args.tag}_diagram.png and _thermo.png")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()