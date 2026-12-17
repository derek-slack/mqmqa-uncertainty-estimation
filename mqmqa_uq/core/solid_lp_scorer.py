#!/usr/bin/env python3
"""
solid_lp_scorer.py - phase-boundary temperatures from a discrete Gibbs minimization (task T3).

Every phase is a finite set of tabulated constitutions: for each T, G_i (J per mole of atoms) and X_i (atom fractions
over the components). The equilibrium assemblage at bulk composition x is the minimum of

    G(lam) = sum_i lam_i G_i     subject to   sum_i lam_i X_i = x,   lam_i >= 0

(an LP; HiGHS). Its active set is the stable assemblage, and mixing points of the same phase reproduces the
common-tangent (two-phase) construction, so miscibility gaps come out of the same solve as liquid-solid equilibria.

Boundaries are found from a gap function
    g(T) = G_without(T) - G_all(T)  >=  0,
where G_without drops the phases whose presence defines the boundary (liquid for a solidus; one solid for a solvus
limit; one solid for an invariant). g > tol means the excluded phase is needed. The boundary is the temperature at
which g crosses tol, found by bisection. Infeasible G_without (bulk outside that phase set) counts as "needed".

Conventions and limits:
  * Every phase's grid must span its full composition range at that T; otherwise the hull is truncated and the
    boundary is wrong. Grid resolution sets the accuracy of the hull (interpolation between grid points is LP mixing).
  * Compositions are atom fractions over a common component list; G and X must be on the same per-mole-of-atoms basis.
  * Liquid enters through liquid(T) -> (G, X), typically a pycalphad calculate(LIQUID) sample at T. Cache it.
  * Tolerance tol (J/mol atoms) sets the boundary definition. The boundary's bias scales as sqrt(tol) (validated:
    10 K at 0.5 J, 0.3 K at 5e-4 J on a regular solution), so keep tol small, but not below the LP round-off, which
    is ~1e-6 J at G ~ 1e4 J/mol. Default 1e-4 J. Scale tol with |G| if the system's energies are much larger.
    Bisection tolerance is 0.01 K.
"""
import numpy as np
from scipy.optimize import linprog

INF = np.inf


class SolidSystem:
    """Container for phases; phases maps name -> callable(T) -> (G array (n,), X array (n, ncomp))."""

    def __init__(self, phases, liquid=None, components=None):
        self.phases = dict(phases)
        self.liquid = liquid                       # callable(T) or None
        self.components = components
        self._cache = {}

    def points(self, T, names):
        """Stacked (G, X, labels) for the requested phase names at T (liquid is named 'LIQUID')."""
        Gs, Xs, labs = [], [], []
        for n in names:
            key = (n, round(float(T), 6))
            if key not in self._cache:
                fn = self.liquid if n == "LIQUID" else self.phases[n]
                G, X = fn(float(T))
                self._cache[key] = (np.asarray(G, float), np.asarray(X, float))
            G, X = self._cache[key]
            Gs.append(G)
            Xs.append(X)
            labs += [n] * len(G)
        if not Gs:
            return np.zeros(0), np.zeros((0, 0)), []
        return np.concatenate(Gs), np.vstack(Xs), labs


def min_gibbs(sys_, T, x, names):
    """LP minimum of G at bulk x using the phases in names. Returns (G_min, lam, labels) or (INF, None, None)."""
    G, X, labs = sys_.points(T, names)
    if len(G) == 0:
        return INF, None, None
    ok = np.isfinite(G)
    G, X = G[ok], X[ok]
    labs = [l for l, k in zip(labs, ok) if k]
    res = linprog(G, A_eq=X.T, b_eq=np.asarray(x, float), bounds=(0, None), method="highs")
    if res.status != 0:
        return INF, None, None
    lam = res.x
    return float(res.fun), lam, labs


def assemblage(sys_, T, x, names=None, min_frac=1e-6):
    """Stable phases at (T, x): {phase: (mole fraction of atoms in that phase, X vector of the point(s))}."""
    names = list(sys_.phases) + (["LIQUID"] if sys_.liquid is not None else []) if names is None else names
    Gm, lam, labs = min_gibbs(sys_, T, x, names)
    if lam is None:
        return None
    out = {}
    G, X, _ = sys_.points(T, names)
    ok = np.isfinite(G)
    X = X[ok]
    for w, lab, Xi in zip(lam, labs, X):
        if w > min_frac:
            out.setdefault(lab, [0.0, []])
            out[lab][0] += w
            out[lab][1].append(Xi)
    return out


def gap(sys_, T, x, excluded, tol=1e-4):
    """g(T) = G_without - G_all at bulk x. 'excluded' is a set of phase names to drop. Returns (g, needed)."""
    names_all = list(sys_.phases) + (["LIQUID"] if sys_.liquid is not None else [])
    G_all, _, _ = min_gibbs(sys_, T, x, names_all)
    names_wo = [n for n in names_all if n not in excluded]
    G_wo, _, _ = min_gibbs(sys_, T, x, names_wo)
    if not np.isfinite(G_all):
        raise RuntimeError(f"no equilibrium at T={T:.2f} K, x={x}")
    if not np.isfinite(G_wo):
        return INF, True
    g = G_wo - G_all
    return g, g > tol


def boundary_T(sys_, x, excluded, T_lo, T_hi, tol=1e-4, dT=0.01):
    """Temperature where the excluded phase(s) stop being needed, bisecting on [T_lo, T_hi].
    The excluded phase must be needed at one end and not at the other; raises if not bracketed."""
    _, need_lo = gap(sys_, T_lo, x, excluded, tol)
    _, need_hi = gap(sys_, T_hi, x, excluded, tol)
    if need_lo == need_hi:
        raise ValueError(f"not bracketed: needed at T_lo={need_lo}, at T_hi={need_hi} (x={x}, excluded={excluded})")
    while abs(T_hi - T_lo) > dT:
        Tm = 0.5 * (T_lo + T_hi)
        _, need_m = gap(sys_, Tm, x, excluded, tol)
        if need_m == need_lo:
            T_lo = Tm
        else:
            T_hi = Tm
    return 0.5 * (T_lo + T_hi)


# ------------------------------------------------------------------------------------------- boundary types
def solidus_T(sys_, x, T_lo, T_hi, tol=1e-4):
    """Solidus at bulk x: the highest T at which the solid-only assemblage is stable (liquid just disappears)."""
    return boundary_T(sys_, x, {"LIQUID"}, T_lo, T_hi, tol)


def solvus_T(sys_, x, phase_only, T_lo, T_hi, tol=1e-4):
    """Solvus at bulk x between phase_only and its partner solid(s). Solid-only test: g = G(phase_only alone) minus
    G(all solids). Zero when the bulk lies on the boundary of phase_only's range; needed (g > 0) inside the gap.
    The system's liquid is ignored here, so call this below the solidus only."""
    solid_only = SolidSystem(sys_.phases, liquid=None, components=sys_.components)
    excl = {n for n in sys_.phases if n != phase_only}
    return boundary_T(solid_only, x, excl, T_lo, T_hi, tol)


def invariant_T(sys_, x, phase_absent, T_lo, T_hi, tol=1e-4):
    """Invariant (or any assemblage change) at bulk x: temperature where phase_absent stops being needed."""
    return boundary_T(sys_, x, {phase_absent}, T_lo, T_hi, tol)