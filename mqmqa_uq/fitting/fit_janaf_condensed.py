#!/usr/bin/env python
"""
Fit NIST-JANAF condensed-phase tables to the database's compound interval format:
  [Tmax, H298 (J/mol), S298 (J/mol/K), [[c, e], ...]]   Cp = sum c T^e
  later intervals: [Tmax, null, null, [[c, e], ...]]    (H and S continuous)

H298 = delta-f H(298.15) of the table (element reference, same convention as the YAML).
Each interval's Cp is fitted by least squares to the tabulated Cp; G(T) is then checked
against the table: G = dfH298 + [H - H298] - T*S.

Usage:
  python -m mqmqa_uq.fitting.fit_janaf_condensed TABLE.txt --breaks 1350 --tmax 4000 [--exps 0,1,-2,-0.5]
  (--breaks: interior interval boundaries, e.g. a glass transition where Cp jumps)
"""
from __future__ import annotations
import argparse, json, math, re
import numpy as np

T0 = 298.15

def parse_janaf(path):
    lines = open(path).read().splitlines()
    title = lines[0].strip()
    rows, transitions = [], []
    for ln in lines[2:]:
        toks = ln.split()
        if not toks:
            continue
        nums = []
        for t in toks:
            try:
                nums.append(float(t))
            except ValueError:
                break
        if "<-->" in ln or "TRANSITION" in ln:
            if len(nums) >= 5:
                transitions.append((nums[0], " ".join(toks[len(nums):])))
                rows.append(nums[:5] + [None])
            continue
        if len(nums) >= 5 and nums[0] >= T0 - 1e-9:
            dfh = nums[5] if len(nums) > 5 else None
            rows.append(nums[:5] + [dfh])
    # rows: T, Cp, S, -(G-H)/T, H-H298 (kJ), dfH (kJ)
    dfh298 = next(r[5] for r in rows if abs(r[0] - T0) < 1e-6)
    return title, rows, transitions, dfh298 * 1000.0

def H_S_increment(cps, Ta, Tb):
    dH = dS = 0.0
    for c, e in cps:
        dH += c * (math.log(Tb / Ta) if e == -1 else (Tb ** (e + 1) - Ta ** (e + 1)) / (e + 1))
        dS += c * (math.log(Tb / Ta) if e == 0 else (Tb ** e - Ta ** e) / e)
    return dH, dS

def model_HSG(intervals, T):
    H, S = intervals[0][1], intervals[0][2]
    Ta = T0
    for Tmax, _, _, cps in intervals:
        Tb = min(T, Tmax)
        if Tb > Ta:
            dH, dS = H_S_increment(cps, Ta, Tb)
            H += dH; S += dS
        if T <= Tmax:
            return H, S, H - T * S
        Ta = Tmax
    raise ValueError(f"T={T} above last interval")

def fit(path, breaks, tmax, exps):
    title, rows, trans, dfh298 = parse_janaf(path)
    S298 = next(r[2] for r in rows if abs(r[0] - T0) < 1e-6)
    bounds = [T0] + sorted(breaks) + [tmax]
    intervals = []
    for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        # use rows strictly inside (lo, hi], plus the duplicate transition row on the correct side
        pts = [(r[0], r[1]) for r in rows if lo - 1e-9 <= r[0] <= hi + 1e-9]
        # at a Cp jump the table repeats T: take the lower-side value for the lower interval
        if k > 0:
            pts = [p for p in pts if not (abs(p[0] - lo) < 1e-6)] + \
                  [next((r[0], r[1]) for r in reversed(rows) if abs(r[0] - lo) < 1e-6)]
        if k < len(bounds) - 2:
            hi_rows = [(r[0], r[1]) for r in rows if abs(r[0] - hi) < 1e-6]
            pts = [p for p in pts if abs(p[0] - hi) > 1e-6] + hi_rows[:1]
        T = np.array([p[0] for p in pts]); cp = np.array([p[1] for p in pts])
        use = list(exps) if np.ptp(cp) > 1e-6 else [0]   # constant-Cp segments get one term
        use = use[: max(1, min(len(use), len(T) - 1))]
        # Fit H and S increments from the interval start (linear in the Cp coefficients), so the
        # Gibbs energy itself is matched, not just Cp. Start values come from the table at lo
        # (on the lower side of any Cp jump; H and S are continuous there).
        r_lo = next(r for r in rows if abs(r[0] - lo) < 1e-6)
        H_lo = dfh298 + r_lo[4] * 1000.0; S_lo = r_lo[2]
        segs = [r for r in rows if lo + 1e-6 < r[0] <= hi + 1e-6]
        seen, uniq = set(), []
        for r in segs:                      # first occurrence of a repeated T (lower side)
            if r[0] not in seen:
                seen.add(r[0]); uniq.append(r)
        if len(uniq) == 0:
            raise ValueError("no table rows in interval")
        Ts = np.array([r[0] for r in uniq])
        dH_t = np.array([dfh298 + r[4] * 1000.0 - H_lo for r in uniq])
        dS_t = np.array([r[2] - S_lo for r in uniq])
        rowsA, rhs = [], []
        for Tk, h, sv in zip(Ts, dH_t, dS_t):
            inc = [H_S_increment([[1.0, e]], lo, Tk) for e in use]
            rowsA.append([d[0] - Tk * d[1] for d in inc]); rhs.append(h - Tk * sv)   # G increment
            rowsA.append([Tk * d[1] for d in inc]); rhs.append(Tk * sv)              # T*S increment
        A = np.array(rowsA); b = np.array(rhs)
        if len(use) > len(b):
            use = use[: len(b)]; A = A[:, : len(use)]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        cps = [[float(round(c, 8)), e] for c, e in zip(coef, use)]
        intervals.append([float(hi), round(dfh298, 3) if k == 0 else None,
                          round(S298, 4) if k == 0 else None, cps])
    # residuals vs table (all tabulated rows up to tmax, skipping duplicate jump rows)
    worst = {"G": 0.0, "H": 0.0, "S": 0.0}; worst_T = None
    for r in rows:
        if r[0] > tmax + 1e-9:
            continue
        Ht = dfh298 + r[4] * 1000.0; St = r[2]; Gt = Ht - r[0] * St
        Hm, Sm, Gm = model_HSG(intervals, r[0])
        for key, d in (("G", Gm - Gt), ("H", Hm - Ht), ("S", Sm - St)):
            if abs(d) > abs(worst[key]):
                worst[key] = d
                if key == "G":
                    worst_T = r[0]
    return title, intervals, trans, worst, worst_T

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--breaks", default="")
    ap.add_argument("--tmax", type=float, required=True)
    ap.add_argument("--exps", default="0,1,-2,-0.5")
    a = ap.parse_args()
    br = [float(x) for x in a.breaks.split(",") if x]
    ex = [float(x) if "." in x else int(x) for x in a.exps.split(",")]
    title, iv, trans, worst, wT = fit(a.table, br, a.tmax, ex)
    print(title); print("transitions in table:", trans)
    print("intervals:", json.dumps(iv))
    print(f"worst |model - table|: G {worst['G']:+.2f} J/mol at {wT} K, H {worst['H']:+.2f} J/mol, S {worst['S']:+.4f} J/mol/K")


# ----------------------------------------------------------------------------
# FactWeb (Compound-Web, FactPS) tables: same row layout as parse_janaf returns
# ----------------------------------------------------------------------------
def parse_factweb(path, phase="L1"):
    """Read the 'All phases -- <phase>' block (T, Cp, H, G, S, H-H298; J units) and, if the
    phase becomes stable, the matching 'Most stable phases -- <phase>' block, so a row at the
    transition temperature is included. Returns (title, rows, transitions, H298) with rows
    [T, Cp, S, None, (H-H298)/1000, None] to match parse_janaf."""
    txt = open(path).read().splitlines()
    title = txt[0].strip()
    def block(header):
        out, on = [], False
        for ln in txt:
            if ln.strip().startswith(header):
                on = True; continue
            if on:
                if ln.strip().startswith(("All phases", "Most stable", "Standard state transitions")):
                    break
                toks = ln.split()
                try:
                    vals = [float(t) for t in toks]
                except ValueError:
                    continue
                if len(vals) == 6:
                    out.append(vals)
        return out
    rows = block(f"All phases -- {phase}") + block(f"Most stable phases -- {phase}")
    rows = sorted({round(r[0], 6): r for r in rows}.values(), key=lambda r: r[0])
    H298 = next(r[2] for r in rows if abs(r[0] - T0) < 1e-6)
    trans = [ln.strip() for ln in txt if "->" in ln]
    return title, [[r[0], r[1], r[4], None, r[5] / 1000.0, None] for r in rows], trans, H298


def fit_rows(parsed, breaks, tmax, exps):
    """Same as fit() but on an already parsed table (JANAF or FactWeb)."""
    global parse_janaf
    saved = parse_janaf
    parse_janaf = lambda _p: parsed
    try:
        return fit("<parsed>", breaks, tmax, exps)
    finally:
        parse_janaf = saved
