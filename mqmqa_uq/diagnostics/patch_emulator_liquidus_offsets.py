#!/usr/bin/env python3
"""
patch_emulator_liquidus_offsets.py - apply to the PACKAGE copy of emulator_fit.py (keeps your package imports):
  * --score liquidus now applies --fit-compounds offsets (true liquidus from offset-corrected driving forces)
  * a data column `solids` (expected first solid) adds a primary-phase penalty: the wrong solid's liquidus above the
    expected one's (K), scored with the point's uncertainty
    python -m mqmqa_uq.diagnostics.patch_emulator_liquidus_offsets mqmqa_uq/fitting/emulator_fit.py
Makes a .bak copy first. Refuses if the file does not contain the expected blocks (already patched or changed).
"""
import shutil
import sys

HELPERS = 'def _df_vals(m, n, T, full, n_unk):\n    """driving forces of every solid at (n, T), with the compound corrections (offsets) applied; None if failed"""\n    d = fm.driving_forces(m, n, T)\n    if d is None:\n        return None\n    vals = {ph: v for ph, (v, _) in d.items()}\n    for ph, (k, n_at) in m.offset_phases.items():\n        if ph in vals:\n            vals[ph] -= (full[n_unk + 2 * k] + full[n_unk + 2 * k + 1] * T) / n_at\n    return vals\n\n\ndef _liquidus_offsets(m, n, lo, hi, full, n_unk, phase=None, tol=0.25):\n    """TRUE liquidus by bisection on the offset-corrected driving forces (all solids, or only `phase`).\n    Returns (T, top solid just below T). All solids: NaN when not bracketed in [lo, hi]. One phase: clipped to\n    lo (never stable in the window) or hi (stable throughout), so a primary-phase penalty stays defined."""\n    def f(T):\n        v = _df_vals(m, n, T, full, n_unk)\n        if v is None:\n            return None, None\n        if phase is None:\n            top = max(v, key=v.get)\n            return v[top], top\n        return v.get(phase, -1e9), phase\n    flo, tlo = f(lo)\n    fhi, _ = f(hi)\n    if flo is None or fhi is None:\n        return np.nan, None\n    if flo <= 0:\n        return (lo, None) if phase is not None else (np.nan, None)\n    if fhi > 0:\n        return (hi, tlo) if phase is not None else (np.nan, tlo)\n    top = tlo\n    while hi - lo > tol:\n        mid = 0.5 * (lo + hi)\n        fm_, tm = f(mid)\n        if fm_ is None:\n            return np.nan, None\n        if fm_ > 0:\n            lo, top = mid, tm\n        else:\n            hi = mid\n    return 0.5 * (lo + hi), top\n\n\n'
LIQ_OLD = '        if _E.get("score") == "liquidus":                   # TRUE liquidus: model T_liq - data T (K); NaN = none in window\n            w = _E["liq_window"]\n            TL = m.liquidus(p["n"], p["T_K"] - w, p["T_K"] + w)\n            out += [(TL - p["T_K"]) if np.isfinite(TL) else np.nan, NO_OTHER]\n            continue'
LIQ_NEW = '        if _E.get("score") == "liquidus":                   # TRUE liquidus: model T_liq - data T (K); NaN = none in window\n            w = _E["liq_window"]\n            lo, hi = p["T_K"] - w, p["T_K"] + w\n            TL, top = _liquidus_offsets(m, p["n"], lo, hi, full, n_unk)\n            pen = NO_OTHER\n            if p["solid"] and np.isfinite(TL) and top != p["solid"]:\n                # primary-phase constraint: how far the wrong solid\'s liquidus lies above the expected one\'s (K)\n                Te, _ = _liquidus_offsets(m, p["n"], lo, hi, full, n_unk, phase=p["solid"])\n                pen = (TL - Te) if np.isfinite(Te) else w\n            out += [(TL - p["T_K"]) if np.isfinite(TL) else np.nan, pen]\n            continue'
GUARD_OLD = '    if args.score == "liquidus" and args.fit_compounds:\n        raise SystemExit("--score liquidus does not apply --fit-compounds offsets; use the driving-force score for those")'
GUARD_NEW = '    # --score liquidus applies --fit-compounds offsets (offset-corrected driving forces in the liquidus search);\n    # a data column `solids` names the expected first solid and adds the primary-phase penalty'


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    p = argv[0]
    s = open(p).read()
    if "_liquidus_offsets" in s:
        raise SystemExit(f"{p} is already patched")
    for name, blk in (("liquidus scoring block", LIQ_OLD), ("liquidus/compounds guard", GUARD_OLD), ("raw_outputs", "def raw_outputs(theta):")):
        if s.count(blk) != 1:
            raise SystemExit(f"{p}: expected exactly one {name}; not patching (file differs from the expected version)")
    shutil.copy(p, p + ".bak")
    s = s.replace("def raw_outputs(theta):", HELPERS + "def raw_outputs(theta):").replace(LIQ_OLD, LIQ_NEW).replace(GUARD_OLD, GUARD_NEW)
    open(p, "w").write(s)
    print(f"patched {p} (backup {p}.bak)")



if __name__ == "__main__":
    main()
