#!/usr/bin/env python
"""Model liquidus T and primary phase at FactSage's 10 NaF-LiF-AlF3 projection invariants."""
import sys
import argparse
import numpy as np
from mqmqa_uq.core import holm_driver as hd
from mqmqa_uq.core import salt_window_bo as swb
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser(); hd.add_common_args(ap)
    return ap


def _run(a):
    db, rows, melt, sysm, *_ = hd.build(a)
    MW = dict(NaF=41.988, LiF=25.939, AlF3=83.977)
    FS = [(0.28912,0.17967,0.53121,690.70,"Cl/LiCryo-D/NaCryo-H"), (0.24027,0.38357,0.37615,687.50,"LiCryo-D/NaCryo-H/Na2LiAlF6"),
          (0.29959,0.15883,0.54158,680.60,"Cl/NaCryo-H/Na2LiAlF6"), (0.25577,0.41561,0.32862,677.65,"LiF/NaCryo-H/Na2LiAlF6"),
          (0.22888,0.42315,0.34798,670.89,"Cl/LiF/Na2LiAlF6"),      (0.18237,0.45340,0.36423,669.08,"Cl/LiCryo-D/LiF"),
          (0.32867,0.11175,0.55958,664.83,"NaCryo-H/Na2LiAlF6/Na5Al3F14"), (0.30714,0.12908,0.56378,652.74,"Cl/Na2LiAlF6/Na5Al3F14"),
          (0.50836,0.41275,0.07890,635.64,"LiF/NaCryo-H/NaF(ss)"),  (0.24889,0.15440,0.59671,615.91,"AlF3/Cl/Na5Al3F14")]
    print(f"== {a.yaml}")
    d_all = []
    for i, (wa, wb, wc, T, lab) in enumerate(FS, 1):
        m = dict(NaF=wa / MW["NaF"], LiF=wb / MW["LiF"], AlF3=wc / MW["AlF3"]); s = sum(m.values())
        n = {k: 0.0 for k in swb.SALTS}; n.update({k: v / s for k, v in m.items()})
        TL = melt.liquidus(n, T + 273.15 - 150, T + 273.15 + 150)
        r = melt.gmax(n, TL - 1.0) if np.isfinite(TL) else None
        ph = r[1] if isinstance(r, (tuple, list)) and len(r) > 1 else "?"
        d = TL - 273.15 - T; d_all.append(d)
        print(f"{i:2d} FS {T:6.1f} C  model {TL - 273.15:6.1f} C  d {d:+6.1f}  primary {ph:20s} [FS: {lab}]")
    d_all = np.array(d_all); print(f"bias {np.nanmean(d_all):+.1f} K  RMS {np.sqrt(np.nanmean(d_all**2)):.1f} K")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
