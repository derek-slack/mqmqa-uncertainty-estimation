#!/usr/bin/env python3
"""
plot_before_after.py - overlay two isopleth_uq_update results (e.g. the ensemble before and after a refit), each with
its own draws and optional weights, plus a measured point.

    python -m mqmqa_uq.plotting.plot_before_after --before run_prior --after run_fit --before-label "before: Li-Al analogy prior" \
        --after-label "after: Li-Al refit to the measured bath" --point 680 15 --top 640 --out before_after.png
Reads isopleth_uq_update_<name>.npz (xs in mol% AlF3, TL in C, one row per draw).
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mqmqa_uq._cli import api


def band(name, wfile):
    z = np.load(f"isopleth_uq_update_{name}.npz", allow_pickle=True)
    xs, TL, x0 = z["xs"], z["TL"], float(z["x0"])
    w = np.load(wfile).astype(float) if wfile else np.ones(TL.shape[0])
    w = w / w.sum()
    q = []
    for j in range(len(xs)):
        v = TL[:, j]; ok = np.isfinite(v)
        if not ok.any():
            q.append((np.nan,) * 3); continue
        o = np.argsort(v[ok]); c = np.cumsum(w[ok][o]); c = (c - 0.5 * w[ok][o]) / c[-1]
        q.append(tuple(np.interp(p, c, v[ok][o]) for p in (0.025, 0.5, 0.975)))
    q = np.array(q)
    T0 = np.array([np.interp(x0, xs, r) if np.all(np.isfinite(r)) else np.nan for r in TL])
    ok = np.isfinite(T0)
    ess = 1 / np.sum((w[ok] / w[ok].sum()) ** 2)
    return xs, q, x0, T0, w, ess


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True); ap.add_argument("--after", required=True)
    ap.add_argument("--before-weights"); ap.add_argument("--after-weights")
    ap.add_argument("--before-label", default="before"); ap.add_argument("--after-label", default="after")
    ap.add_argument("--point", nargs=2, type=float, default=None, metavar=("T", "SIGMA"))
    ap.add_argument("--point-label", default="measured")
    ap.add_argument("--top", type=float, default=640.0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=170)
    for name, wf, lab, col, ls in ((a.before, a.before_weights, a.before_label, "#9a9a9a", "--"),
                                   (a.after, a.after_weights, a.after_label, "#2f6fb5", "-")):
        xs, q, x0, T0, w, ess = band(name, wf)
        ok = np.isfinite(T0)
        pm = np.sum(w[ok] * (T0[ok] < a.top)) / w[ok].sum()
        med0 = np.interp(x0, xs, q[:, 1])
        ax.fill_between(xs, q[:, 0], q[:, 2], color=col, alpha=0.28 if ls == "-" else 0.30, lw=0,
                        label=f"{lab}: 95% band ({ess:.0f} effective draws)")
        ax.plot(xs, q[:, 1], ls, color=col if ls == "-" else "#6f6f6f", lw=2.4 if ls == "-" else 2,
                label=f"{lab}: median ({med0:.0f} C at the bath; P(molten at {a.top:.0f} C) = {pm:.2f})")
        print(f"{lab}: median at the bath {med0:.1f} C, 95% {np.interp(x0, xs, q[:, 0]):.1f}-{np.interp(x0, xs, q[:, 2]):.1f} C, "
              f"P(molten at {a.top:.0f} C) {pm:.2f}, effective draws {ess:.0f}")
    if a.point:
        ax.errorbar([x0], [a.point[0]], yerr=[a.point[1]], fmt="o", color="#c0392b", capsize=4, ms=7, zorder=5,
                    label=f"{a.point_label}: {a.point[0]:.0f} C (+-{a.point[1]:.0f} K)")
    ax.axhline(a.top, color="#333", lw=1, ls=":")
    ax.text(xs[0], a.top + 4, f"T_op {a.top:.0f} C", fontsize=9)
    ax.axvline(x0, color="#bbb", lw=0.8)
    ax.set_xlabel("AlF$_3$ (mol %)  [other salts at the bath's fixed ratio]"); ax.set_ylabel("Liquidus temperature (C)")
    ax.set_title(a.title or f"Liquidus along the AlF$_3$ isopleth: {a.before_label} vs {a.after_label}", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout(); fig.savefig(a.out); print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
