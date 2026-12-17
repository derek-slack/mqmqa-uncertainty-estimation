#!/usr/bin/env python3
"""
Overlay DTA heating curves by composition.

Each composition (e.g. "Bath A") can have several lab results coming from
different files. Each composition gets one colour; each source (lab result)
gets its own line style.

Supported sources
-----------------
csv   : NETZSCH-style export (Sample name / Sample Mass header, then
        Time, Temperature, Heat Flow (Normalized), Heat Flow (mW), ...).
        Heat flow in mW on the left axis.
txt   : instrument text export (Index, Ts, t, HF, Weight, Tr), HF in mW.
        Heat flow in mW on the left axis.
sheet : Reduced-data spreadsheet with several DTA cells in one furnace run.
        Each cell has a temperature column and a ΔT column (°C).
        ΔT is drawn on the RIGHT axis because it is not in mW.

The file contains repeated heat-cool cycles. Use --cycle N to pick the
N-th heating ramp (1 = first heating). Default is 1.

Usage
-----
    python -m mqmqa_uq.data_prep.overlay_dta_by_composition --spec overlay.json --data-dir dta/
    ... --cycle 2 --out fig.png
    ... --no-sheet         # drop the ΔT curves
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

# ============================================================================
# CONFIGURATION: edit this block to match your files
# ============================================================================
# Which files to overlay comes from a spec file (--spec), JSON or YAML:
#   {"Bath A": [{"file": "bathA_lab1.csv", "kind": "csv", "label": "lab 1"},
#               {"file": "furnace_run.csv", "kind": "sheet", "cell": 0, "label": "sheet"}],
#    "Bath B": [{"file": "bathB.txt", "kind": "txt", "label": "lab 2"}]}
# File names are relative to --data-dir.

# Plot settings
TMIN, TMAX = 500, 640
FLIP_SIGN = False          # True if exo peaks should point down
XLABEL = "Sample temperature Ts (°C)"
YLABEL_MW = "Heat flow (mW, exo up)"
YLABEL_DT = "ΔT (°C)  [sheet data]"
YLABEL_NORM = "Heat flow minus baseline (mW or °C, exo up)"
NORMALIZE = False
TITLE = "DTA heating curves, overlay by composition"
STYLES = ["-", "--", ":", "-."]   # one per source within a composition
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red",
          "tab:purple", "tab:brown", "tab:pink", "tab:gray"]


# ============================================================================
# Readers: each returns DataFrame with columns T (°C) and S (signal)
# ============================================================================
def read_csv_source(path):
    """NETZSCH-style CSV. Returns (T, HF_mW) for the whole file."""
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        rows = []
        for row in csv.reader(fh):
            rows.append(row)
            if row and row[0].strip() == "Time":
                break
    df = pd.read_csv(path, skiprows=len(rows) + 1, header=None,
                     names=["t", "T", "HF_Wg", "HF_mW", "dHF"],
                     encoding="utf-8", encoding_errors="replace",
                     on_bad_lines="skip")
    df = df[["T", "HF_mW"]].apply(pd.to_numeric, errors="coerce").dropna()
    return df.reset_index(drop=True).rename(columns={"HF_mW": "S"})


def read_txt_source(path):
    """Instrument text export: Index, Ts, t, HF, Weight, Tr (whitespace separated)."""
    df = pd.read_csv(path, sep=r"\s+", skiprows=[1], engine="python",
                     encoding="utf-8", encoding_errors="replace",
                     names=["idx", "T", "t", "S", "w", "Tr"], header=0)
    df = df[["T", "S"]].apply(pd.to_numeric, errors="coerce").dropna()
    return df.reset_index(drop=True)


def read_sheet_source(path, cell, cell_order=None):
    """
    Reduced-data sheet. Columns (after stripping spaces):
      0 Date&Time, 1 time (h), 2..6 cell temperatures, 7 AlO3, 8 Furnace,
      9 blank, 10..14 ΔT per cell, 15 Furnace Ref delta.
    `cell` is the 0-based cell position (0..4), or a name listed in cell_order.
    """
    i = cell_order.index(cell) if cell_order else int(cell)
    df = pd.read_csv(path, encoding="latin-1")
    T = pd.to_numeric(df.iloc[:, 2 + i], errors="coerce")
    S = pd.to_numeric(df.iloc[:, 10 + i], errors="coerce")
    out = pd.DataFrame({"T": T, "S": S}).dropna().reset_index(drop=True)
    return out


# ============================================================================
# Cycle selection: find heating ramps (rising temperature runs)
# ============================================================================
def heating_ramps(T, min_span=50.0, smooth=15):
    """
    Return a list of (start, end) index pairs for rising-temperature runs
    that span at least min_span degrees.
    """
    T = np.asarray(T, dtype=float)
    n = len(T)
    if n < 10:
        return []
    # Slope over a wide window: a point is "rising" if T increases by more than
    # 0.5 K across the window. Narrow windows are fooled by sampling noise.
    w = max(5, n // 400)
    if n <= 2 * w:
        return []
    diff = T[2 * w:] - T[:-2 * w]
    rising = diff > 0.5
    ramps, start = [], None
    for i, r in enumerate(rising):
        if r and start is None:
            start = i
        elif not r and start is not None:
            ramps.append((start, i + 2 * w))
            start = None
    if start is not None:
        ramps.append((start, n - 1))
    # keep only meaningful ramps
    return [(a, b) for a, b in ramps if T[b] - T[a] >= min_span]


def pick_cycle(df, cycle, is_sheet):
    """
    Return the heating segment of df.
    For CSV and txt sources the whole file is one ramp at the start of the run,
    so cycle 1 is taken from the first ramp. For the sheet we index ramps.
    """
    ramps = heating_ramps(df["T"].values)
    if not ramps:
        return df
    k = min(cycle, len(ramps)) - 1
    a, b = ramps[k]
    seg = df.iloc[a:b + 1].copy()
    return seg


# ============================================================================
# Plot
# ============================================================================
def build_plot(groups, cycle, flip, out_path, show_sheet=True):
    global NORMALIZE
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax2 = ax.twinx() if (show_sheet and not NORMALIZE) else None
    legend_handles = []

    sign = -1 if flip else 1
    for gi, (comp, sources) in enumerate(groups.items()):
        color = COLORS[gi % len(COLORS)]
        for si, src in enumerate(sources):
            style = STYLES[si % len(STYLES)]
            df = src["df"]
            if src["kind"] == "sheet":
                if not show_sheet:
                    continue
                target = ax2 if ax2 is not None else ax
            else:
                target = ax
            target.plot(df["T"], sign * df["S"], color=color, ls=style, lw=1.5)
            legend_handles.append(
                mlines.Line2D([], [], color=color, ls=style, lw=1.5,
                              label=f"{comp}: {src['label']}"))

    ax.set_xlim(TMIN, TMAX)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL_NORM if NORMALIZE else YLABEL_MW)
    ax.grid(True, alpha=0.3)
    if ax2 is not None:
        ax2.set_ylabel(YLABEL_DT, color="gray")
        ax2.tick_params(axis="y", colors="gray")
    ax.set_title(TITLE)
    ax.legend(handles=legend_handles, fontsize=8, loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print(f"Saved {out_path}")
    return fig


# ============================================================================
# Main
# ============================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="JSON or YAML: composition -> list of sources (see the module docstring)")
    ap.add_argument("--data-dir", required=True, help="folder the spec's file names are relative to")
    ap.add_argument("--cycle", type=int, default=1,
                    help="Which heating ramp to use (1 = first). Default 1.")
    ap.add_argument("--out", default=None, help="default: <workdir>/dta_overlay_by_composition.png")
    ap.add_argument("--no-sheet", action="store_true",
                    help="Omit the ΔT curves from the sheet (right axis).")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--normalize", action="store_true",
                    help="Subtract each curve's baseline (median between TMIN and TMIN+10 °C) "
                         "so curves start at zero. All curves then share one axis.")
    ap.add_argument("--smooth", type=int, default=0,
                    help="Rolling-median window (samples) to smooth noisy data. 0 = off.")
    return ap


def _run(args):
    import yaml
    CONFIG = yaml.safe_load(open(args.spec))               # JSON is valid YAML
    DATA_DIR = Path(args.data_dir)
    args.out = args.out or str(workdir() / "dta_overlay_by_composition.png")

    groups = {}
    for comp, sources in CONFIG.items():
        groups[comp] = []
        for s in sources:
            path = DATA_DIR / s["file"]
            if s["kind"] == "csv":
                raw = read_csv_source(path)
            elif s["kind"] == "txt":
                raw = read_txt_source(path)
            elif s["kind"] == "sheet":
                raw = read_sheet_source(path, s["cell"], s.get("cell_order"))
            else:
                raise ValueError(f"unknown kind {s['kind']}")

            seg = pick_cycle(raw, args.cycle, s["kind"] == "sheet")
            seg = seg[(seg["T"] >= TMIN - 5) & (seg["T"] <= TMAX + 5)].copy()
            if args.smooth > 1:
                seg["S"] = seg["S"].rolling(args.smooth, center=True, min_periods=1).median()
            if args.normalize:
                base = seg.loc[seg["T"].between(TMIN, TMIN + 10), "S"].median()
                seg["S"] = seg["S"] - base
            print(f"{comp:8s} | {s['label']:28s} | {len(seg):6d} pts | "
                  f"{seg['T'].min():7.1f} – {seg['T'].max():7.1f} °C")
            groups[comp].append({**s, "df": seg})

    global NORMALIZE
    NORMALIZE = args.normalize
    build_plot(groups, args.cycle, args.flip, args.out, show_sheet=not args.no_sheet)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
