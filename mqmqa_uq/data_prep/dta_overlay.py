#!/usr/bin/env python3
"""
overlay_dta.py: overlay DTA / DSC curves from different labs and instruments.

What it does
------------
* Reads any number of DTA files, in different formats, listed in a config file.
* Groups them by composition: ONE FIGURE PER COMPOSITION.
* Splits every file into heating and cooling segments by the direction of the
  temperature, so each thermal cycle becomes its own curve plotted against
  sample temperature. Cycles are overlaid, not strung out in time.
* Each figure has a Heating panel and a Cooling panel (a panel with no data is
  dropped). Each source gets one colour family; its cycles are shades of it,
  darker = later cycle.
* Optional normalisation so sources with different units, masses or baselines
  can be compared on one axis.
* Raw data by default. Smoothing is display-only and opt-in (--smooth, in °C),
  so the noise of each source stays visible.
* Noise comparison: for every curve the script measures the noise of the RAW
  signal in a quiet temperature window (linear trend removed) and reports
  sigma (native units), peak depth, S/N = depth / sigma, and points per °C.
  These go in the legend, a printed table, dta_noise_summary.csv, and a
  noise figure per composition (residuals scaled by each curve's peak depth,
  so sources in different units are comparable).
* Ramp rate of every segment is measured from the file's own time column
  (K/min, linear fit over tmin..tmax) and shown in the legend and tables, with
  the spread of local rates (20 °C bins) to flag uncontrolled ramps. If rates
  differ between sources on one figure, the title says so and a warning prints.
* Optional export of every segment (long format) and a rough peak table.

Usage
-----
    python overlay_dta.py dta_overlay.toml
    python overlay_dta.py dta_overlay.toml --norm peak --outdir plots/dta
    python overlay_dta.py dta_overlay.toml --only "Bath A" --cycles 2 3 4
    python overlay_dta.py dta_overlay.toml --export
    python overlay_dta.py dta_overlay.toml --smooth 1.5 --show-raw
    python overlay_dta.py dta_overlay.toml --noise-window 600 630
    python overlay_dta.py dta_overlay.toml --only P1 --full   # whole run vs time
    python overlay_dta.py --list-formats

Config (TOML or JSON). Paths are relative to the config file.
-------------------------------------------------------------
    data_dir = "dta"

    [[composition]]
    name = "Bath A"

      [[composition.source]]
      label  = "lab1"
      file   = "bathA_lab1.csv"
      format = "hf_csv"            # optional, auto-detected if omitted

      [[composition.source]]
      label      = "lab 2, cell 4"
      file       = "furnace_run.csv"
      format     = "columns"       # generic reader: pick the columns
      t_col      = 1               # time column, needed for the ramp rate
      t_unit     = "h"             # s, min or h
      T_col      = 5               # 0-based index or header name
      signal_col = 13
      unit       = "°C (ΔT)"

Per-source options (all optional except file)
---------------------------------------------
    label, format, sign (+1/-1, use -1 if exo points down),
    per_mass (divide by sample mass -> W/g), mass_mg (overrides header),
    min_span (°C, shortest ramp counted as a cycle, default 30),
    seg_window (samples, smoothing used to detect ramp direction),
    plus format-specific keys (see --list-formats).

Adding a new instrument format
------------------------------
Write a function that returns a Trace and decorate it:

    @register_reader("my_format", sniff=lambda head: "MyInstrument" in head)
    def read_my_format(path, opts):
        df = ...                              # columns t (min), T (°C), S (signal)
        return Trace(df=df, unit="mW", mass_mg=..., name=...)

"sniff" receives the first ~2 kB of the file as text and returns True if this
reader should handle it when no format is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mqmqa_uq._cli import api

# =============================================================================
# Data containers
# =============================================================================


@dataclass
class Trace:
    """A whole raw file: temperature T (°C) and signal S, in file order."""
    df: pd.DataFrame           # columns: T, S  (optionally t)
    unit: str = "mW"
    mass_mg: float = float("nan")
    name: str = ""


@dataclass
class Segment:
    """One heating or cooling ramp extracted from a Trace."""
    composition: str
    source: str
    direction: str             # "heating" or "cooling"
    cycle: int                 # 1-based, counted separately per direction
    T: np.ndarray              # plotted temperature (smoothed if --smooth)
    S: np.ndarray              # plotted signal (normalised, smoothed if --smooth)
    unit: str
    T_raw: np.ndarray = None   # raw temperature
    S_raw: np.ndarray = None   # raw signal, same normalisation, never smoothed
    noise: dict = field(default_factory=dict)
    rate: dict = field(default_factory=dict)   # K/min: mean, lo, hi (local bins)
    style: dict = field(default_factory=dict)


# =============================================================================
# Reader registry
# =============================================================================

READERS: dict[str, dict] = {}


def register_reader(name, sniff=None, doc=""):
    def deco(func):
        READERS[name] = {"func": func, "sniff": sniff, "doc": doc or (func.__doc__ or "").strip()}
        return func
    return deco


def read_head(path, nbytes=2048):
    with open(path, "rb") as fh:
        return fh.read(nbytes).decode("latin-1", errors="replace")


def detect_format(path):
    head = read_head(path)
    for name, r in READERS.items():
        if r["sniff"] and r["sniff"](head):
            return name
    raise ValueError(f"Cannot auto-detect format of {path.name}. "
                     f"Set format = one of {list(READERS)} in the config.")


_T_UNITS = {"s": 1 / 60, "sec": 1 / 60, "second": 1 / 60, "seconds": 1 / 60,
            "min": 1.0, "minute": 1.0, "minutes": 1.0,
            "h": 60.0, "hr": 60.0, "hour": 60.0, "hours": 60.0}


def to_minutes_factor(unit):
    """Factor converting a time unit string ('s', '[s]', 'min', 'h' ...) to minutes."""
    if unit is None:
        return None
    key = str(unit).strip().strip("[]()").strip().lower()
    return _T_UNITS.get(key)


def _numeric(df, cols):
    out = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    return out.reset_index(drop=True)


# --- Format 1: CSV with "Sample name / Sample Mass" header -------------------
@register_reader(
    "hf_csv",
    sniff=lambda h: "Sample name" in h and "Heat Flow" in h,
    doc="CSV with 'Sample name' and 'Sample Mass' lines, then a header row "
        "'Time,Temperature,Heat Flow (Normalized),Heat Flow,...' and a units row. "
        "Time unit is read from the units row (min if absent). "
        "Option: signal = 'mW' (default, 'Heat Flow') or 'W/g' ('Heat Flow (Normalized)').",
)
def read_hf_csv(path, opts):
    name, mass = path.stem, float("nan")
    with open(path, encoding="latin-1", newline="") as fh:
        rows = []
        for row in csv.reader(fh):
            rows.append(row)
            if row and row[0].strip() == "Time":
                header = [c.strip() for c in row]
                break
        else:
            raise ValueError(f"{path.name}: no 'Time,...' header row found")
    for row in rows:
        if len(row) >= 2 and row[0].strip().lower() == "sample name":
            name = row[1].strip()
        if len(row) >= 2 and row[0].strip().lower() == "sample mass":
            m = re.search(r"[-+]?\d*\.?\d+", row[1])
            mass = float(m.group()) if m else mass

    with open(path, encoding="latin-1", newline="") as fh:
        reader = csv.reader(fh)
        for _ in range(len(rows)):
            next(reader)
        units_row = next(reader, [])
    t_fac = to_minutes_factor(units_row[0] if units_row else None) or 1.0

    df = pd.read_csv(path, skiprows=len(rows) + 1, header=None, encoding="latin-1",
                     on_bad_lines="skip")
    n = df.shape[1]
    df.columns = (header + [f"x{i}" for i in range(n)])[:n]

    want = opts.get("signal", "mW")
    sig_col = "Heat Flow (Normalized)" if want in ("W/g", "normalized") else "Heat Flow"
    unit = "W/g" if sig_col.endswith("(Normalized)") else "mW"
    out = _numeric(df.rename(columns={"Temperature": "T", sig_col: "S", "Time": "t"}),
                   ["t", "T", "S"])
    out["t"] *= t_fac
    return Trace(df=out, unit=unit, mass_mg=mass, name=name)


# --- Format 2: whitespace text "Index Ts t HF Weight Tr" ---------------------
@register_reader(
    "ts_txt",
    sniff=lambda h: all(k in h.split("\n", 1)[0].split() for k in ("Ts", "HF")),
    doc="Whitespace-separated text: header 'Index Ts t HF Weight Tr', a units "
        "row, then data; a trailing footer line is ignored. Mass is read from "
        "the first Weight value.",
)
def read_ts_txt(path, opts):
    with open(path, encoding="latin-1") as fh:
        header = fh.readline().split()
        units = fh.readline().split()
    t_fac = 1 / 60  # this format records t in seconds
    if "t" in header and len(units) == len(header):
        t_fac = to_minutes_factor(units[header.index("t")]) or t_fac
    df = pd.read_csv(path, sep=r"\s+", skiprows=2, header=None, engine="python",
                     encoding="latin-1", on_bad_lines="skip")
    df = df.iloc[:, : len(header)]
    df.columns = header[: df.shape[1]]
    df = df.rename(columns={"Ts": "T", "HF": "S"})
    out = _numeric(df, ["t", "T", "S"])
    out["t"] *= t_fac
    mass = float("nan")
    if "Weight" in df:
        w = pd.to_numeric(df["Weight"], errors="coerce").dropna()
        mass = float(w.iloc[0]) if len(w) else mass
    return Trace(df=out, unit="mW", mass_mg=mass, name=path.stem)


# --- Format 3: generic delimited file, columns chosen in the config ----------
_TABLE_CACHE: dict = {}


def _resolve_col(spec, header, path, ncols=None, key="column"):
    if isinstance(spec, int):
        n = ncols if ncols is not None else len(header)
        if not 0 <= spec < n:
            listing = "\n".join(f"      {i:3d}: {h.strip() or '(blank)'}" for i, h in enumerate(header))
            raise IndexError(
                f"{path.name}: {key} = {spec} is out of range; the file has {n} "
                f"columns (0 to {n - 1}):\n{listing}")
        return spec
    hits = [i for i, h in enumerate(header) if h.strip() == str(spec).strip()]
    if not hits:
        raise KeyError(f"{path.name}: column '{spec}' not found. Header: {header}")
    if len(hits) > 1:
        warnings.warn(f"{path.name}: column name '{spec}' appears {len(hits)} times "
                      f"(indices {hits}); using {hits[0]}. Use an index to be explicit.")
    return hits[0]


@register_reader(
    "columns",
    sniff=None,
    doc="Any delimited text table. Required: T_col, signal_col (0-based index or "
        "exact header name). Optional: t_col with t_unit (s, min or h; needed "
        "for ramp rates), sep (default ','), skiprows "
        "(lines before the header row, default 0), unit (label, default 'a.u.'), "
        "mass_mg. Use this for multi-cell sheets: one source entry per cell.",
)
def read_columns(path, opts):
    sep = opts.get("sep", ",")
    skip = int(opts.get("skiprows", 0))
    key = (str(path), sep, skip)
    if key not in _TABLE_CACHE:
        with open(path, encoding="latin-1", newline="") as fh:
            for _ in range(skip):
                fh.readline()
            header = next(csv.reader([fh.readline()], delimiter=sep))
        table = pd.read_csv(path, sep=sep, skiprows=skip + 1, header=None,
                            encoding="latin-1", on_bad_lines="skip", low_memory=False)
        _TABLE_CACHE[key] = (header, table)
    header, table = _TABLE_CACHE[key]

    n = table.shape[1]
    cols = {"T": _resolve_col(opts["T_col"], header, path, n, "T_col"),
            "S": _resolve_col(opts["signal_col"], header, path, n, "signal_col")}
    if "t_col" in opts:
        cols["t"] = _resolve_col(opts["t_col"], header, path, n, "t_col")
    df = pd.DataFrame({k: table.iloc[:, i] for k, i in cols.items()})
    out = _numeric(df, list(cols))
    if "t" in out:
        fac = to_minutes_factor(opts.get("t_unit"))
        if fac is None:
            print(f"  [warn] {path.name}: t_col given without a valid t_unit "
                  f"(s, min or h); ramp rates will not be reported.")
            out = out.drop(columns="t")
        else:
            out["t"] *= fac
    return Trace(df=out, unit=opts.get("unit", "a.u."),
                 mass_mg=float(opts.get("mass_mg", "nan")), name=path.stem)


# =============================================================================
# Cycle segmentation
# =============================================================================


def split_segments(T, min_span=30.0, window=None, thresh=0.5):
    """
    Split a temperature record into monotonic ramps.

    The direction at sample i is the sign of T[i+w] - T[i-w] (a wide centred
    difference, robust to sampling noise). |difference| < thresh counts as an
    isothermal hold and belongs to no ramp. Ramps spanning less than min_span °C
    are dropped.

    Returns a list of (start, stop, direction) with direction +1 or -1;
    stop is exclusive.
    """
    T = np.asarray(T, dtype=float)
    n = len(T)
    w = int(window) if window else max(3, n // 400)
    if n < 2 * w + 3:
        return []
    d = np.zeros(n)
    d[w:n - w] = T[2 * w:] - T[: n - 2 * w]
    d[:w], d[n - w:] = d[w], d[n - w - 1]
    state = np.where(d > thresh, 1, np.where(d < -thresh, -1, 0))

    segs, start = [], 0
    for i in range(1, n + 1):
        if i == n or state[i] != state[start]:
            if state[start] != 0:
                a, b = start, i
                if T[a:b].max() - T[a:b].min() >= min_span:
                    segs.append((a, b, int(state[start])))
            start = i
    return segs


# =============================================================================
# Signal processing
# =============================================================================


def apply_norm(T, S, mode, tmin, tmax, bw=10.0):
    """
    none     : unchanged
    baseline : subtract the median signal in [tmin, tmin+bw]
    linear   : subtract a straight line through the medians of [tmin, tmin+bw]
               and [tmax-bw, tmax] (falls back to baseline if one window is empty)
    peak     : baseline, then divide by the largest |deviation| in [tmin, tmax]
    """
    if mode == "none" or len(T) == 0:
        return S
    lo = (T >= tmin) & (T <= tmin + bw)
    hi = (T >= tmax - bw) & (T <= tmax)
    if not lo.any():
        return S
    y0 = np.median(S[lo])
    if mode == "linear" and hi.any():
        x0, x1 = np.median(T[lo]), np.median(T[hi])
        y1 = np.median(S[hi])
        S = S - (y0 + (y1 - y0) * (T - x0) / (x1 - x0))
    else:
        S = S - y0
    if mode == "peak":
        win = (T >= tmin) & (T <= tmax)
        m = np.nanmax(np.abs(S[win])) if win.any() else 0
        if m > 0:
            S = S / m
    return S


# =============================================================================
# Smoothing and noise
# =============================================================================


def smooth_segment(T, S, width_C):
    """
    Rolling mean of T and S over a window of width_C degrees, converted to a
    sample count from this segment's own point density. Smoothing T as well
    matters when the furnace temperature oscillates: the signal oscillates with
    it, and smoothing only S leaves a ripple. Display only.
    """
    if width_C <= 0 or len(T) < 5:
        return T, S
    span = float(np.nanmax(T) - np.nanmin(T))
    if span <= 0:
        return T, S
    n = max(1, int(round(width_C * len(T) / span)))
    if n < 2:
        return T, S
    roll = lambda x: pd.Series(x).rolling(n, center=True, min_periods=1).mean().to_numpy()
    return roll(T), roll(S)


def noise_stats(T, S, window, tmin, tmax):
    """
    Noise of the RAW signal in a quiet window [lo, hi]: residual standard
    deviation after removing a linear trend. Also the peak depth over
    [tmin, tmax] (largest |deviation| from the window's trend level), the
    signal-to-noise ratio depth / sigma, and the sampling density (points/°C).
    Returns {} if the window has fewer than 10 points.
    """
    lo, hi = window
    m = (T >= lo) & (T <= hi)
    if m.sum() < 10:
        return {}
    coef = np.polyfit(T[m], S[m], 1)
    resid = S[m] - np.polyval(coef, T[m])
    sigma = float(np.std(resid, ddof=2))
    # Peak depth against the window's median level (not an extrapolated slope,
    # which can run far off over a 100+ °C range).
    full = (T >= tmin) & (T <= tmax)
    level = float(np.median(S[m]))
    depth = float(np.nanmax(np.abs(S[full] - level))) if full.any() else float("nan")
    span = float(T[m].max() - T[m].min()) or float("nan")
    return {
        "sigma": sigma,
        "depth": depth,
        "snr": depth / sigma if sigma > 0 else float("inf"),
        "pts_per_C": m.sum() / span,
        "resid_T": T[m],
        "resid": resid,
    }


# =============================================================================
# Ramp rate
# =============================================================================


def ramp_rate(t, T, tmin, tmax, bin_C=20.0):
    """
    Ramp rate in K/min from time t (min) and temperature T over [tmin, tmax]:
    'mean' is the slope of a linear fit; 'lo' and 'hi' are the smallest and
    largest slopes in bin_C-wide temperature bins. A wide lo..hi spread means
    an uncontrolled or non-linear ramp (latent heat alone also bends a sample
    temperature ramp slightly across a transition).
    Returns {} if time is missing or too short.
    """
    if t is None:
        return {}
    m = (T >= tmin) & (T <= tmax)
    if m.sum() < 10:
        return {}
    tt, TT = t[m], T[m]
    if np.ptp(tt) <= 0:
        return {}
    mean = float(np.polyfit(tt, TT, 1)[0])
    local = []
    for lo in np.arange(tmin, tmax, bin_C):
        b = (TT >= lo) & (TT < lo + bin_C)
        if b.sum() >= 10 and np.ptp(tt[b]) > 0:
            local.append(float(np.polyfit(tt[b], TT[b], 1)[0]))
    lo_r = min(local, key=abs) if local else mean
    hi_r = max(local, key=abs) if local else mean
    return {"mean": mean, "lo": lo_r, "hi": hi_r}


def rate_text(rate):
    if not rate:
        return "rate n/a"
    txt = f"{rate['mean']:+.1f} K/min"
    spread = abs(rate["hi"] - rate["lo"]) / max(abs(rate["mean"]), 1e-9)
    if spread > 0.3:
        txt += f" ({rate['lo']:+.1f} to {rate['hi']:+.1f})"
    return txt


# =============================================================================
# Loading
# =============================================================================


def load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # pip install tomli
    return tomllib.loads(text)


def noise_windows(args):
    """
    Quiet windows for noise statistics, keyed +1 (heating) and -1 (cooling).
    Heating default: tmin to tmin+20 (solid, before melting).
    Cooling default: tmax-30 to tmax (liquid, before the first exotherm); the
    low end of a cooling run often still carries a crystallisation tail.
    """
    h = tuple(args.noise_window) if args.noise_window else (args.tmin, args.tmin + 20)
    c = (tuple(args.noise_window_cooling) if args.noise_window_cooling
         else tuple(args.noise_window) if args.noise_window
         else (args.tmax - 30, args.tmax))
    return {1: h, -1: c}


def build_segments(cfg, cfg_dir, args):
    data_dir = (cfg_dir / cfg.get("data_dir", ".")).resolve()
    out: dict[str, list[Segment]] = {}
    palettes = ["Blues", "Oranges", "Greens", "Purples", "Reds", "Greys",
                "YlOrBr", "BuGn", "RdPu"]
    linestyles = ["-", "--", "-.", ":"]
    nwin = noise_windows(args)
    full_dir = Path(args.outdir_resolved)

    for comp in cfg.get("composition", []):
        cname = comp["name"]
        if args.only and cname not in args.only:
            continue
        segs: list[Segment] = []
        for si, src in enumerate(comp.get("source", [])):
            path = data_dir / src["file"]
            label = src.get("label", Path(src["file"]).stem)
            if not path.exists():
                print(f"  [skip] {cname} | {label}: file not found: {path}")
                continue
            fmt = src.get("format") or detect_format(path)
            if fmt not in READERS:
                raise ValueError(f"Unknown format '{fmt}'. Known: {list(READERS)}")
            if "smooth" in src:
                print(f"  [note] {label}: 'smooth' in the config is ignored; use --smooth.")
            tr = READERS[fmt]["func"](path, src)
            if "mass_mg" in src:
                tr.mass_mg = float(src["mass_mg"])

            T = tr.df["T"].to_numpy(float)
            S = tr.df["S"].to_numpy(float) * float(src.get("sign", 1))
            t = tr.df["t"].to_numpy(float) if "t" in tr.df else None
            unit = tr.unit
            if src.get("per_mass", args.per_mass):
                if np.isfinite(tr.mass_mg) and tr.mass_mg > 0 and unit == "mW":
                    S, unit = S / tr.mass_mg, "W/g"
                elif unit != "W/g":
                    print(f"  [warn] {label}: per_mass requested but mass/unit unusable "
                          f"(mass={tr.mass_mg}, unit={unit})")

            ramps = split_segments(T, min_span=float(src.get("min_span", 30)),
                                   window=src.get("seg_window"))
            if args.full:
                plot_full(cname, label, tr.mass_mg, t, T, S, unit, ramps, args, full_dir)
            nh = sum(1 for r in ramps if r[2] > 0)
            nc = len(ramps) - nh
            mass_txt = f" ({tr.mass_mg:.1f} mg)" if np.isfinite(tr.mass_mg) else ""
            print(f"  {cname:10s} | {label + mass_txt:38s} | {fmt:8s} | "
                  f"{nh} heating, {nc} cooling")

            cmap = plt.get_cmap(palettes[si % len(palettes)])
            counters = {1: 0, -1: 0}
            for a, b, sgn in ramps:
                counters[sgn] += 1
                k = counters[sgn]
                if args.cycles and k not in args.cycles:
                    continue
                # Time order is kept (no sorting by T).
                Tr, Sr = T[a:b], S[a:b]
                tr_t = t[a:b] if t is not None else None
                keep = (Tr >= args.tmin - 5) & (Tr <= args.tmax + 5)
                if keep.sum() < 5:
                    continue
                Tr, Sr = Tr[keep], Sr[keep]
                tr_t = tr_t[keep] if tr_t is not None else None
                rate = ramp_rate(tr_t, Tr, args.tmin, args.tmax)

                # Noise is always measured on the raw, un-normalised signal.
                nz = noise_stats(Tr, Sr, nwin[1 if sgn > 0 else -1], args.tmin, args.tmax)

                Sn = apply_norm(Tr, Sr, args.norm, args.tmin, args.tmax, args.bw)
                Tp, Sp = smooth_segment(Tr, Sn, args.smooth)

                ncyc = nh if sgn > 0 else nc
                shade = 0.75 if ncyc <= 1 else 0.4 + 0.55 * (k - 1) / (ncyc - 1)
                segs.append(Segment(
                    composition=cname, source=label + mass_txt,
                    direction="heating" if sgn > 0 else "cooling", cycle=k,
                    T=Tp, S=Sp, unit="a.u." if args.norm == "peak" else unit,
                    T_raw=Tr, S_raw=Sn, noise=nz, rate=rate,
                    style={"color": cmap(shade), "ls": linestyles[si % len(linestyles)],
                           "raw_unit": unit},
                ))
        out[cname] = segs
    return out, nwin


# =============================================================================
# Plotting
# =============================================================================


def ylabel_for(unit, norm):
    base = {"mW": "Heat flow (mW)", "W/g": "Heat flow (W/g)", "a.u.": "Signal (a.u.)"}.get(
        unit, f"Signal ({unit})")
    tag = {"none": "", "baseline": ", baseline-subtracted", "linear": ", linear baseline removed",
           "peak": ", peak-normalised"}[norm]
    return base + tag + ", exo up"


def _fmt_sigma(x):
    return f"{x:.2g}" if np.isfinite(x) else "n/a"


def legend_label(s, on_right, show_noise):
    lab = f"{s.source}, cycle {s.cycle}, {rate_text(s.rate)}"
    if show_noise and s.noise:
        lab += f"  [σ={_fmt_sigma(s.noise['sigma'])} {s.style['raw_unit']}, S/N={s.noise['snr']:.0f}]"
    if on_right:
        lab += " (right axis)"
    return lab


def rate_mismatch(segs, direction, cname, tol=0.1):
    """
    Return a title suffix (and print a warning) if the mean ramp rates of the
    sources in this panel differ by more than tol (fraction). Compared per
    source using the median over its cycles.
    """
    per_src = {}
    for s in segs:
        if s.direction == direction and s.rate:
            per_src.setdefault(s.source, []).append(s.rate["mean"])
    if not per_src:
        return " (ramp rates unknown)"
    med = {k: float(np.median(v)) for k, v in per_src.items()}
    vals = np.abs(list(med.values()))
    if len(vals) > 1 and (vals.max() - vals.min()) / vals.max() > tol:
        detail = ", ".join(f"{k}: {v:+.1f}" for k, v in med.items())
        print(f"  [warn] {cname} {direction}: ramp rates differ between sources "
              f"(K/min) -> {detail}")
        return ": RAMP RATES DIFFER, see legend"
    return f", {np.median(list(med.values())):+.1f} K/min"


def plot_composition(cname, segs, args, outdir, nwin):
    dirs = [d for d in ("heating", "cooling") if any(s.direction == d for s in segs)]
    if not dirs:
        print(f"  [skip] {cname}: no segments in {args.tmin}-{args.tmax} °C")
        return None
    n_leg = max(sum(1 for s in segs if s.direction == d) for d in dirs)
    fig, axes = plt.subplots(1, len(dirs), figsize=(7.5 * len(dirs), 5 + 0.17 * n_leg),
                             squeeze=False)
    units = list(dict.fromkeys(s.unit for s in segs))
    if len(units) > 2:
        print(f"  [warn] {cname}: {len(units)} different units {units}; "
              f"consider --norm peak. Extra units share the right axis.")

    for ax, d in zip(axes[0], dirs):
        axmap = {units[0]: ax}
        if len(units) > 1:
            twin = ax.twinx()
            for u in units[1:]:
                axmap[u] = twin
            twin.set_ylabel(ylabel_for(units[1], args.norm), color="0.35")
            twin.tick_params(axis="y", colors="0.35")
        handles = []
        for s in segs:
            if s.direction != d:
                continue
            target = axmap[s.unit]
            if args.smooth > 0 and args.show_raw:
                target.plot(s.T_raw, s.S_raw, lw=0.6, color=s.style["color"], alpha=0.3)
            (h,) = target.plot(s.T, s.S, lw=1.3, color=s.style["color"], ls=s.style["ls"],
                               label=legend_label(s, target is not ax, not args.no_noise))
            handles.append(h)
        win = nwin[1 if d == "heating" else -1]
        if not args.no_noise:
            ax.axvspan(*win, color="0.85", alpha=0.5, lw=0, zorder=0)
        for x in args.vlines:
            ax.axvline(x, ls=":", color="k", lw=0.8)
            ax.annotate(f"{x:g} °C", (x, 0.02), xycoords=("data", "axes fraction"),
                        rotation=90, fontsize=8, ha="right", va="bottom")
        ax.set_title(d.capitalize() + rate_mismatch(segs, d, cname))
        ax.set_xlim(args.tmin, args.tmax)
        ax.set_xlabel("Sample temperature (°C)")
        ax.set_ylabel(ylabel_for(units[0], args.norm))
        ax.grid(True, alpha=0.3)
        # Legend below the panel so it never hides data or sits under the twin axis.
        ax.legend(handles=handles, fontsize=7, loc="upper center", frameon=False,
                  bbox_to_anchor=(0.5, -0.13), ncol=1)

    sm = f", smoothed over {args.smooth:g} °C" if args.smooth > 0 else ", raw data"
    nz = "" if args.no_noise else "; grey band = noise window"
    fig.suptitle(f"{cname}: DTA overlay by source and cycle{sm}{nz}")
    fig.tight_layout()
    fig.subplots_adjust(bottom=min(0.6, (0.9 + 0.17 * n_leg) / fig.get_figheight()))
    path = outdir / f"dta_overlay_{_slug(cname)}.{args.format}"
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"  saved {path}")
    return path


def plot_noise(cname, segs, args, outdir, nwin):
    """
    Raw residuals in the noise window, divided by each curve's peak depth, so
    sources with different units and sample masses share one axis. A trace
    spanning ±0.05 has noise about 5 % of its main peak.
    """
    segs = [s for s in segs if s.noise and np.isfinite(s.noise.get("depth", np.nan))
            and s.noise["depth"] > 0]
    dirs = [d for d in ("heating", "cooling") if any(s.direction == d for s in segs)]
    if not dirs:
        return None
    fig, axes = plt.subplots(len(dirs), 1, figsize=(9, 2.2 + 2.6 * len(dirs)),
                             squeeze=False)
    for ax, d in zip(axes[:, 0], dirs):
        group = [s for s in segs if s.direction == d]
        step = 0.0
        for s in group:  # stack traces with a fixed offset for readability
            r = s.noise["resid"] / s.noise["depth"]
            step = max(step, 6 * np.std(r))
        step = step or 0.1
        yt, yl = [], []
        for i, s in enumerate(group):
            r = s.noise["resid"] / s.noise["depth"]
            off = -i * step
            ax.plot(s.noise["resid_T"], r + off, lw=0.7, color=s.style["color"])
            yt.append(off)
            yl.append(f"{s.source}, c{s.cycle}, {rate_text(s.rate)}\n"
                      f"S/N={s.noise['snr']:.0f}, {s.noise['pts_per_C']:.0f} pts/°C")
        ax.set_yticks(yt)
        ax.set_yticklabels(yl, fontsize=7)
        w = nwin[1 if d == "heating" else -1]
        ax.set_title(f"{d.capitalize()}: raw noise in {w[0]:g}-{w[1]:g} °C "
                     f"(linear trend removed, ÷ peak depth; offset {step:.2g} per trace)",
                     fontsize=9)
        ax.grid(True, axis="x", alpha=0.3)
    for a in axes[:, 0]:
        a.set_xlabel("Sample temperature (°C)")
    fig.suptitle(f"{cname}: noise comparison between sources", fontsize=11)
    fig.tight_layout()
    path = outdir / f"dta_noise_{_slug(cname)}.{args.format}"
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"  saved {path}")
    return path


def plot_full(cname, label, mass, t, T, S, unit, ramps, args, outdir):
    """
    Whole run of one source against time: signal on top, temperature below,
    each detected heating (red) and cooling (blue) segment shaded and labelled
    with its cycle number, and the tmin..tmax plotting window marked on the
    temperature axis. Raw data; no normalisation or smoothing.
    """
    if t is None:
        x, xlabel = np.arange(len(T)), "Sample index (no time column)"
    else:
        x = t - t[0]
        if x[-1] > 600:
            x, xlabel = x / 60, "Time (h)"
        else:
            xlabel = "Time (min)"
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    a1.plot(x, S, lw=0.8, color="k")
    a2.plot(x, T, lw=0.9, color="0.2")

    counters = {1: 0, -1: 0}
    for a, b, sgn in ramps:
        counters[sgn] += 1
        col = "tab:red" if sgn > 0 else "tab:blue"
        tag = f"{'H' if sgn > 0 else 'C'}{counters[sgn]}"
        x0, x1 = x[a], x[b - 1]
        for ax in (a1, a2):
            ax.axvspan(x0, x1, color=col, alpha=0.08, lw=0)
        a2.annotate(tag, ((x0 + x1) / 2, 0.97), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=8, color=col)
        # mark where this segment crosses the plotting window
        seg = np.arange(a, b)
        inwin = seg[(T[a:b] >= args.tmin) & (T[a:b] <= args.tmax)]
        if len(inwin):
            a1.axvspan(x[inwin[0]], x[inwin[-1]], color=col, alpha=0.15, lw=0)

    a2.axhspan(args.tmin, args.tmax, color="0.5", alpha=0.12, lw=0)
    a2.text(0.005, (args.tmin + args.tmax) / 2, f" overlay window {args.tmin:g}-{args.tmax:g} °C",
            transform=a2.get_yaxis_transform(), fontsize=7, va="center", color="0.3")
    a1.set_ylabel({"mW": "Heat flow (mW), raw", "W/g": "Heat flow (W/g), raw"}.get(
        unit, f"Signal ({unit}), raw"))
    a2.set_ylabel("Sample temperature (°C)")
    a2.set_xlabel(xlabel)
    for ax in (a1, a2):
        ax.grid(True, alpha=0.3)
        ax.set_xlim(x[0], x[-1])
    mass_txt = f" ({mass:.1f} mg)" if np.isfinite(mass) else ""
    a1.set_title(f"{cname}: {label}{mass_txt}, full run. Red = heating, blue = cooling "
                 f"(darker = inside overlay window); H/C n = cycle number", fontsize=10)
    fig.tight_layout()
    path = outdir / f"dta_full_{_slug(cname)}_{_slug(label)}.{args.format}"
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    print(f"  saved {path}")


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# =============================================================================
# Tables and export
# =============================================================================


def noise_table(all_segs, outdir, nwin):
    rows = []
    for cname, segs in all_segs.items():
        for s in segs:
            if not s.noise:
                continue
            rows.append({"composition": cname, "source": s.source, "direction": s.direction,
                         "cycle": s.cycle, "unit": s.style["raw_unit"],
                         "rate_K_min": s.rate.get("mean", np.nan),
                         "sigma": s.noise["sigma"], "peak_depth": s.noise["depth"],
                         "snr": s.noise["snr"], "pts_per_C": s.noise["pts_per_C"],
                         "noise_window_C": "{:g}-{:g}".format(
                             *nwin[1 if s.direction == "heating" else -1])})
    if not rows:
        print("  [note] no curve has data in its noise window; no noise table.")
        return
    df = pd.DataFrame(rows)
    f = outdir / "dta_noise_summary.csv"
    df.to_csv(f, index=False)
    show = df.copy()
    show["sigma"] = show["sigma"].map(lambda x: f"{x:.3g}")
    show["peak_depth"] = show["peak_depth"].map(lambda x: f"{x:.3g}")
    show["snr"] = show["snr"].map(lambda x: f"{x:.0f}")
    show["pts_per_C"] = show["pts_per_C"].map(lambda x: f"{x:.0f}")
    show["rate_K_min"] = show["rate_K_min"].map(lambda x: f"{x:+.1f}" if np.isfinite(x) else "n/a")
    print("\nNoise of raw signal (sigma in native units; S/N = peak depth / sigma):")
    print(show.drop(columns=["noise_window_C"]).to_string(index=False))
    print(f"  saved {f}\n")


def export(all_segs, args, outdir):
    rows, peaks = [], []
    for cname, segs in all_segs.items():
        for s in segs:
            rows.append(pd.DataFrame({"composition": cname, "source": s.source,
                                      "direction": s.direction, "cycle": s.cycle,
                                      "T_C": s.T_raw, "signal_raw": s.S_raw,
                                      "unit": s.unit}))
            win = (s.T >= args.tmin) & (s.T <= args.tmax)
            if win.any():
                Sw, Tw = s.S[win], s.T[win]
                # Largest event: endotherm (min) on heating, exotherm (max) on cooling
                i = np.argmin(Sw) if s.direction == "heating" else np.argmax(Sw)
                peaks.append({"composition": cname, "source": s.source,
                              "direction": s.direction, "cycle": s.cycle,
                              "largest_peak_T_C": round(float(Tw[i]), 1),
                              "rate_K_min": round(s.rate["mean"], 2) if s.rate else np.nan,
                              "rate_local_min": round(s.rate["lo"], 2) if s.rate else np.nan,
                              "rate_local_max": round(s.rate["hi"], 2) if s.rate else np.nan,
                              "from": "smoothed" if args.smooth > 0 else "raw"})
    if rows:
        f1 = outdir / "dta_segments_long.csv"
        pd.concat(rows).to_csv(f1, index=False)
        f2 = outdir / "dta_peak_summary.csv"
        pd.DataFrame(peaks).to_csv(f2, index=False)
        print(f"  saved {f1}\n  saved {f2}")


# =============================================================================
# Main
# =============================================================================


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="TOML or JSON config file")
    ap.add_argument("--outdir", default=None,
                    help="Output folder (default: dta_plots/ next to the config)")
    ap.add_argument("--tmin", type=float, default=500)
    ap.add_argument("--tmax", type=float, default=640)
    ap.add_argument("--norm", choices=["none", "baseline", "linear", "peak"], default="baseline",
                    help="Per-curve normalisation (default baseline). Use 'peak' to compare "
                         "sources with different units (e.g. mW vs ΔT in °C) on one axis.")
    ap.add_argument("--bw", type=float, default=10.0,
                    help="Width (°C) of the baseline window(s) at tmin (and tmax for 'linear').")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="Display smoothing: rolling mean of T and signal over this many °C, "
                         "converted to samples per curve. Default 0 = raw data. Noise "
                         "statistics always use the raw data.")
    ap.add_argument("--show-raw", action="store_true",
                    help="With --smooth, also draw the raw data faintly underneath.")
    ap.add_argument("--noise-window", type=float, nargs=2, metavar=("LO", "HI"),
                    help="Quiet range (°C) for noise statistics on heating (and on cooling "
                         "unless --noise-window-cooling is given). Pick a range with no "
                         "thermal events. Default heating: tmin to tmin+20.")
    ap.add_argument("--noise-window-cooling", type=float, nargs=2, metavar=("LO", "HI"),
                    help="Quiet range (°C) for noise statistics on cooling. "
                         "Default: tmax-30 to tmax (liquid, before crystallisation).")
    ap.add_argument("--no-noise", action="store_true",
                    help="Skip noise statistics, legend annotations and the noise figure.")
    ap.add_argument("--per-mass", action="store_true",
                    help="Divide mW signals by sample mass (gives W/g) for all sources.")
    ap.add_argument("--cycles", type=int, nargs="+", help="Only plot these cycle numbers.")
    ap.add_argument("--only", nargs="+", help="Only these composition names.")
    ap.add_argument("--vlines", type=float, nargs="*", default=[],
                    help="Mark temperatures with dotted vertical lines.")
    ap.add_argument("--export", action="store_true",
                    help="Also write all raw segments (long CSV) and a rough peak table.")
    ap.add_argument("--format", default="png", help="png, pdf, svg ...")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--full", action="store_true",
                    help="Also plot each source's whole run against time (signal and "
                         "temperature), with detected cycles marked.")
    ap.add_argument("--list-formats", action="store_true", help="Describe the known readers.")
    return ap


def _run(args):
    if args.list_formats:
        for name, r in READERS.items():
            print(f"{name}\n    {r['doc']}\n")
        return
    if not args.config:
        ap.error("a config file is required (or use --list-formats)")

    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    outdir = Path(args.outdir) if args.outdir else cfg_path.parent / "dta_plots"
    outdir.mkdir(parents=True, exist_ok=True)
    args.outdir_resolved = str(outdir)

    print(f"Config: {cfg_path}")
    all_segs, nwin = build_segments(cfg, cfg_path.parent, args)
    for cname, segs in all_segs.items():
        plot_composition(cname, segs, args, outdir, nwin)
        if not args.no_noise:
            plot_noise(cname, segs, args, outdir, nwin)
    if not args.no_noise:
        noise_table(all_segs, outdir, nwin)
    if args.export:
        export(all_segs, args, outdir)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())