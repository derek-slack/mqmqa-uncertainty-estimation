#!/usr/bin/env python3
"""
build_kfal_dataset.py - reconciled KF-AlF3 liquidus data for the kfal14 refit.

Sources (each optional, skipped if the file is missing):
  * Ref 4 Fig. 1 compilation (pd_KF-AlF3.csv; Pushin-Baskov, Bukhalova-Mal'tsev, Phillips, Danielik-Gabcova, Fedotiev-Timofeev,
    Chen et al. 2000, Dergunov, Thoma, Jenssen; source labels lost in digitization)
  * Yan 2019 / Apisarov 2010 binary rows (kfal_binary_extra.csv)
  * Thoma 1964 Table 3 KF-AlF3 rows (multi_thoma1964_table3.csv, rows without LiF)
  * Chen 2020 Table I K-only rows (multi_chen2020_tableI_full.csv, NaF = LiF = 0)
  * Thoma 1964 Table 4 invariants (built in): eutectic 560 C at 44.0, peritectic 575 C at 49.6 mol% AlF3

Decisions (all printed, all in the review file):
  * ARREST: a Ref 4 point within --band K of an invariant temperature, at a composition where the liquidus lies well
    ABOVE that invariant (outside the fields meeting there), is an invariant (solidus) arrest -> excluded. Between the
    560 C eutectic and the 575 C peritectic the KAlF4 liquidus itself lies at 560-575 C, so no test there.
  * Expected first solid by composition (field boundaries below); none within --edge of a boundary (ambiguous).
  * T_unc_eff = sqrt(T_unc^2 + (|dT/dx| * x_unc)^2), dT/dx from a local fit to the kept liquidus points.
Writes data/multi_kfal_reconciled.csv (fit input) and kfal_reconciled_review.csv (all points).
"""
import argparse
import csv
import os

import numpy as np
from mqmqa_uq._cli import api

P = None  # data folder, set from --data-dir
INVARIANTS = [  # T_C, liquid AlF3 mole fraction, description, (x range where the LIQUIDUS itself lies near T_C: no arrest test)
    (825.0, 0.075, "KF(ss)-K3AlF6 eutectic", (0.05, 0.10)),
    (560.0, 0.440, "K3AlF6-KAlF4 eutectic (Thoma 560 C, 44.0 %)", (0.42, 0.50)),
    (575.0, 0.496, "KAlF4 peritectic (Thoma 575 C, 49.6 %)", (0.42, 0.50)),
    (705.0, 0.555, "KAl4F13 peritectic (Ref 4)", (0.54, 0.575))]
FIELDS = [(0.0, 0.075, "KF_SS"), (0.075, 0.440, "K3ALF6_S(S)"), (0.440, 0.496, "KALF4_S(S)"),
          (0.496, 0.555, "KAL4F13_S(S)"), (0.555, 1.0, "ALF3B_S(S)")]
STUDY_FAMILY = {  # Ref 4 Fig. 1 points labelled by original study (ref4_fig1_KF-AlF3_points_by_study.csv)
    "Phillips1966": "low", "Thoma1964": "copy", "Chen2000": "high", "Fedotieff1932": "high", "Danielik2004": "high",
    "Jenssen1969": "high", "Pushin1913": "high"}
LABEL_WINDOW = (0.255, 0.72)   # x range covered by the labelled file: unlabelled compiled points there are dropped ...
LABEL_TWINDOW = (585.0, 1045.0)  # ... but only inside its T window too (points below 585 C were not labelled: keep them)
SRC = {  # source: (T_unc K, x_unc)
    "Ref 4 Fig 1": (15.0, 0.010), "Yan 2019": (8.0, 0.005), "Apisarov 2010": (10.0, 0.005),
    "Thoma 1964 T3": (10.0, 0.005), "Chen 2020 T1": (5.0, 0.005), "Thoma 1964 T4": (5.0, 0.005),
    "Phillips 1966": (10.0, 0.005), "Chen 2000": (10.0, 0.005), "Fedotieff 1932": (15.0, 0.010),
    "Danielik 2004": (15.0, 0.010), "Jenssen 1969": (20.0, 0.010), "Thoma 1964 (Ref 4 copy)": (10.0, 0.005)}


def rows(path):
    if not os.path.exists(path):
        print(f"   (missing, skipped: {path})")
        return []
    with open(path, newline="") as f:                          # newline="" + strip: Windows line endings are harmless
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(l for l in f if l.strip() and not l.startswith("#"))]


def col(r, *names):
    for n in names:
        for k in r:
            if k.strip().lower() == n.lower() and str(r[k]).strip() != "":
                return r[k]
    return None


def field_of(x, edge):
    for lo, hi, ph in FIELDS:
        if lo <= x < hi:
            return "" if min(x - lo, hi - x) < edge and lo > 0 else ph
    return ""


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with processed/ and the digitized literature data files")
    ap.add_argument("--pd", default=None, help="default: <data-dir>/processed/pd_KF-AlF3.csv")
    ap.add_argument("--band", type=float, default=10.0, help="K around an invariant temperature counted as an arrest")
    ap.add_argument("--inv-dx", type=float, default=0.015, help="points this close to an invariant's composition are kept")
    ap.add_argument("--edge", type=float, default=0.010, help="no expected phase within this of a field boundary")
    ap.add_argument("--xmin", type=float, default=0.30, help="keep AlF3 >= this (the acidic side that matters for baths)")
    ap.add_argument("--by-study", default=None,
                    help="Ref 4 Fig. 1 points labelled by study; inside its window it REPLACES the unlabelled compilation")
    ap.add_argument("--acidic", choices=["phillips", "chen"], default="phillips",
                    help="family kept above 0.50 (unresolved, no modern data): Phillips 1966, or Chen 2000 + Thoma 1964")
    ap.add_argument("--shoulder", choices=["phillips", "compiled"], default="phillips",
                    help="0.26-0.33 dome shoulder: Phillips (938 C at 0.281) or the unlabelled compiled points (~1000 C)")
    ap.add_argument("--supersede", default="none",
                    help="lo:hi AlF3 range where the modern stirred cooling-curve data (Yan 2019, Apisarov 2010, Chen 2020) "
                         "replace the compiled Ref 4 liquidus points (older studies 1913-1966 lie 70-90 K higher there); "
                         "'none' keeps them")
    ap.add_argument("--suffix", default="", help="appended to the output file names, e.g. _phillips (keep variants apart)")
    ap.add_argument("--exclude", nargs="*", default=["0.440:560"],
                    help="x:T points to exclude (with any copies), e.g. 0.500:642 (Thoma 642 C at 50 %%: contradicts the "
                         "monotonic KAl4F13 branch 0.516/621, 0.529/678, 0.553/705 above the 575 C peritectic at 0.496; "
                         "0.440:560: Thoma's eutectic COMPOSITION, inconsistent with Yan/Chen/Apisarov at 0.435 (620-636 C); "
                         "Ref 4's eutectic at 0.46 stays)")
    return ap


def _run(args):
    global P
    P = str(args.data_dir).rstrip("/") + "/"
    args.pd = args.pd or P + "processed/pd_KF-AlF3.csv"
    args.by_study = args.by_study or P + "ref4_fig1_KF-AlF3_points_by_study.csv"

    pts = []
    for r in rows(args.pd):                                   # Ref 4 compilation
        x = col(r, "x", "x_AlF3", "AlF3", "X(AlF3)")
        T = col(r, "T_C", "T", "Temperature")
        typ = (col(r, "type", "kind", "source") or "").lower()
        if x is None or T is None:
            continue
        x, T = float(x), float(T)
        if x > 1.0:
            x /= 100.0
        pts.append(dict(src="Ref 4 Fig 1", x=x, T=T, kind="invariant" if "invariant" in typ else "liquidus"))
    lab = rows(args.by_study)
    if lab:                                                    # study-labelled points replace the compilation in the window
        n0 = len(pts)
        lo_w = LABEL_WINDOW[0] if args.shoulder == "phillips" else 0.33
        pts = [p for p in pts if not (p["kind"] == "liquidus" and lo_w <= p["x"] <= LABEL_WINDOW[1]
                                      and LABEL_TWINDOW[0] <= p["T"] <= LABEL_TWINDOW[1])]
        print(f"   {n0 - len(pts)} unlabelled Ref 4 liquidus points in x ({lo_w}, {LABEL_WINDOW[1]}), T {LABEL_TWINDOW} "
              f"replaced by {len(lab)} labelled points")
        for r in lab:
            st = r["study"]
            name = {"Phillips1966": "Phillips 1966", "Chen2000": "Chen 2000", "Fedotieff1932": "Fedotieff 1932",
                    "Danielik2004": "Danielik 2004", "Jenssen1969": "Jenssen 1969", "Thoma1964": "Thoma 1964 (Ref 4 copy)"}.get(st, st)
            pts.append(dict(src=name, x=float(r["x_AlF3"]), T=float(r["T_C"]), kind="liquidus", family=STUDY_FAMILY.get(st, "?")))
    for r in rows(P + "processed/kfal_binary_extra.csv"):
        src = "Apisarov 2010" if "pisarov" in r.get("type", "") else "Yan 2019"
        pts.append(dict(src=src, x=float(r["AlF3"]), T=float(r["T_C"]), kind="liquidus"))
    for r in rows(P + "processed/multi_thoma1964_table3.csv"):
        if float(r.get("LiF") or 0) == 0 and float(r.get("KF") or 0) > 0:
            k, a = float(r["KF"]), float(r["AlF3"])
            pts.append(dict(src="Thoma 1964 T3", x=a / (k + a), T=float(r["T_C"]), kind="liquidus"))
    for r in rows(P + "multi_chen2020_tableI_full.csv"):
        if float(r.get("NaF") or 0) == 0 and float(r.get("LiF") or 0) == 0 and float(r.get("KF") or 0) > 0:
            k, a = float(r["KF"]), float(r["AlF3"])
            pts.append(dict(src="Chen 2020 T1", x=a / (k + a), T=float(r["T_C"]), kind="liquidus"))
    for T, x, d, _ in INVARIANTS[1:3]:
        pts.append(dict(src="Thoma 1964 T4", x=x, T=T, kind="invariant", note=d))

    seen, uniq = set(), []                                    # exact duplicates (e.g. repeated invariant rows)
    for p in pts:
        key = (p["src"], round(p["x"], 4), round(p["T"], 1), p["kind"])
        if key not in seen:
            seen.add(key); uniq.append(p)
    print(f"   {len(pts) - len(uniq)} exact duplicate row(s) removed")
    pts = uniq
    sup = None if args.supersede.lower() == "none" else tuple(float(v) for v in args.supersede.split(":"))
    for p in pts:                                             # classify
        p.setdefault("note", "")
        p.setdefault("family", "")
        p["keep"] = True
        fam = p["family"]
        if fam == "copy":
            p["keep"], p["note"] = False, "copy of Thoma 1964 Table 3 (original row kept)"
        elif fam in ("high", "low") and p["kind"] == "liquidus":
            if p["src"] == "Chen 2000" and abs(p["T"] - 703.0) <= 4.0 and p["x"] > 0.54:
                p["keep"], p["note"] = False, "ARREST: Chen 2000 row on the ~705 C KAl4F13/AlF3 invariant"
            elif p["src"] == "Jenssen 1969":
                p["keep"], p["note"] = False, "Jenssen 1969: several values per composition (arrests mixed in)"
            elif p["x"] > 0.50:                                # acidic side: two families, choose by --acidic
                want = "Phillips 1966" if args.acidic == "phillips" else "Chen 2000"
                if p["src"] != want:
                    p["keep"], p["note"] = False, f"acidic family not selected (--acidic {args.acidic})"
            elif fam == "high":
                p["keep"], p["note"] = False, ("high family (50-250 K above Phillips, Thoma, Yan, Apisarov, Chen 2020 and "
                                               "Chartrand's calculated curve)")
            elif p["src"] == "Phillips 1966" and p["x"] < 0.33 and args.shoulder != "phillips":
                p["keep"], p["note"] = False, "dome shoulder: compiled points selected (--shoulder compiled)"
        if (p["src"] == "Thoma 1964 T3" and p["x"] > 0.495 and p["x"] < 0.505 and args.acidic == "phillips"):
            p["keep"], p["note"] = False, "acidic family not selected (Thoma 642 C at 0.500 goes with Chen 2000)"
        if sup and p["src"] == "Ref 4 Fig 1" and p["kind"] == "liquidus" and sup[0] <= p["x"] <= sup[1]:
            p["keep"], p["note"] = False, (f"superseded by modern data in {sup[0]}-{sup[1]} (Yan 2019 stirred cooling curves, "
                                           f"Apisarov 2010, Chen 2020 agree within ~15 K; compiled older data 70-90 K higher)")
        if p["src"] == "Ref 4 Fig 1" and p["kind"] == "liquidus":   # Ref 4 compiles Thoma [19]: keep the original row
            for q in pts:
                if q["src"] == "Thoma 1964 T3" and abs(q["x"] - p["x"]) <= 0.007 and abs(q["T"] - p["T"]) <= 5.0:
                    p["keep"], p["note"] = False, f"copy of Thoma 1964 T3 ({q['x']:.3f}, {q['T']:.0f} C) in the Ref 4 compilation"
        for spec in args.exclude:
            xe, Te = (float(v) for v in spec.split(":"))
            if abs(p["x"] - xe) <= 0.004 and abs(p["T"] - Te) <= 6.0:
                why = ("Thoma's eutectic composition, inconsistent with the modern K3AlF6-branch data" if abs(xe - 0.44) < 1e-3
                       else "contradicts the monotonic KAl4F13 branch")
                p["keep"], p["note"] = False, f"EXCLUDED (--exclude {spec}): {why}"
        if p["keep"] and p["src"] == "Ref 4 Fig 1" and p["kind"] == "liquidus":
            for T, xi, d, (ex_lo, ex_hi) in INVARIANTS:
                if abs(p["T"] - T) <= args.band and not (ex_lo <= p["x"] <= ex_hi):
                    p["keep"], p["note"] = False, f"ARREST on the {T:.0f} C invariant ({d})"
        if p["x"] < args.xmin:
            p["keep"], p["note"] = False, (p["note"] + "; " if p["note"] else "") + f"x < {args.xmin} (outside the fitted range)"
        p["solid"] = field_of(p["x"], args.edge) if p["kind"] == "liquidus" else ""
    kept = sorted([p for p in pts if p["keep"] and p["kind"] == "liquidus"], key=lambda p: p["x"])
    X = np.array([p["x"] for p in kept]); Tk = np.array([p["T"] for p in kept])
    def fld(x):                                               # field index by composition (no edge exclusion)
        return next(i for i, (lo, hi, _) in enumerate(FIELDS) if lo <= x < hi)
    F = np.array([fld(x) for x in X])
    for p in pts:                                             # slope-aware uncertainty, from points in the SAME field
        uT, ux = SRC[p["src"]]
        near = (np.abs(X - p["x"]) <= 0.03) & (F == fld(p["x"]))
        slope = abs(np.polyfit(X[near], Tk[near], 1)[0]) if near.sum() >= 3 and np.ptp(X[near]) > 0.01 else 0.0
        p["slope"] = slope
        p["unc"] = float(np.sqrt(uT ** 2 + (slope * ux) ** 2))

    out = P + f"processed/multi_kfal_reconciled{args.suffix}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["system", "source", "KF", "AlF3", "T_C", "T_unc_K", "solids", "notes"])
        for p in sorted(pts, key=lambda p: p["x"]):
            if p["keep"]:
                w.writerow(["KF-AlF3", p["src"], f"{1 - p['x']:.5f}", f"{p['x']:.5f}", f"{p['T']:.1f}", f"{p['unc']:.1f}",
                            p["solid"], p["kind"] + ("; " + p["note"] if p["note"] else "")])
    rev = P + f"processed/kfal_reconciled_review{args.suffix}.csv"
    with open(rev, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "AlF3", "T_C", "kind", "kept", "expected_first_solid", "slope_K_per_molfrac", "T_unc_eff_K", "note"])
        for p in sorted(pts, key=lambda p: p["x"]):
            w.writerow([p["src"], f"{p['x']:.4f}", f"{p['T']:.1f}", p["kind"], p["keep"], p["solid"], f"{p['slope']:.0f}",
                        f"{p['unc']:.1f}", p["note"]])
    print(f"\n{len(pts)} points read; kept {sum(p['keep'] for p in pts)}")
    for s in SRC:
        n_all = sum(p["src"] == s for p in pts); n_k = sum(p["src"] == s and p["keep"] for p in pts)
        if n_all:
            print(f"   {s:15s} {n_k:3d} of {n_all:3d} kept")
    print("\nexcluded as arrests:")
    for p in pts:
        if p["note"].startswith("ARREST"):
            print(f"   {p['src']:12s} AlF3 {p['x']:.3f}  {p['T']:6.1f} C   {p['note']}")
    print("\nkept points by expected first solid:")
    for _, _, ph in FIELDS:
        n = sum(p["keep"] and p["solid"] == ph for p in pts)
        if n:
            print(f"   {ph:14s} {n}")
    print(f"\nwrote {out} (fit input) and {rev} (every point with its decision)")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()