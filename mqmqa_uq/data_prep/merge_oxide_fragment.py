#!/usr/bin/env python
"""
Merge an oxide fragment (e.g. ref10_naalfo.yaml) into a COPY of the main database YAML.

  python -m mqmqa_uq.data_prep.merge_oxide_fragment --main my_db.yaml \
      --fragment ref10_naalfo.yaml --out test_ref10_ref1.yaml [--fluoride-dataset ref8]

Load -> update -> yaml.safe_dump(sort_keys=False, width=1e9). Refuses to overwrite --main and refuses
fragments that collide with existing entries (compounds, pairs, coordination, excess).
"""
import argparse, copy, sys
from pathlib import Path
import yaml

def pair_name(p):
    return p if isinstance(p, str) else p["name"]

def merge(main, frag, fluoride_dataset=None):
    d = copy.deepcopy(main)
    els = {e[0] for e in d["elements"]}
    d["elements"] += [e for e in frag.get("elements", []) if e[0] not in els]
    liq = d["liquid"]
    have = {a[0] for a in liq["anions"]}
    for a in frag.get("anions", []):
        if a[0] in have:
            raise SystemExit(f"anion {a[0]} already present")
        liq["anions"].append(a)
    for name, c in frag.get("compounds", {}).items():
        if name in d["compounds"]:
            raise SystemExit(f"compound {name} already present")
        d["compounds"][name] = c
    names = {pair_name(p) for p in liq["pairs"]}
    for p in frag.get("pairs", []):
        if pair_name(p) in names:
            raise SystemExit(f"pair {pair_name(p)} already present")
        q = {k: v for k, v in p.items() if k != "ref"} if isinstance(p, dict) else p
        liq["pairs"].append(q)
    coord = liq["coordination"]
    for key, rows in frag.get("coordination", {}).items():
        coord.setdefault(key, [])
        n = 2 if key == "unary" else (3 if key in ("common_anion", "common_cation") else 4)
        existing = {tuple(r[:n]) for r in coord[key]}
        for r in rows:
            if tuple(r[:n]) in existing:
                raise SystemExit(f"coordination {key} {r[:n]} already present")
            coord[key].append(r)
    sig = lambda t: (t["code"], t["A"], t["B"], t["X"], t["Y"], tuple(t["exps"]),
                     t.get("third_cation"), t.get("third_anion"))
    existing = {sig(t) for t in liq["excess"]}
    for t in frag.get("excess", []):
        if sig(t) in existing:
            raise SystemExit(f"excess term {sig(t)} already present (double counting)")
        liq["excess"].append(t)
    if fluoride_dataset:
        d["fluoride_dataset"] = fluoride_dataset
    d["meta"]["title"] = f"{d['meta'].get('title', '')} + oxide fragment"
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True); ap.add_argument("--fragment", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--fluoride-dataset", choices=["ref1", "ref8"])
    a = ap.parse_args()
    if Path(a.out).resolve() == Path(a.main).resolve():
        sys.exit("refusing to overwrite the main YAML")
    main = yaml.safe_load(Path(a.main).read_text())
    frag = yaml.safe_load(Path(a.fragment).read_text())
    out = merge(main, frag, a.fluoride_dataset)
    Path(a.out).write_text(yaml.safe_dump(out, sort_keys=False, width=10 ** 9))
    print(f"wrote {a.out}  (fluoride_dataset: {out.get('fluoride_dataset', 'ref1')})")
