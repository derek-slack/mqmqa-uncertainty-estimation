#!/usr/bin/env python3
"""
add_entries.py - merge an additions file (new compounds, liquid coordination entries, liquid
excess terms) into the main YAML, keeping every comment (ruamel.yaml). A timestamped backup of
the main YAML is written first. Entries that already exist are skipped and reported, never
overwritten, so running it twice is harmless.

    python -m mqmqa_uq.database.add_entries --yaml my_db.yaml --add kf_alf3_additions.yaml

The additions file has the same layout as the main YAML, with only these sections:
    compounds:                      new compound entries (by name)
    solid_solutions:                new solid-solution entries (by name)
    liquid: coordination: common_anion / common_cation / reciprocal   (matched on species and anions)
    liquid: excess:                 (matched on A, B, X, Y and exps)
Needs: pip install ruamel.yaml
"""
import argparse
import shutil
import sys
from pathlib import Path

from mqmqa_uq.core.yaml_paths import backup_path
from mqmqa_uq._cli import api

try:
    from ruamel.yaml import YAML
except ImportError:
    sys.exit("add_entries.py needs ruamel.yaml (keeps the YAML's comments): pip install ruamel.yaml")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="main YAML to update")
    ap.add_argument("--add", required=True, help="additions file")
    return ap


def _run(args):
    yml = YAML()
    yml.preserve_quotes = True
    yml.width = 4096
    path = Path(args.yaml)
    db = yml.load(path.read_text())
    add = yml.load(Path(args.add).read_text())
    backup = backup_path(path)
    shutil.copy(path, backup)
    print(f"backup: {backup}")
    n_add = n_skip = 0

    for name, entry in (add.get("compounds") or {}).items():
        if name in db["compounds"]:
            print(f"  compound {name}: already present, skipped")
            n_skip += 1
        else:
            db["compounds"][name] = entry
            print(f"  compound {name}: added")
            n_add += 1

    for name, entry in (add.get("solid_solutions") or {}).items():
        have = db.setdefault("solid_solutions", {})
        if name in have:
            print(f"  solid solution {name}: already present, skipped")
            n_skip += 1
        else:
            have[name] = entry
            print(f"  solid solution {name}: added")
            n_add += 1

    liq = add.get("liquid") or {}
    for kind, nkey in (("common_anion", 3), ("common_cation", 3), ("reciprocal", 4)):
        for q in (liq.get("coordination") or {}).get(kind) or []:
            have = db["liquid"]["coordination"].setdefault(kind, [])
            key = tuple(q[:nkey])
            if any(tuple(h[:nkey]) == key for h in have):
                print(f"  coordination {kind} {key}: already present, skipped")
                n_skip += 1
            else:
                have.append(q)
                print(f"  coordination {kind} {key}: added")
                n_add += 1

    def tkey(t):
        return (t["A"], t["B"], t["X"], t["Y"], tuple(t["exps"]), t.get("third_cation"), t.get("third_anion"))
    for t in liq.get("excess") or []:
        if any(tkey(h) == tkey(t) for h in db["liquid"]["excess"]):
            print(f"  excess term {tkey(t)[:5]}: already present, skipped")
            n_skip += 1
        else:
            db["liquid"]["excess"].append(t)
            print(f"  excess term {tkey(t)[:5]}: added")
            n_add += 1

    with open(path, "w") as f:
        yml.dump(db, f)
    print(f"wrote {path}: {n_add} entries added, {n_skip} skipped")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()