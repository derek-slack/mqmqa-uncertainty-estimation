#!/usr/bin/env python3
"""
switch_compound.py - switch compounds off (use: false) or back on in the main YAML, with a note on why.
Keeps every comment (ruamel.yaml) and writes a timestamped backup first. The entry stays in the YAML,
so it can be switched back on later.

    python -m mqmqa_uq.database.switch_compound --yaml my_db.yaml --off Na2LiAlF6a Na2LiAlF6b \
        --note "too stable vs DTA (model 80+ K high with it, ~20 K without); pending NaF-LiF-AlF3 ternary data"
    python -m mqmqa_uq.database.switch_compound --yaml my_db.yaml --on Na2LiAlF6a Na2LiAlF6b
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

from mqmqa_uq.core.yaml_paths import backup_path
from mqmqa_uq._cli import api

try:
    from ruamel.yaml import YAML
except ImportError:
    sys.exit("needs ruamel.yaml: pip install ruamel.yaml")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--off", nargs="*", default=[])
    ap.add_argument("--on", nargs="*", default=[])
    ap.add_argument("--note", default="")
    return ap


def _run(args):
    path = Path(args.yaml)
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    d = y.load(path.read_text())
    missing = [c for c in args.off + args.on if c not in d["compounds"]]
    if missing:
        sys.exit(f"not in the YAML's compounds: {missing}")
    backup = backup_path(path)
    shutil.copy(path, backup)
    print(f"backup: {backup}")
    stamp = time.strftime("%Y-%m-%d")
    for c in args.off:
        d["compounds"][c]["use"] = False
        sol = d["compounds"][c].get("solid")
        if sol is not None and args.note:
            sol["ref"] = f"{sol.get('ref', '')} | switched off {stamp}: {args.note}"
        print(f"  {c}: use: false")
    for c in args.on:
        d["compounds"][c]["use"] = True
        sol = d["compounds"][c].get("solid")
        if sol is not None:
            sol["ref"] = f"{sol.get('ref', '')} | switched back on {stamp}" + (f": {args.note}" if args.note else "")
        print(f"  {c}: use: true")
    with open(path, "w") as f:
        y.dump(d, f)
    print(f"wrote {path}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
