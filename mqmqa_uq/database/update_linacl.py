"""Set the zeroth-order LiCl-NaCl interaction L[0] of the LINACL_SS solid solution in a database YAML (in place)."""
import argparse

import yaml
from pathlib import Path
from mqmqa_uq._cli import api


# Locate LINACL_SS under solid_solutions and update its excess L parameter

# Save updated master database


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML, edited in place")
    ap.add_argument("--a", type=float, default=20000.0, help="new L[0] constant term, J/mol")
    return ap


def _run(args):
    yaml_path = Path(args.yaml)
    with open(yaml_path, 'r') as f:
        db = yaml.safe_load(f)
    if 'solid_solutions' in db and 'LINACL_SS' in db['solid_solutions']:
        linacl = db['solid_solutions']['LINACL_SS']
        for exc in linacl.get('excess', []):
            if exc.get('i') == 'LiCl' and exc.get('j') == 'NaCl':
                # Update zeroth-order interaction parameter
                if 'L' in exc and len(exc['L']) > 0:
                    print(f"Updating LINACL_SS L[0] from {exc['L'][0]} to {{'a': {args.a}}}")
                    exc['L'][0] = {'a': args.a}
    with open(yaml_path, 'w') as f:
        yaml.dump(db, f, default_flow_style=False, sort_keys=False)
    print(f"{yaml_path} updated.")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
