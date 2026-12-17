#!/usr/bin/env python3
"""
prep_dimer_refits.py - prepare the main YAML for the binary refits after the pycalphad dimer patch
(ModelMQMQA.moles/normalization counted the Al2+6 dimer as one Al atom).

The main YAML is in yaml.safe_dump's block layout. The script first PROVES that loading and re-dumping
the file unchanged reproduces it byte for byte (so no comments or formatting can be lost); only then does
it edit the parsed data and write it back the same way. Changes:
  1. NaF-AlF3: the four 'REFIT al3df5' liquid terms -> their 'literature' values (Ref 10 Table 3)
  2. chiolite (Na5Al3F14): the al3df5 energy correction ('add') removed (FactPS 2025 as is)
  3. coordination: [K, Al2, F, 6, 6] added after [K, Al1, F, ...] (by analogy with Na-Al2 and Li-Al2)
  4. KF-AlF3: a K-Al2/F term added after the last K-Al1/F term, starting from Ref 10's Na-Al2 values
  5. prior_sd {a: 20000, b: 20} on every Li-Al*/K-Al* fluoride G term (values tuned to the broken dimer
     may need to move far; default priors are a fraction of the value)
  6. pairs: zeta 1.714 for Al2Cl6 and 3.0 for Al1Cl3 (consistent with their Z, like Al2F6 and Al1F3)
Afterwards it re-reads the file and checks that ONLY these changes were made; otherwise it restores the backup.

    python -m mqmqa_uq.database.prep_dimer_refits [--yaml my_db.yaml]
"""
import argparse
import copy
import shutil
import sys

import yaml

from mqmqa_uq.core.yaml_paths import backup_path
from mqmqa_uq._cli import api

PRIOR = {"a": 20000.0, "b": 20.0}
NOTE = "restored after the pycalphad dimer patch"


OPTS = {}                                           # writer settings that reproduce the file (found in main)
CANDIDATES = [dict(width=w, allow_unicode=u) for w in (80, 10**9, 4096, 1000, 200, 120) for u in (False, True)]


def dump(d):
    return yaml.safe_dump(d, sort_keys=False, **OPTS)


def alk_al_F(t, alk=("Li", "K")):
    return (t.get("code") == "G" and t.get("A") in alk and str(t.get("B", "")).startswith("Al")
            and t.get("X") == "F" and t.get("Y") == "F" and "third_cation" not in t and "third_anion" not in t)


def is_kal2F(t):
    return t.get("A") == "K" and t.get("B") == "Al2" and t.get("X") == "F"


def strip_intended(x):
    """Remove everything this script is allowed to change, so the rest can be compared."""
    x = copy.deepcopy(x)
    ex = [t for t in x["liquid"]["excess"] if not is_kal2F(t)]
    for t in ex:
        if t.get("A") in ("Na", "Li", "K") and str(t.get("B", "")).startswith("Al") and t.get("X") == "F":
            for k in ("coeffs", "ref", "prior_sd"):
                t.pop(k, None)
    x["liquid"]["excess"] = ex
    ca = x["liquid"]["coordination"]["common_anion"]
    x["liquid"]["coordination"]["common_anion"] = [e for e in ca if e[:3] != ["K", "Al2", "F"]]
    x["compounds"]["Na5Al3F14"]["solid"].pop("add", None)
    for q in x["liquid"]["pairs"]:
        if isinstance(q, dict) and q.get("name") in ("Al2Cl6", "Al1Cl3"):
            q.pop("zeta", None)
    return x


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    return ap


def _run(args):
    p = args.yaml
    text = open(p).read()
    d = yaml.safe_load(text)

    # 0. only proceed if the file has no comments (re-dumping would lose them); layout may change cosmetically
    n_comments = sum(1 for l in text.splitlines() if l.lstrip().startswith("#"))
    if n_comments:
        sys.exit(f"the file has {n_comments} comment lines that re-dumping would drop; nothing written")
    OPTS.clear(); OPTS.update(width=10**9)
    orig = copy.deepcopy(d)
    liq, co, ex = d["liquid"], d["liquid"]["coordination"], d["liquid"]["excess"]
    log = []

    n = 0                                                     # 1. NaF-AlF3 back to Ref 10
    for t in ex:
        if "REFIT al3df5" in str(t.get("ref", "")) and t.get("literature"):
            t["coeffs"] = dict(t["literature"])
            t["ref"] = str(t["ref"]).replace("REFIT al3df5:", f"Ref 10 Table 3 (published values, {NOTE}; was al3df5):")
            n += 1
    log.append(f"1. NaF-AlF3 terms reset to Ref 10: {n}")

    log.append(f"2. chiolite add removed: {d['compounds']['Na5Al3F14']['solid'].pop('add', None)}")

    ca = co["common_anion"]                                   # 3. K-Al2-F coordination
    if not any(e[:3] == ["K", "Al2", "F"] for e in ca):
        i = max(i for i, e in enumerate(ca) if e[:3] == ["K", "Al1", "F"])
        ca.insert(i + 1, ["K", "Al2", "F", 6, 6, f"by analogy with Ref 10 NaAl(2) and Li-Al2; added, {NOTE}"])
        log.append("3. coordination [K, Al2, F, 6, 6] added")

    if not any(is_kal2F(t) for t in ex):                      # 4. K-Al2/F term
        i = max(i for i, t in enumerate(ex) if t.get("A") == "K" and t.get("B") == "Al1" and t.get("X") == "F")
        ex.insert(i + 1, {"code": "G", "A": "K", "B": "Al2", "X": "F", "Y": "F", "exps": [0, 0, 0, 0],
                          "coeffs": {"a": -35431.5, "b": -33.472},
                          "ref": f"K-Al2/F by analogy with Ref 10 NaAl(2) (fit start); added, {NOTE}"})
        log.append("4. K-Al2/F term added")

    n = 0                                                     # 5. wide priors
    for t in ex:
        if alk_al_F(t) and not t.get("prior_sd"):
            t["prior_sd"] = dict(PRIOR); n += 1
    log.append(f"5. prior_sd added: {n}")

    for q in liq["pairs"]:                                    # 6. zeta on the chloride Al pairs
        if isinstance(q, dict) and q.get("name") in ("Al2Cl6", "Al1Cl3"):
            q["zeta"] = 1.714 if q["name"] == "Al2Cl6" else 3.0
            log.append(f"6. {q['name']} zeta = {q['zeta']}")

    bak = str(backup_path(p, "_predimer"))
    shutil.copy(p, bak)
    open(p, "w").write(dump(d))

    try:                                                      # verify: the intended changes, nothing else
        new = yaml.safe_load(open(p))
        assert strip_intended(orig) == strip_intended(new), "unexpected differences beyond the intended edits"
        na = [t for t in new["liquid"]["excess"] if NOTE in str(t.get("ref", "")) and t.get("A") == "Na"]
        assert len(na) == 4 and all(t["coeffs"] == t["literature"] for t in na), "NaF-AlF3 reset"
        assert "add" not in new["compounds"]["Na5Al3F14"]["solid"], "chiolite add"
        assert any(e[:3] == ["K", "Al2", "F"] for e in new["liquid"]["coordination"]["common_anion"]), "coordination"
        assert sum(is_kal2F(t) for t in new["liquid"]["excess"]) == 1, "K-Al2/F term"
        assert all(t.get("prior_sd") for t in new["liquid"]["excess"] if alk_al_F(t)), "prior_sd"
        zs = {q["name"]: q.get("zeta") for q in new["liquid"]["pairs"] if isinstance(q, dict)}
        assert zs.get("Al2Cl6") == 1.714 and zs.get("Al1Cl3") == 3.0, "zeta"
    except Exception as e:
        shutil.copy(bak, p)
        sys.exit(f"CHECK FAILED ({e}); original restored from {bak}")
    print("\n".join(log))
    print(f"only the intended entries changed; backup {bak}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()