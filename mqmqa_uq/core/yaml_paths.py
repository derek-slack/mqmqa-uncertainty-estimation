"""
yaml_paths.py - where files derived from a database YAML go.

YAMLs live in YAMLs and its subfolders (backups/, candidates/, specs/, bo/), but the .dat databases built from them
stay in , so paths like salt_db_LiNaKMg_FCl.dat are unchanged. A YAML outside any YAMLs folder keeps its
.dat and backups next to it.
"""
import time
from pathlib import Path


def _yamls_root(p):
    """The nearest ancestor folder named YAMLs, or None."""
    return next((a for a in p.parents if a.name == "YAMLs"), None)


def dat_path(yaml_path):
    """The .dat built from yaml_path: <stem>.dat for a YAML anywhere under YAMLs, else alongside."""
    p = Path(yaml_path)
    root = _yamls_root(p)
    return (root.parent if root is not None else p.parent) / f"{p.stem}.dat"


def backup_path(yaml_path, suffix=""):
    """A new, unused timestamped backup name: in backups for a YAML under YAMLs, else alongside."""
    p = Path(yaml_path)
    root = _yamls_root(p)
    d = root / "backups" if root is not None else p.parent
    d.mkdir(parents=True, exist_ok=True)
    base = f"{p.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{suffix}"
    out, k = d / f"{base}{p.suffix}", 1
    while out.exists():                      # same second: never overwrite an existing backup
        out, k = d / f"{base}_{k}{p.suffix}", k + 1
    return out