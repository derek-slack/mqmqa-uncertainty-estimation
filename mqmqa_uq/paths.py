"""Where results go.

Every tool writes under one working folder (perturb_results/, validation_results/, bo_runs/, figures, ...). It is the
current directory; set_workdir() creates a folder and makes it the current directory (so relative output names land
there too), and the MQMQA_WORKDIR environment variable does the same when the package is imported. Inputs (database YAML/.dat,
digitized data, configs) are always passed explicitly; nothing is read from inside the package.
"""
import os
from pathlib import Path

_WORKDIR = None


def set_workdir(path):
    """Send all results to `path`: creates it and makes it the current directory. Returns it."""
    global _WORKDIR
    _WORKDIR = Path(path).expanduser().resolve()
    _WORKDIR.mkdir(parents=True, exist_ok=True)
    os.chdir(_WORKDIR)
    return _WORKDIR


def workdir():
    """The working folder (the current directory, or the one set with set_workdir)."""
    return _WORKDIR if _WORKDIR is not None else Path.cwd()


if os.environ.get("MQMQA_WORKDIR"):
    set_workdir(os.environ["MQMQA_WORKDIR"])


def package_parent():
    """The folder containing the mqmqa_uq package (for subprocesses that import it)."""
    return Path(__file__).resolve().parents[1]
