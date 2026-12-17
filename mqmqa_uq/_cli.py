"""Turn a command-line tool into a Python function with the same options.

Each tool keeps its argparse parser (build_parser) and the code that uses the parsed options (_run(args)).
api(build_parser, _run) returns run(**options): keyword names are the option names with dashes as underscores,
defaults are the command line's, and required options must be given.
"""
import argparse
import inspect
import sys


def namespace(parser, **options):
    """argparse.Namespace with the parser's defaults, overridden by options. Unknown or missing required names raise."""
    actions = {a.dest: a for a in parser._actions if a.dest not in ("help", argparse.SUPPRESS)}
    unknown = sorted(set(options) - set(actions))
    if unknown:
        raise TypeError(f"unknown option(s) {unknown}; valid: {sorted(actions)}")
    ns = argparse.Namespace(**{d: a.default for d, a in actions.items()})
    for k, v in options.items():
        setattr(ns, k, v)
    missing = [d for d, a in actions.items() if a.required and getattr(ns, d) is None]
    if missing:
        raise TypeError(f"missing required option(s): {missing}")
    return ns


def api(build_parser, body, name="run"):
    """run(**options) -> whatever body(args) returns."""
    def run(**options):
        return body(namespace(build_parser(), **options))
    run.__name__ = name
    opts = [a for a in build_parser()._actions if a.dest not in ("help", argparse.SUPPRESS)]
    doc = inspect.getdoc(body) or (sys.modules[body.__module__].__doc__ or "").strip()
    run.__doc__ = (doc) + "\n\nOptions (keyword arguments):\n" + "\n".join(
        f"  {a.dest}{' (required)' if a.required else f' = {a.default!r}'}: {a.help or ''}" for a in opts)
    return run
