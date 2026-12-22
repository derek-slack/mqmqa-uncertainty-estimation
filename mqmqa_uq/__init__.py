"""mqmqa_uq: MQMQA molten-salt thermodynamic databases with uncertainty.

Every command-line tool is also a Python function with the same options (dashes become underscores):

    import mqmqa_uq as mq
    mq.set_workdir("~/my_runs")                       # results go here (default: current folder)
    mq.build_dat("my_db.yaml", check=True)            # YAML database -> ChemSage .dat
    mq.validate(db="my_db.dat", yaml="my_db.yaml")    # invariants vs literature targets
    mq.fit_liquid(yaml="my_db.yaml", system="LiF-NaF", pd_csv="pd_LiF-NaF.csv")
    mq.bo.ensemble("bo_config.yaml")                  # bath-window ensemble; mq.bo.propose(...), mq.bo.reweight(...)

help(mq.fit_liquid) lists every option; dir(mq) lists the tools. Every module under mqmqa_uq is also a command:
python -m mqmqa_uq.<subpackage>.<module> --help. Inputs are always yours: nothing is read from inside the package.
"""
from importlib import import_module

from mqmqa_uq.paths import set_workdir, workdir

# name -> (module, attribute); imported on first use so `import mqmqa_uq` stays fast
_API = {
    "build_dat": ("mqmqa_uq.core.build_chemsage_dat", "build_dat"),
    "validate": ("mqmqa_uq.core.validation_dat", "run"),
    "fit_liquid": ("mqmqa_uq.core.fit_liquid", "run"),
    "fit_multi": ("mqmqa_uq.core.fit_multi", "run"),
    "perturb_invariants": ("mqmqa_uq.core.perturb_invariants", "run"),
    "refit_uq": ("mqmqa_uq.core.refit_uq", "run"),
    "realdata": ("mqmqa_uq.core.realdata", "run"),
    "holm_join": ("mqmqa_uq.core.holm_driver", "run"),
    "salt_window_bo": ("mqmqa_uq.core.salt_window_bo", "run"),
    "make_draws": ("mqmqa_uq.core.make_draws_only", "run"),
    "bo": ("mqmqa_uq.core.bo_pool", None),
    # database editing
    "add_entries": ("mqmqa_uq.database.add_entries", "run"),
    "adopt_fit": ("mqmqa_uq.database.adopt_fit", "run"),
    # fitting
    "fit_cef_liquidus": ("mqmqa_uq.fitting.fit_cef_liquidus", "run"),
    "emulate_fit": ("mqmqa_uq.fitting.emulate_fit", "run"),
    "binary_is": ("mqmqa_uq.fitting.binary_is", "run"),
    "calibrate_structural": ("mqmqa_uq.fitting.calibrate_structural", "run"),
    "density_fit": ("mqmqa_uq.fitting.density_fit", "run"),
    "conductivity_fit": ("mqmqa_uq.properties.conductivity_fit", "run"),
    # predictions, sections and uncertainty
    "predict_liquidus": ("mqmqa_uq.validation.predict_liquidus", "run"),
    "isopleth": ("mqmqa_uq.plotting.isopleth_alf3", "run"),
    "section": ("mqmqa_uq.plotting.section_map", "run"),
    "ternary_liquidus": ("mqmqa_uq.plotting.ternary_liquidus", "run"),
    "plot_uncertainty": ("mqmqa_uq.uq.plot_uncertainty", "run"),
    "isopleth_uq": ("mqmqa_uq.uq.isopleth_uq", "run"),
    "isopleth_uq_update": ("mqmqa_uq.plotting.isopleth_uq_update", "run"),
    "dta_uq": ("mqmqa_uq.uq.dta_uq", "run"),
    # bath selection
    "volatility": ("mqmqa_uq.optimization.volatility_index", "run"),
    "named_windows": ("mqmqa_uq.plotting.named_windows", "run"),
    "compare_windows": ("mqmqa_uq.optimization.compare_windows", "run"),
    "remelt": ("mqmqa_uq.optimization.remelt", "run"),
    "remelt_vapor": ("mqmqa_uq.optimization.remelt_vapor", "run"),
    # checks
    "health_check": ("mqmqa_uq.validation.health_check", "run"),
    "scorecard": ("mqmqa_uq.validation.scorecard", "run"),
    # hand-off to the electrolysis package
    "activity_table": ("mqmqa_uq.export.jax_activity_table", "run"),
}

__all__ = ["set_workdir", "workdir", *_API]


def __getattr__(name):
    if name in _API:
        mod, attr = _API[name]
        obj = import_module(mod)
        obj = getattr(obj, attr) if attr else obj
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'mqmqa_uq' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_API))
