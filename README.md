# mqmqa_uq

Tools for MQMQA (modified quasichemical, quadruplet) molten-salt databases: fitting liquid and solid parameters to
phase-diagram and thermochemical data, propagating parameter uncertainty to liquidus predictions, and choosing baths
(AlF3-depletion window, volatility, Bayesian optimization).

No database or data is included: you supply your own database YAML (converted to a ChemSage `.dat` by the package)
and your own data files. Literature targets used by `validate` are built in.

## Install

```bash
pip install "mqmqa_uq @ git+https://github.com/derek-slack/mqmqa-uncertainty-estimation.git"
# extras: [espei] ESPEI/MCMC fits and examples, [bo] BoTorch proposals, [app] the browser app,
#         [electrolysis] the bo_pool dphi objective (mselec)
```

It installs pycalphad from the `saltdb-1` tag of
[pycalphad-normalization-fix](https://github.com/derek-slack/pycalphad-normalization-fix).

## Use from Python or a notebook

```python
import mqmqa_uq as mq

mq.set_workdir("~/runs/my_project")                    # all results go here
mq.build_dat("my_db.yaml", check=True)                 # YAML -> ChemSage .dat
mq.validate(db="my_db.dat", yaml="my_db.yaml")         # invariants vs literature targets
mq.fit_liquid(yaml="my_db.yaml", system="LiF-NaF", pd_csv="pd_LiF-NaF.csv")
mq.predict_liquidus(table="my_baths.csv", units="wt", yaml="my_db.yaml")
mq.bo.ensemble("bo_config.yaml")                       # then mq.bo.propose(...), mq.bo.reweight(...)
```

Every tool takes the same options as its command line, with dashes as underscores; `help(mq.fit_liquid)` lists them
and a missing or misspelled option raises a clear error. `dir(mq)` lists the tools.

## Use from the command line

Every module is a command:

```bash
python -m mqmqa_uq.core.fit_liquid --help
python -m mqmqa_uq.validation.predict_liquidus my_baths.csv --units wt --yaml my_db.yaml
```

## Browser app

```bash
pip install "mqmqa_uq[app]"
MQMQA_DB=my_db.yaml streamlit run "$(python -c 'import mqmqa_uq.optimization.bath_app as m; print(m.__file__)')"
```

Type a bath composition to get its liquidus along the AlF3 isopleth, the AlF3-depletion window and relative
volatility. The database can also be chosen or uploaded in the sidebar.

## Layout

| Folder | What |
|---|---|
| `core/` | database building, validation, liquid fits, UQ refits, Bayesian optimization of baths |
| `fitting/` | specialised fits: CEF solid solutions, emulators, importance reweighting, density, structural UQ |
| `database/` | editing a database YAML: add compounds, adopt fit results |
| `uq/` | uncertainty bands on phase diagrams, isopleths and measured baths |
| `validation/` | predictions vs data, scorecards, health checks |
| `plotting/` | isopleths, sections, ternary liquidus projections |
| `optimization/` | volatility, window comparisons, the browser app |
| `properties/` | density and conductivity models |
| `diagnostics/` | focused checks of the liquid model |
| `data_prep/` | converting digitized and instrument data into the formats the fits read |
| `export/` | `jax_activity_table`: activity table for the electrolysis package (`mselec`) |
| `examples/alcuy/` | ESPEI and BO on the Al-Cu-Y system, with its own synthetic data |
