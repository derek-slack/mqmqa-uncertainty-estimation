# mqmqa_uq

Tools for MQMQA (modified quasichemical model in the quadruplet approximation) molten-salt databases:

- **Build** a ChemSage `.dat` database from a human-readable YAML parameter registry.
- **Fit** liquid and solid parameters to phase-diagram, liquidus and thermochemical data, with MCMC uncertainty.
- **Propagate** parameter uncertainty to liquidus temperatures, isopleths and phase diagrams.
- **Choose baths**: the AlF3-depletion window, volatility and Bayesian optimization of compositions.

The system it was built for is Li-Na-K-Mg-Al // F-Cl (cryolite-type electrolysis baths), but nothing is tied to a
particular database: you bring your own database YAML and data. The only data in the repository are the literature
invariant temperatures that `validate` checks against, and the Al-Cu-Y example.

Companion package: [molten-salt-electrolysis](https://github.com/derek-slack/molten-salt-electrolysis) (`mselec`)
analyses electrolysis runs and uses this package's activity tables.

---

## Install

```bash
pip install "mqmqa_uq @ git+https://github.com/derek-slack/mqmqa-uncertainty-estimation.git"
# optional extras, e.g. pip install "mqmqa_uq[espei,bo] @ git+..."
#   espei        ESPEI / MCMC refits and the examples      bo   BoTorch batch proposals
#   app          the browser app (streamlit)                electrolysis   bo_pool's dphi objective (mselec)
#   test         pytest
```

Python ≥ 3.10. pycalphad is installed from the `saltdb-1` tag of
[pycalphad-normalization-fix](https://github.com/derek-slack/pycalphad-normalization-fix), a fork with the MQMQA
normalization fix this package needs. A stock pycalphad gives wrong results for Al dimer species.

For development: `git clone ...` then `pip install -e ".[espei,bo,app,test]"`.

## Quick start

### From Python or a notebook

```python
import mqmqa_uq as mq

mq.set_workdir("~/runs/my_project")                    # every result goes here (it becomes the current folder)
mq.build_dat("my_db.yaml", check=True)                 # YAML -> my_db.dat, and load-test it in pycalphad
mq.validate(db="my_db.dat", yaml="my_db.yaml")         # invariants vs literature targets -> validation_results/
mq.fit_liquid(yaml="my_db.yaml", system="LiF-NaF", pd_csv="pd_LiF-NaF.csv", th_csv="th_LiF-NaF.csv")
mq.predict_liquidus(table="my_baths.csv", units="wt", yaml="my_db.yaml")
mq.bo.ensemble("bo_config.yaml"); mq.bo.propose("bo_config.yaml")
```

Every tool is a function whose keyword arguments are its command-line options with dashes turned into underscores.
`help(mq.fit_liquid)` lists them, `dir(mq)` lists the tools, and a missing or misspelled option raises a clear error.
Any module not exposed at the top level is reachable as `mqmqa_uq.<subpackage>.<module>.run(...)`.

### From the command line

```bash
python -m mqmqa_uq.core.fit_liquid --help
python -m mqmqa_uq.validation.predict_liquidus my_baths.csv --units wt --yaml my_db.yaml
```

### Browser app

```bash
MQMQA_DB=my_db.yaml streamlit run "$(python -c 'import mqmqa_uq.optimization.bath_app as m; print(m.__file__)')"
```

Type a bath composition to see its liquidus along the AlF3 isopleth, the AlF3-depletion window and the relative
volatility. The database can also be typed or uploaded in the sidebar.

---

## How the pieces fit together

```
                    database YAML  (every parameter with its literature reference)
                         │  core/build_chemsage_dat
                         ▼
                    ChemSage .dat  ──► core/validation_dat  (invariants vs literature)
                         │
   data (pd_/th_/multi_ CSVs) ──► core/fit_liquid, core/fit_multi, fitting/*   (MCMC fits → trace.npy)
                         │            │
                         │            └─► database/adopt_fit, add_entries   (write results back into the YAML)
                         ▼
        uncertainty:  uq/*  (bands on diagrams, isopleths, measured baths)
                         │
        bath choice:  core/bo_pool (ensemble of parameter draws → window W → proposals),
                      optimization/*, plotting/named_windows, isopleth_alf3, ternary_liquidus
                         │
        salt reuse:   optimization/remelt (deposits → remelt bath) → optimization/remelt_vapor (vapor over it)
                         │
        hand-off:     export/jax_activity_table → activity table .npz → mselec (electrolysis)
```

The usual loop: build and validate the database, fit the binaries (`fit_liquid`), then ternary and reciprocal terms
(`fit_multi`, or `emulate_fit` when the model is slow), adopt the results into the YAML, re-validate, check nothing got
worse (`validation/scorecard`, `health_check`), and finally run `bo_pool` to rank baths with their uncertainty.

### Key ideas

- **The YAML is the database.** `.dat` files are always built from it, never edited by hand. Tools that change the
  YAML (`database/*`) keep comments (ruamel.yaml) and write a timestamped backup first. `core/yaml_paths` decides
  where derived files go: a YAML under a `YAMLs/` folder builds its `.dat` in the parent folder, any other YAML builds
  it alongside.
- **Uncertainty is carried as parameter draws.** Fits save MCMC traces (`trace.npy`). Downstream tools (`bo_pool`,
  `uq/*`, `isopleth_uq`) draw parameter sets from those traces and recompute, so every band is a set of real model
  calculations.
- **True liquidus vs driving forces.** Many tools find the liquidus as the temperature where no solid has a positive
  driving force over the liquid (liquid-only calculations). This is more robust than pycalphad's multiphase solver in
  these systems, and is what `salt_window_bo.Melt` implements.
- **The AlF3-depletion window W** is the amount of AlF3 that can be removed per mole of bath, keeping the other
  salts' ratios fixed, before a solid appears at the operating temperature. It is the main objective for bath choice.

### Files you provide

| File | What | Columns / keys |
|---|---|---|
| database YAML | the parameter registry `build_chemsage_dat` reads | see the docstring of `core/build_chemsage_dat.py` |
| `pd_<system>.csv` | phase-diagram points of a binary | `system, source, figure, point_type, T_C, x, x_salt, x_unit, solids, T_unc_K, notes` |
| `th_<system>.csv` | thermochemical data (activity, ΔH/ΔG of mixing) | `system, source, figure, quantity, salt, T_C, x, x_salt, x_unit, value, unit, unc, ref, notes` |
| `multi_*.csv` | multicomponent liquidus points | one column per salt (mole fractions) + `T_C`, optional `T_unc_K`, `solids`, `source` |
| `bo_config.yaml` | settings for `bo_pool`, `dta_uq`, `isopleth_uq`, ... | `yaml, tag, T_op_C, n_draws, n_pool, binary_traces, adopted_runs, extra_terms, ...` (see `core/bo_pool.py`) |
| baths CSV | measured baths for `dta_uq`, `meeting_figs`, `calibrate_gp_discrepancy` | described in each module |

Lines starting with `#` are comments in every CSV. `core/realdata.py` turns plain digitized (x, T) files into
`pd_`/`th_` files.

### Where results go

Results are written under the work folder: the current directory, or the folder given to `mq.set_workdir()` or the
`MQMQA_WORKDIR` environment variable. Typical subfolders are `perturb_results/<system>/` (fits, bands),
`validation_results/`, `bo_runs/<tag>/` (ensembles, proposals), `uq_runs/`, `logs/` and `figures/`. These folders are
ignored by git.

---

## Package layout

Every module is a self-contained tool unless marked *library*. Each one documents its method, inputs and outputs in
its docstring, so start there.

### `core/`: the main pipeline

| Module | Purpose |
|---|---|
| `build_chemsage_dat` | Builds the ChemSage `.dat` (MQMQA liquid, RKMP solid solutions, stoichiometric solids) from the YAML; `build_dat()` from Python |
| `validation_dat` | Checks a `.dat` against literature invariant temperatures (`TARGETS`, built in); also holds shared helpers (`salt_stoich`, `join_conditions`) |
| `fit_liquid` | MCMC fit of one binary's liquid parameters to thermochemical data and trusted liquidus branches |
| `fit_multi` | MCMC fit of liquid parameters to multicomponent liquidus data, with binary uncertainty propagated |
| `refit_uq` | Parameter uncertainty from an ESPEI MCMC refit to synthetic or real phase-diagram data |
| `perturb_invariants` | Forward propagation: perturb a binary's coefficients and watch its invariants move |
| `realdata` | Imports digitized phase-diagram and thermochemical data; checks the model against thermochemical data |
| `salt_window_bo` | The `Melt` model used everywhere (liquid + solids, liquidus by driving force) and a Bayesian optimization of the liquid window |
| `bo_pool` | Pool-based Bayesian optimization of the AlF3-depletion window over an ensemble of parameter draws (`ensemble`, `propose`, `reweight`) |
| `make_draws_only` | Writes an ensemble's parameter draws without computing windows (input for isopleth tools) |
| `cef_solids` | *library*: sublattice (CEF) solid solutions, e.g. cryolite-elpasolite |
| `solid_lp_scorer` | *library*: phase-boundary temperatures from a discrete Gibbs minimization |
| `holm_driver` | Scores Na3AlF6-Li3AlF6 join data (Holm & Holm 1970) with `solid_lp_scorer` |
| `yaml_paths` | *library*: where `.dat` files and backups of a YAML go |
| `draw_dist` | *library*: distribution specs (`uniform:0,1`, `normal:640,3`, `beta:2,2`, ...) for uncertain inputs |

### `fitting/`: specialised fits

| Module | Purpose |
|---|---|
| `emulate_fit` | `fit_multi`'s posterior via an emulator, for few parameters and a slow model (e.g. NaCl melts) |
| `binary_is` | Importance reweighting of a binary fit's draws against true-liquidus data |
| `fit_cef_liquidus` | Fits sublattice (CEF) solid-solution parameters to liquidus data |
| `fit_li_solids` | Fits the Na3AlF6-Li3AlF6 solid solutions to Holm & Holm (1970) |
| `fit_lial` | One-parameter Bayesian fit of the Li-Al//F,Cl reciprocal term to one measured bath |
| `lsq_naalcl` | MAP fit of Na-Al-F-Cl liquid terms with a no-miscibility-gap constraint |
| `calibrate_structural` | Data-based model-form uncertainty for the windows, per primary phase |
| `calibrate_gp_discrepancy` | Model discrepancy as a Gaussian process in composition |
| `gp_isopleth` | Isopleth band using the GP discrepancy (fast, no new thermodynamic calculations) |
| `density_fit`, `density_fit_apisarov` | Fit excess-volume terms to NIST and Apisarov density data |
| `fit_janaf_condensed` | Converts NIST-JANAF condensed-phase tables to the database's compound format |
| `pyc_liquidus_worker` | Liquidus of every row of multicomponent CSVs, for one database (a worker for batch jobs) |

### `database/`: editing the database YAML

| Module | Purpose |
|---|---|
| `add_entries` | Merges an additions file (compounds, coordination entries, excess terms) into the YAML |
| `adopt_fit` | Writes fit results (posterior medians) into the YAML |
| `adopt_emulator_terms` | Same, for an emulator fit |
| `switch_compound` | Turns compounds off or on, with a note |
| `add_cryolithionite`, `add_li_cryolite` | Add the garnet cryolithionite and Li-cryolite solid solutions |
| `make_k2lialf6`, `make_nk_compounds` | Provisional Gibbs energies for compounds missing from FactPS |
| `make_al3species_yaml` | Derives the three-species Al liquid variant (Ref 10) |
| `prep_dimer_refits` | Prepares the YAML for refits after the pycalphad Al-dimer fix |
| `make_naalcl4_gas` | Writes a JANAF-format NaAlCl4(g) table |
| `update_linacl` | Sets the LiCl-NaCl interaction of the LINACL_SS solid solution |

### `uq/`: uncertainty bands

| Module | Purpose |
|---|---|
| `plot_uncertainty` | One phase diagram with liquidus bands for several perturbation ranges |
| `run_all` | `plot_uncertainty` for every binary in a figure manifest |
| `uq_liquidus_df` | Liquidus band from a fit's posterior (driving-force liquidus) |
| `posterior_band` | Propagates an emulator posterior through the true liquidus |
| `laplace_is` | Real-model posterior for an emulator fit's parameters |
| `isopleth_uq` | AlF3 isopleth with bands from a `bo_pool` ensemble |
| `dta_uq` | Liquidus bands for measured baths, against one or two DTA analyses |

### `validation/`: model vs data

| Module | Purpose |
|---|---|
| `predict_liquidus` | Model liquidus for a table of bath compositions (vs measured values) |
| `scorecard` | Compares databases region by region, so a change is only "better" if no region gets worse |
| `calibrate_regional` | Regional model-discrepancy description from a scorecard |
| `health_check` | Automatic checks for known model artefacts on a composition grid |
| `compare_liquidus` | Liquidus of one or more `.dat` files against digitized points |
| `recip_test` | Checks reciprocal (Na,Al//F,Cl) data without fitting |
| `join_section` | Full phase diagram along the Na3AlF6-Li3AlF6 join with data |
| `fs_invariant_check` | Model vs FactSage's NaF-LiF-AlF3 projection invariants |
| `stage1_oxide_anion_test` | Checks the machinery with O2- as a third liquid anion |
| `validate_density`, `robelin_naf_alf3_check`, `describe_dof_run` | Density-model checks |

### `plotting/`

| Module | Purpose |
|---|---|
| `isopleth_alf3` | Liquidus along an AlF3 isopleth (the path a bath follows as AlF3 is consumed) |
| `isopleth_uq_update` | AlF3 isopleth before and after a Bayesian update, with the measured point |
| `section_map` | Full phase diagram along any straight composition section |
| `ternary_liquidus` | Liquidus projection of a ternary: isotherms, primary fields, marked baths |
| `named_windows` | Window W for named baths over every draw of an ensemble |
| `best_from_ensemble` | Best pool composition of finished ensembles, with its uncertainty |
| `fullcl_window` | AlCl3-depletion window of chloride baths |
| `plot_alf3_cross_section` | Fast AlF3 cross-section with posterior bands and primary phases |
| `plot_binary_diagrams` | Fitted binary diagrams with bands and data (systems from a spec file) |
| `nacl_kcl_diagram` | NaCl-KCl diagram with measured arrests |
| `plot_window_comparison`, `plot_before_after`, `plot_dta_comparison`, `plot_yan_elpasolite` | Comparison plots of earlier tool outputs |
| `meeting_figs`, `story_figs` | Slide-ready figure sets (Na-Al//F,Cl results; two electrolysis runs side by side) |

### `optimization/`

| Module | Purpose |
|---|---|
| `bath_app` | Browser app: liquidus, window and volatility of a typed bath |
| `volatility_index` | Relative volatility of baths from liquid activities; also JANAF table helpers |
| `compare_windows` | Window of your current bath vs `bo_pool` proposals, same draws |
| `explore_propose` | Exploration-heavier batch proposal from an ensemble |
| `remelt` | Salt deposited on the electrodes (AlF3 line to a solid edge, nucleation, lever rule, trapped liquid) and remelted for reuse, one sample per draw; optionally that remelt bath at furnace temperatures |
| `remelt_vapor` | Partial pressure of every gas species over a remelt, per sample and furnace T: from `remelt`'s furnace or sample files, reported compositions, or per-sample compositions; optional chart |

### `diagnostics/`: focused checks of the model

| Module | Purpose |
|---|---|
| `solid_paths` | *library + tool*: which solids form along a path (cathode, Scheil) |
| `cl_evolution_window` | How far electrolysis can go before a solid forms, for two anode reactions |
| `nominal_windows` | Window W for named baths at nominal parameters |
| `transport_window`, `tabulate_bath`, `score_baths` | Transport-limited current along depletion paths |
| `diagnose_bath` | Why the ensemble calls a bath solid when the plain model calls it liquid |
| `check_rterm`, `check_zpf`, `check_liquid_hmix`, `check_endmembers`, `check_kalf4` | Small checks of single terms, likelihoods and end members |
| `compare_dft` | Compound formation enthalpies vs Materials Project DFT |
| `grid_naalcl2`, `scan_nacl_terms`, `scal_cl_terms`, `screen_cl` | Scans of Na-Al-F-Cl and chloride liquid terms |
| `patch_emulator_liquidus_offsets` | Patch utility for `emulate_fit` |

### `properties/`: post-processing models

| Module | Purpose |
|---|---|
| `density`, `density_excess`, `density_eq` | Melt density: ideal, excess volume (Robelin & Chartrand 2007), and the hook into `Melt` |
| `conductivity`, `conductivity_fit` | Electrical conductivity of the liquid and its fit/validation |

### `data_prep/`: getting data into the right format

| Module | Purpose |
|---|---|
| `isopleth_to_multi`, `join_to_multi` | Digitized isopleth or join points → multicomponent rows |
| `convert_thermo_solidref` | Mixing enthalpies referred to a solid → liquid reference |
| `dewing_li3alf6_convert` | Dewing (1976) Li3AlF6 liquidus → phase-diagram rows |
| `factps_to_janaf` | FactPS gas tables → JANAF layout |
| `make_kalf4_gas` | Calibrates a KAlF4(g) table to a literature vapor-pressure line |
| `build_kfal_dataset`, `reconciled_to_pd` | Reconciled KF-AlF3 liquidus dataset and its conversion for `fit_liquid` |
| `merge_oxide_fragment` | Merges an oxide fragment into a copy of the YAML |
| `composition_basis` | *library*: composition basis conversions |
| `dta_overlay`, `overlay_dta_by_composition` | Overlay DTA/DSC curves from different labs and instruments |

### `export/`

| Module | Purpose |
|---|---|
| `jax_activity_table` | AlF3 activity, Γ = d ln a / d ln x and window edges along a composition line, per temperature and draw → `.npz` for `mselec` |

### Infrastructure

| File | Purpose |
|---|---|
| `__init__.py` | The top-level API (`mq.fit_liquid`, ...); tools are imported on first use |
| `paths.py` | The work folder (`set_workdir`, `workdir`) |
| `_cli.py` | Turns each tool's argparse options into `run(**options)` |
| `examples/alcuy/` | ESPEI and BO on the Al-Cu-Y system (`espei_alcuy`, `bo_window`, `diagnose_posterior`), self-contained |

---

## Conventions for adding a tool

Each tool module has the same shape, so it works both as a command and as a function:

```python
def build_parser():          # argparse options; inputs are required options, never hard-coded paths
    ...
def _run(args):              # the work; write results under workdir()
    ...
run = api(build_parser, _run)                # from mqmqa_uq._cli import api
def main(argv=None):
    return _run(build_parser().parse_args(argv))
if __name__ == "__main__":
    main()
```

- Importing a module must not do any work or read files.
- Never commit data, databases or results; the `.gitignore` keeps the usual output folders out.
- To expose a tool at the top level, add it to `_API` in `mqmqa_uq/__init__.py`.
- To check everything still loads, import every module and run `python -m <module> --help` for each, and run `pytest`.

## Known issues

- Automated tests (`pytest`) cover only the remelt helpers so far (`tests/test_remelt_helpers.py`, no database
  needed). Other regression checks compared outputs against the original project code.
- `jax_activity_table` needs an external `jax_liquidus.py` (`--jax-dir`), which is not part of this package.
- The pycalphad fork tag pinned in `pyproject.toml` (`saltdb-1`) is older than the one `jax_activity_table` records
  (`saltdb-3`). Push the newer tag to the fork and update the pin.
- Some docstrings refer to literature as "Ref N"; the numbering follows the original project's reference list.

## License

Copyright (c) 2026 Derek Slack. All rights reserved.

No license is granted at this time: the code may be read, but not used, copied, modified or distributed without
written permission from the author.
