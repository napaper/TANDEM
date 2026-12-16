# Changelog

Every result set of TANDEM is tied to a git tag `v<major>.<minor>`. A major version changes cost terms, model
logic or the code structure, a minor version adds variants, fixes or merges. Versions up to v5.2 belong to the
internal development history, the public history starts with v6.0.0. Decision numbers (Dxx) refer to the
internal decision log ([CONTRIBUTING.md](CONTRIBUTING.md)).

## Unreleased
Tests and continuous integration only, models, inputs and results are unchanged.
- The tests that solve a REVOL-E-TION scenario use Gurobi only where a valid licence lets it solve, otherwise the
  open-source HiGHS. The licence that pip ships with gurobipy 12 expired on 2026-11-23, so `import gurobipy` alone
  no longer means Gurobi can solve. Tests that read Gurobi's own status are skipped without a licence.
- Continuous integration runs on Linux and Windows for every push, on macOS when started by hand.
- `tandem.plan.__version__` is the version of the distribution, no longer a separate 5.2.0.

## v6.1.1 (2026-12-14)
Code quality release. Models, inputs and results are unchanged, the example depot costs the same as in v6.1.0.
- PEP 8 throughout the published code: `ruff format` at line length 120, no finding of pycodestyle or pyflakes,
  `tests/test_pep8.py` keeps it that way. The vendored REVOL-E-TION keeps its upstream style.
- Every public module, class, method and function carries a docstring.
- Unused variables and a block of the run report that built SVG figures it never showed are removed.
- Run report: the metadata row "Solver" names the solver of the run (HiGHS in the example) instead of always
  Gurobi.
- Continuous integration runs the tests and the quickstart on Linux, Windows and macOS for every push.
- README: the clone command names the repository.

## v6.1.0 (2026-12-04)
- Run overview: `dashboard.html` now answers three questions at a glance (cost against the diesel fleet, who switches
  when, what the depot builds), inline SVG without Plotly, light and dark mode. The former page stays as the
  technical report `report.html` next to it.
- Charging points: the lower bound of the shared park no longer counts the own points of trucks that need one twice.
  Before, a park with such points grew by their number in every later stage at a constant fleet (example depot
  1, 4, 6, 8, 10, 12 points, now 1, 4, 6, 6, 6, 6). Runs up to v5.2 carry the old behavior, the effect on the total
  cost of ownership of the article runs is at most 0.4 % and changes no sign (D198).
- README: one block per stage (question, inputs, steps, outputs, example, article section), a table of the example
  depot against the paper depots, the same base stack for your own depot as for the example, a note that configs
  override the scenario template.
- The example depot now costs 6.78 instead of 6.88 million EUR (charging point fix above), the diesel fleet is
  unchanged at 8.93 million EUR.
- pandas is pinned below 4, and the deprecated `weekday` and `infer_freq` calls are replaced, so the suite runs
  without pandas warnings outside the vendored REVOL-E-TION.
- `RUN.md` lists the values that are not fully sourced in English, by config key.
- Comments, docstrings and configs are in English throughout. References to internal working files point to
  `docs/parameters_matrix.csv` or the module docstrings instead.

## v6.0.0 (2026-12-02)
First public release. The code follows the six stages of the method. Models and results are unchanged.
- One package `src/tandem/` with one subpackage per stage: `prepare`, `analyze`, `electrify`, `rank`, `plan`,
  `scale`, plus `reporting`. One command `tandem <stage>` per stage, outputs under `outputs/<depot>/<stage>/`.
- New stage commands: `tandem prepare` (raw telematics to trips, stop classes from site geofences),
  `tandem electrify` (longitudinal vehicle model per trip, vehicle log and year profile), `tandem analyze` (duty
  cycle statistics), `tandem rank` (feasibility and payback screening per truck), `tandem check-data` (data
  quality), `DATA.md` (data requirements).
- The example depot starts from synthetic 1 Hz raw telematics, and the quickstart runs all stages.
- Release tags may carry a patch number (`v6.0.0`), the run ID keeps `v<major>.<minor>`.
- The run dashboard shows all stages of the depot.
- Old and new module paths (the paper runs used the old ones, tags v4.0 to v5.2):

  | Up to v5.2 | From v6.0 |
  |---|---|
  | `src/multi_stage/` | `src/tandem/plan/` |
  | `src/preprocessing/bev_log_builder.py`, `year_profile.py`, `holidays_*.py`, `transforms/` | `src/tandem/prepare/` |
  | `src/preprocessing/energy/longitudinal.py` | `src/tandem/electrify/longitudinal.py` |
  | `src/reporting/` | `src/tandem/reporting/` |
  | `tandem.scale.national` | `src/tandem/scale/national.py` (`tandem scale`) |
  | `python -m multi_stage.main` | `python -m tandem.plan.main` |

- Regression check: the example run gives a bit-identical total cost on the old example data, the national
  scale-up gives byte-identical outputs, and the duty cycle table of the article is byte-identical.

## v5.2.0 (2026-11-23)
Model version of the last runs of the article (under review).
- Public charging restricted to motorway service and rest areas at Depot C: stops away from the depot are
  classified against OpenStreetMap `highway=services` and `highway=rest_area` within 150 m, with the variant
  `uk_depot_c_public_dc_motorway_only`. The base log of Depot C is unchanged.
- Provenance of the solver in the run manifest falls back to the selected stage chains (D177).
- Source data of every data figure under `results/`, and the national scale-up runs from
  `results/scaling_inputs/` without the run outputs (D182, D183).
- The stage linear programs, the timing program and all base runs are unchanged against v5.1.

## v5.1 (2026-11-18)
Revision of the article.
- Decoupled benchmark that prices the energy of each truck at its own split between depot and public charging
  (`--depot-cost decoupled_mix`, split from the reference chain or the feasibility screen).
- Vintage accounting inside the timing program (`--capital-booking vintage`).
- Local search around the selected policy of the approximate program, moving one truck group or 1, 2, or 5 of
  its trucks by one stage.
- Sensitivities of the timing program through `--extra-config`, demand charge on the 15 min peak as a
  configuration option, and diesel counterparts of the 15 min check runs.
- The stage linear programs are unchanged, results of v4.0 and v4.9 stay valid.

## v5.0 (2026-11-18)
Tag withdrawn before any run finished, replaced by v5.1.

## v4.9 (2026-11-17)
Pre-submission audit.
- Depot C buys grid electricity in the DESNZ size band that matches its annual consumption (band Small,
  0.340 EUR/kWh in 2025 instead of 0.302 EUR/kWh), set per depot rather than per country (D152).
- The decoupled timing program prices diesel trucks along the same price path as the stage chain (D154).
- Vintage accounting charges the discounted stage share of an asset, consistent with the stage LP (D154).

## v4.8 (2026-11-16)
- Replacement timing (ADP) for Depot C, with the UK heavy goods vehicle levy in the closed-form vehicle cost.

## v4.6 to v4.7 (2026-11-13 to 2026-11-16)
- Variants that apply the British regulatory and price frame to a German depot (D115 b).
- Merge of the timing program, the UK frame and the carbon budget into one code base.

## v4.3 to v4.5 (2026-11-12)
- Hybrid timing program on the cost basis of v4.2 (fleet per year, depot cost per stage, interpolated).
- Retry and clean abort of stage LPs that crash in the solver, resume from the LP cache.

## v4.0 to v4.2 (2026-11-11 to 2026-11-12)
- Greenhouse gas quota revenue per battery electric truck as a reported cost item (D122, D124).
- Optional carbon budget on Scope 1 and 2 including public charging (ninth change to REVOL-E-TION, D126).
- Capacity charge of the distribution network operator of Depot C (D119).

## v3.x (2026-10-27 to 2026-11-10)
- Cost basis 2026: vehicle prices, diesel path, charging point path, storage C-rate, start ages of the fleet.
- Depot C (United Kingdom) runnable, with UK prices, levy and grid factors.
- Timing program with grid axes per group of trucks (D107).
- Run manifests with the vendored REVOL-E-TION version and tree hash.
- Pre-existing photovoltaics without investment cost, charging park heuristic per stage (D71, D84).

## v2.x (2026-10-20 to 2026-10-21)
- All-diesel counterfactual per depot as the reference for every comparison (D54).
- Grid connection charged once per stage (D61).

## v1.0 (2026-10-19)
- First tagged parameter package: grid CO2 path, battery price path, grid connection with full construction scope.
