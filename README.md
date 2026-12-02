<p align="center">
  <img src="images/tandem-banner.svg" alt="TANDEM: fleet and depot electrification planned together over six five-year stages from 2025 to 2054" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0065BD" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12-0065BD" alt="Python 3.12">
  <img src="https://img.shields.io/badge/LP-oemof--solph%20%7C%20REVOL--E--TION-005293" alt="LP: oemof-solph and REVOL-E-TION">
  <img src="https://img.shields.io/badge/tests-pytest-64A0C8" alt="Tests: pytest">
  <img src="https://img.shields.io/badge/status-research%20code-E37222" alt="Status: research code">
</p>

**TANDEM** (Trucks AND Energy systems, Multi-stage) plans the electrification of a truck fleet and its depot
energy system together. For each of six five-year stages from 2025 to 2054 it decides which diesel truck a battery
electric truck replaces and sizes the charging points, grid connection, photovoltaics and stationary storage that
this fleet needs at the depot, at minimum total cost of ownership. The result is an investment and system cost
pathway per depot that scales to national fleets.

TANDEM starts from raw telematics of a real fleet and ends at a national pathway. Every step of the method is one
command and one Python package:

<p align="center"><img src="images/tandem-workflow.svg" alt="TANDEM in six stages: prepare, analyze, electrify, rank, plan and scale, each with its command and its package" width="100%"></p>

| Stage | Question it answers | Command | Package |
|---|---|---|---|
| **1 Prepare** | Which trips did each truck drive, and where did it stop? | `tandem prepare` | [`src/tandem/prepare/`](src/tandem/prepare/) |
| **2 Analyze** | How does the fleet operate: daily distance, departure and arrival, dwell time at the depot? | `tandem analyze` | [`src/tandem/analyze/`](src/tandem/analyze/) |
| **3 Electrify** | How much energy would each trip need as a battery electric truck? | `tandem electrify` | [`src/tandem/electrify/`](src/tandem/electrify/) |
| **4 Rank** | Which truck can switch, and which pays off first? | `tandem rank` | [`src/tandem/rank/`](src/tandem/rank/) |
| **5 Plan** | Which trucks switch in which year, and what does the depot need for it? | `tandem plan` | [`src/tandem/plan/`](src/tandem/plan/README.md) |
| **6 Scale** | What does this mean for the national fleets of Germany and the United Kingdom? | `tandem scale` | [`src/tandem/scale/`](src/tandem/scale/README.md) |

Stages 1 to 4 write to `outputs/<depot>/<stage>/`, stage 5 writes one folder per run to `runs/<variant>/`, and every
run comes with an offline dashboard that shows all stages of its depot.

## Contents

[Quick start](#quick-start),
[Your own depot](#your-own-depot),
[The method](#the-method),
[Dashboard](#dashboard),
[Repository layout](#repository-layout),
[Configuration](#configuration),
[Outputs](#outputs),
[Reproducing the paper](#reproducing-the-paper),
[Tests](#tests),
[Created by](#created-by),
[Acknowledgements and funding](#acknowledgements-and-funding),
[Licensing](#licensing),
[Related publications](#related-publications),
[Citation](#citation)

## Quick start

TANDEM needs Python 3.12. The example runs with the open-source solver HiGHS and needs no confidential data and
no commercial solver license.

```bash
git clone <repository-url> tandem
cd tandem
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
sh run_quickstart.sh                   # Windows: run_quickstart.bat
```

The quickstart runs all stages on a synthetic example depot of six tractor-trailers
([`examples/README.md`](examples/README.md)): it builds the trips from one week of synthetic 1 Hz telematics,
computes the energy of every trip, analyzes and ranks the fleet, and then solves the electrification path and its
all-diesel counterfactual over six stages. It takes about five minutes on a laptop and prints both totals and the
path to the dashboards. It moves the results of an earlier quickstart to `runs/_archive/` first. The example is invented and covers 28 days, so its numbers illustrate the method and are no
results to cite.

The same chain step by step:

```bash
tandem prepare   --depot example       # raw telematics to trips       -> outputs/example/prepare/
tandem analyze   --depot example       # fleet statistics and figures  -> outputs/example/analyze/
tandem electrify --depot example       # energy per trip, vehicle log  -> outputs/example/electrify/
tandem rank      --depot example       # feasibility and payback order -> outputs/example/rank/
tandem plan      --variant example_base         # electrification path -> runs/example_base/
tandem plan      --variant example_diesel_only  # diesel counterfactual -> runs/example_diesel_only/
tandem --help                          # all commands, tandem <stage> --help for the options
```

The example variants are marked illustrative: they run from any commit, and their run ID and manifest say that
they are not citable (see [Configuration](#configuration)). `tandem plan` never overwrites a finished run: move
`runs/<variant>/` away before you run the same variant again.

## Your own depot

[`DATA.md`](DATA.md) lists every input file, its columns and units, the minimum data quality and what the code does
when a field is missing. In short:

1. Copy `examples/example_depot/` to a new folder `<depot>/` and replace its content:
   - `raw/telematics.csv` with the raw telematics of the fleet (`vehicle_id`, `timestamp`, `latitude`, `longitude`,
     ideally `speed_kmh` and `altitude_m` at 1 Hz), and `raw/sites.csv` with the depot and known stop sites,
   - `depot.yaml` with the time zone, the holidays and the observed window,
   - `scenarios/base.csv` with the site, the simulated period, the fleet size and the building load,
   - `toll_shares.csv` with the tolled share per truck, and the PV weather series under `timeseries/`
     (PVGIS hourly data for the site).
2. Check the data: `tandem check-data --depot-dir <depot>` grades sampling rate, gaps, observation period and the
   share of trips the vehicle model accepts.
3. Run the stages: `tandem prepare --depot-dir <depot>`, `tandem analyze --depot-dir <depot>`,
   `tandem electrify --depot-dir <depot> --install` (writes the vehicle log into the depot folder), then
   `tandem rank --depot-dir <depot> --variant <name>` once the variant of step 4 exists.
4. Copy `configs/examples/example_depot.yaml` to `configs/depots/<name>.yaml` and set the fleet size, roof limit and
   toll file. Add a variant next to `example_base` in `scripts/run_variant.py`:

   ```python
   VARIANTS["<name>_base"] = {
       "configs": ["configs/base.yaml", "configs/depots/<name>.yaml", "configs/solver/highs.yaml"],
       "scenario": "<depot>/scenarios/base.csv",
       "description": "My depot, base run",
   }
   ```

   Then `tandem plan --variant <name>_base --allow-untagged` solves it. Drop `configs/solver/highs.yaml` to use
   Gurobi, and tag the commit for a run you want to cite.

A depot that already has a trip table with energy per trip, or a finished vehicle log, starts at stage 2 or 5.

## The method

**Stages 1 to 3** turn telematics into the demand of a battery electric fleet. Stage 1 cuts the samples of every
truck into trips at stops of at least 15 minutes and classifies each stop by the site it lies in: the depot, a motorway
rest or service area, a customer site, or elsewhere. Stage 3 computes the traction energy of every trip from speed and
altitude with a longitudinal vehicle model (rolling, air and grade resistance, drivetrain efficiency, recuperation)
and extends the observed weeks to the simulated period with whole calendar weeks and the local holidays.

**Stages 2 and 4** describe and screen the fleet. Stage 2 reports the duty cycles. Stage 4 checks per truck on how
many days a battery electric truck completes its tours with depot charging alone or with public charging at its
recorded stops, and estimates the annual cost difference against a diesel truck in closed form. Stage 4 only orders
the trucks. Stage 5 decides.

**Stage 5** is the core of TANDEM. Six linked linear programs of the depot energy system, one per five-year stage and
solved with [REVOL-E-TION](https://gitlab.lrz.de/energysystemmodelling/revol-e-tion) on oemof-solph over the
simulated period at hourly resolution, size PV, storage and the grid connection around a charging park that a
heuristic sets from the dwell windows. Each stage hands its installed capacity to the next one, installed capacity only
grows, and each stage pays only the share of an investment it uses up.

Stage 5 decides the switching years in two steps. `tandem plan` runs the stage chain: every diesel truck leaves the
fleet at its maximum age, and a rule-based ramp replaces the fleet to fully battery electric by the last stage, class 1
trucks before class 2 and within a class the largest diesel saving first. The switching-year program then chooses the
switching year of every truck group jointly with the depot cost on a grid of stage LPs and recomputes the chosen policy
with the exact stage chain:

```bash
python -m tandem.plan.timing.hybrid_run --depot <depot> --space B --bands quantile2 --resolution stage \
  --grid-axes group --rate-mode stage_constant --workers 8
```

It runs for every depot with a base run in `BASE_RUN` of `scripts/run_variant.py` and solves many LPs, so it needs a
commercial solver and hours of compute for a real fleet. The article reports both.

Vehicle capital, diesel and electricity, toll, the UK heavy goods vehicle levy, greenhouse gas quota revenue, public
charging, maintenance, discounting and residual values enter in real EUR of 2025. Every depot also runs against an
all-diesel fleet, with price scenarios, tipping points and an optional carbon budget.
[`src/tandem/plan/README.md`](src/tandem/plan/README.md) describes the modules.

**Stage 6** scales the depot results per kilometer and per truck to the tractor-trailer fleets of Germany and the
United Kingdom and keeps price, data fidelity and statistics bands apart
([`src/tandem/scale/README.md`](src/tandem/scale/README.md)).

<p align="center"><img src="images/tandem-architecture.svg" alt="TANDEM architecture of the plan stage" width="100%"></p>

## Dashboard

Every run of `tandem plan` writes `runs/<variant>/dashboard.html`, a single file that opens offline in any browser. It
shows the depot along the six stages: the trips and data quality of stage 1, the duty cycles of stage 2, the energy per
trip of stage 3, the ranking of stage 4 and the stage results of the plan, with the fleet transition, the investments
per stage and the cost split.

<p align="center"><img src="images/dashboard.png" alt="Run dashboard of the example depot" width="100%"></p>

## Repository layout

```
src/tandem/            the TANDEM package, one subpackage per stage
  prepare/             1  raw telematics to trips, vehicle log, year profile
  analyze/             2  duty cycle statistics
  electrify/           3  longitudinal vehicle model, energy per trip
  rank/                4  feasibility and payback screening
  plan/                5  stage chain, cost terms, switching year (timing/)
  scale/               6  national scale-up
  reporting/           run dashboard
  check_data.py        data quality check
  cli.py               the tandem command
src/revoletion/        REVOL-E-TION 1.7.1, the depot energy system LP of one stage (vendored, see its NOTICE)
configs/               stacked YAML configuration: base, countries, depots, scenarios, sensitivities
examples/              synthetic example depot and its generator
results/               source data of every figure of the article, inputs of the national scale-up
analysis/              comparison of two runs (tco_comparison.py, results_by_class.py) and helpers of the scale-up
scripts/               run launcher and parameter tools
tests/                 pytest suite
DATA.md                data requirements
```

Comments and config file names refer to design decisions as `D<number>`. These point to the internal decision log
of the project, which is not public, and the comment next to each reference states the decision
([CONTRIBUTING.md](CONTRIBUTING.md)).

## Configuration

**Variants.** A variant is a named stack of configs, defined in `scripts/run_variant.py`. `tandem plan --list` shows
all of them.

**Stacked configs.** Values resolve from general to specific: `configs/base.yaml`, the country
(`configs/countries/`), the depot (`configs/depots/`), then a scenario (`configs/scenarios/`) or a sensitivity file
(`configs/sensitivity/`). A sensitivity file changes one parameter, so every variant differs from its base by exactly
one file.

**Parameters.** `docs/parameters_matrix.csv` holds every cost and physical value with its source. It is a working
table with German headers and notes. Appendix C and Table D.2 of the article document the same values and sources in
English. `python scripts/apply_parameters.py` shows any difference between the matrix and the configs.

**Solver.** The paper runs use Gurobi 12 (`gurobipy`, academic license). Append `configs/solver/highs.yaml` to a
config stack to solve with HiGHS instead, as the example does.

**Versioned runs.** A run that may enter a publication starts from a clean tree whose commit carries a version tag.
Its run ID is `<date>_<variant>_v<major>.<minor>`, and its manifest records the commit, the solver and every input
hash. `--allow-untagged` lifts the tag check for a local test, and the run ID then says so. The example variants
are illustrative and need no tag.

## Outputs

| Stage | Folder | Main files |
|---|---|---|
| 1 Prepare | `outputs/<depot>/prepare/` | `trips.csv`, `prepare_report.json` |
| 2 Analyze | `outputs/<depot>/analyze/` | `per_truck.csv`, `per_day.csv`, `summary.json`, figures |
| 3 Electrify | `outputs/<depot>/electrify/` | `trip_energy.csv`, `bev_log.csv`, `electrify_report.json` |
| 4 Rank | `outputs/<depot>/rank/` | `ranking.csv`, `rank_summary.json`, figure |
| 5 Plan | `runs/<variant>/` | `dashboard.html`, `manifest.yaml`, `multi_stage_results.json`, `stages/`, `investment_timeline.csv`, `figures/`, `RUN.md` |
| 6 Scale | `--out` folder | national paths and summary table |

[`DATA.md`](DATA.md) lists the columns of stages 1 and 3, the module docstrings of `tandem.analyze.fleet` and
`tandem.rank.screen` those of stages 2 and 4.

## Reproducing the paper

The depot telematics of the paper come from logistics operators under confidentiality and are not part of this
repository. Texts name the depots only as Depot A, B and C. The configuration chains of the paper runs are under
`configs/`. The paper runs used the model versions v4.0 to v5.2 of the internal development history, and the public
history starts with v6.0.0, which reorganizes the code into the stage packages without changing the model
(see [CHANGELOG.md](CHANGELOG.md) for the map of old to new module paths). The values behind every figure of the
article are in `results/`, see [`results/README.md`](results/README.md). The national scale-up runs from the
aggregated inputs in `results/scaling_inputs/`:

```bash
tandem scale --inputs results/scaling_inputs --out scaling_out
```

## Tests

```bash
pytest -q                  # full suite
pytest -q -m "not slow"    # without the tests that solve an LP
```

## Created by

Anna Paper, Chair of Automotive Technology (Prof. Markus Lienkamp), Technical University of Munich, in
cooperation with Prof. Stephan Goetz, Department of Engineering, University of Cambridge.

The depot energy system model REVOL-E-TION is by Philipp Rosner and Brian Dietermann (TUM). TANDEM ships it in
`src/revoletion/` and lists every change in its `NOTICE`.

## Acknowledgements and funding

The multi-stage framework builds on the depot energy system model REVOL-E-TION.

This work was supported by the German Federal Ministry for Economic Affairs and Energy (BMWE) within the project
SPIRIT-E (grant number 01MV23015A). The TUM press release on the project results describes how electric trucks can
serve as energy storage for freight carriers:
[E-Lkw als Stromspeicher: Wie es sich für Speditionen rechnen kann](https://www.tum.de/aktuelles/alle-meldungen/pressemitteilungen/details/e-lkw-als-stromspeicher-wie-es-sich-fuer-speditionen-rechnen-kann)
(in German).

## Licensing

TANDEM is licensed under the [Apache License 2.0](LICENSE). The vendored REVOL-E-TION keeps its own Apache 2.0
license and notice in `src/revoletion/`. See [NOTICE](NOTICE). The PV weather series of the example comes from
PVGIS (c) European Union, 2001-2026.

## Related publications

- A. Paper et al., *Coupling fleet electrification and depot energy systems: Multi-period optimization for battery
  electric trucks in Germany and the United Kingdom*, journal article, under review. This repository is its code.
- A. Paper et al., *Assessing battery electric truck feasibility in heavy-duty logistics fleets: Insights from
  GPS-based energy simulations and charging load profiles*, eTransportation 29, 100616, 2026,
  [doi:10.1016/j.etran.2026.100616](https://doi.org/10.1016/j.etran.2026.100616). The source of the longitudinal
  vehicle model of stage 3.

## Citation

Please cite the journal article once it is published, and the software version you used. Citation metadata is in
[`CITATION.cff`](CITATION.cff). The [changelog](CHANGELOG.md) lists what each version changed.
