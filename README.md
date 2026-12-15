<p align="center">
  <img src="images/tandem-banner.svg" alt="TANDEM: fleet and depot electrification planned together over six five-year stages from 2025 to 2054" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0065BD" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12-0065BD" alt="Python 3.12">
  <img src="https://img.shields.io/badge/LP-oemof--solph%20%7C%20REVOL--E--TION-005293" alt="LP: oemof-solph and REVOL-E-TION">
  <a href="https://github.com/napaper/TANDEM/actions/workflows/tests.yml"><img src="https://github.com/napaper/TANDEM/actions/workflows/tests.yml/badge.svg" alt="Tests on Linux, Windows and macOS"></a>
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
run comes with an offline overview page of its result and a technical report of all stages.

## Contents

[Quick start](#quick-start),
[The six stages](#the-six-stages),
[Example depot and paper depots](#example-depot-and-paper-depots),
[Dashboard](#dashboard),
[Your own depot](#your-own-depot),
[Configuration](#configuration),
[Repository layout](#repository-layout),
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
git clone https://github.com/napaper/TANDEM.git tandem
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
path to the dashboards. It moves the results of an earlier quickstart to `runs/_archive/` first. The example is
invented and covers 28 days, so its numbers illustrate the method and are no results to cite.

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

## The six stages

Each stage below answers one question, reads a few files, writes a few files and has one command. The numbers
come from the example depot and only illustrate the method. The last line of each stage points to the part of the
article that describes it.

### 1 Prepare: which trips, and where did each truck stop?

**In** `raw/telematics.csv` (1 Hz samples), `raw/sites.csv` (depot, customer sites, rest areas with a radius),
`depot.yaml`. **Out** `outputs/<depot>/prepare/trips.csv`, `prepare_report.json`. **Code**
[`src/tandem/prepare/telematics.py`](src/tandem/prepare/telematics.py).

1. An interval between two samples is a standstill if the speed stays below 2 km/h at both ends. A logging gap
   longer than 30 s counts only if the position did not change.
2. A standstill of at least 15 minutes is a stop. Everything between two stops is a trip.
3. The distance of a trip comes from the odometer if it is complete and never decreases, else from the GPS steps.
4. The stop after each trip takes the class of the site it lies in: depot, motorway rest or service area, customer
   site, or elsewhere.

*Example:* 543,287 sampling intervals at a median of 1 s, 6 trucks, 80 trips, 10,204 km in one observed week.
*Article:* Section "Input data".

### 2 Analyze: how does the fleet operate?

**In** the trip table of stage 1. **Out** `outputs/<depot>/analyze/per_truck.csv`, `per_day.csv`, `summary.json`
and three figures. **Code** [`src/tandem/analyze/`](src/tandem/analyze/).

Descriptive statistics only, no model result: active days, daily distance (mean, median, 90th percentile,
maximum), annual distance, first departure and last arrival, dwell time at the depot and stops away from it. Stage 2
runs before stage 3, so its energy columns stay empty until `tandem electrify` has run.

*Example:* trucks 1 and 2 drive 178 km per day and stand 19 h at the depot, trucks 5 and 6 drive 520 to 540 km and
stop once a day for 45 minutes at a rest area. *Article:* duty cycle table and figure in the appendix.

### 3 Electrify: how much energy would each trip need as a battery electric truck?

**In** the raw samples and the trip table. **Out** `outputs/<depot>/electrify/trip_energy.csv`, `bev_log.csv`,
`electrify_report.json`. **Code** [`src/tandem/electrify/`](src/tandem/electrify/),
[`src/tandem/prepare/year_profile.py`](src/tandem/prepare/year_profile.py).

1. A longitudinal vehicle model computes the battery energy of every trip longer than 5 km from speed and altitude:
   rolling, air, grade and acceleration resistance, drivetrain efficiency and recuperation, for a 572 kWh tractor
   with trailer and 19.3 t payload. It reproduces the code of the eTransportation feasibility study, all values with
   their source in [`configs/preprocessing/longitudinal_model.yaml`](configs/preprocessing/longitudinal_model.yaml).
2. A trip with a logging gap longer than 30 s takes the fleet mean energy per kilometer.
3. The vehicle log for the plan stage holds, per truck and 15-minute step, whether the truck is at the depot, its
   consumption, and whether it stands at a public charger.
4. Whole observed calendar weeks are laid one after the other until the simulated period is full. Monday stays
   Monday, and public holidays take the profile of the Sunday of their week.

*Example:* 74 of 80 trips modeled (91 % of the distance), 6 fallbacks, 1.12 kWh/km on average, 1.01 kWh/km for the
regional trucks and 1.16 kWh/km on the motorway. *Article:* Section "Input data" and the eTransportation study.

### 4 Rank: which truck can switch, and which pays off first?

**In** the vehicle log and the config chain of a plan variant. **Out** `outputs/<depot>/rank/ranking.csv`,
`rank_summary.json`. **Code** [`src/tandem/rank/screen.py`](src/tandem/rank/screen.py).

A screening that only orders the trucks. Stage 5 decides. Each truck gets an electrification class from its failed
days, that is, days on which the battery would fall below 15 % of its capacity:

$$
\mathrm{class}_i=\begin{cases}
1 & F^{\mathrm{dep}}_i\le 0.05\,N^{\mathrm{day}}_i \text{ and } F^{\mathrm{pub}}_i=0 \quad\text{(depot charging suffices)}\\
2 & F^{\mathrm{dep}}_i>0.05\,N^{\mathrm{day}}_i \text{ and } F^{\mathrm{pub}}_i=0 \quad\text{(needs public charging at its stops)}\\
3 & F^{\mathrm{pub}}_i>0 \quad\text{(stays diesel)}
\end{cases}
$$

and an annual cost difference against a diesel truck in closed form (vehicle capital, energy at the depot grid
price, maintenance, toll, greenhouse gas quota), negative where the battery electric truck is cheaper. The column
`plan_order` shows the order of the rule-based policy of stage 5, which takes class 1 before class 2 and therefore
differs from the cost rank.

*Example:* the motorway trucks save about 40,000 EUR per year but need public charging (class 2), the regional
trucks cost about 9,700 EUR per year more than diesel because they drive 39,000 km against a break-even of
63,000 km. *Article:* Section "Feasibility screen".

### 5 Plan: which trucks switch when, and what does the depot need for it?

**In** the vehicle log, the scenario template `scenarios/base.csv`, the config stack of the variant. **Out**
`runs/<variant>/`. **Code** [`src/tandem/plan/`](src/tandem/plan/README.md).

The horizon 2025 to 2054 splits into six five-year stages. For every stage TANDEM

1. sets the fleet of the stage: every diesel truck leaves at its maximum age of 7.7 years, and a ramp reaches a
   fully battery electric scope by the last stage, class 1 before class 2, within a class the largest diesel saving
   first,
2. sizes the depot charging points with a heuristic (below),
3. writes one [REVOL-E-TION](https://gitlab.lrz.de/energysystemmodelling/revol-e-tion) scenario with the prices of
   the stage and the installed capacity of the previous stage,
4. solves one linear program of the depot energy system at hourly resolution, which sizes photovoltaics, stationary
   storage and the grid connection and schedules every charging event,
5. adds the terms that do not depend on the dispatch in closed form: diesel fuel, maintenance and capital, toll or
   the British levy, and the German greenhouse gas quota.

The objective is the total cost of ownership of the depot, discounted with a real rate $r$ of 6.37 % to 2025,

$$
\mathrm{TCO}=\sum_{w}(1+r)^{-(y_w-2025)}\left(C^{\mathrm{dep}}_w+C^{\mathrm{ICE}}_w+C^{\mathrm{toll}}_w-R^{\mathrm{quota}}_w\right),
$$

and the stages are linked: what one stage builds, the next one inherits, and capacity never shrinks,

$$
K^{\mathrm{existing}}_{c,w}=K^{\mathrm{existing}}_{c,w-1}+K^{\mathrm{new}}_{c,w-1},\qquad K^{\mathrm{new}}_{c,w}\ge 0 .
$$

Each stage pays the full installed capacity at its own prices and gets the linear residual value back at its end,
so a late investment carries no artificial penalty. After every stage TANDEM checks that no capacity decreased and
that the energy balance closes.

**Charging points.** Before each stage a heuristic replays the dwell windows of the battery electric trucks at the
depot. A truck occupies a point only while it charges, and a point serves at most two trucks per operating day. For
the classes 50, 150 and 350 kW it searches the park with the lowest annual cost, the annuity of the points plus the
energy they cannot deliver priced at the public charging price, and keeps the points of the previous stage. The
linear program then charges every truck within the envelope of this park
([`src/tandem/plan/charging_points.py`](src/tandem/plan/charging_points.py)).

**Switching years.** `tandem plan` runs this rule-based chain. The switching-year program chooses the switching
stage of every truck group jointly with the depot cost by dynamic programming over a grid of stage linear programs
and recomputes the chosen policy with the exact chain:

```bash
python -m tandem.plan.timing.hybrid_run --depot <depot> --space B --bands quantile2 --resolution stage \
  --grid-axes group --rate-mode stage_constant --workers 8
```

It runs for every depot with a base run in `BASE_RUN` of `scripts/run_variant.py` and solves many linear programs,
so it needs a commercial solver and hours of compute for a real fleet. Every run has an all-diesel counterpart
(`configs/scenarios/diesel_only.yaml`), and the difference of the two totals is the cost of electrification.

*Example:* 1, 4 and then all 6 trucks battery electric in 2025, 2030 and 2035, 108 kWp of photovoltaics at the roof
limit from the start, the existing 630 kW connection suffices, 6 charging points of 50 kW. The path costs 6.78
million EUR against 8.93 million EUR for the diesel fleet, 24 % less. *Article:* Sections "Problem framing" to
"Solution by dynamic programming".

<p align="center"><img src="images/tandem-architecture.svg" alt="TANDEM architecture of the plan stage" width="100%"></p>

### 6 Scale: what does this mean for the national fleets?

**In** the aggregated depot results in `results/scaling_inputs/`. **Out** national paths and a summary table.
**Code** [`src/tandem/scale/`](src/tandem/scale/README.md).

Every depot result becomes a value per electrifiable kilometer (energy, emissions, mileage-driven costs) and per
truck (vehicle capital, charging points, quota revenue). These values multiply the national tractor-trailer mileage
in depot-based operation and the matching number of trucks,

$$
X^{\mathrm{nat}}_w=x^{\mathrm{km}}_w\,\mathrm{km}^{\mathrm{elig}}+x^{\mathrm{truck}}_w\,N^{\mathrm{elig}},\qquad
\mathrm{km}^{\mathrm{elig}}=\mathrm{km}^{\mathrm{tractor}}\cdot s^{\mathrm{haulage}}\cdot s^{\mathrm{depot}} .
$$

Three sources of uncertainty stay apart and are never added: the price scenarios of the depot runs, the national
statistics and the fidelity of the depot data. The result is a sectoral investment and system cost path, no
macroeconomic assessment. *Article:* Section "National scaling".

## Example depot and paper depots

| | Example depot | Depots A and B (Germany) | Depot C (United Kingdom) |
|---|---|---|---|
| Trips | synthetic, 6 trucks, one week | recorded telematics of the whole fleet, 21 and 8 weeks | one year of recorded positions without a speed channel |
| Building load | standard load profile G1, 50 MWh per year, invented | measured load series of the site | no record, the depot demand is truck charging only |
| Simulated period | 28 days from 7 April 2025 | one year | one year |
| Solver | HiGHS | Gurobi 12 | Gurobi 12 |
| Citable | never | by run ID | by run ID |

The example uses a standard load profile because it has no site. For a real depot, put the measured load into
`timeseries/` as a file with a column `power_w` and point `dem,load_profile` of `scenarios/base.csv` to it
([`DATA.md`](DATA.md)).

## Dashboard

Every run of `tandem plan` writes two pages that open offline in any browser. `runs/<variant>/dashboard.html`
answers three questions at a glance: what the electrification path costs against the diesel fleet, which truck
switches when, and what the depot builds in each stage. It finds the diesel counterpart of the run next to it and
follows the light or dark mode of the system. `runs/<variant>/report.html` is the technical report with every stage
of the depot in detail, all plausibility checks, the methodology and the REVOL-E-TION output.

<p align="center"><img src="images/dashboard.png" alt="Run overview of the example depot" width="100%"></p>

## Your own depot

[`DATA.md`](DATA.md) lists every input file, its columns and units, the minimum data quality and what the code does
when a field is missing. In short:

1. Copy `examples/example_depot/` to a new folder `<depot>/` and replace its content:
   - `raw/telematics.csv` with the raw telematics of the fleet (`vehicle_id`, `timestamp`, `latitude`, `longitude`,
     ideally `speed_kmh` and `altitude_m` at 1 Hz), and `raw/sites.csv` with the depot and known stop sites,
   - `depot.yaml` with the time zone, the holidays and the observed window,
   - `scenarios/base.csv` with the site, the simulated period, the fleet size and the building load (a measured
     load file, see above),
   - `toll_shares.csv` with the tolled share per truck, and the PV weather series under `timeseries/`
     (PVGIS hourly data for the site).
2. Check the data: `tandem check-data --depot-dir <depot>` grades sampling rate, gaps, observation period and the
   share of trips the vehicle model accepts.
3. Run the stages: `tandem prepare --depot-dir <depot>`, `tandem analyze --depot-dir <depot>`,
   `tandem electrify --depot-dir <depot> --install` (writes the vehicle log into the depot folder), then
   `tandem rank --depot-dir <depot> --variant <name>` once the variant of step 4 exists.
4. Copy `configs/examples/example_depot.yaml` to `configs/depots/<name>.yaml` and set the fleet size, roof limit and
   toll file. Add a variant next to `example_base` in `scripts/run_variant.py`, with the same base stack as the
   example and the paper runs:

   ```python
   VARIANTS["<name>_base"] = {
       "configs": ["configs/base.yaml", "configs/depots/<name>.yaml",
                   "configs/sensitivity/co2_pathway_none.yaml",   # no carbon budget
                   "configs/sensitivity/diesel_opex_ets2.yaml",   # diesel cost in the objective, path with ETS2
                   "configs/solver/highs.yaml"],
       "scenario": "<depot>/scenarios/base.csv",
       "description": "My depot, base run",
   }
   ```

   Then `tandem plan --variant <name>_base --allow-untagged` solves it. Drop `configs/solver/highs.yaml` to use
   Gurobi, and tag the commit for a run you want to cite.

A depot that already has a trip table with energy per trip, or a finished vehicle log, starts at stage 2 or 5.

## Configuration

**Variants.** A variant is a named stack of configs, defined in `scripts/run_variant.py`. `tandem plan --list` shows
all of them.

**Stacked configs.** Values resolve from general to specific: `configs/base.yaml` (all cost paths and the German
frame), `configs/countries/uk.yaml` for a British depot, the depot (`configs/depots/`), then a scenario
(`configs/scenarios/`) or a sensitivity file (`configs/sensitivity/`), and the solver last. The base stack of every
depot also carries `co2_pathway_none.yaml` and `diesel_opex_ets2.yaml`. A sensitivity file changes one parameter and
goes on top of that base stack.

**Configs override the template.** Where a config sets a value, it replaces the row of `scenarios/base.csv` in the
scenario of each stage. The example template states a cost of capital of 3.5 %, for instance, and every stage runs
with the real 6.37 % of `configs/base.yaml`. The scenario a stage really ran with is in `runs/<variant>/stages/`.

**Parameters.** `docs/parameters_matrix.csv` holds every cost and physical value with its source. It is a working
table with German headers and notes. Appendix C and Table D.2 of the article document the same values and sources in
English. `python scripts/apply_parameters.py` shows any difference between the matrix and the configs.

**Solver.** The paper runs use Gurobi 12 (`gurobipy`, academic license). Append `configs/solver/highs.yaml` to a
config stack to solve with HiGHS instead, as the example does.

**Versioned runs.** A run that may enter a publication starts from a clean tree whose commit carries a version tag.
Its run ID is `<date>_<variant>_v<major>.<minor>`, and its manifest records the commit, the solver and every input
hash. `--allow-untagged` lifts the tag check for a local test, and the run ID then says so. The example variants
are illustrative and need no tag.

## Repository layout

```
src/tandem/            the TANDEM package, one subpackage per stage
  prepare/             1  raw telematics to trips, vehicle log, year profile
  analyze/             2  duty cycle statistics
  electrify/           3  longitudinal vehicle model, energy per trip
  rank/                4  feasibility and payback screening
  plan/                5  stage chain, charging points, cost terms, switching year (timing/)
  scale/               6  national scale-up
  reporting/           run overview and technical report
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

## Outputs

| Stage | Folder | Main files |
|---|---|---|
| 1 Prepare | `outputs/<depot>/prepare/` | `trips.csv`, `prepare_report.json` |
| 2 Analyze | `outputs/<depot>/analyze/` | `per_truck.csv`, `per_day.csv`, `summary.json`, figures |
| 3 Electrify | `outputs/<depot>/electrify/` | `trip_energy.csv`, `bev_log.csv`, `electrify_report.json` |
| 4 Rank | `outputs/<depot>/rank/` | `ranking.csv`, `rank_summary.json`, figure |
| 5 Plan | `runs/<variant>/` | `dashboard.html`, `report.html`, `manifest.yaml`, `RUN.md`, `multi_stage_results.json`, `stages/`, `investment_timeline.csv`, `figures/` |
| 6 Scale | `--out` folder | national paths and summary table |

[`DATA.md`](DATA.md) lists the columns of stages 1 and 3, the module docstrings of `tandem.analyze.fleet` and
`tandem.rank.screen` those of stages 2 and 4.

## Reproducing the paper

The depot telematics of the paper come from logistics operators under confidentiality and are not part of this
repository. Texts name the depots only as Depot A, B and C. The configuration chains of the paper runs are under
`configs/`. The paper runs used the model versions v4.0 to v5.2 of the internal development history, and the public
history starts with v6.0.0, which reorganizes the code into the stage packages without changing the model
(see [CHANGELOG.md](CHANGELOG.md) for the map of old to new module paths and for later fixes). The values behind
every figure of the article are in `results/`, see [`results/README.md`](results/README.md). The national scale-up
runs from the aggregated inputs in `results/scaling_inputs/`:

```bash
tandem scale --inputs results/scaling_inputs --out scaling_out
```

The aggregated inputs of the British depot follow once their release is cleared. Until then `tandem scale`
reports the German scale-up only, which reproduces the German values of the article.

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
