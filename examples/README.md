# Example depot: run TANDEM in one command

This folder holds a small **synthetic** depot that runs through the full TANDEM chain (six five-year investment
stages from 2025 to 2054, REVOL-E-TION per stage) without the confidential telematics of the paper depots
and without a commercial solver license. It is an illustration of the method. **Its numbers are not
results** and are not citable: the trips, the site and the building load are invented, and the simulated
period is four weeks in spring instead of the full year of the paper runs.

## Quickstart

```sh
python -m pip install -e ".[dev]"   # once, Python >= 3.12
sh run_quickstart.sh                # Linux, macOS, Git Bash
run_quickstart.bat                  # Windows cmd
```

Both scripts run two variants of `scripts/run_variant.py` and then `examples/quickstart_summary.py`:

| Variant | What it is |
|---|---|
| `example_base` | The electrification path: the model decides per stage which trucks become battery-electric (BET) and how large PV, stationary storage, grid connection and charging park are. |
| `example_diesel_only` | Counterfactual: the same depot with the diesel fleet kept. |

Runtime on a laptop: about five minutes in total, roughly 100 s for `example_base` and 50 s for
`example_diesel_only` (HiGHS via highspy, Windows 11 laptop, measured 2026-11-17). The summary prints the run folders, the dashboards and the discounted total cost of ownership
(TCO) of both variants. Choose the interpreter with `PYTHON=/path/to/python sh run_quickstart.sh` or
`set PYTHON=C:\path\python.exe` before the `.bat`.

### What comes out

Everything lands in `runs/` (ignored by git). Per variant, `runs/<variant>/` contains

| File | Content |
|---|---|
| `dashboard.html` | Interactive overview of the six stages, open in a browser |
| `manifest.yaml` | Run ID, commit, solver, runtime and the KPIs (`kpis:`), e.g. `npv_total_discounted_tco_eur` (negative = cost) |
| `multi_stage_results.json`, `stages/stage_<year>.json` | Per-stage sizes, fleet, costs and emissions |
| `investment_timeline.csv` | Investments per stage and component |
| `figures/` | Static plots (PDF, SVG) |
| `results_timeseries/` | Depot power flows and charging flows per stage |
| `RUN.md` | Run record: configs as driven, input hashes, flagged assumptions |

The run ID has the form `<date>_<variant>_illustrative_<commit>`. It deliberately fails the manifest schema
(`docs/manifest.schema.json`), so an example run can never be taken for a paper run. For the same reason
the paper's evaluation scripts (`analysis/tco_comparison.py` and others) refuse example runs, they accept
only runs from a tagged model version.

A previous quickstart output is moved to `runs/_archive/quickstart_<timestamp>/` before a new run.

### Solver

The example chain ends with `configs/solver/highs.yaml`, which sets `revoletion.solver: highs`. HiGHS is
open source (MIT) and installed with the `highspy` dependency. Any other chain can use it the same way by
appending that file. Without the key, REVOL-E-TION uses its default, Gurobi (licence needed), which is
what the paper runs use. `cbc` is accepted as well if the CBC binary is on the path.

## The example depot

Six tractor-trailers in three duty classes, two trucks each, working Monday to Friday, parked at the depot
overnight and at the weekend:

| Trucks (`vehicle_id`) | Duty | Distance per working day | Daytime stop |
|---|---|---|---|
| 1, 2 | regional, two tours out and back | about 180 km | 30 min at the customer, one hour at the depot around noon (depot charging) |
| 3, 4 | medium, out and back | about 320 km | 45 min at a customer site (no charging) |
| 5, 6 | long, motorway | about 520 km | 45 min at a motorway rest area (public DC charging) |

The example starts from synthetic **raw telematics** (`raw/telematics.csv.xz`, 1 Hz samples of
speed, position and altitude over one observed week, Monday 3 to Friday 7 March 2025) and the depot's sites
(`raw/sites.csv`). Stage 1 (`tandem prepare`) cuts the samples into trips, stage 3 (`tandem electrify`)
computes the energy of every trip with the longitudinal vehicle model of the eTransportation feasibility study and builds the vehicle log:
the observed week is cycled onto the 28 simulated days with the year profile, and Good Friday, Easter Monday and 1 May get the
Sunday profile (holidays of Thuringia, `depot.yaml`). Routes are synthetic polylines around the site, each
day a truck draws one of three sites of its duty class, departure times vary by up to 30 minutes, all from a
fixed random seed. A few logging dropouts make the model skip some trips, which take the fleet mean kWh/km
(the fallback of the vehicle model). The data requirements and the formats are in `DATA.md` at the repository root.

```sh
tandem check-data --depot example
tandem prepare --depot example          # outputs/example/prepare/
tandem electrify --depot example        # outputs/example/electrify/, --install copies the log here
```

| Item | Value | Origin |
|---|---|---|
| Site | 51.163 N, 10.448 E | Geographic centre of Germany, a generic German site, no depot there |
| Period | 28 days from Monday 7 April 2025, hourly | Short on purpose (runtime). Costs and energy are extrapolated to each five-year stage from this period, so the spring weeks stand for the whole year |
| PV weather | `timeseries/pvgis_example_2023.csv` | PVGIS 5.3 hourly series (SARAH3, 2023) for the site above, European Commission JRC, free reuse with attribution ("PVGIS (c) European Union, 2001-2026") |
| Building load | BDEW standard load profile G1, 50 MWh/a | Invented consumption, the profile ships with REVOL-E-TION |
| Grid connection | 630 kW existing | Standard distribution transformer size, as in the German template |
| PV roof limit | 108 kWp | Invented 2,000 m2 roof x 0.054 kWp/m2 (usable share used for the paper depots) |
| Tolled share | 0.35 / 0.60 / 0.85 per duty class | Invented |
| Diesel tailpipe CO2 | 0.756 kg/km | 0.283 l/km (ICCT, generic tractor-trailer) x 2.67 kg CO2e/l (GLEC v2.0) |
| All cost and technology parameters | as in the paper's German base run | `configs/base.yaml` and the template rows, sources in `docs/parameters_matrix.csv` |

Good Friday, Easter Monday and 1 May fall into the 28 simulated days and take the Sunday profile, so 17 of the 20
weekdays are driving days. Stage 2 extrapolates the observed week to a working year, stage 4 the simulated period
to a calendar year, and their annual distances therefore differ by about 15 % (truck 1: 46,400 against 39,200 km).
The short window makes the holidays weigh more than in a full simulated year.

## Files

```
examples/
  make_example_depot.py      generator of the synthetic files (deterministic, seed 159)
  quickstart_summary.py      prints folders, dashboards and TCO after the quickstart
  example_depot/
    scenarios/base.csv       scenario template (parameters), hand-maintained
    depot.yaml               settings of stages 1 and 3, hand-maintained
    raw/telematics.csv.xz    synthetic raw telematics, 1 Hz     (generated)
    raw/sites.csv            depot, customer sites, rest areas  (generated)
    trips.csv                trip table with energy per trip    (generated, stages 1 and 3)
    toll_shares.csv          tolled share per truck             (generated)
    timeseries/
      bev_log.csv            vehicle log read by the model      (generated)
      bev_log_vehicle_map.csv  bev<i> -> vehicle_id             (generated)
      pvgis_example_2023.csv PV weather, stored PVGIS response  (fetched once)
configs/examples/example_depot.yaml   depot layer of the config chain
configs/solver/highs.yaml             solver layer
```

Regenerate the synthetic files after a change to the generator or to the period or fleet size in the
template, and check that the tracked files match the generator:

```sh
python examples/make_example_depot.py
python examples/make_example_depot.py --check
python scripts/fetch_pvgis.py --depot example     # only if the site or the year changes
python scripts/check_runnable.py --variant example_base
```

## Input data formats

These are the formats every depot uses, the example files are complete instances of them.

### Trip table (`trips.csv`)

One row per trip, the input of the log builder (`src/tandem/prepare/bev_log_builder.py`, `build_bev_log`).

| Column | Unit | Meaning |
|---|---|---|
| `vehicle_id` | id | Local truck id. Sorted ids become the model ids `bev0`, `bev1`, ... |
| `start_time`, `stop_time` | ISO 8601 with UTC offset | Start and end of driving |
| `distance_km` | km | Distance of the trip |
| `energy_consumption_kwh_cleaned` | kWh | Traction energy of the trip as a BET. If empty, `distance_km` x the mean of an optional column `avg_energy_consumption_kwh/km_cleaned` |
| `home_base` | bool | The trip ends at the depot: the truck is at the depot until its next trip |
| `rest_area`, `service_area_fuel` | bool | The trip ends at a motorway site (location class `motorway`) |
| `industrial_area` | bool | The trip ends at an industrial or customer site (class `site`) |

A stop away from the depot gets public charging only if the charging infrastructure of the builder
offers a channel at its location class and the stop lasts at least `min_stop_h` (0.25 h).

### Vehicle log (`timeseries/bev_log.csv`)

The time series REVOL-E-TION reads (`vehicles,filename` in the template, without `.csv`) and TANDEM
uses for its fleet decisions. Two header rows: the first names the vehicle (`bev0` ... `bev<n-1>`), the
second the attribute. The first column (`time`, `time`) is the step start, local time with UTC offset,
on a regular grid (15 minutes in the example and in the paper depots). The log must cover the simulated
period exactly. Per vehicle nine columns:

| Attribute | Unit | Meaning |
|---|---|---|
| `atbase` | bool | The whole step is spent parked at the depot (depot charging possible) |
| `dsoc` | 1 | Required state of charge on departure, 0 throughout (not used) |
| `consumption` | W | Mean traction power over the step, energy of the step divided by the step length |
| `atac`, `atdc` | bool | The whole step is spent at an external AC or DC charging opportunity |
| `dist` | km | Distance driven in the step (`demand.bev_log_dist_unit: km` in the depot config) |
| `atbase_share`, `atac_share`, `atdc_share` | 1, in [0, 1] | Share of the step at the depot, at external AC, at external DC. Sum per step at most 1 |

`timeseries/bev_log_vehicle_map.csv` (`model_id`, `vehicle_id`, `freight_forwarder`) maps the model ids
back to the trip table, the toll share is joined through it (`toll.forwarder` in the depot config must
equal `freight_forwarder`).

### Toll shares (`toll_shares.csv`)

| Column | Unit | Meaning |
|---|---|---|
| `vehicle_id` | id | As in the trip table |
| `tolled_share` | 1, in [0, 1] | Share of the truck's distance on tolled roads |

Toll rates per drivetrain and stage are in `configs/base.yaml` (`toll:`).

### Scenario template (`scenarios/base.csv`)

Columns `block,key,<scenario name>`, one parameter per row, read by REVOL-E-TION. TANDEM writes one copy
per stage and replaces the cost and technology rows by the stage values of the YAML configs, so cost
assumptions are changed in `configs/`, not here. REVOL-E-TION units are W, Wh, EUR, EUR/W, EUR/Wh and
EUR/Wh per year for maintenance. The depot rows a user changes for another depot:

| Block, key | Unit | Meaning |
|---|---|---|
| `scenario,starttime` | dd.mm.yyyy | First simulated day, a Monday |
| `scenario,sim_duration` | days | Length of the simulated period, the log must cover it |
| `scenario,latitude`, `scenario,longitude` | degrees | Site (PV weather, time zone, holidays) |
| `scenario,country` | ISO code | `DE` earns the German GHG quota (`ghg_quota.country_scope`) |
| `dem,load_profile` | file name or SLP id | Building load: a file in `timeseries/` (column `power_w`, W) or a BDEW profile id (`g0` to `g6`, `h0`, `l0` to `l2`) |
| `dem,consumption_yrl` | Wh per year | Annual building consumption, scales a BDEW profile (ignored for a file) |
| `pv,filename` | path | PVGIS hourly CSV relative to the depot folder (`pv,data_source` `pvgis file`) |
| `grid,size_g2s_preexisting` | W | Existing grid connection (import), the model may extend it |
| `vehicles,filename` | path | Vehicle log relative to the depot folder, without `.csv` |
| `bev,num` | count | Number of trucks, equal to `demand.base_num_vehicles` of the depot config |
| `bev,size_storage_preexisting` | Wh | Battery capacity per BET |
| `bev,pwr_chg_max` | W | Depot charging power per truck (50 kW level) |
| `bev,pwr_ext_dc_max` | W | Public DC charging power |
| `bev,soc_min`, `bev,soc_max` | 1 | Usable state-of-charge window |

The cost rows (`capex_spec`, `opex_spec_*`, `capex_fix_*`, `mntex_*`) of `pv`, `ess`, `grid`, `public`,
`pv_feedin` and `bev` are overwritten per stage from `configs/base.yaml` (technology cost paths,
electricity price path, feed-in tariff, charge point and vehicle prices, maintenance). Their 2025 values
in the template must stay equal to the 2025 values of those paths (`tests/test_parameter_alignment.py`).

### Depot config (`configs/examples/example_depot.yaml`)

| Key | Unit | Meaning |
|---|---|---|
| `demand.base_num_vehicles` | count | Fleet size, equal to `bev,num` |
| `demand.bev_log_dist_unit` | `km` or `m` | Unit of the `dist` column |
| `pv_roof.size_block_max_kwp` | kWp | Upper limit of the PV plant |
| `diesel_tailpipe_co2.kg_per_km` | kg CO2e/km | Tailpipe emission of a diesel truck |
| `toll.forwarder`, `toll.tolled_share_file` | text, path | Vehicle map key and toll share file (path from the repo root) |

Further depot layers of the paper runs (diesel price path per depot, existing PV, start ages of the
diesel fleet) are optional and fall back to `configs/base.yaml`.
