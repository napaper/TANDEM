# Data requirements

This file lists the data TANDEM needs for each stage of the method, the format of every input file, the minimum
quality, and what the code does when a field is missing. The synthetic example depot under
`examples/example_depot/` is a complete instance of every file described here (`examples/README.md`).
`tandem check-data` grades a dataset against these requirements before a run.

## 1. Overview

| Stage | Command | Reads | Writes |
|---|---|---|---|
| 1 Prepare | `tandem prepare --depot <name>` | `raw/telematics.csv[.gz or .xz]`, `raw/sites.csv`, `depot.yaml` | `outputs/<name>/prepare/trips.csv`, `prepare_report.json` |
| 2 Analyze | `tandem analyze --depot <name>` | vehicle log, toll shares | `outputs/<name>/analyze/` |
| 3 Electrify | `tandem electrify --depot <name> [--install]` | trip table of stage 1, raw telematics, `depot.yaml`, `scenarios/base.csv` | `outputs/<name>/electrify/` (energy per trip, vehicle log) |
| 4 Rank | `tandem rank --depot <name>` | vehicle log, configs | `outputs/<name>/rank/` |
| 5 Plan | `tandem plan --variant <variant>` | scenario template, vehicle log, building load, PV weather, configs | `runs/<variant>/` |
| 6 Scale | `tandem scale` | plan results | national scale-up |

Stages 1 and 3 need raw telematics. A depot that already has a trip table with energy per trip, or a finished vehicle
log, can skip them and start at stage 2 or 5. Section 8 lists the inputs of the plan stage that do not come from
telematics.

A depot is one folder:

```
<depot>/
  raw/telematics.csv.gz     stage 1 input, raw samples per truck (.csv, .csv.gz or .csv.xz)
  raw/sites.csv             depot geofence and known stop sites
  depot.yaml                settings of stages 1 and 3
  trips.csv                 trip table with energy per trip (written by `tandem electrify --install`)
  toll_shares.csv           tolled share of the distance per truck
  scenarios/base.csv        scenario template (parameters of the energy system model)
  timeseries/bev_log.csv    vehicle log the plan stage reads (written by `tandem electrify --install`)
  timeseries/<weather>.csv  PV weather series
```

`--depot example` resolves to `examples/example_depot/`. `--depot-dir <path>` points at any folder.

## 2. Raw telematics (`raw/telematics.csv`)

One CSV file for the whole fleet, one row per sample. The reader opens gzip (`.csv.gz`) and xz (`.csv.xz`)
compression directly and sorts the rows by truck and time.

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `vehicle_id` | text or whole number | yes | Truck id. Numeric ids sort numerically, the sorted ids become the model ids `bev0`, `bev1`, ... |
| `timestamp` | ISO 8601 with UTC offset | yes | Time of the sample, for example `2025-03-03T05:30:00+01:00` or `2025-03-03T04:30:00Z`. The reader refuses a timestamp without offset, because local time is ambiguous at the daylight saving change |
| `latitude`, `longitude` | degrees, WGS84 | yes | Position. Stage 1 uses it for the stop sites and, without odometer, for the distance |
| `speed_kmh` | km/h | for stage 3 | Vehicle speed from the vehicle bus or the logger. Missing: stage 3 derives the speed from the positions (section 6) |
| `altitude_m` | m | for stage 3 | Altitude, the source of the road grade. Stage 3 skips samples without altitude, a trip without any altitude takes the fallback energy |
| `odometer_km` | km | no | Total distance of the truck. Used for the trip distance when every sample of the trip carries a value and the value never decreases, otherwise the distance comes from the positions |

Whole units are enough for speed and altitude. The example stores speed in km/h and altitude in m as whole numbers,
the odometer in 0.1 km and positions in 1e-5 degrees.

## 3. Sites (`raw/sites.csv`)

One row per known place. Stage 1 compares the position where a truck stops after a trip with these circles.

| Column | Unit | Meaning |
|---|---|---|
| `site_id` | text | Name of the site |
| `latitude`, `longitude` | degrees, WGS84 | Centre |
| `radius_m` | m | Radius of the geofence |
| `location_class` | `depot`, `motorway` or `site` | Class of the stop |

A stop inside a `depot` circle counts as a stop at the depot, where the truck can charge at the depot. A depot
circle wins over every other circle that contains the same position. Otherwise the nearest containing circle gives
the class. `motorway` stands for rest areas and service areas, `site` for customer and industrial sites. A stop
outside every circle has the class `other`. The chain needs at least one depot site, and every truck needs at least one
trip that ends inside it, otherwise the vehicle log never offers depot charging for that truck.

## 4. Depot settings (`depot.yaml`)

| Key | Meaning |
|---|---|
| `timezone` | Time zone of the site, for example `Europe/Berlin`. Weeks, days and holidays count in local time |
| `holidays` | `{country: DE, region: <Land code, e.g. BY>}`, `{country: GB, region: england_wales}` or `none`. Holidays get the Sunday profile of their week. There is no default, the file must name it |
| `observed_window` | `{start: YYYY-MM-DD, end: YYYY-MM-DD}`, local dates, end exclusive. The period the raw data cover. Needed when the logger is off at weekends, because the data alone then end on a Friday and hold no whole week. Without it the window runs from the first to the day after the last sample |
| `log_step` | Step of the vehicle log, `15min` in the paper depots and the example. The plan stage resamples it to hours |
| `forwarder` | Label of the depot in the vehicle map. Must equal `toll.forwarder` of the depot config |
| `charging_infrastructure` | Charging away from the depot: the external channel (`ac`, `dc` or `none`) per location class and the minimum stop `min_stop_h`. Format of `configs/infrastructure/*.yaml`. Without the block no stop away from the depot offers charging |

The command line options `--tz` and `--raw` override the file.

## 5. Minimum data quality

### Sampling rate

The longitudinal model of stage 3 is the vehicle model of the earlier feasibility study of the same fleets
(Related publications in the README), rebuilt in `src/tandem/electrify/longitudinal.py`. It works on a series with one sample per second
(`profile.dt_s` in `configs/preprocessing/longitudinal_model.yaml`). Its altitude filter spans 291 samples, so a
modelled trip needs at least about five minutes of samples. Stage 3 places every trip on a one second grid by linear
interpolation, which leaves a clean 1 Hz series unchanged.

| Median sample interval | Grade | Consequence |
|---|---|---|
| up to 1.5 s | OK | The model sees the series as recorded |
| above 1.5 s up to 30 s | WARN | Under the default gap rule (below) the model rejects the trips and they take the fallback. Under `split_pieces` stage 3 interpolates the series onto 1 s. No validation yet shows how far a coarser series biases the energy, `TODO(info)` |
| above 30 s | FAIL | The model accepts no trip |

The tolerance of 0.5 s above the 1 s model step is a documented choice of `tandem check-data` that absorbs rounding
of logger timestamps.

### Gaps

The reference model rejects a track whose largest gap exceeds 30 s or whose gaps add up to more than 2 % of its duration, where
a gap is the sample interval minus the nominal 1 s (`track_filter` of the model config). TANDEM offers two rules, set by `energy.gap_handling` in
`configs/preprocessing/telematics.yaml`:

| Rule | What happens to a trip with a gap |
|---|---|
| `reject_trip` (default) | The rule of the reference model. The model skips the trip and the trip takes the fleet fallback |
| `split_pieces` | The rule of the UK depot of the paper. Stage 3 cuts the trip at every gap longer than 30 s and models each piece on its own. The trip value is the energy of its modelled pieces over their distance |

A logger that stops recording while the truck stands parked creates no problem: stage 1 treats such a gap as a stop when
the truck did not move across it. A logger that also stops during short stops inside a trip, for example a delivery
with the ignition off, splits nothing in stage 1 but creates gaps inside the trip for stage 3.

### Trips

Stage 1 ends a trip at every standstill of at least `min_stop_h` (0.25 h, the 15 minute break segment of Regulation
(EC) No 561/2006 Art. 7, the same value as the minimum stop for charging away from the depot). A sample interval
counts as standstill when the speed is below 2 km/h at both ends (a method choice taken over from the UK depot
of the paper). Shorter stops stay inside the trip. The model of stage 3 skips trips of at most 5 km and trips that are
standing still at least half of the time (rules of the reference model), these take the fallback.

### Observation period

The plan stage simulates the period set by `scenario,starttime` and `scenario,sim_duration` of the scenario
template, a full year of 365 days from a Monday in the paper runs. Stage 3 fills that period from the observed
data with the year profile of `src/tandem/prepare/year_profile.py`:

1. The year profile cuts whole calendar weeks, Monday 00:00 to Sunday 24:00 local time, from the observed window and
   drops incomplete weeks at the edges.
2. A holiday inside an observed week (Monday to Saturday) takes the Sunday of that week.
3. The observed weeks follow one another in observed order until they fill the period. A Monday stays a Monday.
4. Holidays of the simulated period get the Sunday profile of their week.
5. The mapping follows local wall clock time, so a week with a daylight saving change maps onto a regular week. Every
   full week keeps the energy and distance of its source week.

The year profile needs at least one whole week. More weeks carry more of the variation of the operation. The year profile does
not reproduce seasonal changes in the operation or in the energy per km (no temperature dependence). For orientation
only, not as a requirement: the year profiles of the two German paper depots repeat 21 and 8 observed weeks, the
example depot repeats one observed week over 28 simulated days.

`prepare_report.json` lists per truck the days and calendar weeks with samples, and the observed window with its
number of whole weeks.

## 6. Missing fields and fallbacks

| Missing | What the code does |
|---|---|
| `odometer_km` | Trip distance from the positions: sum of great circle steps, a step faster than 50 m/s counts 0 m (position jump rule of the UK depot of the paper) |
| `speed_kmh` | Stage 1 decides standstill from the positions. Stage 3 takes the speed as the distance over a centred baseline of 12 s (calibrated on the UK depot of the paper) |
| `altitude_m` | Stage 3 skips samples without altitude. Trips without altitude take the fallback. `tandem check-data` fails when the column is absent |
| A trip the model rejects (gap, at most 5 km, mostly standstill, too few samples for the filters, no altitude) | Fleet fallback of the reference model: the unweighted mean kWh/km of all modelled trips (`reject_trip`) or pieces (`split_pieces`) times the trip distance. `trip_energy.csv` names the reason per trip |
| The model accepts no trip at all | Stage 3 stops, there is no value to fall back on |
| Net recuperation on a trip (negative energy) | Stage 3 stops, `--negative-energy zero` sets such trips to zero and records it |
| `raw/sites.csv` | Every stop gets the class `other`, no trip ends at the depot. `tandem check-data` warns |
| `depot.yaml` `holidays` or `timezone` | Stages 1 and 3 stop and ask for it. The code assumes nothing |

## 7. Stage outputs

`outputs/<depot>/prepare/trips.csv`, one row per trip, row i is trip i:

| Column | Meaning |
|---|---|
| `vehicle_id` | Truck id of the raw data |
| `start_time`, `stop_time` | Start and end of driving, local time with UTC offset |
| `distance_km` | Trip distance, odometer or positions |
| `energy_consumption_kwh_cleaned` | Empty after stage 1, filled by stage 3 |
| `home_base`, `rest_area`, `service_area_fuel`, `industrial_area` | Class of the stop after the trip: depot, motorway (both motorway flags), site |

`outputs/<depot>/electrify/trip_energy.csv`, one row per trip: `trip`, `vehicle_id`, `start_time`, `stop_time`,
`km`, `kwh`, `kwh_per_km`, `method` (`model` or `fallback`), `reason`, `samples`, `pieces`, `pieces_ok`, `km_model`,
`kwh_model`, `largest_gap_s`, `gap_ratio`.

The same folder holds `trips_with_energy.csv` (the trip table with the energy column filled), `bev_log.csv` and
`bev_log_vehicle_map.csv` (format in `examples/README.md`), `bev_log_checks.json` (checks of the year profile) and
`electrify_report.json` (share of modelled trips, fallback reasons, kWh/km per truck). `--install` copies the trip
table, the log and the map into the depot folder under the log name of the template row `vehicles,filename`.

## 8. Inputs that do not come from telematics

| Input | Where | Source and format |
|---|---|---|
| Simulated period, site, country | `scenarios/base.csv`, rows `scenario,starttime`, `scenario,sim_duration`, `scenario,latitude`, `scenario,longitude`, `scenario,country` | Set per depot. The start is a Monday |
| Building load | `dem,load_profile`, `dem,consumption_yrl` | A file in `timeseries/` with column `power_w` in W, or a BDEW standard load profile id scaled to the annual consumption in Wh. A measured load must cover the simulated period |
| PV weather | `pv,filename`, `pv,data_source` | PVGIS hourly series for the site. `scripts/fetch_pvgis.py` stores the response once for the depots it knows. Using it for a new depot needs an entry there, `TODO(info)` |
| Existing grid connection | `grid,size_g2s_preexisting` | Import capacity in W. The model may extend it |
| PV roof limit | `pv_roof.size_block_max_kwp` in the depot config | Usable roof area times the specific PV power per m2 of roof |
| Fleet size and truck data | `bev,num`, `bev,size_storage_preexisting`, `bev,pwr_chg_max`, `bev,pwr_ext_dc_max`, `bev,soc_min`, `bev,soc_max`, `demand.base_num_vehicles` | `bev,num` equals the number of trucks in the vehicle log |
| Tolled share per truck | `toll_shares.csv` (`vehicle_id`, `tolled_share` in [0, 1]) | Share of each truck's distance on tolled roads. Toll rates are in `configs/base.yaml` |
| Diesel tailpipe emission | `diesel_tailpipe_co2.kg_per_km` in the depot config | kg CO2e per km of a diesel truck |
| Cost and technology parameters | `configs/base.yaml` and the cost rows of the template | Technology cost paths, electricity and diesel prices, feed in tariff, charge point and vehicle prices, maintenance, interest rate. Their sources are in `docs/parameters_matrix.csv` and in Appendix C and Table D.2 of the article. The plan stage overwrites the cost rows of the template per stage from the configs |

Where a config sets a value, it wins over the template. The example template states an interest rate of 3.5 %, for
instance, and every stage runs with the real 6.37 % of `configs/base.yaml`. The scenario each stage ran with is in
`runs/<variant>/stages/scenario_stage_<year>.csv`.

`examples/README.md` describes every row of the scenario template and the depot config in detail.

## 9. Data check (`tandem check-data`)

```sh
tandem check-data --depot <name>
tandem check-data --raw fleet.csv.gz --sites sites.csv --tz Europe/Berlin
```

One line per criterion with `OK`, `WARN` or `FAIL`, the measured value and the threshold. The exit code is 1 if any
criterion fails. `--skip-model` skips the pass of the longitudinal model.

| Criterion | OK | WARN | FAIL | Origin of the threshold |
|---|---|---|---|---|
| Required columns | all present | | one missing | Section 2 |
| `speed_kmh`, `altitude_m` present | all samples | some samples, or speed absent | altitude absent | Section 6 |
| Timestamps with UTC offset | all | | any without | Section 2 |
| Monotonic per truck | no step backwards, no duplicate | otherwise (the reader sorts) | | |
| Sampling interval | median up to 1.5 s | up to 30 s | above 30 s | Model step 1 s plus a tolerance of 0.5 s (documented choice), largest gap 30 s of the model config |
| Positions in range | all | | any outside WGS84 | |
| Speed range | 0 to 180 km/h | above 180 km/h | negative | 50 m/s jump rule (`segmentation.max_step_speed_m_s`) |
| GPS position jumps | none | any step faster than 50 m/s | | Same rule |
| Altitude jumps | at most 0.1 % of steps change faster than 5 m/s | more | | Both values documented choices of the check |
| Trips found | at least one | | none | `min_stop_h` |
| Driving time in gaps | at most 2 % of driving time in gaps above 30 s | more | | Gap ratio of the reference model |
| Observed weeks | at least one whole week | | none | Year profile |
| Trips the model accepts | at least 50 % | fewer | none | 50 % is a documented choice of the check |
| Depot site | at least one | | none | Section 3 |
| Depot geofence hits | every truck ends at least one trip at the depot | | a truck never does | Section 3 |

The values live in `configs/preprocessing/telematics.yaml` (`check_data`, `segmentation`, `energy`) and
`configs/preprocessing/longitudinal_model.yaml` (`track_filter`, `profile`).

## 10. Open points

- `TODO(info)`: validation of the energy per km for series coarser than 1 Hz.
- `TODO(info)`: `scripts/fetch_pvgis.py` for any depot folder.
