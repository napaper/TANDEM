# tandem.prepare.uk_depot_c: duty cycles of the UK depot

This module turns the telematics of the British depot (Depot C) into the same inputs the two German
depots use: a trip log of the simulated year and a scenario template for the stage 5 optimization.
It reuses the log builder (`tandem.prepare.bev_log_builder`) and the year profile
(`tandem.prepare.year_profile`) of the German chain. Only the first step is specific to the UK data:
the telematics come as legs, often one whole shift per leg, and are converted into a trip table with
the columns of the German chain.

## What the chain does

1. Reads the legs of every truck and assigns each leg to the depot when it ends inside the depot
   radius.
2. Splits a leg that carries GPS points at stops of at least the configured minimum stop time.
3. Takes the distance of a leg from the odometer, else from the GPS track, else from a
   per-truck model of distance per shift hour. A log with modelled distances is written with the
   suffix `_provisional`.
4. Assigns energy per leg, either a constant consumption per km or the result of the longitudinal
   vehicle model of the eTransportation feasibility study, run on the GPS tracks
   (`tandem.electrify.uk_depot_c`).
5. Extends the observed weeks to a full year with whole calendar weeks and the bank holidays of
   England and Wales, and writes the log with its check report and vehicle map.

`stop_locations.py` classifies the away stops as motorway service or rest areas from public
OpenStreetMap data, for the sensitivity with public charging only at motorway sites.
`create_uk_depot_c_scenario.py` writes the scenario template of the depot from the template of a
German depot and the rows set in the configuration.

## Usage

```
python -m tandem.electrify.uk_depot_c
python -m tandem.prepare.uk_depot_c.create_uk_depot_c_log --energy-method longitudinal_model
python -m tandem.prepare.uk_depot_c.create_uk_depot_c_scenario
```

Settings are in `configs/preprocessing/uk_depot_c.yaml`. `--dry-run` writes nothing and prints the
key figures only. No step accesses a network, and the scripts print counts, never leg-level rows.

## Inputs

The chain expects the telematics extraction of the depot, the depot location, and for the motorway
sensitivity a public OpenStreetMap export of service and rest areas. The depot data are confidential
inputs under `data/` and are not public. They are not part of this repository, so the chain cannot
run on a fresh clone. The synthetic example depot in `examples/` shows the method without them.
