# Depot configurations

Depot-specific overrides of `configs/base.yaml`: fleet size, input paths, roof limit of the PV, start ages,
diesel consumption and toll. Everything else (technology costs, WACC, stage years) comes from `configs/base.yaml`,
for the UK depot also from the country layer `configs/countries/uk.yaml`.

## Usage

A depot config is one layer of a config chain. The named variants of `scripts/run_variant.py` (`tandem plan --list`)
hold the full chains, for example:

```bash
python -m tandem.plan.main \
    -c configs/base.yaml configs/depots/depot_a.yaml \
       configs/sensitivity/co2_pathway_none.yaml configs/sensitivity/diesel_opex_ets2.yaml \
    -s data/processed/inputs/depot_a/scenarios/base_180d.csv \
    --name depot_a_base
```

## Depots

| File | Chain | Fleet (`demand.base_num_vehicles`) | PV roof limit (`pv_roof.size_block_max_kwp`) | Scenario template |
|---|---|---|---|---|
| `depot_a.yaml` | base, depot | 18 | 340 kWp | `inputs/depot_a/scenarios/base_180d.csv` |
| `depot_b_180d.yaml` | base, depot | 83 | 233 kWp, equal to the existing PV (`pv_preexisting`) | `inputs/depot_b/scenarios/base_180d.csv` |
| `uk_depot_c.yaml` | base, `countries/uk.yaml`, depot | 21 | 18.8 kWp | `inputs/uk_depot_c/scenarios/base.csv` |

Every stage simulates one year (`scenario,sim_duration` 365 in the template, D29), the suffix `_180d` of two file
names is historical. The scenario templates lie under `data/processed/`, which is not part of the repository.

## What is depot-specific

- `demand.base_num_vehicles`: fixed fleet size, the same in every stage
- `demand.bev_log_dist_unit`: distance unit of the trip log
- `emissions.base_limit_kg`: CO2 baseline (Depot A and B, Depot C uses the value of `configs/base.yaml`)
- `revoletion.settings_path`, `revoletion.scenario_path`: REVOL-E-TION inputs of the depot
- `pv_roof.size_block_max_kwp`: roof limit of the PV, including existing PV
- `pv_preexisting.size_kwp`: existing PV without investment cost (Depot B)
- `vehicle_start_age.source`: distribution of the start ages of the trucks
- `diesel_tailpipe_co2.kg_per_km`: tailpipe CO2 of the diesel trucks
- `fleet_replacement.diesel_opex_eur_per_km`, `diesel_opex_trajectory`: diesel fuel rate from the depot's own
  consumption (Depot A and B, Depot C uses the UK rate of `configs/countries/uk.yaml`)
- `toll.forwarder`, `toll.tolled_share_file`: tolled share per truck (Depot A and B)
- `electricity_price_trajectory`, `scenario_paths`: electricity price band and public DC price path of Depot C

The comment above each block in the YAML files names the decision and the evidence for its value.
