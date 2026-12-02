# Sensitivity Analysis Configurations

Minimal override files - each changes ONE parameter from base.yaml.

## Usage

```bash
# Chain: base + depot + sensitivity
python -m tandem.plan.main \
    -c configs/base.yaml configs/depots/depot_b_180d.yaml configs/sensitivity/wacc_high.yaml \
    -s inputs/depot_b/scenarios/base_180d.csv \
    --name depot_b_wacc_high
```

## Parameters

Values are set from `docs/parameters_matrix.csv` by `scripts/apply_parameters.py`, never by
hand. Bounds follow chapter 4 (`tab:CostSensitivity`) since D26, 2026-10-01.

| File | Parameter | Base | Test | Source |
|------|-----------|------|------|--------|
| wacc_fraunhofer_real.yaml | economics.wacc | 0.063725 | 0.035 | Fraunhofer ISE 2024 real, former base (D27) |
| wacc_low.yaml | economics.wacc | 0.063725 | 0.035 | Fraunhofer ISE 2024 real, low end of the band (D28 as amended by D44 B5), same value as wacc_fraunhofer_real.yaml. Was 0.025 |
| wacc_high.yaml | economics.wacc | 0.063725 | 0.0775 | PwC T&L upper bound 9.9 % nominal (Sep. 2026), real 1.099/1.02-1 (D44 B5). Was 0.053 |
| pv_capex_low.yaml | pv.base_cost_per_w | 0.90 | 0.568 | Li2024 via chapter 4, scales the stage path (rule below) |
| pv_capex_high.yaml | pv.base_cost_per_w | 0.90 | 1.60 | FraunhoferEE2024 via chapter 4, scales the stage path (rule below) |
| ess_capex_low.yaml | ess.base_cost_per_wh | 0.432 | 0.378 | Li2024 via chapter 4 |
| ess_capex_high.yaml | ess.base_cost_per_wh | 0.432 | 0.80 | FraunhoferEE2024 via chapter 4 |
| grid_capex_low.yaml | grid.capex_spec | 0.17459 | 0.11923 | Lyu2024 via chapter 4 |
| grid_capex_high.yaml | grid.capex_spec | 0.17459 | 0.671 | Li2023 via chapter 4 |
| grid_tariff_low.yaml | electricity_price_trajectory.anchor.energy_eur_per_wh | 0.000134 (2025, path after D44 A3 b) | 0.000043 in 2025 | Bertucci2025 via chapter 4, scales the energy price path by 0.000043 / 0.000134 (D48 b), demand charge stays on the base path (see below) |
| grid_tariff_high.yaml | electricity_price_trajectory.anchor.energy_eur_per_wh | 0.000134 (2025, path after D44 A3 b) | 0.00023 in 2025 | Bakker2025 via chapter 4, scales the energy price path by 0.00023 / 0.000134 (D48 b), demand charge stays on the base path (see below) |
| bet_battery_capex_low.yaml | bev.base_cost_per_wh | 0.165 | 0.100 | Danielis2025 via chapter 4, acts in every chain since base.yaml carries technology_costs.bev, scales the D46 battery path once it is filled |
| bet_battery_capex_high.yaml | bev.base_cost_per_wh | 0.165 | 0.496 | Danielis2025 via chapter 4, acts in every chain since base.yaml carries technology_costs.bev, scales the D46 battery path once it is filled |
| diesel_fuel_low.yaml | fleet_replacement.diesel_opex_eur_per_km, trajectory, flag on | 0.383 | 0.189 | Alp2022 via chapter 4, path rebased with the D44 formula |
| diesel_fuel_high.yaml | fleet_replacement.diesel_opex_eur_per_km, trajectory, flag on | 0.383 | 0.510 | Syre2025 via chapter 4, path rebased with the D44 formula |
| diesel_opex_ets2.yaml | fleet_replacement.diesel_opex_in_objective | false | true | D10 step 1, D15 |
| c2_charge_low.yaml | bev.pwr_chg_max | template | 22000 | not a D23 level, no sourced charger cost |
| c2_charge_high.yaml | bev.pwr_chg_max, bev.capex_fix_charger, depot_charging_level_kw | template | 150000, 78419, 150 | D23 level 150 kW, maintenance of the level from base.yaml (D44 A5). Not run since D51 (a), same as `charging_levels/depot_150kw.yaml` |
| c2_tolerance_high.yaml | fleet_replacement.max_infeasible_day_frac | 0.05 | 0.10 | D23 |
| vehicle_order_c2_margin.yaml | fleet_replacement.priority | diesel_savings | c2_margin | D55 (a): the vehicle order up to v1.0, bit-identical. No run of its own in the series, the check M2 reports the stage-1 cost of this set |
| co2_pathway_none.yaml | emissions.pathway_type | sbti_aca | none | Pure economic optimum |
| d44b_c2_tolerance_zero.yaml | fleet_replacement.max_infeasible_day_frac | 0.05 | 0.0 | Strict case, Link and Ploetz 2022 (D23, D44 B3) |
| d44b_bet_battery_633kwh.yaml | bev.size_storage_preexisting | 572000 | 633000 | Market state 2026 (D24, D44 B8), scenario_overrides |
| d44b_bet_battery_798kwh.yaml | bev.size_storage_preexisting | 572000 | 798000 | Schneider et al. 2023 via chapter 3 (D24, D44 B8), scenario_overrides |
| d44b_charger_mntex_kap4.yaml | bev.mntex_fix_glider | 511 / 1568 (after D44 A5) | 3000 | Chapter 4, Funke2019 (D44 A5), scenario_overrides |
| d44a_electricity_price_constant.yaml | public.opex_spec_g2s, grid.opex_spec_peak | path (D44 A3 b) | 0.000134, 0.18279 constant | Chapter 4 tariff package in every stage (D44 A3 a), scenario_overrides |
| d44a_co2_price_high.yaml | fleet_replacement.diesel_opex_trajectory, flag on | 0.383 ... 0.540 (UBA/Prognos 2026) | 0.390 ... 0.674 | Guenther et al. 2025 CO2 price 55 to 480 EUR/t (D44 A2), EUR2022 deflated with CPI 1.106 (D117 C5). Still rebased on the UBA path, NOT on the Hoppe base case of D125, lies below the D125 base path from 2030 (params/diesel_costs/NOTES.md 10.5), not a registered variant |
| d125_diesel_uba_prognos_depot_a.yaml, d125_diesel_uba_prognos_depot_b.yaml | fleet_replacement.diesel_opex_trajectory, flag on | Hoppe et al. 2026 BAU (D125) | UBA/Prognos 2026 Tab. 11 at the depot consumption, 0.3449 ... 0.4096 / 0.3573 ... 0.4243 | Former base path (D108 3), one file per depot (params/diesel_costs/NOTES.md 9.2, 10.5) |
| d125_public_charging_flat_050.yaml | scenario_paths bev,opex_spec_ext_dc | Hoppe MCS path 0.0005 ... 0.0003218 (D125) | 0.0005 in every stage | Former flat price, chapter 4, Biedenbach2024 (params/bet_vehicle/NOTES.md 9) |
| d125_uk_public_charging_hoppe.yaml | scenario_paths bev,opex_spec_ext_dc | 0.0005 (template, uk_depot_c.yaml null) | 0.0005 ... 0.0003359 | Depot C only, Hoppe MCS UK path, prepared while D127 is open (params/uk_market/NOTES.md D125/D127) |
| d127_uk_diesel_hoppe_with_co2.yaml | fleet_replacement.diesel_opex_trajectory, flag on | 0.393 ... 0.378 (Green Book) | 0.393 / 0.616 ... 0.749 | Depot C only, D127 option (a), Hoppe UK path incl. ETS2 |
| d127_uk_diesel_hoppe_without_co2.yaml | fleet_replacement.diesel_opex_trajectory, flag on | 0.393 ... 0.378 (Green Book) | 0.393 / 0.486 ... 0.715 | Depot C only, D127 option (b), Hoppe UK path minus its CO2 component |
| d44a_grid_co2_cap.yaml | grid_co2_trajectory | BAU 0.350 ... 0.182 | CAP 0.350 ... 0.029 | Seckinger and Radgen 2021 Tab. 2 CAP fc (D44 B8, C2), acts only with a CO2 limit |
| d44a_toll_bet_eu75.yaml | toll.bet_eur_per_km_trajectory | 0 / 0.118 / 0.168 | 0 / 0.036 / 0.052 | Directive (EU) 2022/362 Art. 7ga, 75 % reduction (D44 A4), wired since v3.0 (D25) |
| toll_off.yaml | toll.enabled | true | false | No toll at all, accounting of v2.1 (D25) |
| toll_share_low.yaml | toll.share_column | tolled_share | p05 | Lower bound of the bootstrap 90 % interval per truck (D31) |
| toll_share_high.yaml | toll.share_column | tolled_share | p95 | Upper bound of the bootstrap 90 % interval per truck (D31) |
| uk_hgv_levy_bet_from_2031.yaml | toll.bet_eur_per_vehicle_year_trajectory | 0 in every stage | 0 / 558 / 697 ... | Depot C only. BET pays the HGV levy like diesel from 2031-01-01 (D44 C4, params/uk_market/NOTES.md section 6) |

Files with `scenario_overrides` replace any other `scenario_overrides` list in the same chain
(`config_loader.deep_merge`), for example a power level from `configs/charging_levels/`. Run them
with the template's depot power only. The D21 infrastructure scenarios with sourced parameters
(`configs/infrastructure/d44b_*.yaml`) are not part of the paper series.

The former plus/minus 20 percent tariff timeseries (`timeseries/grid_opex_{g2s,s2g}_180d_{low,high}`)
are no longer referenced. The files stay in place.

## Stage paths and sensitivities (D44, src change of 2026-10-15, D48 and D46 of 2026-10-17)

- **Base runs carry the cost paths (D48 a).** Since 2026-10-17 the paper base chains in
  `scripts/run_variant.py` no longer contain `configs/no_tech_learning.yaml`. PV path, ESS decline,
  charge point path and electricity price path act in `<depot>_base` and in every variant
  built on it (`_charger_<kW>kw`, `_public_dc_motorway_only`, `_check_timestep_15min`). Frozen
  technology costs (PV, ESS, charge point, battery) are the sensitivity `<depot>_costs_frozen_2025`,
  which is exactly the pre-D48 base stack. Results of base runs before D48 compare to
  `_costs_frozen_2025`, not to the new base.

- **PV stage path.** `technology_costs.pv.cost_by_year` in `base.yaml` is used as a shape anchored
  on `base_cost_per_w`: cost(year) = path[year] x base_cost_per_w / path[2025]
  (`config_loader.TechCostConfig.get_cost`). A file that only sets the base cost, like
  `pv_capex_low.yaml` and `pv_capex_high.yaml` or `configs/scenarios/*.yaml`, therefore scales the
  whole path by the same ratio and keeps its effect in every stage. `cost_by_year: null` switches
  the path off (`configs/no_tech_learning.yaml`).
- **BET battery path (D46 b, values pending).** `technology_costs.bev` in `base.yaml` writes
  `bev,capex_spec` per stage with the same rule as PV. The start value 0.165 EUR/Wh is chapter 4.
  `cost_by_year` is a commented `TODO(param)` until the stage values from Link et al. 2024 are in,
  until then the battery price is flat as before. `bet_battery_capex_low/high.yaml` set the 2025
  value and therefore scale the path. `configs/d15.yaml` (5 %/a, D15 arm) and the variant
  `depot_a_run_d15` are retired since D49 (a), 2026-10-19.
- **Sweeps and C2 variants on the base chain (D49 a).** Since 2026-10-19 the sweeps
  `depot_a_sens_{pv_capex,storage_capex,wacc,electricity_price}_{low,high}` and the C2 variants
  `depot_a_sens_c2_charge_22kw` and `depot_a_sens_c2_tolerance_10pct` are the exact `depot_a_base`
  chain (including `diesel_opex_ets2.yaml`) plus their one file from this folder, appended last so
  it wins the merge. Each changes exactly one thing against the base run
  (`tests/test_d49_sweep_base.py`). Before D49 they stacked on the D15 case without Diesel in the
  objective, so earlier sweep results are not directly comparable. The base chain carries no
  `scenario_overrides`, so the list of `c2_charge_low.yaml` is the full list of the run.
- **Variant names and files (D52, 2026-10-19).** Variant names say what changes, the files keep
  their stems. `storage_capex` runs `ess_capex_{low,high}.yaml`, `electricity_price` runs
  `grid_tariff_{low,high}.yaml`, `c2_charge_22kw` runs `c2_charge_low.yaml`, `c2_tolerance_10pct`
  runs `c2_tolerance_high.yaml`. `c2_charge_high.yaml` is no longer part of any variant (D51 a), it
  merged to the same configuration as `configs/charging_levels/depot_150kw.yaml`, the 150 kW case
  is `depot_a_charger_150kw`. The mapping from the pre-D52 names (`depot_a_run_*`) is in
  `runs/INDEX.md`.
- **Electricity price path.** `electricity_price_trajectory` is written into `public,opex_spec_g2s`
  and `grid,opex_spec_peak` per stage before the `scenario_overrides`, so an override wins in every
  stage. `grid_tariff_low.yaml` and `grid_tariff_high.yaml` scale the energy price path (D48 b,
  decided 2026-10-17): the chapter-4 bound is `electricity_price_trajectory.anchor.energy_eur_per_wh`,
  the value of the path in 2025, and every stage gets path[year] x anchor / path[2025]
  (`config_loader._apply_electricity_price_anchor`). Only the level changes, not the form. The
  demand charge stays on its base path. Between D44 and D48 they fixed a constant energy price in
  every stage, before D44 they compared against a constant base. They no longer carry
  `scenario_overrides` and can be combined with a charging level.
- **Charge point cost path.** `charger_cost_trajectory` scales `bev,capex_fix_charger` per stage
  AFTER the overrides. A charging level (`configs/charging_levels/`, `c2_charge_high.yaml`) sets
  the 2025 cost of its charge point, the path scales it. Maintenance stays real constant.
- **Charging level.** `depot_charging_level_kw` (levels files and `c2_charge_high.yaml`) writes the
  level's `mntex_eur_per_year` from `base.yaml` into `bev,mntex_fix_glider` and checks power and
  2025 charge point cost against the level. A chain whose later `scenario_overrides` list replaced
  the level's own fails with an error instead of running the template power.
