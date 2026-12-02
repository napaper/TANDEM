# Stage 5 Plan

**Question.** Which trucks switch to battery electric, in which year, and what does the depot need for it?

**Command.**

```bash
tandem plan --list                       # all variants
tandem plan --variant example_base       # one run into runs/example_base/
```

`tandem plan` and `python scripts/run_variant.py` are the same launcher.

## Method

The planning horizon 2025 to 2054 splits into six five-year stages. Each stage is one linear program of the depot
energy system in REVOL-E-TION (`src/revoletion/`), which sizes PV, stationary storage and the grid connection around
a charging park that a heuristic sets from the dwell windows (`charging_points.py`), and dispatches them over a
representative period at hourly resolution. Four rules hold across the stages:

1. **Stage linking.** The capacity installed at the end of a stage enters the next stage as existing capacity.
2. **Capacity monotonicity.** Installed capacity only grows. The model never removes a component.
3. **Residual value.** Each stage pays only the share of a purchase it uses up. The model credits the residual value at
   the end of the stage, so a late investment carries no artificial penalty.
4. **Discounting.** The model discounts the cash flows of every stage to the base year 2025 with the real weighted
   average cost of capital.

The fleet enters every stage LP as fixed demand. `tandem plan` runs the stage chain with a rule-based replacement:
every diesel truck leaves at its maximum age, and a ramp replaces the fleet to fully battery electric by the last stage,
class 1 trucks (depot charging suffices) before class 2 (needs public charging) and within a class the largest diesel
saving first. The switching-year program in `timing/` chooses the switching year of every truck group jointly with
the depot cost on a grid of stage LPs and recomputes its policy with the exact chain:

```bash
python -m tandem.plan.timing.hybrid_run --depot <depot> --space B --bands quantile2 --resolution stage \
  --grid-axes group --rate-mode stage_constant --workers 8
```

It runs for the depots with a base run in `BASE_RUN` of `scripts/run_variant.py`. Cost terms that do not depend on the dispatch, such as diesel
fuel, toll, the UK HGV levy and the German GHG quota, stay outside the LP and enter the objective in closed form.

Every run also has a diesel-only counterpart (`scenarios/diesel_only.yaml`), and the difference of the two total costs
is the cost of electrification.

## Modules

| Module | Role |
|---|---|
| `main.py`, `sequential_optimizer.py` | Run one variant stage by stage |
| `config_loader.py`, `scenario_builder.py` | Resolve the stacked YAML configs and write one REVOL-E-TION scenario per stage |
| `fleet_state.py`, `vehicle_records.py` | Powertrain state, age and replacement of every truck |
| `charging_points.py` | Charging park per stage from the dwell windows |
| `residual.py`, `vintage.py` | Residual value convention and the alternative purchase-price booking |
| `diesel_opex.py`, `toll.py`, `ghg_quota.py`, `co2_accounting.py` | Cost and emission terms outside the LP |
| `results_parser.py`, `manifest.py`, `invariant_checks.py` | Results per stage, run manifest, hard checks of the stage chain |
| `timing/` | Switching year per truck group: dynamic program, hybrid grid, local search |
| `global_optimum.py`, `coupled_search.py`, `coupled_prototype.py` | Prototypes of a joint optimum over all stages, kept for comparison |

## Output

One folder `runs/<variant>/` with `dashboard.html`, `manifest.yaml`, `multi_stage_results.json`, `stages/`,
`investment_timeline.csv`, `figures/` and `RUN.md`. The main README lists the files.
