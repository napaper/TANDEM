# Stage 6 Scale

**Question.** What do the depot results mean for a national fleet?

**Command.**

```bash
tandem scale                                             # reads results/scaling_inputs/
tandem scale --inputs results/scaling_inputs --out scaling_out
```

## Method

The depot results of the plan stage become cost, energy and emission paths per truck and per kilometer. An archetype
mapping assigns each depot to the tractor-trailer segment of national vehicle statistics, and the national path is the
depot path times the eligible national fleet or mileage. The result is a sectoral investment and system cost path. It
is no macroeconomic assessment: employment, GDP and grid expansion at substation level lie outside its scope.

Three bands stay apart in the output: the price scenarios of the plan stage, a fidelity factor for how well a few
depots represent a national fleet (applied to energy, emissions and capacities, not to costs), and the range of the
national statistics.

## Input and output

`results/scaling_inputs/` holds the aggregated depot inputs, no per-truck data. The run writes the national paths and a
summary table to the output folder, by default `analysis/scaling/out/`.
