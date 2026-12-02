# Scenario Configurations

Complete storylines about the future - different from sensitivities.

## Usage

```bash
# Chain: base + depot + scenario
python -m tandem.plan.main \
    -c configs/base.yaml configs/depots/depot_b_180d.yaml configs/scenarios/favorable.yaml \
    -s inputs/depot_b/scenarios/base_180d.csv \
    --name depot_b_favorable
```

## Scenarios

| File | Description |
|------|-------------|
| favorable.yaml | Cheap tech, strict CO2, low WACC, expensive grid |
| adverse.yaml | Expensive tech, weak CO2, high WACC, cheap grid |
| diesel_only.yaml | D54 counterfactual: no truck becomes a BET, ICET renewed like for like, depot energy system still optimised |

favorable and adverse combine multiple parameter shifts to represent coherent future storylines.
diesel_only changes exactly one value and runs as `<depot>_diesel_only` on the depot's base chain
(`scripts/run_variant.py`). Compare it with the base run through `analysis/tco_comparison.py`.
