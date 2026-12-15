"""
Builder for a minimal, fully upstream-1.7.1-compliant REVOL-E-TION scenario.

Every field name here is verified against src/revoletion/models.py and the
package's own shipped example (example/scenarios.csv of the upstream repository, kept
in the upstream REVOL-E-TION repository since D12 dropped it from the vendored copy),
not guessed. The
scenario is intentionally tiny (one day, hourly resolution, no Fleet) so the real
behavior tests in test_revoletion_co2_and_preexisting.py solve in seconds: FixedDemand
(dem) served by a GridConnection (grid, one GridMarket "public") and a CO2-free
ControllableSource (gen) as the fallback the optimizer can shift to under a tight
co2_max.
"""

from pathlib import Path
from typing import Any

import pandas as pd

# Constant hourly demand: 100 W for 24h -> 2.4 kWh/day, 100 * 8760 Wh/yr.
DEMAND_CONSUMPTION_YRL = 100 * 8760
GEN_CAPACITY_W = 1000.0
GRID_CAPACITY_W = 1000.0
GRID_OPEX_SPEC_G2S = 0.0002  # EUR/Wh = 0.20 EUR/kWh
GEN_OPEX_SPEC = 0.0005  # EUR/Wh = 0.50 EUR/kWh, deliberately pricier than grid
CO2_SPEC_G2S_DEFAULT = 0.35  # kg/kWh, Seckinger & Radgen (2021) BAU 2025 baseline


def _rows(block: str, **kwargs: Any) -> list[tuple[str, str, Any]]:
    return [(block, key, value) for key, value in kwargs.items()]


def build_minimal_scenario(
    *,
    co2_max: float | None = None,
    co2_spec_g2s: float = CO2_SPEC_G2S_DEFAULT,
    grid_size_g2s_preexisting: float = GRID_CAPACITY_W,
    invest_g2s: bool = False,
    include_gen: bool = True,
) -> pd.DataFrame:
    """
    Build the minimal scenario as a `block,key,value` DataFrame ready to write to CSV.

    Parameters mirror exactly the TANDEM fields under test: `co2_max` (scenario-wide cap),
    `co2_spec_g2s` (grid-block trajectory value), and the grid's preexisting g2s capacity/
    investability, used by the stage-linking (preexisting) test. `include_gen=False` removes
    the CO2-free fallback source entirely, so the scenario is only feasible if the grid's
    preexisting capacity is actually honored (used by the preexisting test).
    """
    rows: list[tuple[str, str, Any]] = []

    rows += _rows(
        "scenario",
        starttime="01.01.2025",
        timestep="1h",
        sim_duration=1,
        sim_endtime="None",
        prj_duration=1,
        compensate_sim_prj=False,
        strategy="go",
        len_ph="None",
        len_ch="None",
        truncate_ph=True,
        invest_max="None",
        wacc=0.05,
        currency="EUR",
        latitude=48.2652,
        longitude=11.6686,
        country="DE",
        state="BY",
        consider_holidays=False,
        temp_air=15.0,
        cost_eps=1e-8,
        storage_reward_eps=1e-8,
        co2_max="None" if co2_max is None else co2_max,
        blocks=(
            "{'dem': 'FixedDemand', 'grid': 'GridConnection', 'gen': 'ControllableSource'}"
            if include_gen
            else "{'dem': 'FixedDemand', 'grid': 'GridConnection'}"
        ),
    )

    # Pure-AC system: core's AC/DC converters carry zero size and zero cost (SystemCoreModel
    # docstring: "For pure AC or DC systems, the respective core cost and size parameters can
    # be set to zero to have no effect on the result.")
    rows += _rows(
        "core",
        size_acdc_preexisting=0,
        capex_acdc_preexisting=False,
        size_acdc_max="None",
        invest_acdc=False,
        size_dcac_preexisting="equal",
        capex_dcac_preexisting=False,
        size_dcac_max="equal",
        invest_dcac="equal",
        capex_spec=0.0,
        mntex_spec=0.0,
        opex_spec=0.0,
        ls=20,
        ccr=1,
        eff_dcac=0.95,
        eff_acdc=0.95,
    )

    rows += _rows(
        "dem",
        capex_metering_preexisting=False,
        capex_fix_metering=0.0,
        mntex_fix_metering=0.0,
        load_profile="const",
        consumption_yrl=DEMAND_CONSUMPTION_YRL,
        system="ac",
        crev_spec=0.0,
    )

    if include_gen:
        rows += _rows(
            "gen",
            size_block_preexisting=GEN_CAPACITY_W,
            capex_block_preexisting=False,
            size_block_max="None",
            invest_block=False,
            system="ac",
            capex_spec=0.0,
            mntex_spec=0.0,
            opex_spec=GEN_OPEX_SPEC,
            ls=10,
            ccr=1,
            eff_block=1.0,
        )

    rows += _rows(
        "grid",
        size_g2s_preexisting=grid_size_g2s_preexisting,
        capex_g2s_preexisting=False,
        size_g2s_max="None",
        invest_g2s=invest_g2s,
        size_s2g_preexisting=0,
        capex_s2g_preexisting=False,
        size_s2g_max="None",
        invest_s2g=False,
        system="ac",
        peakshaving=False,
        peak_period="day",
        peak_period_start="calendar",
        peak_period_measurement="1h",
        peak_power_init=0,
        opex_spec_peak=0.0,
        capex_spec=0.0,
        mntex_spec=0.0,
        ls=30,
        ccr=1,
        eff_block=1.0,
        markets="['public']",
        co2_spec_g2s=co2_spec_g2s,
    )

    rows += _rows(
        "public",
        res_only=False,
        opex_spec_g2s=GRID_OPEX_SPEC_G2S,
        opex_spec_s2g=0.0,
        pwr_g2s="None",
        pwr_s2g=0,
    )

    return pd.DataFrame(rows, columns=["block", "key", "test"])


def write_minimal_scenario(path: Path, **overrides: Any) -> Path:
    """Build the minimal scenario and write it to `path` as a single-column scenario CSV."""
    df = build_minimal_scenario(**overrides)
    df.to_csv(path, index=False)
    return path
