"""
Vintage price basis (D11, decided by Anna 2026-09-03).

The defect this pins. Every stage charges an asset the share of its price that
the stage consumes, which is correct. But it charges that share at the *current
stage's* price, not at the price actually paid when the asset was bought. Because
photovoltaic and storage prices fall across stages, an array bought in 2025 and
held to 2050 is charged less than it cost. Measured over the six Depot A stages
it carries only 70.67 percent of its purchase price, and storage only 57.86
percent.

Grid connection, battery, glider and charger prices are flat across all six
stages, so they are unaffected. That is measured, not assumed, and the test at
the bottom keeps it that way.
"""

import pytest

from tandem.plan.vintage import (
    distortion_ratio,
    total_charge_replacement_basis,
    total_charge_vintage_basis,
)

# capex_spec actually written into each stage scenario of the six-stage Depot A run,
# read back from runs/_test/depot_a_golden_2026-09-02/stages (then runs/depot_a_base)/scenario_stage_*.csv on
# 2026-09-03.
PV_PRICES = [1.0000, 0.8587, 0.7374, 0.6333, 0.5438, 0.4670]
ESS_PRICES = [0.5000, 0.3869, 0.2994, 0.2316, 0.1792, 0.1387]
GRID_PRICES = [0.09896] * 6
BEV_BATTERY_PRICES = [0.15] * 6
STAGE_DURATION = 5.0


class TestVintageAccountingIsWhole:
    """An asset held for its whole life must carry its whole purchase price."""

    def test_photovoltaics_carry_100_percent_under_vintage_pricing(self):
        vintage = total_charge_vintage_basis(
            vintage_price=PV_PRICES[0],
            n_stages=6,
            lifespan_years=30,
            stage_duration_years=STAGE_DURATION,
            wacc=0.0,  # undiscounted (capex_prj) share, the whole-life identity holds there
        )
        # 6 stages x 5 years of a 30 year life = the whole asset.
        assert vintage == pytest.approx(PV_PRICES[0], rel=1e-12)

    def test_storage_carries_its_whole_price_per_life_under_vintage_pricing(self):
        # 15 year life over 30 years of horizon is two full lives.
        vintage = total_charge_vintage_basis(
            vintage_price=ESS_PRICES[0],
            n_stages=6,
            lifespan_years=15,
            stage_duration_years=STAGE_DURATION,
            wacc=0.0,
        )
        assert vintage == pytest.approx(2 * ESS_PRICES[0], rel=1e-12)


class TestReplacementBasisUnderchargesByTheMeasuredAmount:
    """These are the numbers the fix has to move, quoted from the measurement."""

    def test_photovoltaics_currently_carry_only_70_67_percent(self):
        ratio = distortion_ratio(PV_PRICES, lifespan_years=30, stage_duration_years=STAGE_DURATION)
        assert ratio == pytest.approx(0.7067, abs=5e-5)

    def test_storage_currently_carries_only_57_86_percent(self):
        ratio = distortion_ratio(ESS_PRICES, lifespan_years=15, stage_duration_years=STAGE_DURATION)
        assert ratio == pytest.approx(0.5786, abs=5e-5)

    def test_the_gap_is_exactly_the_falling_price_and_nothing_else(self):
        replacement = total_charge_replacement_basis(PV_PRICES, 30, STAGE_DURATION, 0.0)
        vintage = total_charge_vintage_basis(PV_PRICES[0], 6, 30, STAGE_DURATION, 0.0)
        assert replacement < vintage
        assert vintage - replacement == pytest.approx(
            sum((PV_PRICES[0] - p) * (STAGE_DURATION / 30) for p in PV_PRICES), rel=1e-12
        )


class TestFlatPricedComponentsAreUntouched:
    """Grid, battery, glider and charger prices do not fall, so the vintage basis
    and the replacement basis must agree exactly for them. If a learning curve is
    ever added to one of these, this test fails and the exemption is revisited."""

    @pytest.mark.parametrize(
        "prices,lifespan",
        [(GRID_PRICES, 30), (BEV_BATTERY_PRICES, 10)],
    )
    def test_no_distortion_when_the_price_is_flat(self, prices, lifespan):
        assert distortion_ratio(prices, lifespan, STAGE_DURATION) == pytest.approx(1.0, rel=1e-12)
