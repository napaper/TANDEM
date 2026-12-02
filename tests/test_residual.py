"""
Tests for residual, the residual value accounting of each stage (Invariant 3).

Two tests carry the weight. One asserts that TANDEM's depreciation convention is
REVOL-E-TION's own, so the two cannot drift apart. The other pins the per-stage
charge against a number measured in a real run, 133,900 EUR of a 267,800 EUR
vehicle, which is the evidence that the residual credit is already inside the
model rather than missing from it.
"""

import pytest

from tandem.plan.residual import (
    AssetOnBooks,
    build_depot_assets,
    build_vehicle_assets,
    compute_embedded_residual,
    discount_factor,
    embedded_residual_credit,
    linear_residual_fraction,
    remaining_lifetime_years,
    stage_charge_fraction,
)

# Depot A scenario, bev block: capex_fix_glider + capex_fix_charger +
# capex_spec * size_storage_preexisting.
BET_NEW_PRICE_EUR = 172_800 + 20_000 + 0.15 * 500_000
# Measured in runs/_prototype_coupled_milp/.../\*_summary.csv, block "vehicles",
# key "capex_prj": 401,700 for three vehicles in 2025 and 803,400 for six in 2030.
BET_CHARGED_PER_STAGE_EUR = 133_900.0


class TestDepreciationConvention:
    def test_matches_revoletion_own_functions(self):
        """If this fails, one of the two conventions moved and the credit reported
        here is no longer the credit the solver actually applied."""
        revoletion_utils = pytest.importorskip("revoletion.economics.utils")

        for lifespan in (10, 15, 20, 30):
            for age in range(0, 31, 5):
                theirs_remaining = revoletion_utils.calc_lifetime_remaining(
                    project_duration=age, ls=lifespan, init_age=0
                )
                theirs_fraction = revoletion_utils.calc_residual_value(
                    lifetime_remaining_frac=theirs_remaining / float(lifespan),
                    residual_at_ls=0,
                )
                assert remaining_lifetime_years(age, lifespan) == pytest.approx(theirs_remaining)
                assert linear_residual_fraction(age, lifespan) == pytest.approx(theirs_fraction)

    def test_at_a_replacement_boundary_the_credit_is_zero(self):
        """REVOL-E-TION's convention: "a remaining lifespan fraction of 1 is
        considered as 0 as the component is not replaced anymore"."""
        assert linear_residual_fraction(age_years=0, lifespan_years=30) == 0.0
        assert linear_residual_fraction(age_years=10, lifespan_years=10) == 0.0

    def test_partially_used_asset_depreciates_linearly(self):
        assert remaining_lifetime_years(25, 30) == 5
        assert linear_residual_fraction(25, 30) == pytest.approx(5 / 30)

    def test_lifespan_must_be_positive(self):
        with pytest.raises(ValueError):
            remaining_lifetime_years(5, 0)


class TestPerStageCharge:
    def test_reproduces_the_charge_measured_in_a_real_run(self):
        """The load-bearing measurement. A ten year vehicle in a five year stage is
        charged exactly half its replacement price, which is what the prototype's
        summary files show for both stages."""
        fraction = stage_charge_fraction(lifespan_years=10, stage_duration_years=5, wacc=0.0)  # capex_prj basis

        assert fraction == pytest.approx(0.5)
        assert BET_NEW_PRICE_EUR * fraction == pytest.approx(BET_CHARGED_PER_STAGE_EUR)

    def test_credit_and_charge_add_up_to_the_replacement_price(self):
        """There is no unamortized balance left over, which is exactly why adding a
        separate horizon credit on top would be a double count."""
        price, lifespan, stage = 267_800.0, 10.0, 5.0
        asset = AssetOnBooks("bev", 2030, price, lifespan)

        assert asset.charge_eur(stage) + asset.credit_eur(stage) == pytest.approx(price)

    def test_a_longer_lived_asset_is_charged_less_per_stage(self):
        # Thirty year photovoltaics consume one sixth of their life in a five year stage.
        assert stage_charge_fraction(30, 5, 0.0) == pytest.approx(5 / 30)
        assert stage_charge_fraction(15, 5, 0.0) == pytest.approx(5 / 15)

    def test_embedded_credit_is_the_untouched_remainder(self):
        assert embedded_residual_credit(267_800.0, 10.0, 5.0) == pytest.approx(133_900.0)


class TestDiscounting:
    def test_matches_the_results_parser_convention(self):
        assert discount_factor(2030, 2025, 0.035) == pytest.approx(1 / (1.035**5))
        assert discount_factor(2025, 2025, 0.035) == 1.0


class TestInvestmentTiming:
    def test_a_vehicle_bought_early_is_charged_in_every_stage_it_runs(self):
        """The investment timing effect, with no extra term needed: a vehicle
        electrified in the first stage is on the books in both stages and is
        charged twice, one electrified in the second stage is charged once. This is
        why late investment is not penalized, which is what Invariant 3 asks for."""
        stage_years = [2025, 2030]
        unit_cost = {2025: BET_NEW_PRICE_EUR, 2030: BET_NEW_PRICE_EUR}

        early = build_vehicle_assets({0: ["bev7"], 1: ["bev7"]}, stage_years, unit_cost, 10.0)
        late = build_vehicle_assets({0: [], 1: ["bev7"]}, stage_years, unit_cost, 10.0)

        assert len(early) == 2, "on the books in both stages"
        assert len(late) == 1, "on the books in the second stage only"

        early_charge = sum(a.charge_eur(5.0) for a in early)
        late_charge = sum(a.charge_eur(5.0) for a in late)
        assert early_charge == pytest.approx(BET_NEW_PRICE_EUR)
        assert late_charge == pytest.approx(BET_NEW_PRICE_EUR / 2)

    def test_credit_is_reported_per_stage_and_per_component(self):
        stage_years = [2025, 2030]
        unit_cost = {2025: BET_NEW_PRICE_EUR, 2030: BET_NEW_PRICE_EUR}
        assets = build_vehicle_assets({0: ["bev7"], 1: ["bev7"]}, stage_years, unit_cost, 10.0)

        report = compute_embedded_residual(assets, base_year=2025, wacc=0.035, stage_duration_years=5.0)

        assert set(report.by_stage) == {2025, 2030}
        assert report.by_stage[2025] == pytest.approx(BET_CHARGED_PER_STAGE_EUR)
        assert report.by_stage[2030] == pytest.approx(BET_CHARGED_PER_STAGE_EUR / (1.035**5))
        assert report.by_component["bev"] == pytest.approx(report.total_discounted_eur)

    def test_report_carries_its_own_definition_and_the_no_subtract_warning(self):
        """A metric without a definition is a BLOCKER per the internal review checklist,
        and this one additionally has to say that it must not be subtracted."""
        report = compute_embedded_residual([], base_year=2025, wacc=0.035, stage_duration_years=5.0)
        payload = report.to_dict()

        assert "must not be subtracted" in payload["definition"]
        assert "TODO(param)" in payload["icet_status"]


class TestDepotAssets:
    def test_uses_operated_capacity_not_only_new_investment(self):
        """A stage is charged for everything it runs, so inherited capacity counts.
        Using size_invest here would miss the carried-over capacity entirely."""
        stage_results = {
            2025: {"pv_size_total": 100_000.0, "ess_size_total": 0.0, "grid_size_g2s": 630_000.0},
            2030: {"pv_size_total": 150_000.0, "ess_size_total": 200_000.0, "grid_size_g2s": 630_000.0},
        }
        specs = {2025: {"pv": 1.00, "grid": 0.09896}, 2030: {"pv": 0.86, "ess": 0.39, "grid": 0.09896}}
        lifespans = {"pv": 30.0, "ess": 15.0, "grid": 30.0}

        assets = build_depot_assets(stage_results, specs, lifespans)

        pv_2030 = next(a for a in assets if a.component == "pv" and a.stage_year == 2030)
        assert pv_2030.replacement_price_eur == pytest.approx(150_000.0 * 0.86)
        # ESS is absent in 2025 (zero capacity) but present in 2030.
        assert not any(a.component == "ess" and a.stage_year == 2025 for a in assets)
        assert any(a.component == "ess" and a.stage_year == 2030 for a in assets)
