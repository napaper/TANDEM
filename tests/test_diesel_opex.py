"""
Tests for diesel_opex.py (D10 step 1, the internal decision log, flag-gated).

Two things carry the weight. One pins the discounted present value against a
hand-computed number, independent of the module's own formula, so a sign or
compounding-direction bug would actually be caught. The other confirms the flag
this ships behind, fleet_replacement.diesel_opex_in_objective, defaults to False
in configs/base.yaml and that adding it changed nothing else depot_a_base's own
golden test depends on - this module is not called by any production path yet.
"""

from pathlib import Path

import pandas as pd
import pytest

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.diesel_opex import (
    DieselOpexReport,
    annual_km_from_bev_log,
    compute_diesel_opex,
    diesel_opex_for_stage,
)
from tandem.plan.fleet_state import BET, ICET

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPOT_A_BEV_LOG = REPO_ROOT / "data/processed/inputs/depot_a/timeseries/bev_log_180d.csv"


def _master_values(*key_codes):
    """Read parameter values from docs/parameters_matrix.csv, the hand-maintained
    master that scripts/apply_parameters.py propagates into the configs."""
    import csv

    master = REPO_ROOT / "docs/parameters_matrix.csv"
    wanted = set(key_codes)
    found = {}
    with master.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["key_code"] in wanted:
                found[row["key_code"]] = float(row["wert"])
    missing = wanted - set(found)
    assert not missing, f"key_code(s) missing from the parameter master: {sorted(missing)}"
    return found


class TestDieselOpexForStage:
    def test_sums_only_icet_vehicles(self):
        plan_stage = {"bev0": ICET, "bev1": BET, "bev2": ICET}
        annual_km = {"bev0": 10_000.0, "bev1": 999_999.0, "bev2": 5_000.0}
        cost = diesel_opex_for_stage(plan_stage, annual_km, diesel_opex_eur_per_km=0.49, stage_duration_years=5)
        # bev1 is BET and must not appear at all, however large its km.
        assert cost == pytest.approx((10_000.0 + 5_000.0) * 0.49 * 5)

    def test_all_bet_is_zero_cost(self):
        plan_stage = {"bev0": BET, "bev1": BET}
        annual_km = {"bev0": 10_000.0, "bev1": 10_000.0}
        assert diesel_opex_for_stage(plan_stage, annual_km, 0.49, 5) == 0.0

    def test_vehicle_missing_from_km_map_counts_as_zero(self):
        plan_stage = {"bev0": ICET}
        cost = diesel_opex_for_stage(
            plan_stage, annual_km_by_vehicle={}, diesel_opex_eur_per_km=0.49, stage_duration_years=5
        )
        assert cost == 0.0


class TestDieselMaintenance:
    """D26: diesel maintenance is a fixed amount per ICET vehicle and year
    (Syre 2025 via chapter 4, 18,350 EUR/a), separate from the fuel-only km rate.
    Before D26 the km rate 0.49 EUR/km carried 0.18 EUR/km maintenance, so the two
    must never be applied together on the old rate. Default 0 keeps every existing
    caller byte-identical."""

    def test_adds_a_fixed_amount_per_icet_vehicle_and_year(self):
        plan_stage = {"bev0": ICET, "bev1": BET, "bev2": ICET}
        annual_km = {"bev0": 10_000.0, "bev1": 999_999.0, "bev2": 5_000.0}
        cost = diesel_opex_for_stage(
            plan_stage,
            annual_km,
            diesel_opex_eur_per_km=0.308,
            stage_duration_years=5,
            maintenance_eur_per_year=18_350.0,
        )
        # Hand-computed: fuel for the two ICET trucks plus two maintenance years x 5.
        assert cost == pytest.approx((10_000.0 + 5_000.0) * 0.308 * 5 + 2 * 18_350.0 * 5)

    def test_maintenance_applies_even_without_a_km_figure(self):
        """A truck with no duty cycle in the map still exists and is still serviced."""
        cost = diesel_opex_for_stage(
            {"bev0": ICET},
            annual_km_by_vehicle={},
            diesel_opex_eur_per_km=0.308,
            stage_duration_years=5,
            maintenance_eur_per_year=18_350.0,
        )
        assert cost == pytest.approx(18_350.0 * 5)

    def test_default_is_zero_and_changes_nothing(self):
        plan_stage = {"bev0": ICET}
        annual_km = {"bev0": 10_000.0}
        assert diesel_opex_for_stage(plan_stage, annual_km, 0.308, 5) == pytest.approx(10_000.0 * 0.308 * 5)

    def test_compute_discounts_maintenance_like_fuel(self):
        plan = {0: {"bev0": ICET}, 1: {"bev0": ICET}}
        report = compute_diesel_opex(
            plan=plan,
            stage_years=[2025, 2030],
            annual_km_by_vehicle={"bev0": 0.0},
            diesel_opex_eur_per_km=0.308,
            stage_duration_years=5,
            base_year=2025,
            wacc=0.0637,
            maintenance_eur_per_year=18_350.0,
        )
        expected = 18_350.0 * 5 * (1.0 + 1.0 / 1.0637**5)
        assert report.total_discounted_eur == pytest.approx(expected)
        assert report.maintenance_eur_per_year == 18_350.0


class TestComputeDieselOpex:
    def test_matches_hand_computed_present_value(self):
        """Two stages, one vehicle staying ICET throughout, one electrified after
        stage 0. Expected value computed independently of the module under test."""
        plan = {
            0: {"bev0": ICET, "bev1": ICET},
            1: {"bev0": ICET, "bev1": BET},
        }
        stage_years = [2025, 2030]
        annual_km = {"bev0": 20_000.0, "bev1": 15_000.0}
        wacc = 0.035
        stage_duration_years = 5
        rate = 0.49

        # Hand-computed, not calling the module: stage 0 both ICET, stage 1 only bev0.
        stage0_cost = (20_000.0 + 15_000.0) * rate * stage_duration_years
        stage1_cost = 20_000.0 * rate * stage_duration_years
        stage0_pv = stage0_cost / (1.0 + wacc) ** (2025 - 2025)
        stage1_pv = stage1_cost / (1.0 + wacc) ** (2030 - 2025)
        expected_total = stage0_pv + stage1_pv

        report = compute_diesel_opex(
            plan=plan,
            stage_years=stage_years,
            annual_km_by_vehicle=annual_km,
            diesel_opex_eur_per_km=rate,
            stage_duration_years=stage_duration_years,
            base_year=2025,
            wacc=wacc,
        )

        assert isinstance(report, DieselOpexReport)
        assert report.total_discounted_eur == pytest.approx(expected_total)
        assert report.by_stage_undiscounted_eur[2025] == pytest.approx(stage0_cost)
        assert report.by_stage_undiscounted_eur[2030] == pytest.approx(stage1_cost)
        assert report.by_stage_discounted_eur[2030] == pytest.approx(stage1_pv)
        # Later stages discount to less than their own undiscounted cost.
        assert report.by_stage_discounted_eur[2030] < report.by_stage_undiscounted_eur[2030]

    def test_electrifying_earlier_lowers_total_cost(self):
        """The whole point of D10 step 1: a plan that electrifies bev0 one stage
        earlier must cost strictly less in diesel opex, all else equal."""
        stage_years = [2025, 2030, 2035]
        annual_km = {"bev0": 20_000.0}
        common = dict(
            stage_years=stage_years,
            annual_km_by_vehicle=annual_km,
            diesel_opex_eur_per_km=0.49,
            stage_duration_years=5,
            base_year=2025,
            wacc=0.035,
        )

        electrify_late = compute_diesel_opex(plan={0: {"bev0": ICET}, 1: {"bev0": ICET}, 2: {"bev0": BET}}, **common)
        electrify_early = compute_diesel_opex(plan={0: {"bev0": ICET}, 1: {"bev0": BET}, 2: {"bev0": BET}}, **common)
        assert electrify_early.total_discounted_eur < electrify_late.total_discounted_eur

    def test_empty_plan_is_zero_not_an_error(self):
        report = compute_diesel_opex(
            plan={},
            stage_years=[],
            annual_km_by_vehicle={},
            diesel_opex_eur_per_km=0.49,
            stage_duration_years=5,
            base_year=2025,
            wacc=0.035,
        )
        assert report.total_discounted_eur == 0.0


@pytest.mark.skipif(not DEPOT_A_BEV_LOG.is_file(), reason="Depot A bev_log not present")
class TestAnnualKmFromBevLog:
    """ "dist" is in meters, not km, despite its cost parameter (opex_spec_dist)
    being documented in EUR/km - see diesel_opex.py's module docstring for the
    cross-check against the DT-TECH consumption figure that found this. These
    pin the plausible range so a regression (e.g. someone removing the /1000)
    would fail loudly instead of silently producing a 1000x-inflated cost."""

    def test_real_vehicles_land_in_a_plausible_annual_range(self):
        km = annual_km_from_bev_log(DEPOT_A_BEV_LOG, num_vehicles=18, sim_duration_days=180)
        assert len(km) == 18
        # Regional/depot HGV annual mileage: comfortably below 200,000 km/a even
        # for a heavily-used vehicle, comfortably above 0 for anything that runs.
        for vehicle_id, annual_km in km.items():
            assert 0 <= annual_km < 200_000, f"{vehicle_id}: {annual_km} km/a is not a plausible truck mileage"

    def test_matches_the_dt_tech_consumption_cross_check(self):
        """Independent of annual_km_from_bev_log's own arithmetic: total energy
        divided by total distance (both from the raw file, converted here by
        hand) must land near the ~1.19 kWh/km DT-TECH figure, not near it x1000."""
        df = pd.read_csv(DEPOT_A_BEV_LOG, header=[0, 1], index_col=0)
        dt_hours = 0.25  # 15-minute resolution, confirmed via pd.infer_freq in diesel_opex.py's finding
        energy_kwh = (df[("bev0", "consumption")].astype(float) * dt_hours).sum() / 1000
        dist_km = df[("bev0", "dist")].astype(float).sum() / 1000
        assert energy_kwh / dist_km == pytest.approx(1.149, abs=0.01)


class TestFlagDefaultsToProductionBehavior:
    """diesel_opex_in_objective must default to False, and adding the two new
    fields must not change any other resolved value depot_a_base's golden test
    depends on. This does not re-run the solve - that confirmation is
    tests/golden/depot_a_base_baseline.json, unaffected because no production
    code path reads either new field yet (see diesel_opex.py's module docstring)."""

    @pytest.fixture
    def config(self):
        return MultiStageConfig.from_yaml_chain(
            [str(REPO_ROOT / "configs/base.yaml"), str(REPO_ROOT / "configs/depots/depot_a.yaml")]
        )

    def test_diesel_opex_defaults_off(self, config):
        assert config.fleet_replacement.diesel_opex_in_objective is False

    def test_diesel_opex_rate_matches_master(self, config):
        # Read from docs/parameters_matrix.csv like the test below, not pinned as a
        # literal: the literal 0.49 went stale with D26 (fuel only, 0.308 EUR/km).
        values = _master_values(
            "fleet_replacement.diesel_opex_eur_per_km",
            "fleet_replacement.diesel_maintenance_eur_per_year",
        )
        fr = config.fleet_replacement
        # D75 addendum (v3.0): the depot config scales the master fuel rate (28.3 l/100 km) by the
        # questionnaire consumption, Depot A 25.1 l/100 km, rounded to 0.0001 in configs/depots/depot_a.yaml.
        assert fr.diesel_opex_eur_per_km == pytest.approx(
            values["fleet_replacement.diesel_opex_eur_per_km"] * 25.1 / 28.3, abs=5e-4
        )  # D108 (3): rounding of the master
        assert fr.diesel_maintenance_eur_per_year == pytest.approx(
            values["fleet_replacement.diesel_maintenance_eur_per_year"]
        )

    def test_unrelated_fleet_replacement_fields_unchanged(self, config):
        """Spot-check the fields depot_a_base's golden baseline actually exercises,
        to catch the new fields accidentally shadowing or reordering an existing
        one during **fleet_replacement_cfg construction.

        The numeric fields are read from docs/parameters_matrix.csv rather than
        hard-coded. An earlier version pinned them to literals and went silently
        red when the C2 re-parameterisation of 2026-09-11 moved two of them
        (icet_max_age_years 8.0 -> 13.4, soc_buffer_frac 0.15 -> 0.05); this
        test's job is to catch shadowing, not to freeze parameter values.
        """
        fr = config.fleet_replacement
        assert fr.pathway_type == "forced"
        for key, value in _master_values(
            "fleet_replacement.icet_max_age_years",
            "fleet_replacement.soc_buffer_frac",
            "fleet_replacement.max_infeasible_day_frac",
        ).items():
            assert getattr(fr, key.split(".")[-1]) == pytest.approx(value), key


def _tiny_log(path, dist_values):
    """Two-row-header bev_log with one vehicle and a dist column, synthetic."""
    import pandas as pd

    idx = pd.date_range("2025-01-01", periods=len(dist_values), freq="15min", tz="UTC")
    df = pd.DataFrame({("bev0", "dist"): dist_values, ("bev0", "consumption"): [0.0] * len(dist_values)}, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.index.name = "time"
    df.to_csv(path)
    return path


class TestDistUnit:
    """The dist column is metres in one log and km in another, so the unit is explicit."""

    def test_km_log_is_not_divided_again(self, tmp_path):
        p = _tiny_log(tmp_path / "km.csv", [50.0, 50.0])
        km = annual_km_from_bev_log(p, num_vehicles=1, sim_duration_days=365, dist_unit="km")
        assert km["bev0"] == pytest.approx(100.0)

    def test_metre_log_is_divided(self, tmp_path):
        p = _tiny_log(tmp_path / "m.csv", [50_000.0, 50_000.0])
        km = annual_km_from_bev_log(p, num_vehicles=1, sim_duration_days=365, dist_unit="m")
        assert km["bev0"] == pytest.approx(100.0)

    def test_unknown_unit_is_rejected(self, tmp_path):
        p = _tiny_log(tmp_path / "x.csv", [1.0])
        with pytest.raises(ValueError):
            annual_km_from_bev_log(p, num_vehicles=1, sim_duration_days=365, dist_unit="miles")
