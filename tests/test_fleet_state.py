"""
Tests for fleet_state.py: fixed fleet size, single-vehicle ICET/BET replacement.
See the internal decision log C2/C3 and src/tandem/plan/fleet_state.py.

These exercise the real module logic (not tautological synthetic-dataframe checks):
- fixed fleet size across stages (no growth)
- per-vehicle powertrain monotonicity, with the age-replacement exception
- the C2 hard exclusion mask actually excludes an infeasible vehicle
- age-based replacement triggers at max age
- the forced (C3) pathway reaches 100% electrified by the final stage
"""
from pathlib import Path

import pandas as pd
import pytest

from tandem.plan.config_loader import MultiStageConfig, TechCostConfig
from tandem.plan.fleet_state import (
    BET,
    ICET,
    FleetState,
    VehicleScore,
    compute_electrification_scores,
    forced_electrification_target,
    select_and_rename_vehicles,
)


def _make_bev_log(path: Path, num_vehicles: int, num_days: int, infeasible_ids=()):
    """
    Build a synthetic two-level-header bev_log CSV, hourly resolution.

    Each day: vehicles NOT in `infeasible_ids` drive 16 h at a consumption rate that
    fits well within the test battery/charge-power assumptions below, then sit
    `atbase` for 8 h at a charge power that more than covers the day's energy.
    Vehicles in `infeasible_ids` drive 20 h at a much higher consumption rate and
    only get 4 h `atbase`, so neither range nor chargeability is ever satisfied.
    """
    hours = num_days * 24
    index = pd.date_range("2025-01-01", periods=hours, freq="1h", tz="UTC")
    hour_of_day = index.hour

    columns = [("time", "time")]
    data = {("time", "time"): index.tz_localize(None).astype(str)}
    for i in range(num_vehicles):
        vid = f"bev{i}"
        if vid in infeasible_ids:
            driving = hour_of_day < 20
            consumption = pd.Series(0.0, index=index)
            consumption[driving] = 50_000.0  # W, 20 h/day -> 1,000,000 Wh/day
            atbase = ~driving
        else:
            driving = hour_of_day < 16
            consumption = pd.Series(0.0, index=index)
            consumption[driving] = 20_000.0  # W, 16 h/day -> 320,000 Wh/day
            atbase = ~driving

        for attr, series in [
            ("atbase", pd.Series(atbase, index=index).astype(int)),
            ("dsoc", pd.Series(0.0, index=index)),
            ("consumption", consumption),
            ("atac", pd.Series(0, index=index)),
            ("atdc", pd.Series(0, index=index)),
            ("dist", pd.Series(0.0, index=index)),
        ]:
            columns.append((vid, attr))
            data[(vid, attr)] = series.values

    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(columns)
    df = df[columns]  # preserve insertion order
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


BATTERY_WH = 400_000.0
CHARGE_POWER_W = 50_000.0
MAX_INFEASIBLE_FRAC = 0.05


class TestFixedFleetSize:
    def test_calculate_fleet_size_constant_across_stages(self):
        config = MultiStageConfig(
            stages=[2025, 2030, 2035, 2040, 2045, 2050],
            stage_duration_years=5,
            tech_costs={"pv": TechCostConfig(2025, 1000, 0.05)},
            demand_base_year=2025,
            demand_base_num_vehicles=18,
            demand_annual_growth_rate=0.02,
            emissions_pathway_type="none",
            emissions_base_year=2025,
            emissions_base_limit_kg=500000,
            emissions_final_year=2050,
            emissions_final_limit_kg=100000,
            wacc=0.035,
            investable_blocks=[],
            demand_blocks=[],
            revoletion_settings_path=Path("."),
            revoletion_results_base_dir=Path("."),
            stage_scenarios_dir=Path("."),
            summary_output_dir=Path("."),
        )
        sizes = [config.calculate_fleet_size(year) for year in config.stages]
        assert sizes == [18] * 6, "fleet size must stay fixed at the depot size across all stages"

    def test_calculate_fleet_size_rejects_year_before_base(self):
        config = MultiStageConfig(
            stages=[2025],
            stage_duration_years=5,
            tech_costs={},
            demand_base_year=2025,
            demand_base_num_vehicles=18,
            demand_annual_growth_rate=0.0,
            emissions_pathway_type="none",
            emissions_base_year=2025,
            emissions_base_limit_kg=500000,
            emissions_final_year=2050,
            emissions_final_limit_kg=100000,
            wacc=0.035,
            investable_blocks=[],
            demand_blocks=[],
            revoletion_settings_path=Path("."),
            revoletion_results_base_dir=Path("."),
            stage_scenarios_dir=Path("."),
            summary_output_dir=Path("."),
        )
        with pytest.raises(ValueError):
            config.calculate_fleet_size(2020)


class TestElectrificationScoreExclusion:
    def test_feasible_vehicle_not_excluded(self, tmp_path):
        log_path = tmp_path / "bev_log.csv"
        _make_bev_log(log_path, num_vehicles=2, num_days=10, infeasible_ids=("bev1",))

        scores = compute_electrification_scores(
            bev_log_path=log_path,
            num_vehicles=2,
            usable_battery_capacity_wh=BATTERY_WH,
            depot_charge_power_w=CHARGE_POWER_W,
            max_infeasible_day_frac=MAX_INFEASIBLE_FRAC,
        )
        by_id = {s.vehicle_id: s for s in scores}
        assert by_id["bev0"].excluded is False
        assert by_id["bev0"].infeasible_day_frac == 0.0

    def test_infeasible_vehicle_hard_excluded(self, tmp_path):
        log_path = tmp_path / "bev_log.csv"
        _make_bev_log(log_path, num_vehicles=2, num_days=10, infeasible_ids=("bev1",))

        scores = compute_electrification_scores(
            bev_log_path=log_path,
            num_vehicles=2,
            usable_battery_capacity_wh=BATTERY_WH,
            depot_charge_power_w=CHARGE_POWER_W,
            max_infeasible_day_frac=MAX_INFEASIBLE_FRAC,
        )
        by_id = {s.vehicle_id: s for s in scores}
        assert by_id["bev1"].excluded is True
        assert by_id["bev1"].infeasible_day_frac == 1.0

    def test_missing_vehicle_raises(self, tmp_path):
        log_path = tmp_path / "bev_log.csv"
        _make_bev_log(log_path, num_vehicles=2, num_days=3)

        with pytest.raises(ValueError):
            compute_electrification_scores(
                bev_log_path=log_path,
                num_vehicles=3,  # bev2 does not exist
                usable_battery_capacity_wh=BATTERY_WH,
                depot_charge_power_w=CHARGE_POWER_W,
                max_infeasible_day_frac=MAX_INFEASIBLE_FRAC,
            )


def _score(vehicle_id, excluded=False, margin=0.5):
    return VehicleScore(
        vehicle_id=vehicle_id,
        range_feasible_day_frac=1.0 if not excluded else 0.0,
        charge_feasible_day_frac=1.0 if not excluded else 0.0,
        infeasible_day_frac=0.0 if not excluded else 1.0,
        excluded=excluded,
        range_margin=margin,
        charge_margin=margin,
    )


class TestFleetStateMonotonicity:
    def test_bet_never_reverts_to_icet(self):
        scores = [_score("bev0", margin=0.9), _score("bev1", margin=0.5), _score("bev2", margin=0.1)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)

        fleet.advance_stage(0, target_electrified_count=1)
        assert fleet.states["bev0"].powertrain == BET

        fleet.advance_stage(1, target_electrified_count=2)
        assert fleet.states["bev0"].powertrain == BET  # still BET
        assert fleet.states["bev1"].powertrain == BET

    def test_lowering_the_pathway_target_raises(self):
        """A decreasing target sequence means a broken pathway, and is still rejected."""
        scores = [_score("bev0", margin=0.9), _score("bev1", margin=0.5)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)
        fleet.advance_stage(0, target_electrified_count=2)
        with pytest.raises(ValueError):
            fleet.advance_stage(1, target_electrified_count=1)

    def test_age_forced_overshoot_of_the_target_is_not_an_error(self):
        """Regression for the abort of depot_a_run_c2tol_high in stage 2035.

        The C3 target is a floor. Age-triggered replacement runs first and can push
        the fleet past it, so a later stage can open with more BET vehicles than its
        own target asks for. That is the normal consequence of a replacement cycle
        shorter than two stages (D16), not a monotonicity violation. Before the fix
        this raised, and it raised inconsistently: the identical overshoot passed in
        the stage before, because the guard sat ahead of the ageing step.
        """
        scores = [_score(f"bev{i}", margin=1.0 - i / 4) for i in range(4)]
        fleet = FleetState(scores, icet_max_age_stages=2, bet_max_age_stages=100)

        # Stage 0: target 1, nobody is old enough yet -> exactly the target.
        fleet.advance_stage(0, target_electrified_count=1)
        assert fleet.electrified_count() == 1

        # Stage 1: the three remaining ICET vehicles all reach max age at once and
        # are forced to BET, overshooting the target of 2.
        fleet.advance_stage(1, target_electrified_count=2)
        assert fleet.electrified_count() == 4

        # Stage 2: opens with 4 electrified against a target of 3. Must not raise.
        snapshot = fleet.advance_stage(2, target_electrified_count=3)
        assert fleet.electrified_count() == 4
        assert all(powertrain == BET for powertrain in snapshot.values())


class TestFleetStateExclusionMask:
    def test_excluded_vehicle_never_becomes_bet(self):
        scores = [_score("bev0", margin=0.9), _score("bev1", excluded=True)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)

        fleet.advance_stage(0, target_electrified_count=1)
        assert fleet.states["bev0"].powertrain == BET
        assert fleet.states["bev1"].powertrain == ICET

    def test_target_beyond_electrifiable_ceiling_raises(self):
        """Since D17 (a) the C3 ramp is computed against the C2-feasible subset, so a
        target above the electrifiable ceiling means the wrong reference size was
        passed. Until 2026-09-30 this was silently capped; now it must fail, and the
        excluded vehicle is still never electrified (the internal decision log C2, D17)."""
        scores = [_score("bev0", margin=0.9), _score("bev1", excluded=True)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)

        with pytest.raises(ValueError, match="D17"):
            fleet.advance_stage(0, target_electrified_count=2)
        assert fleet.states["bev1"].powertrain == ICET

    def test_electrifiable_count_excludes_c2_masked_vehicles(self):
        scores = [_score("bev0", margin=0.9), _score("bev1", excluded=True), _score("bev2", margin=0.5)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)
        assert fleet.fleet_size == 3
        assert fleet.electrifiable_count == 2


class TestFleetStateAgeReplacement:
    def test_icet_forced_to_bet_at_max_age(self):
        scores = [_score("bev0", margin=0.9), _score("bev1", margin=0.5)]
        fleet = FleetState(scores, icet_max_age_stages=2, bet_max_age_stages=100)

        # Stage 0: no target electrification requested, but bev0/bev1 both age by 1.
        fleet.advance_stage(0, target_electrified_count=0)
        assert fleet.states["bev1"].powertrain == ICET

        # Stage 1: bev1 reaches age 2 == icet_max_age_stages -> forced to BET.
        fleet.advance_stage(1, target_electrified_count=0)
        assert fleet.states["bev1"].powertrain == BET

    def test_age_replacement_of_excluded_vehicle_renews_as_icet(self):
        """C2 hard exclusion means 'never BET' - an excluded vehicle at max age is
        replaced by another ICET (age resets), not forced to BET."""
        scores = [_score("bev0", excluded=True)]
        fleet = FleetState(scores, icet_max_age_stages=1, bet_max_age_stages=100)
        fleet.advance_stage(0, target_electrified_count=0)
        assert fleet.states["bev0"].powertrain == ICET
        assert fleet.states["bev0"].age_stages == 0

    def test_bet_renewal_resets_age_without_reverting(self):
        scores = [_score("bev0", margin=0.9)]
        fleet = FleetState(scores, icet_max_age_stages=1, bet_max_age_stages=2)

        fleet.advance_stage(0, target_electrified_count=1)  # ICET ages out -> BET, age=0
        assert fleet.states["bev0"].powertrain == BET
        assert fleet.states["bev0"].age_stages == 0

        fleet.advance_stage(1, target_electrified_count=1)  # BET age=1
        assert fleet.states["bev0"].powertrain == BET
        assert fleet.states["bev0"].age_stages == 1

        fleet.advance_stage(2, target_electrified_count=1)  # BET age=2 == max -> renewed
        assert fleet.states["bev0"].powertrain == BET
        assert fleet.states["bev0"].age_stages == 0


class TestForcedElectrificationPathway:
    def test_reaches_100_percent_by_final_stage(self):
        num_stages = 6
        fleet_size = 18
        targets = [
            forced_electrification_target(i, num_stages, fleet_size) for i in range(num_stages)
        ]
        assert targets == [3, 6, 9, 12, 15, 18]
        assert targets[-1] == fleet_size

    def test_full_pathway_via_fleet_state(self):
        fleet_size = 18
        scores = [_score(f"bev{i}", margin=1.0 - i / fleet_size) for i in range(fleet_size)]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)

        num_stages = 6
        for stage_index in range(num_stages):
            target = forced_electrification_target(stage_index, num_stages, fleet_size)
            fleet.advance_stage(stage_index, target)

        assert fleet.electrified_count() == fleet_size

    def test_ramp_against_depot_chargeable_subset(self):
        """D17 (a): Depot A's 9 C2-feasible vehicles give the ramp stated in the
        decision, which needs half-up rounding (half-to-even would give 4 at k=3)."""
        targets = [forced_electrification_target(i, 6, 9) for i in range(6)]
        assert targets == [2, 3, 5, 6, 8, 9]

    def test_depot_a_shape_reaches_subset_without_raising(self):
        """18 vehicles, 9 excluded: the subset ramp reaches all 9 feasible and never
        hits the C2 ceiling."""
        scores = [_score(f"bev{i}", margin=1.0 - i / 18) for i in range(9)] + [
            _score(f"bev{i}", excluded=True) for i in range(9, 18)
        ]
        fleet = FleetState(scores, icet_max_age_stages=100, bet_max_age_stages=100)
        for stage_index in range(6):
            fleet.advance_stage(
                stage_index, forced_electrification_target(stage_index, 6, fleet.electrifiable_count)
            )
        assert fleet.electrified_count() == 9
        assert fleet.history[0] and sum(v == BET for v in fleet.history[0].values()) == 2


class TestSelectAndRenameVehicles:
    def test_round_trip_selects_and_renames(self, tmp_path):
        log_path = tmp_path / "bev_log.csv"
        _make_bev_log(log_path, num_vehicles=5, num_days=2)
        out_path = tmp_path / "bev_log_stage.csv"

        select_and_rename_vehicles(log_path, out_path, ["bev3", "bev1"])

        result = pd.read_csv(out_path, header=[0, 1])
        vehicle_ids = sorted(set(result.columns.get_level_values(0)) - {"time"})
        assert vehicle_ids == ["bev0", "bev1"]

        original = pd.read_csv(log_path, header=[0, 1])
        pd.testing.assert_series_equal(
            result[("bev0", "consumption")], original[("bev3", "consumption")], check_names=False
        )
        pd.testing.assert_series_equal(
            result[("bev1", "consumption")], original[("bev1", "consumption")], check_names=False
        )

    def test_missing_vehicle_raises(self, tmp_path):
        log_path = tmp_path / "bev_log.csv"
        _make_bev_log(log_path, num_vehicles=2, num_days=2)
        out_path = tmp_path / "out.csv"
        with pytest.raises(ValueError):
            select_and_rename_vehicles(log_path, out_path, ["bev5"])
