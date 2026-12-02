"""The C2 screen must see the same effective values as the dispatch.

Before 2026-09-12 it did not: `_apply_scenario_overrides` was applied when each
stage scenario was written, but the electrifiability screen was built from the
raw template. An override of battery capacity, charge power or the SOC window
reached the dispatch and never reached the screen, so a C2 sensitivity sweep
measured nothing and looked like a null result.

These tests pin the contract in both directions: an override that should move
the split does move it, and no override leaves everything exactly as before.

Expected splits are the ones measured in archive/docs/c2_split_sensitivitaet.md.
"""
from pathlib import Path

import pandas as pd
import pytest

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.fleet_state import build_fleet_state
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "data/processed/inputs/depot_a/scenarios/base_180d.csv"
COLUMN = "depot_a_180d"
CONFIGS = [REPO / "configs/base.yaml", REPO / "configs/depots/depot_a.yaml"]

pytestmark = pytest.mark.skipif(
    not TEMPLATE.exists(), reason="Depot A scenario template not available")


def _config(overrides=None):
    cfg = MultiStageConfig.from_yaml_chain([str(p) for p in CONFIGS])
    cfg.scenario_overrides = overrides
    return cfg


def _feasible_count(overrides=None):
    """Number of C2-feasible vehicles (C2 a, electrification class 1) the screen reports
    under these overrides. Counted from the scores, not from the priority order: since
    D37 (C) the priority order also holds class 2 (tests/test_electrification_classes.py).
    The availability mode is the one the run uses (D39, configs/base.yaml 'share')."""
    cfg = _config(overrides)
    builder = ScenarioBuilder(TEMPLATE, cfg)
    fleet = build_fleet_state(
        template=builder.effective_template(COLUMN),
        template_path=TEMPLATE,
        column=COLUMN,
        replacement_config=cfg.fleet_replacement,
        stage_duration_years=cfg.stage_duration_years,
        availability=cfg.demand_bev_log_availability,
        vehicle_start_age=cfg.vehicle_start_age,  # D25, base.yaml start_age 'distribution'
    )
    return sum(1 for s in fleet.scores.values() if not s.excluded)


def _battery(wh):
    return [{"block": "bev", "key": "size_storage_preexisting", "value": wh}]


class TestBatteryCapacityOverrideReachesTheScreen:
    """Battery capacity moves the split, so it proves the propagation works.

    Re-pinned 2026-10-05 for D35: C2 in the optimizer's view (REVOL-E-TION physics on the
    1 h grid, configs/base.yaml c2_view optimizer) and strict (c2_backup strict, no failed
    day with public DC). On the D20 log (bev_log_365d), 572 kWh, window 15 to 90 percent.
    Before D35 (lossless, 15 min) the same overrides gave 7 baseline, 5 / 6 at 400 / 500 kWh
    and 11 at 798 kWh.

    Re-pinned 2026-10-06 for D39 (availability shares, base.yaml 'share'): 400 kWh 5
    instead of 4, 500 kWh 6 instead of 5, 798 kWh 11 instead of 8. Baseline unchanged at 6.
    """

    def test_baseline_is_six_of_eighteen(self):
        assert _feasible_count() == 6

    def test_smaller_battery_shrinks_the_feasible_set(self):
        assert _feasible_count(_battery(400_000)) == 5
        assert _feasible_count(_battery(500_000)) == 6

    def test_larger_battery_grows_the_feasible_set(self):
        assert _feasible_count(_battery(798_000)) == 11

    def test_the_override_is_what_moves_it_not_the_call_path(self):
        # The no-override path must land on the same number as an explicit override
        # with the template value.
        assert _feasible_count(_battery(572_000)) == _feasible_count() == 6


def _power(w):
    return [{"block": "bev", "key": "pwr_chg_max", "value": w}]


class TestChargePowerReachesTheScreen:
    """Depot charge power moves the split at the low end and between 75 and 150 kW.

    Re-pinned 2026-10-05 for D35 (optimizer view, strict). Before D35 the split rose
    5, 6, 6, 7, 7 from 11 to 50 kW and saturated at 8 from 75 kW. In the optimizer's view
    the hourly point sampling of atbase and the charging losses change the shape: one
    step at 11 kW, flat from 22 to 75 kW, one more truck from 150 kW. This is the C2 side
    of the D23 outer loop over 50, 150 and 350 kW.

    Re-pinned 2026-10-06 for D39 (shares): 11 kW 5, flat 6 from 22 to 50 kW, 7 at 75 kW,
    8 from 150 kW. With the flags (before D39) it was 4, 6, 6, 6, 6, 6, 7, 7.
    """

    @pytest.mark.parametrize("kw,expected", [(11, 5), (22, 6), (30, 6), (44, 6), (50, 6), (75, 7),
                                             (150, 8), (350, 8)])
    def test_power_moves_the_split(self, kw, expected):
        assert _feasible_count(_power(kw * 1000)) == expected


def _bev(key, value):
    return [{"block": "bev", "key": key, "value": value}]


class TestOptimizerPhysicsReachTheScreen:
    """D35: the efficiencies, the SOC window and the public DC power come from the
    (effective) template as well, so a sensitivity override of them must move C2 the way
    it moves the dispatch. Measured 2026-10-05."""

    def test_roundtrip_efficiency(self):
        assert _feasible_count(_bev("eff_storage_roundtrip", 0.6)) == 5  # 4 before D39

    @pytest.mark.parametrize("key,value", [("soc_max", 0.7), ("soc_min", 0.35)])
    def test_soc_window(self, key, value):
        assert _feasible_count(_bev(key, value)) == 5  # 4 before D39

    def test_without_public_dc_the_strict_backup_excludes_more(self):
        # The two trucks with depot-only failure days within the 5 % need public DC.
        assert _feasible_count(_bev("pwr_ext_dc_max", 0)) == 4


class TestRawTemplateIsNotMutated:
    def test_effective_template_leaves_the_raw_one_alone(self):
        cfg = _config(_battery(400_000))
        builder = ScenarioBuilder(TEMPLATE, cfg)
        raw_before = builder.template.copy()
        builder.effective_template(COLUMN)
        pd.testing.assert_frame_equal(builder.template, raw_before)

    def test_without_overrides_effective_equals_raw(self):
        """Without overrides only the stage-independent v3.0 writer touches the template: D74 (b)
        writes the per-km BET maintenance into bev,opex_spec_dist. Every other row stays raw."""
        cfg = _config(None)
        builder = ScenarioBuilder(TEMPLATE, cfg)
        effective = builder.effective_template(COLUMN)
        written = (effective['block'] == 'bev') & (effective['key'] == 'opex_spec_dist')
        assert float(effective.loc[written, COLUMN].iloc[0]) == pytest.approx(cfg.vehicle_maintenance.bet_opex_spec_dist())
        pd.testing.assert_frame_equal(effective[~written], builder.template[~written])
