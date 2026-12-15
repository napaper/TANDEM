"""D37 option (C) (the internal decision log, decided 2026-10-05): electrification classes.

Class 1: C2 (a), depot-only failed driving days within max_infeasible_day_frac and no
failed day with the public DC the log offers. Class 2: not class 1, but no failed day
with public DC. Class 3: the rest, with the share of driving days that would need an
adapted tour. With fleet_replacement.electrification_scope 'public' the C3 ramp runs
over classes 1 and 2, class 1 first, class 3 is never electrified and reported per
stage. 'depot' is the pre-D37 behaviour, 'adaptation' is option (B), reserved.

Synthetic trucks on an hourly log, numbers chosen for hand-checkable arithmetic (the
template of tests/test_c2_optimizer_view.py: 100 kWh, window 15 to 90 percent, 10 kW
depot at 0.81 into the cell, public DC 50 kW at 0.9 into the cell).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tandem.plan.config_loader import FleetReplacementConfig, MultiStageConfig
from tandem.plan.fleet_state import (
    BET,
    ICET,
    FleetState,
    OptimizerVehiclePhysics,
    VehicleScore,
    build_fleet_state,
    compute_electrification_scores_optimizer_view,
)
from tests.test_c2_optimizer_view import _set, _template, _write_log

REPO = Path(__file__).resolve().parents[1]
DAYS = 20


def _truck(long_days, with_dc, small_kwh=20.0):
    """A small 20 kWh trip every day, plus on each of `long_days` two 40 kWh trips
    (88.9 kWh in the cell, more than the 75 kWh window) with a one-hour stop away from
    the depot between them, where public DC is offered if `with_dc`."""
    n = DAYS * 24
    cons = np.zeros(n)
    for d in range(DAYS):
        cons[d * 24 + 8] = small_kwh * 1000
    atdc = np.zeros(n, dtype=bool)
    away = np.zeros(n, dtype=bool)
    for d in long_days:
        cons[d * 24 + 8] = 0.0
        cons[d * 24 + 8 : d * 24 + 12] = 10_000
        cons[d * 24 + 13 : d * 24 + 17] = 10_000
        away[d * 24 + 12] = True
        atdc[d * 24 + 12] = with_dc
    atbase = (cons == 0) & ~away
    return {"consumption": cons, "atbase": atbase, "atdc": atdc}


TRUCKS = [
    _truck([], False),  # bev0: class 1, never fails
    _truck([3], True),  # bev1: class 1, 1 depot-only failure of 20 = 5 %, DC rescues
    _truck([3, 9], True),  # bev2: class 2, 2 of 20 = 10 % depot-only, DC rescues
    _truck([3], False),  # bev3: class 3, 1 of 20 days needs an adapted tour
    _truck([3, 9, 15], False),  # bev4: class 3, 3 of 20
]


def _template_n(n):
    return _set(_set(_template(), "bev", "num", n), "scenario", "sim_duration", DAYS)


@pytest.fixture
def scores(tmp_path):
    log = _write_log(tmp_path / "timeseries" / "bev_log.csv", TRUCKS, days=DAYS)
    physics = OptimizerVehiclePhysics.from_template(_template_n(len(TRUCKS)), "synthetic")
    return compute_electrification_scores_optimizer_view(log, len(TRUCKS), physics, 0.05, backup="strict")


class TestClasses:
    def test_classes_and_adaptation_shares(self, scores):
        assert [s.electrification_class for s in scores] == [1, 1, 2, 3, 3]
        assert [s.driving_days for s in scores] == [DAYS] * 5
        assert [s.adaptation_day_frac for s in scores] == pytest.approx([0, 0, 0, 1 / 20, 3 / 20])
        # class 1 is exactly C2 (a)
        assert [not s.excluded for s in scores] == [True, True, False, False, False]

    def test_no_classes_without_the_strict_backup(self, tmp_path):
        log = _write_log(tmp_path / "timeseries" / "bev_log.csv", TRUCKS, days=DAYS)
        physics = OptimizerVehiclePhysics.from_template(_template_n(len(TRUCKS)), "synthetic")
        scores = compute_electrification_scores_optimizer_view(log, len(TRUCKS), physics, 0.05)
        assert all(s.electrification_class is None and s.adaptation_day_frac is None for s in scores)


def _score(vid, cls, margin, frac=0.0):
    return VehicleScore(
        vehicle_id=vid,
        range_feasible_day_frac=1.0,
        charge_feasible_day_frac=1.0,
        infeasible_day_frac=0.0,
        excluded=cls != 1,
        range_margin=margin,
        charge_margin=margin,
        electrification_class=cls,
        adaptation_day_frac=frac,
    )


class TestScope:
    SCORES = [
        _score("bev0", 2, 0.9),
        _score("bev1", 1, 0.2),
        _score("bev2", 3, 0.8, 0.1),
        _score("bev3", 1, 0.5),
        _score("bev4", 2, 0.4),
        _score("bev5", 3, 0.7, 0.3),
    ]

    def test_depot_scope_is_the_c2_mask(self):
        state = FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="depot")
        assert state._priority_order == ["bev3", "bev1"]

    def test_public_scope_class_1_before_class_2_each_by_margin(self):
        state = FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public")
        assert state._priority_order == ["bev3", "bev1", "bev0", "bev4"]
        assert state.electrifiable_count == 4

    def test_ramp_and_age_replacement_never_touch_class_3(self):
        state = FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public")
        snap = state.advance_stage(0, 3)
        assert {v for v, p in snap.items() if p == BET} == {"bev3", "bev1", "bev0"}
        snap = state.advance_stage(1, 4)  # every ICET ages out here
        assert {v for v, p in snap.items() if p == BET} == {"bev0", "bev1", "bev3", "bev4"}
        assert snap["bev2"] == snap["bev5"] == ICET

    def test_class_report(self):
        state = FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public")
        state.advance_stage(0, 3)
        report = state.class_report(0)
        assert report["class_1"] == {"available": 2, "electrified": 2}
        assert report["class_2"] == {"available": 2, "electrified": 1}
        assert report["class_3"]["available"] == 2 and report["class_3"]["electrified"] == 0
        assert report["class_3"]["adaptation_day_frac_median"] == pytest.approx(0.2)
        assert report["class_3"]["adaptation_day_frac_max"] == pytest.approx(0.3)
        assert report["scope"] == "public"
        json.dumps(report)  # goes into multi_stage_results.json

    def test_no_report_without_classes(self):
        legacy = [VehicleScore("bev0", 1, 1, 0, False, 0.5, 0.5)]
        state = FleetState(legacy, icet_max_age_stages=2, bet_max_age_stages=2)
        state.advance_stage(0, 1)
        assert state.class_report(0) is None

    def test_public_scope_needs_classes(self):
        legacy = [VehicleScore("bev0", 1, 1, 0, False, 0.5, 0.5)]
        with pytest.raises(ValueError, match="classes"):
            FleetState(legacy, icet_max_age_stages=2, bet_max_age_stages=2, scope="public")

    def test_adaptation_is_reserved_for_option_b(self):
        with pytest.raises(NotImplementedError, match="D37"):
            FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="adaptation")

    def test_unknown_scope(self):
        with pytest.raises(ValueError):
            FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="all")


class TestBuildFleetState:
    def _build(self, tmp_path, **cfg):
        template_path = tmp_path / "scenarios" / "t.csv"
        _write_log(tmp_path / "timeseries" / "bev_log.csv", TRUCKS, days=DAYS)
        config = FleetReplacementConfig(soc_mode="continuous", c2_view="optimizer", **cfg)
        return build_fleet_state(_template_n(len(TRUCKS)), template_path, "synthetic", config, 5)

    def test_public(self, tmp_path):
        state = self._build(tmp_path, c2_backup="strict", electrification_scope="public")
        assert state.electrifiable_count == 3
        assert state._priority_order[-1] == "bev2"

    def test_depot_default_unchanged(self, tmp_path):
        state = self._build(tmp_path, c2_backup="strict")
        assert state.scope == "depot" and state.electrifiable_count == 2

    def test_public_needs_strict(self, tmp_path):
        with pytest.raises(ValueError, match="strict"):
            self._build(tmp_path, c2_backup="none", electrification_scope="public")

    def test_adaptation_raises(self, tmp_path):
        with pytest.raises(NotImplementedError, match="D37"):
            self._build(tmp_path, c2_backup="strict", electrification_scope="adaptation")


class TestConfig:
    def test_dataclass_defaults_are_the_old_behaviour(self):
        assert FleetReplacementConfig().electrification_scope == "depot"

    def test_base_yaml_selects_public_and_shares(self):
        cfg = MultiStageConfig.from_yaml_chain(
            [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml")]
        )
        assert cfg.fleet_replacement.electrification_scope == "public"
        assert cfg.demand_bev_log_availability == "share"

    @pytest.mark.parametrize(
        "yaml_text",
        [
            "fleet_replacement:\n  electrification_scope: everything\n",
            "fleet_replacement:\n  c2_backup: none\n",  # public needs strict
            "demand:\n  bev_log_availability: minutes\n",
        ],
    )
    def test_inconsistent_settings_rejected(self, tmp_path, yaml_text):
        p = tmp_path / "bad.yaml"
        p.write_text(yaml_text, encoding="utf-8")
        with pytest.raises(ValueError):
            MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(p)])

    def test_legacy_c2_view_needs_flag_availability(self, tmp_path):
        p = tmp_path / "legacy.yaml"
        p.write_text(
            "fleet_replacement:\n  c2_view: legacy\n  c2_backup: none\n  electrification_scope: depot\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="D39"):
            MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(p)])
        p.write_text(
            "fleet_replacement:\n  c2_view: legacy\n  c2_backup: none\n"
            "  electrification_scope: depot\ndemand:\n  bev_log_availability: flag\n",
            encoding="utf-8",
        )
        cfg = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(p)])
        assert cfg.demand_bev_log_availability == "flag"
