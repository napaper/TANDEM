"""building block A: exact stage-1 electrification override in fleet_state.

Pure-python (no REVOL-E-TION / Gurobi): checks that a fixed stage-1 set overrides
the greedy priority pick for stage 1 only, that it is validated, and that later
stages are unaffected.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "fleet_state_under_test",
    Path(__file__).resolve().parent.parent / "src" / "tandem" / "plan" / "fleet_state.py",
)
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)


def _score(i, margin, excluded=False):
    return fs.VehicleScore(f"bev{i}", 1.0, 1.0, 0.0, excluded, margin, margin + 0.5)


def _scores():
    # 9 feasible, distinct priority margins (bev0 best .. bev8 worst); 2 excluded.
    return [_score(i, 0.9 - 0.05 * i) for i in range(9)] + [_score(9, -1, True), _score(10, -1, True)]


def _fresh():
    return fs.FleetState(_scores(), icet_max_age_stages=2, bet_max_age_stages=2)


def test_greedy_default_picks_top_margin():
    g = _fresh()
    g.advance_stage(0, 3)
    assert g.electrified_vehicle_ids(0) == ["bev0", "bev1", "bev2"]


def test_override_picks_exact_set():
    e = _fresh()
    e.set_stage1_electrification(["bev3", "bev5", "bev8"])
    e.advance_stage(0, 3)
    assert e.electrified_vehicle_ids(0) == ["bev3", "bev5", "bev8"]


def test_override_only_affects_stage_one():
    e = _fresh()
    e.set_stage1_electrification(["bev3", "bev5", "bev8"])
    e.advance_stage(0, 3)
    e.advance_stage(1, 9)
    assert len(e.electrified_vehicle_ids(1)) == 9  # all feasible forced by stage 2


def test_override_validation():
    import pytest

    for bad in (["bev3", "bev5"], ["bev3", "bev5", "bev9"], ["bev3", "bev5", "bevX"]):
        b = _fresh()
        b.set_stage1_electrification(bad)
        with pytest.raises(ValueError):
            b.advance_stage(0, 3)


def test_none_restores_greedy():
    n = _fresh()
    n.set_stage1_electrification(["bev3", "bev5", "bev8"])
    n.set_stage1_electrification(None)
    n.advance_stage(0, 3)
    assert n.electrified_vehicle_ids(0) == ["bev0", "bev1", "bev2"]
