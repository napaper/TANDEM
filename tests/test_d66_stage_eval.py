"""D66 / D85 / D87: the stage-cost evaluator of the timing DP without a solver.

What is pinned here: the cache key covers stage, BET set, inheritance and config chain; the
inheritance holds exactly what the next stage scenario reads (a stage built from the reduced
inheritance equals one built from the full stage result); the cached and parallel evaluation; the
mapping from a count state to concrete trucks; the C3 switch of PathFleetState for space B without
the C3 floor (D87 (3) a). Stage results here are SYNTHETIC numbers, not model values."""

import json
import math
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.d66_support import base_config, depot_trucks, load_fixture, max_age_stages, num_stages
from tests.test_d66_groups import _toy
from tests.test_d66_path_fleet import _reference_path, _scores, _state
from tandem.plan.fleet_state import BET, ICET, FleetState
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.path_fleet import PathFleetState
from tandem.plan.timing.stage_eval import (CachedStageEvaluator, StageRequest, group_batch_evaluator,
                                           inheritance_digest, inheritance_from_result, linked_result_keys,
                                           lp_key, set_stage_snapshot, trucks_from_optimizer)

INVESTABLE = [SimpleNamespace(name="pv"), SimpleNamespace(name="ess"), SimpleNamespace(name="grid")]
CONFIG = SimpleNamespace(investable_blocks=INVESTABLE)


def _result(**over):
    """A synthetic parsed stage result with linked sizes and many fields the next stage never reads."""
    r = {"status": "successful", "npv_discounted": -1.0e6, "npv_discounted_tco": -2.0e6,
         "pv_size_total": 120_000.0, "ess_size_total": 0.0, "grid_size_total": None,
         "grid_size_g2s": 300_000.0, "grid_size_s2g": 300_000.0, "pv_size_invest": 5.0,
         "charging_park": {"points": {"50.0": 4, "150.0": 1}, "capex_eur": 123.0, "dedicated": ["bev1"]},
         "co2_sim_kg": 1.0, "vehicles": [{"id": "bev0"}]}
    r.update(over)
    return r


# --- inheritance and cache key --------------------------------------------------------------


def test_linked_keys_follow_the_investable_blocks():
    assert linked_result_keys(CONFIG) == ("pv_size_total", "ess_size_total", "grid_size_total",
                                          "grid_size_g2s", "grid_size_s2g")


def test_inheritance_is_what_the_next_stage_reads():
    inh = inheritance_from_result(_result(), CONFIG)
    assert inh == {"pv_size_total": 120_000.0, "ess_size_total": 0.0, "grid_size_total": None,
                   "grid_size_g2s": 300_000.0, "grid_size_s2g": 300_000.0,
                   "charging_park": {"points": {"150.0": 1, "50.0": 4}}}
    assert inheritance_from_result(_result(charging_park=None), CONFIG)["charging_park"] is None
    import numpy as np
    assert inheritance_from_result(_result(pv_size_total=np.float64(120_000.0)), CONFIG) == inh


def test_cache_key_covers_the_inheritance():
    inh = inheritance_from_result(_result(), CONFIG)
    bets = ("bev1", "bev2")
    k = lp_key(2030, bets, inh, "chain")
    assert k == lp_key(2030, ("bev2", "bev1"), dict(reversed(list(inh.items()))), "chain")
    for field, value in (("pv_size_total", 120_001.0), ("ess_size_total", 1.0), ("grid_size_g2s", 1.0),
                         ("grid_size_s2g", 1.0)):
        assert lp_key(2030, bets, {**inh, field: value}, "chain") != k, field
    assert lp_key(2030, bets, {**inh, "charging_park": {"points": {"50.0": 5, "150.0": 1}}}, "chain") != k
    assert lp_key(2030, bets, {**inh, "charging_park": None}, "chain") != k
    assert lp_key(2030, bets, None, "chain") != k
    assert lp_key(2035, bets, inh, "chain") != k
    assert lp_key(2030, ("bev1",), inh, "chain") != k
    assert lp_key(2030, bets, inh, "other chain") != k
    assert inheritance_digest(inh) == inheritance_digest(json.loads(json.dumps(inh)))


def test_stage_request_needs_inheritance_after_stage_zero():
    with pytest.raises(ValueError, match="inheritance"):
        StageRequest(1, 2030, ("bev1",), None)
    with pytest.raises(ValueError, match="no inheritance"):
        StageRequest(0, 2025, ("bev1",), {"pv_size_total": 1.0})
    assert StageRequest(0, 2025, ("bev2", "bev10", "bev1"), None).bet_ids == ("bev1", "bev2", "bev10")


def test_reduced_inheritance_builds_the_same_stage_scenario(tmp_path):
    """Drift guard: if ScenarioBuilder starts to read another field of the previous stage, a stage
    built from the reduced inheritance would differ from the production one built from the full
    result."""
    from tests.test_d48_cost_paths import COL, TEMPLATE_ROWS, _config
    from tandem.plan.scenario_builder import ScenarioBuilder

    template = tmp_path / "depot" / "scenarios" / "base.csv"
    template.parent.mkdir(parents=True, exist_ok=True)
    rows = TEMPLATE_ROWS + [("grid", "size_g2s_preexisting", "250000"), ("grid", "size_s2g_preexisting", "250000"),
                           ("grid", "invest_g2s", "True"), ("grid", "size_g2s_max", "None"),
                           ("grid", "invest_s2g", "equal"), ("grid", "size_s2g_max", "None")]
    pd.DataFrame(rows, columns=["block", "key", COL]).to_csv(template, index=False)
    cfg = _config(tmp_path)
    full = _result(charging_park=None)
    out = {}
    for label, prev in (("full", full), ("reduced", inheritance_from_result(full, cfg))):
        builder = ScenarioBuilder(template, cfg)
        path = builder.create_stage_scenario(2030, tmp_path / f"{label}.csv", previous_stage_results=prev,
                                             scenario_column=COL)
        out[label] = pd.read_csv(path, dtype=object, keep_default_na=False)
    pd.testing.assert_frame_equal(out["full"], out["reduced"])
    row = out["reduced"][(out["reduced"]["block"] == "pv") & (out["reduced"]["key"] == "size_block_preexisting")]
    assert float(row[COL].iloc[0]) == 120_000.0


# --- cached and parallel evaluation ---------------------------------------------------------


class FakeSolver:
    def __init__(self, fail_on=None, delay=0.0):
        self.calls = []
        self.lock = threading.Lock()
        self.fail_on = fail_on
        self.delay = delay

    def __call__(self, req, key):
        with self.lock:
            self.calls.append(key)
        time.sleep(self.delay)
        if self.fail_on is not None and req.bet_ids == self.fail_on:
            raise RuntimeError("solver crashed")
        pv = 1000.0 * len(req.bet_ids) + (0.0 if req.inheritance is None else req.inheritance["pv_size_total"])
        result = _result(pv_size_total=pv, npv_discounted_tco=-pv)
        return {"status": "successful", "npv_discounted_tco": -pv, "result": result}


def _reqs():
    inh = inheritance_from_result(_result(), CONFIG)
    return [StageRequest(0, 2025, ("bev1",), None), StageRequest(0, 2025, ("bev1", "bev2"), None),
            StageRequest(1, 2030, ("bev1", "bev2"), inh),
            StageRequest(1, 2030, ("bev1", "bev2"), {**inh, "pv_size_total": 7.0})]


def test_evaluator_caches_by_key_and_on_disk(tmp_path):
    solver = FakeSolver()
    ev = CachedStageEvaluator(solver, tmp_path / "cache", chain="c", config=CONFIG, workers=1)
    recs = ev.evaluate_many(_reqs() + _reqs()[:2])
    assert len(recs) == 6 and len(solver.calls) == 4  # the inheritance makes the last two distinct
    assert recs[0]["cost_eur"] == pytest.approx(1000.0)
    assert recs[2]["cost_eur"] != recs[3]["cost_eur"]
    assert recs[2]["outputs"]["pv_size_total"] == pytest.approx(2000.0 + 120_000.0)
    again = CachedStageEvaluator(FakeSolver(), tmp_path / "cache", chain="c", config=CONFIG, workers=1)
    assert again.evaluate_many(_reqs()) == recs[:4]
    other = CachedStageEvaluator(solver2 := FakeSolver(), tmp_path / "cache", chain="d", config=CONFIG, workers=1)
    other.evaluate_many(_reqs()[:1])
    assert len(solver2.calls) == 1  # another config chain never reads this cache


def test_parallel_evaluation_gives_the_serial_result(tmp_path):
    serial = CachedStageEvaluator(FakeSolver(), tmp_path / "a", chain="c", config=CONFIG, workers=1)
    parallel = CachedStageEvaluator(FakeSolver(delay=0.05), tmp_path / "b", chain="c", config=CONFIG, workers=4)
    started = time.time()
    p = parallel.evaluate_many(_reqs())
    assert time.time() - started < 4 * 0.05 + 0.15  # the four solves overlap
    s = serial.evaluate_many(_reqs())
    assert [r["cost_eur"] for r in p] == [r["cost_eur"] for r in s]
    assert [r["key"] for r in p] == [r["key"] for r in s]


def test_a_crashed_solve_is_reported_and_not_cached(tmp_path):
    solver = FakeSolver(fail_on=("bev1",))
    ev = CachedStageEvaluator(solver, tmp_path / "cache", chain="c", config=CONFIG, workers=2)
    recs = ev.evaluate_many(_reqs()[:2])
    assert recs[0]["status"] == "error" and recs[0]["cost_eur"] is None
    assert recs[1]["status"] == "successful"
    assert not (tmp_path / "cache" / f"{recs[0]['key']}.json").exists()


def test_group_batch_evaluator_maps_counts_to_the_oldest_trucks(tmp_path):
    gs = build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc")
    solver = FakeSolver()
    ev = CachedStageEvaluator(solver, tmp_path / "cache", chain="c", config=CONFIG, workers=1)
    batch = group_batch_evaluator(gs, [2025, 2030, 2035], ev)
    inh = inheritance_from_result(_result(), CONFIG)
    out = batch([(0, (2, 1), None), (1, (2, 1), inh)])
    assert out[0][0] == pytest.approx(3000.0)
    assert out[1][1]["pv_size_total"] == pytest.approx(3000.0 + 120_000.0)
    # group 1 oldest first bev3, bev2; group 2 tie on age, higher km first: bev5
    assert set(ev.last_requests[0].bet_ids) == {"bev3", "bev2", "bev5"}


def test_failed_stage_is_infinite_cost_for_the_dp(tmp_path):
    gs = build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc")
    ev = CachedStageEvaluator(FakeSolver(fail_on=("bev3",)), tmp_path / "cache", chain="c", config=CONFIG,
                              workers=1)
    out = group_batch_evaluator(gs, [2025, 2030, 2035], ev)([(0, (1, 0), None)])
    assert out[0][0] == math.inf


# --- fleet snapshot and PathFleetState ------------------------------------------------------


def _production_state(depot="depot_a"):
    trucks = depot_trucks(depot)
    data = load_fixture()["depots"][depot]
    cfg = base_config()
    return FleetState(_scores(trucks), max_age_stages(float(cfg["fleet_replacement"]["icet_max_age_years"])),
                      max_age_stages(float(data["bev_ls_years"])), scope=cfg["fleet_replacement"]["electrification_scope"],
                      first_replacement_stage={t.vehicle_id: t.due_stage for t in trucks}), trucks


def test_snapshot_sets_exactly_the_state_trucks():
    fs, trucks = _production_state()
    set_stage_snapshot(fs, 2, ["bev10", "bev2"])
    assert fs.electrified_vehicle_ids(2) == ["bev2", "bev10"]
    assert fs.history[2] == {t.vehicle_id: (BET if t.vehicle_id in ("bev2", "bev10") else ICET) for t in trucks}
    assert fs.electrified_count() == 2
    with pytest.raises(ValueError, match="scope"):
        set_stage_snapshot(fs, 2, ["bev3"])  # class 3 stays diesel


def test_b_without_c3_floor_ignores_the_ramp_target():
    path = {v: 5 for v in _reference_path("depot_a")}
    fs, _, _ = _state("depot_a", path, "B")
    with pytest.raises(ValueError, match="C3"):
        fs.advance_stage(0, 2)
    prod, _ = _production_state()
    free = PathFleetState.from_fleet_state(prod, path, "B", num_stages(), check_c3_target=False)
    for t in range(num_stages()):
        free.advance_stage(t, 11)  # the ramp target the production chain passes, not a bound here
    assert free.electrified_count() == 11
    with pytest.raises(ValueError, match="space A"):
        PathFleetState.from_fleet_state(prod, _reference_path("depot_a"), "A", num_stages(), check_c3_target=False)


def test_from_fleet_state_copies_the_production_rules():
    prod, trucks = _production_state()
    ps = PathFleetState.from_fleet_state(prod, _reference_path("depot_a"), "A", num_stages())
    assert ps.first_replacement_stage == prod.first_replacement_stage
    assert ps.icet_max_age_stages == prod.icet_max_age_stages
    assert ps.bet_max_age_stages == prod.bet_max_age_stages
    assert ps.electrifiable_count == prod.electrifiable_count
    prod.advance_stage(0, 2)
    with pytest.raises(ValueError, match="advanced"):
        PathFleetState.from_fleet_state(prod, _reference_path("depot_a"), "A", num_stages())


def test_trucks_from_optimizer_reads_the_production_state():
    prod, trucks = _production_state()
    km = {t.vehicle_id: t.annual_km for t in trucks}
    from tandem.plan.config_loader import VehicleStartAgeConfig
    opt = SimpleNamespace(fleet_state=prod, _vehicle_km=km,
                          config=SimpleNamespace(vehicle_start_age=VehicleStartAgeConfig.from_dict(
                              base_config()["vehicle_start_age"])))
    got = trucks_from_optimizer(opt)
    assert got == trucks
