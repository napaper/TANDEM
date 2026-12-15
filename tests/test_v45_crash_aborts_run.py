"""v4.5, D132 (a): a stage LP that still ends with REVOL-E-TION status 'failed' after the one retry of v4.4
stops the run with a clear message (stage, fleet state, LP key, status folder) instead of standing as an
infeasible node (cost infinity) in the DP. The LP verdict 'infeasible' stays an infeasible node. A crash is
never cached, so a resume after the stop solves exactly that LP again.

Stub solvers and stub chains, no solver."""

import json
import math
from types import SimpleNamespace

import pytest

CONFIG = SimpleNamespace(investable_blocks=[])


def _solver(statuses, calls):
    def solve(req, key):
        status = statuses[len(calls)] if len(calls) < len(statuses) else "successful"
        calls.append(key)
        cost = -2.0e6 if status == "successful" else None
        return {
            "status": status,
            "npv_discounted_tco": cost,
            "result": {"status": status},
            "status_dir": f"/work/revoletion/{key}/261112_173922_scenario_stage_2035",
        }

    return solve


def _req():
    from tandem.plan.timing.stage_eval import StageRequest

    return StageRequest(2, 2035, ("bev3", "bev1"), {"pv_size_total": 1.0, "charging_park": None})


# --- grid, validation LPs (CachedStageEvaluator) ---------------------------------------------------


def test_a_crash_after_the_retry_stops_the_run_with_stage_fleet_key_and_folder(tmp_path):
    from tandem.plan.timing.stage_eval import CachedStageEvaluator, StageCrashError

    calls = []
    ev = CachedStageEvaluator(_solver(["failed"], calls), tmp_path / "cache", chain="c", config=CONFIG)
    req = _req()
    with pytest.raises(StageCrashError) as info:
        ev.evaluate(req)
    msg = str(info.value)
    key = req.key("c")
    assert "2035" in msg and "stage 2" in msg
    assert key in msg and "bev1" in msg and "bev3" in msg
    assert f"/work/revoletion/{key}/261112_173922_scenario_stage_2035" in msg
    assert "D132" in msg
    assert not list(ev.cache_dir.glob("*.json"))


def test_a_crash_inside_a_batch_propagates_also_with_workers(tmp_path):
    from tandem.plan.timing.stage_eval import CachedStageEvaluator, StageCrashError, StageRequest

    calls = []
    ev = CachedStageEvaluator(_solver(["failed"] * 10, calls), tmp_path / "cache", chain="c", config=CONFIG, workers=2)
    reqs = [StageRequest(0, 2025, (f"bev{i}",), None) for i in range(4)]
    with pytest.raises(StageCrashError):
        ev.evaluate_many(reqs)


def test_infeasible_stays_an_infinite_node_and_the_run_goes_on(tmp_path):
    from tandem.plan.timing.stage_eval import CachedStageEvaluator

    calls = []
    ev = CachedStageEvaluator(_solver(["infeasible"], calls), tmp_path / "cache", chain="c", config=CONFIG)
    rec = ev.evaluate(_req())
    cost = rec["cost_eur"] if rec.get("cost_eur") is not None else math.inf
    assert rec["status"] == "infeasible" and cost == math.inf
    assert len(list(ev.cache_dir.glob("*.json"))) == 1  # the verdict is cached


def test_a_resume_after_the_stop_solves_the_crashed_lp_again(tmp_path):
    from tandem.plan.timing.stage_eval import CachedStageEvaluator, StageCrashError

    calls = []
    ev = CachedStageEvaluator(_solver(["failed"], calls), tmp_path / "cache", chain="c", config=CONFIG)
    with pytest.raises(StageCrashError):
        ev.evaluate(_req())
    resumed = CachedStageEvaluator(_solver(["successful"], calls2 := []), tmp_path / "cache", chain="c", config=CONFIG)
    rec = resumed.evaluate(_req())
    assert len(calls2) == 1 and rec["status"] == "successful"
    assert rec["cost_eur"] == pytest.approx(2.0e6)


# --- reference and policy chains (run_chain), coupled and decoupled ------------------------------


def _chain_stub(monkeypatch, tmp_path, error, status):
    """run_chain with a stub optimizer whose optimize() ends like SequentialStageOptimizer on a stage that
    did not solve (error dict, stage_results up to the failed stage)."""
    from tandem.plan.timing import stage_eval as se
    import tandem.plan.config_loader as cl
    import tandem.plan.sequential_optimizer as so

    config = SimpleNamespace(stages=[2025, 2030], investable_blocks=[])

    class FakeOpt:
        def __init__(self, cfg, scenario, folder, run_name):
            self.revoletion_output_dir = folder / "revoletion"
            self.stage_results = {
                2025: {"status": "successful", "npv_discounted_tco": -1.0},
                2030: {
                    "status": status,
                    "npv_discounted_tco": None,
                    "result_dir": str(self.revoletion_output_dir / "x_stage_2030"),
                },
            }
            self.fleet_state = SimpleNamespace(electrified_vehicle_ids=lambda i: ["bev1"], bet_purchases={})

        def optimize(self):
            return {"error": error, "stage_status": status, "infeasible_year": 2030}

    monkeypatch.setattr(cl.MultiStageConfig, "from_yaml_chain", staticmethod(lambda paths: config))
    monkeypatch.setattr(so, "SequentialStageOptimizer", FakeOpt)
    monkeypatch.setattr(se, "_check_tco_chain", lambda c: None)
    monkeypatch.setattr(se, "link_timeseries", lambda s, f: None)
    monkeypatch.setattr(se, "unlink_timeseries", lambda f: None)
    return se


def test_a_crashed_chain_stage_stops_the_run_and_is_not_cached(tmp_path, monkeypatch):
    se = _chain_stub(monkeypatch, tmp_path, "failed_stage", "failed")
    folder = tmp_path / "reference_chain"
    with pytest.raises(se.StageCrashError) as info:
        se.run_chain([], tmp_path / "s.csv", folder, label="reference")
    msg = str(info.value)
    assert "reference" in msg and "2030" in msg and str(folder / "revoletion") in msg
    assert not (folder / "chain_summary.json").exists()  # a resume runs the chain again


def test_an_infeasible_chain_stage_is_reported_as_before(tmp_path, monkeypatch):
    se = _chain_stub(monkeypatch, tmp_path, "infeasible_stage", "infeasible")
    folder = tmp_path / "policy_chain"
    out = se.run_chain([], tmp_path / "s.csv", folder, label="policy")
    assert out["complete"] is False and out["error"] == "infeasible_stage"
    assert json.loads((folder / "chain_summary.json").read_text(encoding="utf-8"))["complete"] is False
