"""v4.4: a stage whose REVOL-E-TION subprocess crashed is solved again once, and a crashed LP is never
cached as an infeasible state of the timing DP.

Background (hybrid ADP, tag v4.3, VM, 2026-11-12): stage 3 (2035) of the reference chain ended with
REVOL-E-TION status 'failed' and a Pyomo IndexError ("Indexed components can only be indexed with
simple slices") raised while Pyomo loaded the solution, in SetProduct._flatten_product. The stage
scenario was byte-identical to the v4.0 production run that solved it, the same stage with the same
code and thread setting solved locally, and the error can only arise when an ordered Pyomo Set sits
where Pyomo holds an index tuple (pinned below), a state ordinary Python cannot produce. The fault is
therefore transient, not a property of the stage. Status 'failed' is REVOL-E-TION's mark for a Python
exception, 'infeasible' its mark for the LP verdict, so only 'failed' is retried.

Stub subprocess, SYNTHETIC result folders, no solver."""

import subprocess
from types import SimpleNamespace

import pytest

PYOMO_MESSAGE = ("Indexed components can only be indexed with simple slices: start and stop values are "
                 "not allowed.")


# --- the mechanism ------------------------------------------------------------------------------


def test_the_reported_message_is_what_an_ordered_set_gives_for_a_tuple_slice():
    """_flatten_product slices its argument (val[:i]). On a tuple that is a tuple, on an ordered Pyomo Set
    it is IndexedComponent.__getitem__ with a slice that has a stop, which raises exactly the message of
    the VM run. itertools.product only yields tuples, so the message marks a corrupted object, not a
    model with an odd index."""
    import pyomo.environ as po

    m = po.ConcreteModel()
    m.A = po.Set(initialize=[("a", "b"), ("c", "d")], dimen=2)
    m.T = po.Set(initialize=[0, 1, 2])
    m.x = po.Var(m.A, m.T)
    assert len(list(m.x.values())) == 6  # the nested product flattens normally
    with pytest.raises(IndexError, match="simple slices: start and stop values are not allowed"):
        m.T[:1]


# --- SequentialStageOptimizer._run_revoletion ----------------------------------------------------


def _write_status(folder, status, exception=""):
    folder.mkdir(parents=True)
    (folder / f"{folder.name}_status.csv").write_text(
        "scenario,status,exception,traceback\n"
        f'depot_a_180d,{status},"{exception}","Traceback (most recent call last): ..."\n', encoding="utf-8")


def _stub(tmp_path, monkeypatch, statuses):
    """Optimizer whose REVOL-E-TION writes one result folder per call, with the given statuses."""
    from tandem.plan import sequential_optimizer as so
    from tandem.plan.results_parser import ResultsParser

    opt = object.__new__(so.SequentialStageOptimizer)
    opt.config = SimpleNamespace(revoletion_debugmode=False, revoletion_keep_lp_dump=False)
    opt.output_dir = tmp_path / "run"
    opt.revoletion_output_dir = opt.output_dir / "revoletion"
    opt.revoletion_output_dir.mkdir(parents=True)
    opt.results_parser = object.__new__(ResultsParser)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        status = statuses[len(calls) - 1]
        exception = PYOMO_MESSAGE if status == "failed" else ""
        _write_status(opt.revoletion_output_dir / f"261112_17392{len(calls)}_scenario_stage_2035", status,
                      exception)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(so.subprocess, "run", fake_run)
    scenario = tmp_path / "scenario_stage_2035.csv"
    scenario.write_text("block,key,x\n", encoding="utf-8")
    return opt, calls, scenario


def test_a_crashed_stage_is_solved_again_once_and_the_new_folder_is_used(tmp_path, monkeypatch):
    opt, calls, scenario = _stub(tmp_path, monkeypatch, ["failed", "successful"])
    result_dir = opt._run_revoletion(scenario, 2035)
    assert len(calls) == 2
    assert calls[0] == calls[1]  # the same command, the same LP
    assert result_dir.name == "261112_173922_scenario_stage_2035"
    retries = opt._last_revoletion_retries
    assert len(retries) == 1
    assert retries[0]["result_dir"] == "261112_173921_scenario_stage_2035"
    assert PYOMO_MESSAGE in retries[0]["exception"]
    assert (opt.revoletion_output_dir / retries[0]["result_dir"]).is_dir()  # kept for diagnosis


def test_an_infeasible_stage_is_not_solved_again(tmp_path, monkeypatch):
    opt, calls, scenario = _stub(tmp_path, monkeypatch, ["infeasible"])
    result_dir = opt._run_revoletion(scenario, 2035)
    assert len(calls) == 1
    assert result_dir.name == "261112_173921_scenario_stage_2035"
    assert opt._last_revoletion_retries == []


def test_a_successful_stage_runs_once_and_records_no_retry(tmp_path, monkeypatch):
    opt, calls, scenario = _stub(tmp_path, monkeypatch, ["successful"])
    opt._run_revoletion(scenario, 2035)
    assert len(calls) == 1
    assert opt._last_revoletion_retries == []


def test_a_stage_that_crashes_twice_stays_failed_after_one_retry(tmp_path, monkeypatch):
    from tandem.plan.sequential_optimizer import REVOLETION_CRASH_RETRIES

    opt, calls, scenario = _stub(tmp_path, monkeypatch, ["failed"] * (REVOLETION_CRASH_RETRIES + 1))
    result_dir = opt._run_revoletion(scenario, 2035)
    assert REVOLETION_CRASH_RETRIES == 1
    assert len(calls) == 2
    status = (result_dir / f"{result_dir.name}_status.csv").read_text(encoding="utf-8")
    assert ",failed," in status  # the chain then stops as before, nothing is masked
    assert len(opt._last_revoletion_retries) == 1


# --- CachedStageEvaluator ------------------------------------------------------------------------


def _evaluator(tmp_path, status):
    from tandem.plan.timing.stage_eval import CachedStageEvaluator, StageRequest

    def solve(req, key):
        cost = -2.0e6 if status == "successful" else None
        return {"status": status, "npv_discounted_tco": cost, "result": {"status": status}}

    config = SimpleNamespace(investable_blocks=[])
    ev = CachedStageEvaluator(solve, tmp_path / "cache", chain="grid", config=config)
    return ev, StageRequest(0, 2025, ("bev0", "bev1"), None)


def test_a_crashed_lp_is_not_cached_as_an_infeasible_state(tmp_path):
    from tandem.plan.timing.stage_eval import StageCrashError

    ev, req = _evaluator(tmp_path, "failed")
    with pytest.raises(StageCrashError):  # v4.5, D132 (a): the run stops (tests/test_v45_crash_aborts_run.py)
        ev.evaluate(req)
    assert not list(ev.cache_dir.glob("*.json"))  # a resume solves it again


@pytest.mark.parametrize("status", ["successful", "infeasible"])
def test_an_lp_verdict_is_cached(tmp_path, status):
    ev, req = _evaluator(tmp_path, status)
    ev.evaluate(req)
    assert len(list(ev.cache_dir.glob("*.json"))) == 1
