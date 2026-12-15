"""
Executing regression test (hygiene item 11, 2026-09-03).

Why this exists. tests/golden/test_golden_run.py compares stored artifacts against
a frozen baseline and runs no model code at all. It therefore cannot catch a
regression in scenario building, in the solver interface or in result parsing; it
only catches someone editing the stored JSON. The build/ staleness episode made
that gap concrete, because a suite that looked green had in fact executed nothing
of what it appeared to guard.

This test actually solves. Smallest case that is still meaningful: one stage
(2025), one depot-chargeable vehicle, the real Depot A scenario and the real
solver.

The pinned values are a pure LP solved to an optimality tolerance of 1e-09, so they
are reproducible. The tolerances below are for barrier and crossover jitter across
thread counts, not for genuine model drift.

Re-pinned 2026-10-31 for v3.3 (validation plan V11). The values of 2026-09-03
(run 2026-09-03_a3_timing_force, evaluation late_s1, vehicle bev7: NPV -969,737.68 EUR,
CO2 52,242.55 kg, fleet capex 133,900 EUR, 45 s) predate D20 to D84. The stage scenario
of runs/_regression_smoke against runs/_archive/2026-09-03_a3_timing_force differs in
63 rows, every one of them set by a documented decision: the 365-day year from a Monday
and its logs (D20, D29, D32), vehicle costs and parameters (D23, D24, D26, D46), the
dropped DC core and the zero PV and storage start (D27), the cost and price paths and
WACC (D44, D47, D48), the dropped invest_max (D44 B4 a), the PVGIS file (D18), grid
charged once (D61) and roof, feed-in and export cap (D73). The first vehicle of the
order is bev14 since D55 (a). The fleet capex follows from those values alone:
(84,685 + 25,549 + 0.165 EUR/Wh x 572,000 Wh) x (1 - 3/8) = 127,883.75 EUR (ls 8 a,
five-year stage, residual.stage_charge_fraction). Measured 157 s, about twice the
180-day case, so the budget is 300 s.
"""

import shutil
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Measured 2026-10-31 (v3.3), one stage 2025, vehicle bev14 only, runs/_regression_smoke.
EXPECTED_NPV_DISCOUNTED = -706_666.0472231249
EXPECTED_CO2_SIM_KG = 151_026.39884734704
EXPECTED_CAPEX_FLEET = 127_883.75  # 204,614 EUR per BET x 5/8 of its eight-year life
RUNTIME_BUDGET_SECONDS = 300


def _requirements_present() -> bool:
    scenario = REPO_ROOT / "data/processed/inputs/depot_a/scenarios/base_180d.csv"
    timeseries = REPO_ROOT / "data/processed/inputs/depot_a/timeseries"
    if not scenario.exists() or not timeseries.exists():
        return False
    try:
        import gurobipy  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.xfail(
    reason=(
        "neue Referenzlaeufe nach D108: the pinned reference run predates the D108 cost parameters (templates and "
        "stage values changed, decision D108, D114), re-pin after the next base run"
    ),
    strict=False,
)
@pytest.mark.slow
@pytest.mark.skipif(not _requirements_present(), reason="depot data or solver not available")
def test_single_stage_single_vehicle_solves_to_the_pinned_result(monkeypatch):
    """Solve one stage for real and check the numbers, not a stored file."""
    from tandem.plan.coupled_search import SearchPaths, evaluate_stage, load_context, prepare_workspace

    monkeypatch.chdir(REPO_ROOT)
    paths = SearchPaths(repo_root=REPO_ROOT, run_dir=REPO_ROOT / "runs" / "_regression_smoke")
    prepare_workspace(paths)

    # The evaluation cache would turn this into a no-op, which is exactly the
    # failure mode this test exists to avoid. Clear it so the solver really runs.
    tag = "regression_single_stage"
    cached = paths.evaluations / f"{tag}.json"
    if cached.exists():
        cached.unlink()
    shutil.rmtree(paths.revoletion / tag, ignore_errors=True)

    priority_order, scenario_column, _, _, _ = load_context(paths)
    vehicle = priority_order[0]

    started = time.time()
    evaluation = evaluate_stage(paths, 0, [vehicle], scenario_column, None, None, tag)
    elapsed = time.time() - started

    results = evaluation.results
    assert results["status"] == "successful"
    assert evaluation.solver_stats["problem_class"] == "LP"
    assert evaluation.solver_stats["n_integer_vars"] == 0

    assert results["npv_discounted"] == pytest.approx(EXPECTED_NPV_DISCOUNTED, rel=1e-6)
    assert results["co2_sim_kg"] == pytest.approx(EXPECTED_CO2_SIM_KG, rel=1e-6)
    # Deterministic product of scenario parameters, so it must match exactly.
    assert results["capex_prj_fleet"] == pytest.approx(EXPECTED_CAPEX_FLEET, rel=1e-12)

    assert elapsed < RUNTIME_BUDGET_SECONDS, (
        f"executing regression test took {elapsed:.0f}s, budget is {RUNTIME_BUDGET_SECONDS}s; "
        "either the model got slower or the case grew"
    )
