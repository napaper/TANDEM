"""Tests for the GO prototype (src/tandem/plan/global_optimum.py, D1 (c), the internal project notes).

Two groups:

* Synthetic stages built from the minimal REVOL-E-TION fixture (no depot data, Gurobi only):
  model construction, the single-period identity with REVOL-E-TION's own stage optimum,
  linking and monotonicity, and GO never worse than the myopic path in the same accounting.
* Depot A on the reference run ``runs/depot_a_base`` (skipped without depot data or the
  run folder): inputs regenerate bit-identically, and one shortened period reproduces
  REVOL-E-TION's own stage-2025 optimum on the same input.

V11, 2026-10-31: the reference was ``runs/depot_a_run_base`` (series 2026-10-06, before D44). Its
recorded template hash no longer matches, because the Depot A template has since been rewritten
from docs/parameters_matrix.csv by documented decisions (D44 and later, scripts/apply_parameters.py).
The reference is now the v3.1 run ``runs/depot_a_base`` (tag v3.1, run 2026-10-28), whose template
hash matches the current template.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "runs" / "depot_a_base"  # v3.1, see the module docstring (V11)
DEPOT_A_TEMPLATE = REPO / "data" / "processed" / "inputs" / "depot_a" / "scenarios" / "base_180d.csv"


def _gurobi_available() -> bool:
    """Return True if Pyomo finds Gurobi and a valid licence lets it solve."""
    from tests.fixtures.solvers import gurobi_usable

    if not gurobi_usable():
        return False
    try:
        import pyomo.environ as po

        return bool(po.SolverFactory("gurobi", solver_io="lp").available(exception_flag=False))
    except Exception:  # noqa: BLE001
        return False


needs_gurobi = pytest.mark.skipif(
    not _gurobi_available(), reason="Gurobi not usable here (not installed or no valid licence)"
)
needs_depot_a = pytest.mark.skipif(
    not (REFERENCE.is_dir() and DEPOT_A_TEMPLATE.is_file()), reason="Depot A data or reference run not present"
)

# Synthetic stage values. All test-only numbers, no model parameters.
_DEMAND_W = {2025: 100.0, 2030: 160.0, 2035: 220.0}
_WACC = 0.05
_GEN_CAPEX = 0.5  # EUR/W
_GEN_MNTEX = 0.01  # EUR/W/a
_GEN_OPEX = 0.0001  # EUR/Wh, cheaper than the grid of the fixture (0.0002)
_GEN_LS = 15


def _write_stage(path: Path, year: int) -> Path:
    df = build_minimal_scenario(include_gen=True)
    col = "test"

    def put(block, key, value):
        mask = (df["block"] == block) & (df["key"] == key)
        assert mask.any(), (block, key)
        df.loc[mask, col] = value

    put("scenario", "prj_duration", 5)
    put("scenario", "compensate_sim_prj", True)
    put("scenario", "wacc", _WACC)
    put("dem", "consumption_yrl", _DEMAND_W[year] * 8760)
    put("gen", "size_block_preexisting", 0.0)
    put("gen", "invest_block", True)
    put("gen", "capex_spec", _GEN_CAPEX)
    put("gen", "mntex_spec", _GEN_MNTEX)
    put("gen", "opex_spec", _GEN_OPEX)
    put("gen", "ls", _GEN_LS)
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def synthetic_stages(tmp_path):
    return {y: _write_stage(tmp_path / f"stage_{y}.csv", y) for y in _DEMAND_W}


def _build(go, files, tmp_path, years, tag):
    return [go.build_stage_model(y, files[y], files[y].parent, tmp_path / tag / str(y)) for y in years]


# ---------------------------------------------------------------------------------------------
# Cost coefficients
# ---------------------------------------------------------------------------------------------


class TestCapexCoefficient:
    @needs_gurobi
    def test_one_stage_horizon_reduces_to_revoletions_own_ep_cost(self, synthetic_stages, tmp_path):
        from tandem.plan import global_optimum as go

        (stage,) = _build(go, synthetic_stages, tmp_path, [2025], "coef")
        size = stage.sizes[("gen", "block")]
        k = go.capex_coefficient(size, stage.scenario.eco_params, project_years=5)
        assert k == pytest.approx(size.capex.spec_ep, rel=1e-12)
        # and capex + mntex is exactly what the stage objective charges per unit
        assert k + go.mntex_coefficient(size) == pytest.approx(size.ep_costs, rel=1e-12)

    @needs_gurobi
    def test_horizon_adds_replacement_and_takes_residual_at_the_horizon(self, synthetic_stages, tmp_path):
        from tandem.plan import global_optimum as go

        (stage,) = _build(go, synthetic_stages, tmp_path, [2025], "coef2")
        size = stage.sizes[("gen", "block")]
        # 25 years, life 15: buy at 0, replace at 15, at the end 5 of 15 years left.
        k = go.capex_coefficient(size, stage.scenario.eco_params, project_years=25)
        q = 1 + _WACC
        expected = _GEN_CAPEX * (1 + q**-15 - (5 / 15) * q**-25)
        assert k == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------------------------
# Construction and solution on synthetic stages
# ---------------------------------------------------------------------------------------------


@needs_gurobi
class TestSyntheticGo:
    def test_model_builds_with_shared_expansion_variables(self, synthetic_stages, tmp_path):
        from tandem.plan import global_optimum as go

        stages = _build(go, synthetic_stages, tmp_path, sorted(_DEMAND_W), "build")
        problem = go.GoProblem(stages=stages, base_year=2025)
        m = problem.build()
        assert problem.horizon_end == 2040
        assert ("gen", "block") in set(m.SIZES)
        assert len(m.link) == len(m.SIZES) * len(_DEMAND_W)
        # every stage model is a sub-block whose own objective is off
        for s in stages:
            assert not s.model.objective.active
        # sizes without an investment option cannot grow
        assert m.new[("grid", "g2s"), 2030].fixed

    def test_single_period_reproduces_revoletions_stage_optimum(self, synthetic_stages, tmp_path):
        from revoletion import scenario as scn, simulation

        from tandem.plan import global_optimum as go

        path = synthetic_stages[2030]
        paths = scn.SimulationPaths.from_plain_paths(scenario=path, input=path.parent, output=tmp_path / "native")
        native = scn.Scenario.create_from_file(paths, scn.ScenarioSettings(largescalemode=True))
        simulation.PredictionHorizon(0, native, simulation.SimulationSettings(), native.logger).execute()
        native_gen = native.block_registry["TopLevelBlock"]["gen"].sizes["block"].expansion

        (stage,) = _build(go, synthetic_stages, tmp_path, [2030], "single")
        problem = go.GoProblem(stages=[stage], base_year=2030)
        res = problem.solve(logfile=tmp_path / "single.log")
        assert res["status"] == "optimal"
        assert problem.horizon_end == 2035
        assert res["objective_eur"] == pytest.approx(native.objective_opt, rel=1e-7)
        go_gen = res["stages"][0]["sizes"]["gen/block"]["expansion_cumulative"]
        assert go_gen == pytest.approx(native_gen, rel=1e-6, abs=1e-6)
        assert go_gen > 0  # the synthetic case does invest, so the check is not vacuous

    def test_linking_is_cumulative_and_monotone(self, synthetic_stages, tmp_path):
        from tandem.plan import global_optimum as go

        stages = _build(go, synthetic_stages, tmp_path, sorted(_DEMAND_W), "link")
        problem = go.GoProblem(stages=stages, base_year=2025)
        res = problem.solve(logfile=tmp_path / "link.log")
        assert res["status"] == "optimal"
        cum = [s["sizes"]["gen/block"]["expansion_cumulative"] for s in res["stages"]]
        new = [s["sizes"]["gen/block"]["new"] for s in res["stages"]]
        assert all(n >= -1e-9 for n in new)
        assert all(b >= a - 1e-9 for a, b in zip(cum, cum[1:]))
        assert cum == pytest.approx(list(pd.Series(new).cumsum()), abs=1e-6)
        assert cum[-1] > cum[0]  # demand grows, so does the plant

    def test_go_is_never_worse_than_the_myopic_path_in_the_same_accounting(self, synthetic_stages, tmp_path):
        from tandem.plan import global_optimum as go

        years = sorted(_DEMAND_W)
        res_go, _ = go.solve_go(
            synthetic_stages, tmp_path, tmp_path / "scratch", 2025, "gurobi", {"OptimalityTol": 1e-9}, tmp_path, years
        )
        chain = go.solve_myopic_chain(
            synthetic_stages, tmp_path, tmp_path / "scratch", 2025, "gurobi", {"OptimalityTol": 1e-9}, tmp_path, years
        )
        assert chain["status"] == "optimal"
        fixed = {int(y): {tuple(k.split("/")): v for k, v in d.items()} for y, d in chain["new"].items()}
        res_fixed, _ = go.solve_go(
            synthetic_stages,
            tmp_path,
            tmp_path / "scratch",
            2025,
            "gurobi",
            {"OptimalityTol": 1e-9},
            tmp_path,
            years,
            fixed_new=fixed,
            tag="fixed",
        )
        assert res_go["status"] == res_fixed["status"] == "optimal"
        assert res_go["objective_eur"] <= res_fixed["objective_eur"] * (1 + 1e-9)
        # the size statistics needed for the run-time estimate are reported
        assert res_go["rows"] > 0 and res_go["columns"] > 0 and "gurobi_seconds" in res_go


# ---------------------------------------------------------------------------------------------
# Depot A on the reference run
# ---------------------------------------------------------------------------------------------


@needs_depot_a
@pytest.mark.xfail(
    reason=(
        "neue Referenzlaeufe nach D108: the pinned reference run predates the D108 cost parameters "
        "(templates and stage values changed, decision D108, D114), re-pin after the next base run"
    ),
    strict=False,
)
class TestDepotAInputs:
    def test_reference_stages_regenerate_identically(self, tmp_path):
        from tandem.plan import global_optimum as go

        ref = go.ReferenceRun.load(REFERENCE, REPO)
        files = go.regenerate_reference_stages(ref, tmp_path, verify=True)  # raises on any difference
        assert sorted(files) == [2025, 2030, 2035, 2040, 2045, 2050]
        assert (tmp_path / "timeseries").is_dir()

    def test_go_stage_files_reset_the_stage_links_only(self, tmp_path):
        from tandem.plan import global_optimum as go

        ref = go.ReferenceRun.load(REFERENCE, REPO)
        files = go.regenerate_reference_stages(ref, tmp_path, verify=True)
        go_files = go.write_go_stage_scenarios(files, tmp_path / "go_stages", sim_duration_days=2)
        first = pd.read_csv(go_files[2025], dtype=str, keep_default_na=False).set_index(["block", "key"]).iloc[:, 0]
        last = pd.read_csv(go_files[2050], dtype=str, keep_default_na=False).set_index(["block", "key"]).iloc[:, 0]
        ref_last = pd.read_csv(files[2050], dtype=str, keep_default_na=False).set_index(["block", "key"]).iloc[:, 0]
        for key in [
            ("pv", "size_block_preexisting"),
            ("ess", "size_storage_preexisting"),
            ("grid", "size_g2s_preexisting"),
            ("grid", "size_s2g_preexisting"),
        ]:
            assert last[key] == first[key]
        assert last[("scenario", "sim_duration")] == "2"
        # everything else stays the reference stage's value
        changed = {k for k in last.index if str(last[k]).replace("\\", "/") != str(ref_last[k]).replace("\\", "/")}
        assert changed <= {
            ("pv", "size_block_preexisting"),
            ("ess", "size_storage_preexisting"),
            ("grid", "size_g2s_preexisting"),
            ("grid", "size_s2g_preexisting"),
            ("scenario", "sim_duration"),
        }
        assert last[("bev", "num")] == "11" and first[("bev", "num")] == "2"

    def test_cli_leaves_no_vehicle_logs_behind(self, tmp_path, monkeypatch):
        """project rule 2: the regenerated stage logs and copied timeseries are removed after a
        run and replaced by a hash record, the stage scenarios (parameters) stay."""
        from tandem.plan import global_optimum as go

        monkeypatch.chdir(REPO)
        out = tmp_path / "go_cli"
        # A local test on the working tree, not a run: the D52 version gate is lifted.
        assert go.main(["--reference", str(REFERENCE), "--out", str(out), "--prepare-only", "--allow-untagged"]) == 0
        assert (out / "go_results.json").is_file()
        assert not list(out.glob("stages/bev_log_stage_*.csv"))
        assert not (out / "timeseries").exists()
        record = (out / "REMOVED_INPUTS.md").read_text(encoding="utf-8")
        assert "bev_log_stage_2030.csv" in record
        assert len(list((out / "go_stages").glob("scenario_go_stage_*.csv"))) == 6

    @needs_gurobi
    def test_one_period_reproduces_revoletions_stage_2025(self, tmp_path):
        from revoletion import scenario as scn, simulation

        from tandem.plan import global_optimum as go

        ref = go.ReferenceRun.load(REFERENCE, REPO)
        files = go.regenerate_reference_stages(ref, tmp_path, verify=True)
        go_files = go.write_go_stage_scenarios(files, tmp_path / "go_stages", sim_duration_days=2)

        paths = scn.SimulationPaths.from_plain_paths(
            scenario=go_files[2025], input=tmp_path, output=tmp_path / "native"
        )
        native = scn.Scenario.create_from_file(paths, scn.ScenarioSettings(largescalemode=True))
        simulation.PredictionHorizon(0, native, simulation.SimulationSettings(), native.logger).execute()

        (stage,) = [go.build_stage_model(2025, go_files[2025], tmp_path, tmp_path / "go")]
        problem = go.GoProblem(stages=[stage], base_year=2025)
        res = problem.solve(logfile=tmp_path / "go.log")
        assert res["status"] == "optimal"
        assert res["objective_eur"] == pytest.approx(native.objective_opt, rel=1e-6)
        blocks = native.block_registry["TopLevelBlock"]
        sizes = res["stages"][0]["sizes"]
        for key, (block, size) in {
            "ess/storage": ("ess", "storage"),
            "pv/block": ("pv", "block"),
            "grid/g2s": ("grid", "g2s"),
        }.items():
            native_value = blocks[block].sizes[size].expansion
            assert sizes[key]["expansion_cumulative"] == pytest.approx(native_value, rel=1e-4, abs=1.0), key
        assert math.isfinite(res["objective_eur"])
