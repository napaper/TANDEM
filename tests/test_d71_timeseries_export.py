"""
D71 (7), Anna 2026-10-26: v3.0 runs keep the stage time series for the back-check (c).

1. REVOL-E-TION writes its result time series in largescalemode when REVOLETION_SAVE_TIMESERIES=1
   (sixth adaptation, src/revoletion/NOTICE), and not without it (upstream behaviour).
2. timeseries_export keeps the depot series and, per BET, only the charging flows. SOC and
   consumption per vehicle never reach the run folder. The full file is deleted, the reduced one
   is listed with its hash for the manifest.
3. The optimizer sets the switch for every stage since v3.3 (V6 energy balance), and keeps the
   reduced file only with output.save_timeseries.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tandem.plan import timeseries_export as tx
from tests.fixtures.minimal_revoletion_scenario import write_minimal_scenario


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


def _run_largescale(tmp_path: Path) -> Path:
    from revoletion.optimization import OptimizationBackend
    from revoletion.run import SimulationRun
    from revoletion.scenario import SimulationPaths
    from revoletion.simulation import SimulationSettings
    from tests.fixtures.solvers import scenario_solver

    csv_path = write_minimal_scenario(tmp_path / "s.csv")
    paths = SimulationPaths.from_plain_paths(scenario=csv_path, output=tmp_path / "out")
    settings = SimulationSettings(solver=scenario_solver(), backend=OptimizationBackend.OEMOF, largescalemode=True)
    SimulationRun(paths=paths, settings=settings).execute()
    return Path(paths.output)


@pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")
@pytest.mark.parametrize("flag, expected", [("1", 1), (None, 0)])
def test_largescalemode_writes_time_series_only_with_the_switch(tmp_path, monkeypatch, flag, expected):
    if flag is None:
        monkeypatch.delenv(tx.ENV_FLAG, raising=False)
    else:
        monkeypatch.setenv(tx.ENV_FLAG, flag)
    out = _run_largescale(tmp_path)
    assert len(list(out.rglob("*_results_ts.feather"))) == expected
    assert not list(out.rglob("*.html"))  # largescalemode still skips the plot


def _fake_feather(path: Path) -> Path:
    idx = pd.date_range("2025-01-06", periods=4, freq="1h", tz="Europe/Berlin")
    cols = [
        ("grid", "in"),
        ("grid", "out"),
        ("ess", "soc"),
        ("pv", "out"),
        ("vehicles", "in"),
        ("bev0", "in"),
        ("bev0", "ext_dc"),
        ("bev0", "ext_ac"),
        ("bev0", "soc"),
        ("bev0", "consumption"),
        ("bev0", "energy"),
        ("bev12", "in"),
        ("bev12", "soc_min"),
    ]
    df = pd.DataFrame(
        np.arange(len(idx) * len(cols), dtype=float).reshape(len(idx), len(cols)),
        index=idx,
        columns=pd.MultiIndex.from_tuples(cols),
    )
    df.index.name = "time"
    df.reset_index().to_feather(path)
    return path


def test_reduction_keeps_depot_and_charging_only(tmp_path):
    df = tx.reduce_results(_fake_feather(tmp_path / "x_results_ts.feather"))
    kept = set(df.columns)
    assert {("grid", "in"), ("grid", "out"), ("ess", "soc"), ("pv", "out"), ("vehicles", "in")} <= kept
    assert {("bev0", "in"), ("bev0", "ext_dc"), ("bev0", "ext_ac"), ("bev12", "in")} <= kept
    for dropped in [("bev0", "soc"), ("bev0", "consumption"), ("bev0", "energy"), ("bev12", "soc_min")]:
        assert dropped not in kept


def test_export_writes_reduced_file_and_deletes_the_full_one(tmp_path):
    result_dir = tmp_path / "revoletion" / "stage"
    result_dir.mkdir(parents=True)
    src = _fake_feather(result_dir / "s_results_ts.feather")
    run_dir = tmp_path
    info = tx.export_stage(result_dir, run_dir, 2030)
    assert info["path"] == "results_timeseries/stage_2030.csv.gz"
    assert not src.exists()
    back = pd.read_csv(run_dir / info["path"], header=[0, 1], index_col=0)
    assert ("bev0", "consumption") not in back.columns
    assert tx.list_outputs(run_dir) == [{"path": info["path"], "sha256": info["sha256"]}]
    assert tx.export_stage(result_dir, run_dir, 2035) is None  # nothing written by that stage


@pytest.mark.parametrize("save", [True, False])
def test_optimizer_always_sets_the_switch(save, monkeypatch):
    """Since v3.3 for every stage: the V6 energy balance needs the full time series. Without
    output.save_timeseries the optimizer deletes the file right after the balance
    (tests/test_invariant_checks.py::test_loop_records_the_balance_and_deletes_the_full_file)."""
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    monkeypatch.delenv(tx.ENV_FLAG, raising=False)
    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    opt.config = SimpleNamespace(save_timeseries=save)
    env = opt._revoletion_env()
    assert env.get(tx.ENV_FLAG) == "1"


def test_base_config_keeps_time_series():
    from tandem.plan.config_loader import MultiStageConfig

    repo = Path(__file__).resolve().parent.parent
    config = MultiStageConfig.from_yaml_chain([str(repo / "configs/base.yaml")])
    assert config.save_timeseries is True
