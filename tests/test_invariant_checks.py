"""
Hard chain checks after every stage (the internal project notes V2 and V6, v3.3).

V2: installed capacity (PV, storage, grid g2s and s2g, BET, charge points) never falls from one
stage to the next beyond 1 W or 1 Wh (counts exact). V6: the closed energy balance of every stage,
computed from the full result time series before it is reduced or deleted, relative residual at
most 1e-6 (D56), written into the stage JSON as `energy_balance`.

1. V2 unit cases and the real v3.1 chains (all pass, a manipulated chain fails).
2. V6 unit cases and the real v3.1 stage time series.
3. The optimizer loop: a two-stage chain with a stub solver stops on a capacity drop and on an
   open balance, and records the balance of a clean chain.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tandem.plan import invariant_checks as ic

REPO = Path(__file__).resolve().parents[1]


def _stage(pv=100_000.0, ess=50_000.0, g2s=630_000.0, s2g=630_000.0, bet=2, park=None):
    return {
        "pv_size_total": pv,
        "ess_size_total": ess,
        "grid_size_g2s": g2s,
        "grid_size_s2g": s2g,
        "fleet_electrified": bet,
        "charging_park": park,
    }


# --- 1. V2 ---------------------------------------------------------------------------------------


def test_growth_and_equality_pass():
    ic.check_capacity_monotonic(2025, _stage(), 2030, _stage(pv=120_000.0, bet=5))
    ic.check_capacity_monotonic(2025, _stage(), 2030, _stage())


def test_solver_noise_within_one_watt_passes():
    ic.check_capacity_monotonic(2025, _stage(), 2030, _stage(pv=100_000.0 - 0.5, ess=50_000.0 - 1e-6))


@pytest.mark.parametrize(
    "field, value", [("pv", 99_998.0), ("ess", 49_000.0), ("g2s", 600_000.0), ("s2g", 0.0), ("bet", 1)]
)
def test_every_drop_stops_the_run(field, value):
    key = {
        "pv": "pv_size_total",
        "ess": "ess_size_total",
        "g2s": "grid_size_g2s",
        "s2g": "grid_size_s2g",
        "bet": "fleet_electrified",
    }[field]
    with pytest.raises(ic.CapacityMonotonicityError) as exc:
        ic.check_capacity_monotonic(2030, _stage(), 2035, _stage(**{field: value}))
    assert key in str(exc.value) and "2030" in str(exc.value) and "2035" in str(exc.value)


def test_a_size_that_disappears_is_a_drop():
    cur = _stage()
    cur["ess_size_total"] = None
    with pytest.raises(ic.CapacityMonotonicityError, match="ess_size_total"):
        ic.check_capacity_monotonic(2025, _stage(), 2030, cur)


def test_park_points_per_class():
    before = _stage(park={"points": {"50": 5, "150": 1, "350": 0}})
    ic.check_capacity_monotonic(2030, before, 2035, _stage(park={"points": {"50": 6, "150": 1, "350": 1}}))
    with pytest.raises(ic.CapacityMonotonicityError, match="charge_points_150kw"):
        ic.check_capacity_monotonic(2030, before, 2035, _stage(park={"points": {"50": 7, "150": 0, "350": 0}}))


def test_points_without_park_follow_the_bet():
    with pytest.raises(ic.CapacityMonotonicityError, match="charge_points"):
        ic.check_capacity_monotonic(2025, _stage(bet=4), 2030, _stage(bet=3))


def test_park_appearing_after_a_stage_without_bet_passes():
    ic.check_capacity_monotonic(2025, _stage(bet=0), 2030, _stage(bet=3, park={"points": {"50": 2}}))


REAL_CHAINS = ["depot_a_base", "depot_b_charger_50kw", "depot_b_diesel_only", "depot_a_sens_charging_park_k1"]


def _real_chain(name):
    path = REPO / "runs" / name / "multi_stage_results.json"
    if not path.is_file():
        pytest.skip(f"{path} not present")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(int(y), data[y]) for y in sorted(data, key=int)]


@pytest.mark.parametrize("name", REAL_CHAINS)
def test_real_v31_chains_are_monotone(name):
    chain = _real_chain(name)
    assert len(chain) == 6
    for (y0, s0), (y1, s1) in zip(chain, chain[1:]):
        ic.check_capacity_monotonic(y0, s0, y1, s1)


def test_manipulated_real_chain_is_caught():
    chain = _real_chain("depot_a_base")
    (y0, s0), (y1, s1) = chain[2], chain[3]
    s1 = copy.deepcopy(s1)
    s1["ess_size_total"] = s0["ess_size_total"] - 10.0
    with pytest.raises(ic.CapacityMonotonicityError, match="ess_size_total"):
        ic.check_capacity_monotonic(y0, s0, y1, s1)


# --- 2. V6 ---------------------------------------------------------------------------------------


def _frame(hours=4, imbalance=0.0, core=None):
    idx = pd.date_range("2025-01-06", periods=hours, freq="1h", tz="Europe/Berlin")
    pv = np.array([0.0, 50.0, 80.0, 10.0])[:hours]
    dem = np.array([30.0, 30.0, 30.0, 30.0])[:hours]
    ess_in = np.array([0.0, 20.0, 40.0, 0.0])[:hours]
    ess_out = np.array([0.0, 0.0, 0.0, 15.0])[:hours]
    fleet_in = np.array([10.0, 0.0, 0.0, 10.0])[:hours]
    export = np.array([0.0, 0.0, 10.0, 0.0])[:hours]
    grid_out = dem + ess_in + fleet_in + export - pv - ess_out
    grid_out = np.clip(grid_out, 0, None)
    grid_out[0] += imbalance
    cols = {
        ("pv", "out"): pv,
        ("pv", "curt"): pv * 0,
        ("dem", "in"): dem,
        ("ess", "in"): ess_in,
        ("ess", "out"): ess_out,
        ("ess", "soc"): pv * 0 + 0.5,
        ("vehicles", "in"): fleet_in,
        ("vehicles", "out"): fleet_in * 0,
        ("grid", "in"): export,
        ("grid", "out"): grid_out,
        ("public", "out"): grid_out,
        ("pv_feedin", "in"): export,
        ("bev0", "in"): fleet_in,
        ("bev0", "ext_dc"): fleet_in * 3,
    }
    for k, v in (core or {}).items():
        cols[("core", k)] = np.asarray(v, dtype=float)
    df = pd.DataFrame(cols, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


BLOCKS = ["dem", "grid", "pv", "ess", "vehicles"]


def test_balanced_stage_has_zero_residual():
    b = ic.stage_energy_balance(_frame(), BLOCKS)
    assert b["residual_rel"] == 0.0 and b["residual_abs_wh"] == 0.0
    assert b["blocks"]["pv"]["out_wh"] == 140.0
    assert b["blocks"]["grid"]["in_wh"] == 10.0  # export, the market mirror is not counted twice
    ic.check_energy_balance(2025, b)


def test_open_balance_stops_the_run():
    b = ic.stage_energy_balance(_frame(imbalance=1.0), BLOCKS)
    assert b["residual_abs_wh"] == pytest.approx(1.0)
    with pytest.raises(ic.EnergyBalanceError, match="stage 2030"):
        ic.check_energy_balance(2030, b)


def test_opposite_errors_do_not_cancel():
    df = _frame()
    df[("grid", "out")] = df[("grid", "out")] + np.array([1.0, -1.0, 0.0, 0.0])
    b = ic.stage_energy_balance(df, BLOCKS)
    assert b["residual_net_wh"] == pytest.approx(0.0)
    assert b["residual_abs_wh"] == pytest.approx(2.0)


def test_step_length_scales_to_wh():
    df = _frame(imbalance=4.0)
    df.index = pd.date_range("2025-01-06", periods=4, freq="15min", tz="Europe/Berlin")
    b = ic.stage_energy_balance(df, BLOCKS)
    assert b["step_hours"] == 0.25 and b["residual_abs_wh"] == pytest.approx(1.0)


def test_deficit_is_supply_and_reported():
    df = _frame(
        imbalance=-2.0, core={"acdc": [0] * 4, "dcac": [0] * 4, "deficit_ac": [2, 0, 0, 0], "deficit_dc": [0] * 4}
    )
    b = ic.stage_energy_balance(df, BLOCKS)
    assert b["deficit_wh"] == 2.0 and b["residual_abs_wh"] == 0.0


def test_core_conversion_is_refused():
    df = _frame(core={"acdc": [0, 1, 0, 0], "dcac": [0] * 4})
    with pytest.raises(ValueError, match="AC and DC"):
        ic.stage_energy_balance(df, BLOCKS)


def test_block_without_flows_is_refused():
    with pytest.raises(ValueError, match="'gen'"):
        ic.stage_energy_balance(_frame(), BLOCKS + ["gen"])


def test_missing_and_unavailable_balance():
    with pytest.raises(ic.EnergyBalanceError):
        ic.check_energy_balance(2025, None)
    ic.check_energy_balance(2025, {"status": "unavailable", "reason": "resumed"})


@pytest.mark.parametrize("name", ["depot_a_base", "depot_b_charger_50kw", "depot_b_diesel_only"])
def test_real_v31_stage_series_close(name):
    folder = REPO / "runs" / name
    files = sorted((folder / "results_timeseries").glob("stage_*.csv.gz"))
    if not files:
        pytest.skip(f"{folder} has no stage time series")
    for f in files:
        year = f.name[6:10]
        scenario = sorted(folder.glob(f"revoletion/*_scenario_stage_{year}/scenario_stage_{year}.csv"))[-1]
        df = pd.read_csv(f, header=[0, 1], index_col=0)
        b = ic.stage_energy_balance(df, ic.top_level_blocks(scenario))
        ic.check_energy_balance(int(year), b)
        assert b["residual_rel"] < 1e-12


# --- 3. the optimizer loop -------------------------------------------------------------------------


def _scenario_csv(path: Path) -> Path:
    pd.DataFrame([("scenario", "blocks", str({b: "X" for b in BLOCKS}))], columns=["block", "key", "s"]).to_csv(
        path, index=False
    )
    return path


def _feather(result_dir: Path, df: pd.DataFrame) -> None:
    out = df.copy()
    out.columns = [f"{b}/{k}" for b, k in out.columns]
    out.index.name = "time"
    out.reset_index().to_feather(result_dir / "stage_results_ts.feather")


def _stub_optimizer(tmp_path, stages, frames, save_timeseries=False):
    """SequentialStageOptimizer with every external step stubbed: the stage 'solves' to the given
    sizes and writes the given time series."""
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    years = sorted(stages)
    opt.config = SimpleNamespace(
        stages=years, save_timeseries=save_timeseries, emissions_auto_baseline=False, calculate_fleet_size=lambda y: 18
    )
    opt.output_dir = tmp_path
    opt.resume = False
    opt.stage_results = {}
    opt._annual_km = None
    opt.fleet_state = SimpleNamespace(electrified_count=lambda: 2, class_report=lambda i: None)
    opt.scenario_builder = SimpleNamespace(last_charging_park=None)
    scenario = _scenario_csv(tmp_path / "scenario.csv")
    opt._generate_stage_scenario = lambda year, stage_idx: scenario

    def run(scenario_path, year):
        d = tmp_path / f"rev_{year}"
        d.mkdir()
        _feather(d, frames[year])
        return d

    opt._run_revoletion = run
    opt.results_parser = SimpleNamespace(
        parse_stage_results=lambda result_dir, stage_year: {
            "status": "successful",
            "capex_prj_fleet": 0.0,
            **stages[stage_year],
        }
    )
    opt._vehicle_fields_for_stage = lambda i, y, r: {}
    opt._co2_terms_for_stage = lambda r: {}
    opt._print_stage_summary = lambda y, r: None
    opt._apply_vintage_correction = lambda: {}
    opt._save_results = lambda aggregated: None
    opt._print_trajectory_summary = lambda: None
    opt._print_final_summary = lambda aggregated: None
    opt.results_parser.aggregate_multi_stage_results = lambda sr: {"stage_results": sr}
    return opt


def test_loop_records_the_balance_and_deletes_the_full_file(tmp_path):
    stages = {2025: _stage(), 2030: _stage(pv=110_000.0)}
    opt = _stub_optimizer(tmp_path, stages, {2025: _frame(), 2030: _frame()})
    opt.optimize()
    for year in (2025, 2030):
        assert opt.stage_results[year]["energy_balance"]["residual_rel"] == 0.0
        assert not list((tmp_path / f"rev_{year}").glob("*_results_ts.feather"))  # rule 2, no SOC kept


def test_loop_stops_on_a_capacity_drop(tmp_path):
    stages = {2025: _stage(), 2030: _stage(pv=90_000.0)}
    opt = _stub_optimizer(tmp_path, stages, {2025: _frame(), 2030: _frame()})
    with pytest.raises(ic.CapacityMonotonicityError, match="pv_size_total"):
        opt.optimize()


def test_loop_stops_on_an_open_balance(tmp_path):
    stages = {2025: _stage(), 2030: _stage()}
    opt = _stub_optimizer(tmp_path, stages, {2025: _frame(), 2030: _frame(imbalance=5.0)})
    with pytest.raises(ic.EnergyBalanceError, match="stage 2030"):
        opt.optimize()


def test_fresh_stage_without_time_series_is_an_error(tmp_path):
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    scenario = _scenario_csv(tmp_path / "scenario.csv")
    with pytest.raises(ic.EnergyBalanceError, match="no \\*_results_ts.feather"):
        opt._stage_energy_balance(tmp_path, scenario, 2025)
    assert opt._stage_energy_balance(tmp_path, scenario, 2025, resumed=True)["status"] == "unavailable"
