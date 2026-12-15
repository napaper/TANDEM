"""
D71 (a), Anna 2026-10-26: charging point park per stage (tandem.plan.charging_points).

Synthetic logs only, every number below is a test number, not a model parameter.
1. Windows and need: the trip between two depot stays is refilled at the next stay, grid side.
2. Variant B: one point serves two trucks one after the other when K allows it, not when K = 1.
3. The park: high penalty buys a point, a penalty below the point cost leaves the depot empty.
4. Hand-over: shares never exceed the availability, they carry exactly the served energy, and the
   rewritten stage log keeps every other column.
5. Invariant 2: the previous park is a lower bound.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tandem.plan import charging_points as cp

DT_H = 0.25
STEPS = 96 * 2  # two days of 15 min
PHYS = cp.ChargePhysics(
    soc_lo_kwh=10.0,
    soc_hi_kwh=110.0,
    cell_per_consumption=1.0,
    depot_to_cell=1.0,
    ext_ac_kw=0.0,
    ext_ac_to_cell=1.0,
    ext_dc_kw=0.0,
    ext_dc_to_cell=1.0,
)
LEVELS = {50: {"capex_eur": 1000.0, "mntex_eur_per_year": 10.0}, 150: {"capex_eur": 3000.0, "mntex_eur_per_year": 30.0}}


def _log(n_trucks: int = 2, drive_kw: float = 40.0) -> pd.DataFrame:
    """Each truck at the depot except 08:00 to 10:00 every day, drawing drive_kw while away.
    Truck i arrives back at 10:00, so all trucks are at the depot at the same time."""
    idx = pd.date_range("2025-01-06", periods=STEPS, freq="15min", tz="Europe/Berlin")
    hours = idx.hour + idx.minute / 60
    away = (hours >= 8) & (hours < 10)
    cols = {}
    for i in range(n_trucks):
        v = f"bev{i}"
        cols[(v, "atbase")] = (~away).astype(int)
        cols[(v, "atbase_share")] = (~away).astype(float)
        cols[(v, "atac")] = np.zeros(STEPS, dtype=int)
        cols[(v, "atac_share")] = np.zeros(STEPS)
        cols[(v, "atdc")] = np.zeros(STEPS, dtype=int)
        cols[(v, "atdc_share")] = np.zeros(STEPS)
        cols[(v, "consumption")] = np.where(away, drive_kw * 1000.0, 0.0)
        cols[(v, "dsoc")] = np.zeros(STEPS)
        cols[(v, "dist")] = np.zeros(STEPS)
    df = pd.DataFrame(cols, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_window_need_is_the_trip_before_it():
    log = _log(1)
    w = cp.charging_windows(log, ["bev0"], PHYS, min_window_h=0.5)
    # windows: day 1 00:00-08:00 (need 0, starts full), day 1 10:00 to day 2 08:00, day 2 10:00-end
    assert list(w.need_kwh.round(6)) == [0.0, 80.0, 80.0]  # 40 kW x 2 h, grid side with eff 1
    assert not w.failed.any()


def test_short_stays_are_no_window():
    w = cp.charging_windows(_log(1), ["bev0"], PHYS, min_window_h=100.0)
    assert w.empty


def _problem(n_trucks=2, k_day_start=12.0):
    log = _log(n_trucks)
    ids = [f"bev{i}" for i in range(n_trucks)]
    w = cp.charging_windows(log, ids, PHYS, 0.5)
    return log, ids, cp.prepare(w, log, ids, k_day_start)


def test_one_point_serves_two_trucks_in_turn_with_k2():
    _, _, P = _problem()
    r2 = cp.simulate(P, {50.0: 1, 150.0: 0}, K=2)
    assert r2["unserved_kwh"] == pytest.approx(0.0, abs=1e-6)  # 2 x 80 kWh in 22 h at 50 kW


def test_k1_limits_a_point_to_one_window_per_operating_day():
    _, _, P = _problem()
    r1 = cp.simulate(P, {50.0: 1, 150.0: 0}, K=1)
    # Operating days start at noon. Day 1 10:00: bev0 takes the point (operating day 0). bev1 waits
    # until the new operating day at 12:00 and is served then. Day 2 10:00 is still operating
    # day 1, the point has served its one window, so one truck stays unserved: 80 kWh.
    assert r1["unserved_kwh"] == pytest.approx(80.0, abs=1e-6)
    r1b = cp.simulate(P, {50.0: 2, 150.0: 0}, K=1)
    assert r1b["unserved_kwh"] == pytest.approx(0.0, abs=1e-6)


def test_a_point_is_never_used_twice_in_one_step():
    _, ids, P = _problem(3)
    r = cp.simulate(P, {50.0: 1, 150.0: 0}, K=10, record=True)
    per_step = r["energy"].sum(axis=1)
    assert (per_step <= 50.0 * DT_H + 1e-9).all()
    assert r["served_kwh"] == pytest.approx(r["energy"].sum())


def test_park_follows_the_penalty():
    _, _, P = _problem()
    classes = cp.point_classes(LEVELS, wacc=0.0, life_years=10.0)  # 50 kW: 110 EUR/a
    year_factor = 365.0 / 2.0  # two simulated days
    # unserved 160 kWh per two days without a point, x 182.5 = 29,200 kWh/a
    high = cp.optimise_park(P, classes, penalty_eur_per_kwh=1.0, K=2, year_factor=year_factor)
    assert high["n"] == {50.0: 1, 150.0: 0}
    low = cp.optimise_park(P, classes, penalty_eur_per_kwh=1e-6, K=2, year_factor=year_factor)
    assert low["n"] == {50.0: 0, 150.0: 0}


def test_previous_park_is_a_lower_bound():
    _, _, P = _problem()
    classes = cp.point_classes(LEVELS, wacc=0.0, life_years=10.0)
    r = cp.optimise_park(P, classes, penalty_eur_per_kwh=1e-6, K=2, year_factor=1.0, n_min={150.0: 2})
    assert r["n"][150.0] == 2


def test_point_class_annual_cost():
    (c50, _) = cp.point_classes(LEVELS, wacc=0.05, life_years=8, capex_factor=0.5)
    crf = 0.05 * 1.05**8 / (1.05**8 - 1)
    assert c50.capex_eur == 500.0
    assert c50.annual_eur == pytest.approx(500.0 * crf + 10.0)


def test_plan_and_handover_round_trip(tmp_path):
    log = _log(2)
    ids = ["bev0", "bev1"]
    park = cp.plan_park(
        log,
        ids,
        PHYS,
        LEVELS,
        wacc=0.0,
        life_years=10.0,
        capex_factor=1.0,
        penalty_eur_per_kwh=1.0,
        k=2,
        min_window_h=0.5,
        day_start_hour=12.0,
    )
    assert park.n == {50.0: 1, 150.0: 0}
    assert park.p_nom_kw == 50.0
    shares = cp.handover_shares(park, DT_H)
    original = np.column_stack([log[(v, "atbase_share")].to_numpy() for v in ids])
    assert (shares <= original + 1e-12).all()
    assert (shares * park.p_nom_kw * DT_H).sum() == pytest.approx(park.need_kwh - park.unserved_kwh)

    # stage log file as select_and_rename_vehicles writes it
    path = tmp_path / "bev_log_stage_2030.csv"
    out = log.copy()
    out.index = out.index.tz_convert("UTC")
    out.index.name = None
    flat = out.reset_index()
    flat.columns = pd.MultiIndex.from_tuples([("time", "time")] + list(out.columns))
    flat.to_csv(path, index=False)
    before = pd.read_csv(path, header=[0, 1])
    cp.write_handover(path, ids, pd.DataFrame(shares, index=log.index, columns=ids))
    after = pd.read_csv(path, header=[0, 1])
    for v in ids:
        assert np.allclose(after[(v, "atbase_share")].to_numpy(), shares[:, ids.index(v)])
        for attr in ("atbase", "consumption", "atdc_share"):
            pd.testing.assert_series_equal(after[(v, attr)], before[(v, attr)])
    pd.testing.assert_series_equal(after.iloc[:, 0], before.iloc[:, 0])


# --- 6. wiring in ScenarioBuilder and the probe solve of Anna's answer (4) ----------------------

REPO = Path(__file__).resolve().parent.parent
DEPOT_A = REPO / "data/processed/inputs/depot_a"
needs_data = pytest.mark.skipif(
    not (DEPOT_A / "scenarios/base_180d.csv").is_file(), reason="depot data not present (data/ is not in git)"
)


def _depot_a_stage(tmp_path, n_bet=4, days=14):
    import yaml

    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.scenario_builder import ScenarioBuilder

    over = tmp_path / "probe.yaml"
    over.write_text(
        yaml.safe_dump(
            {
                "output": {"stage_scenarios_dir": str(tmp_path / "stages"), "summary_output_dir": str(tmp_path)},
                "scenario_overrides": [{"block": "scenario", "key": "sim_duration", "value": days}],
            }
        )
    )
    cfg = MultiStageConfig.from_yaml_chain(
        [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml"), str(over)]
    )
    builder = ScenarioBuilder(DEPOT_A / "scenarios/base_180d.csv", cfg)
    base_log = pd.read_csv(DEPOT_A / "timeseries/bev_log_365d.csv", header=[0, 1], nrows=1)
    ids = list(dict.fromkeys(base_log.columns.get_level_values(0)[1:]))[:n_bet]
    (tmp_path / "stages").mkdir()
    out = builder.create_stage_scenario(2030, tmp_path / "stages" / "scenario_stage_2030.csv", None, None, ids)
    return builder, out, ids


@needs_data
def test_builder_writes_park_rows_and_shares(tmp_path):
    builder, out, ids = _depot_a_stage(tmp_path)
    park = builder.last_charging_park
    assert park is not None and park["n_bet"] == len(ids)
    df = pd.read_csv(out, dtype=object)
    col = df.columns[2]

    def row(block, key):
        return float(df[(df.block == block) & (df.key == key)][col].iloc[0])

    assert row("bev", "pwr_chg_max") == park["p_nom_kw"] * 1000
    assert row("bev", "capex_fix_charger") == pytest.approx(park["capex_2025_eur"] / len(ids) * park["capex_factor"])
    assert row("bev", "mntex_fix_glider") == pytest.approx(park["mntex_eur_per_year"] / len(ids))
    assert (tmp_path / "stages" / "charging_park_2030.json").is_file()
    stage_log = pd.read_csv(tmp_path / "stages" / "bev_log_stage_2030.csv", header=[0, 1])
    base = pd.read_csv(DEPOT_A / "timeseries/bev_log_365d.csv", header=[0, 1])
    for i, src in enumerate(ids):
        assert (
            stage_log[(f"bev{i}", "atbase_share")].to_numpy() <= base[(src, "atbase_share")].to_numpy() + 1e-9
        ).all()
    assert park["check"]["trucks_failing_with_public"] == {}


@pytest.mark.slow
@needs_data
def test_probe_solve_charges_within_the_handed_over_shares(tmp_path):
    """Anna 2026-10-26 (4): confirm the availability-share hand-over with one probe solve."""
    import shutil

    from tests.fixtures.solvers import solver_usable

    if not solver_usable():
        pytest.skip("no usable solver (Gurobi licence or HiGHS)")
    from tests.fixtures.revoletion_harness import run_scenario

    builder, out, ids = _depot_a_stage(tmp_path)
    shutil.copytree(DEPOT_A / "timeseries", tmp_path / "timeseries", ignore=shutil.ignore_patterns("bev_log*"))
    shutil.copy(out, tmp_path / out.name)
    result = run_scenario(tmp_path / out.name, tmp_path / "out")
    assert result.status == "successful", result.exception
    log = pd.read_csv(tmp_path / "stages" / "bev_log_stage_2030.csv", header=[0, 1])
    log = log.set_index(pd.to_datetime(log.iloc[:, 0], utc=True)).drop(log.columns[0], axis=1)
    p_nom = builder.last_charging_park["p_nom_kw"] * 1000
    for i in range(len(ids)):
        flow = result.flows[(f"bev{i}", "in")]
        flow.index = pd.to_datetime(flow.index, utc=True)
        cap = (log[(f"bev{i}", "atbase_share")].resample("1h").mean() * p_nom).reindex(flow.index)
        assert float((flow - cap).max()) <= 1e-3


def test_dedicated_points_add_cost_and_power_of_the_level():
    """Repair loop (v3.1): trucks that fail with the shared park get own points at the depot level."""
    import numpy as np
    from tandem.plan import charging_points as cp

    levels = {
        50: {"capex_eur": 25549.0, "mntex_eur_per_year": 511.0},
        150: {"capex_eur": 60000.0, "mntex_eur_per_year": 1000.0},
    }
    park = cp.StagePark(
        n={50.0: 2, 150.0: 1},
        p_nom_kw=150.0,
        capex_eur=100.0,
        capex_2025_eur=111.0,
        mntex_eur_per_year=10.0,
        need_kwh=1.0,
        unserved_kwh=0.0,
        penalty_eur_per_kwh=0.5,
        k=2,
        n_bet=5,
        windows=3,
        windows_failed=0,
        evaluations=1,
        energy=np.zeros((2, 5)),
    )
    out = cp.add_dedicated_points(park, 2, 50.0, levels, capex_factor=0.9)
    assert out.n == {50.0: 4, 150.0: 1}
    assert out.p_nom_kw == 150.0
    assert out.capex_2025_eur == 111.0 + 2 * 25549.0
    assert out.capex_eur == 100.0 + 2 * 25549.0 * 0.9
    assert out.mntex_eur_per_year == 10.0 + 2 * 511.0
    assert out.n_bet == 7
    assert cp.add_dedicated_points(park, 0, 50.0, levels, 0.9) is park
