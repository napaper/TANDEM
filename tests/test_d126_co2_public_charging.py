"""D126 (a), Anna 2026-11-11: public charging inside the CO2 limit of REVOL-E-TION, floor of the budget path.

Ninth REVOL-E-TION adaptation (src/revoletion/NOTICE): the optional scenario key `co2_spec_ext` (kg CO2 per
kWh drawn from public AC and DC chargers, metered at the charger) adds the public charging of every
ElectricFleetUnit to the co2_max constraint. Absent or None keeps adaptation 1 unchanged (depot grid import
only). TANDEM writes it, equal to the stage's grid factor (the factor of the D75 accounting), only on
emissions.scope 'ttw_grid' in a stage with a limit, so the post-solve check of D123 becomes a consistency
check that should never fire.

`emissions.final_floor_share` (sbti_aca only): E(t) = E(base) x max(floor, 1 - LARR x (t - base_year)).
Absent = None = the old path max(0, ...) bit for bit.

All numbers in the solver tests are test inputs chosen for hand-checkable arithmetic, not model parameters.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig

REPO = Path(__file__).resolve().parents[1]
BASE_CHAIN = [
    "configs/base.yaml",
    "configs/depots/depot_a.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]
D123 = "configs/sensitivity/d123_co2_budget_ttw_sbti15.yaml"


def _chain(*files):
    return MultiStageConfig.from_yaml_chain([str(REPO / c) for c in BASE_CHAIN + list(files)])


def _yaml(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(p)


# --- budget path floor ---------------------------------------------------------------------------------


def _sbti(tmp_path, **emissions):
    block = {
        "pathway_type": "sbti_aca",
        "annual_reduction_rate": 0.042,
        "auto_baseline": False,
        "base_year": 2025,
        "base_limit_kg": 100_000.0,
    }
    block.update(emissions)
    return MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in BASE_CHAIN] + [_yaml(tmp_path, "e.yaml", {"emissions": block})]
    )


def test_floor_default_is_none_and_the_path_is_bit_identical(tmp_path):
    cfg = _sbti(tmp_path)
    assert cfg.emissions_final_floor_share is None
    for year in (2025, 2030, 2035, 2040, 2045, 2050):
        old = max(0.0, 100_000.0 * (1 - 0.042 * (year - 2025)))
        assert cfg.calculate_co2_limit(year) == old  # exact, not approx
    assert cfg.calculate_co2_limit(2050) == 0.0


def test_floor_holds_the_2050_limit_at_ten_percent_of_the_base(tmp_path):
    cfg = _sbti(tmp_path, final_floor_share=0.10)
    assert cfg.calculate_co2_limit(2030) == pytest.approx(100_000.0 * (1 - 0.042 * 5))
    assert cfg.calculate_co2_limit(2045) == pytest.approx(100_000.0 * (1 - 0.042 * 20))  # 0.16 > 0.10
    assert cfg.calculate_co2_limit(2050) == pytest.approx(10_000.0)  # floored
    assert cfg.calculate_co2_limit(2060) == pytest.approx(10_000.0)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_floor_outside_the_unit_interval_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="final_floor_share"):
        _sbti(tmp_path, final_floor_share=bad)


def test_floor_only_with_sbti_aca(tmp_path):
    with pytest.raises(ValueError, match="final_floor_share"):
        MultiStageConfig.from_yaml_chain(
            [str(REPO / c) for c in BASE_CHAIN]
            + [_yaml(tmp_path, "e.yaml", {"emissions": {"pathway_type": "linear", "final_floor_share": 0.1}})]
        )


def test_d123_scenario_carries_the_floor():
    cfg = _chain(D123)
    assert cfg.emissions_final_floor_share == pytest.approx(0.10)
    cfg.emissions_base_limit_kg = 50_000.0
    assert cfg.calculate_co2_limit(2050) == pytest.approx(5_000.0)
    assert cfg.calculate_co2_limit(2045) == pytest.approx(50_000.0 * (1 - 0.042 * 20))


def test_base_chain_has_no_floor():
    assert _chain().emissions_final_floor_share is None


# --- scenario builder: co2_spec_ext only on ttw_grid with a limit ----------------------------------------


def _builder(scope, lp_cap):
    from tandem.plan.scenario_builder import ScenarioBuilder

    b = ScenarioBuilder.__new__(ScenarioBuilder)
    b.config = SimpleNamespace(emissions_scope=scope)
    b.last_co2_budget = None if scope != "ttw_grid" else {"co2_budget_lp_cap_sim_kg": lp_cap}
    return b


def _df(with_row=False):
    rows = [("scenario", "co2_max", "None"), ("grid", "co2_spec_g2s", 0.182)]
    if with_row:
        rows.append(("scenario", "co2_spec_ext", "None"))
    return pd.DataFrame(rows, columns=["block", "key", "col"], dtype=object)


def test_depot_grid_leaves_the_scenario_untouched():
    df = _df()
    out = _builder("depot_grid", None)._apply_public_charging_co2_factor(df.copy(), "col")
    pd.testing.assert_frame_equal(out, df)


def test_ttw_grid_without_limit_leaves_the_scenario_untouched():
    df = _df()
    out = _builder("ttw_grid", None)._apply_public_charging_co2_factor(df.copy(), "col")
    pd.testing.assert_frame_equal(out, df)


@pytest.mark.parametrize("with_row", [False, True])
def test_ttw_grid_with_limit_writes_the_stage_grid_factor(with_row):
    b = _builder("ttw_grid", 1234.0)
    out = b._apply_public_charging_co2_factor(_df(with_row), "col")
    mask = (out["block"] == "scenario") & (out["key"] == "co2_spec_ext")
    assert mask.sum() == 1
    assert float(out.loc[mask, "col"].iloc[0]) == pytest.approx(0.182)
    assert b.last_co2_budget["co2_budget_public_factor_kg_per_kwh"] == pytest.approx(0.182)


def test_ttw_grid_without_grid_factor_fails_loudly():
    df = pd.DataFrame([("scenario", "co2_max", 5.0)], columns=["block", "key", "col"], dtype=object)
    with pytest.raises(ValueError, match="co2_spec_g2s"):
        _builder("ttw_grid", 5.0)._apply_public_charging_co2_factor(df, "col")


# --- REVOL-E-TION, solver-backed -----------------------------------------------------------------------


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


GRID_FACTOR = 0.35  # kg/kWh, the fixture's default grid factor
PUBLIC_DC_PRICE = 0.0003  # EUR/Wh, between grid (0.0002) and the CO2-free generator (0.0005)
N = 48


def _one_truck_with_public_dc(tmp_path, co2_max, co2_spec_ext="absent"):
    """Fixture scenario (grid, CO2-free generator, fixed demand) plus one truck. Trip 1 (60 kWh) at step 8,
    away at steps 8 and 9 with public DC at step 9, back at base from step 10, trip 2 (60 kWh) at step 30.
    Between the trips the truck must recharge about 45 kWh in the cell, either at the public DC hour or at
    the depot (from grid or generator)."""
    from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario
    from tests.test_c2_optimizer_view import _template, _write_log

    cons = np.zeros(N)
    cons[8] = 60_000.0
    cons[30] = 60_000.0
    atbase = ~np.isin(np.arange(N), [8, 9, 30, 31])
    atdc = np.isin(np.arange(N), [9])
    _write_log(tmp_path / "timeseries" / "bev_log.csv", [{"consumption": cons, "atbase": atbase, "atdc": atdc}], days=2)

    col = "test"
    df = build_minimal_scenario(include_gen=True, grid_size_g2s_preexisting=1e6, co2_max=co2_max)
    template = _template()

    def set_row(block, key, value):
        df.loc[(df["block"] == block) & (df["key"] == key), col] = value

    set_row("scenario", "sim_duration", 2)
    set_row("scenario", "starttime", "06.01.2025")
    set_row(
        "scenario",
        "blocks",
        "{'dem': 'FixedDemand', 'grid': 'GridConnection', 'gen': 'ControllableSource', 'vehicles': 'Fleet'}",
    )
    set_row("gen", "size_block_preexisting", 1e6)
    veh = dict(template[template["block"] == "vehicles"][["key", "synthetic"]].itertuples(index=False))
    veh.update(
        {
            "subfleets": "['bev']",
            "filename_mapper": "mapper_timeframe",
            "pwr_lim_f2s": "None",
            "opex_spec_f2s": 0,
            "opex_spec_s2f": 0,
        }
    )
    bev = dict(template[template["block"] == "bev"][["key", "synthetic"]].itertuples(index=False))
    bev.update(
        {
            "type_unit": "ev",
            "size_storage_max": "None",
            "invest_storage": False,
            "capex_storage_preexisting": False,
            "capex_fix_glider": 0,
            "capex_glider_preexisting": False,
            "capex_fix_charger": 0,
            "capex_charger_preexisting": False,
            "ccr": 1,
            "mntex_spec": 0,
            "mntex_fix_glider": 0,
            "opex_spec": 0,
            "opex_spec_dist": 0,
            "crev_spec_time": 0,
            "crev_spec_dist": 0,
            "opex_spec_ext_ac": 0.0004,
            "opex_spec_ext_dc": PUBLIC_DC_PRICE,
            "capex_spec": 0,
            "rex": "None",
            "forecast_hours": "None",
            "aging": False,
            "chemistry": "lfp",
            "temp_battery": 25,
            "soc_target": 0.9,
            "soc_return": 0.15,
            "dsoc_buffer": 0.05,
            "pwr_dis_max": 0,
        }
    )
    rows = [("vehicles", k, v) for k, v in veh.items()] + [("bev", k, v) for k, v in bev.items()]
    if co2_spec_ext != "absent":
        rows.append(("scenario", "co2_spec_ext", co2_spec_ext))
    df = pd.concat([df, pd.DataFrame(rows, columns=["block", "key", col])], ignore_index=True)
    path = tmp_path / "scenario.csv"
    df.to_csv(path, index=False)
    return path


def _kwh(flows, key):
    cols = [c for c in flows.columns if c[1] == key]
    assert cols, f"no flow '{key}' in {sorted(set(c[1] for c in flows.columns))}"
    return float(sum(flows[c].sum() for c in cols)) / 1000.0


def _solve(tmp_path, **kw):
    from tests.fixtures.revoletion_harness import run_scenario

    res = run_scenario(_one_truck_with_public_dc(tmp_path, **kw), tmp_path / "out")
    assert res.status == "successful", res.exception
    return res.flows


@pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")
class TestPublicChargingInTheCo2Limit:
    def test_without_the_key_public_charging_escapes_the_limit(self, tmp_path):
        """Adaptation 1 as before: with no grid emissions allowed the truck moves its charge to public DC,
        cheaper than the CO2-free generator and not counted."""
        flows = _solve(tmp_path, co2_max=0.0)
        assert _kwh(flows, "ext_dc") > 1.0
        assert _kwh(flows, "out") >= 0.0

    def test_none_row_is_the_same_as_no_row(self, tmp_path):
        a = _solve(tmp_path / "a", co2_max=0.0)
        b = _solve(tmp_path / "b", co2_max=0.0, co2_spec_ext="None")
        assert _kwh(a, "ext_dc") == pytest.approx(_kwh(b, "ext_dc"), abs=1e-6)

    def test_with_the_key_public_charging_counts(self, tmp_path):
        flows = _solve(tmp_path, co2_max=0.0, co2_spec_ext=GRID_FACTOR)
        assert _kwh(flows, "ext_dc") == pytest.approx(0.0, abs=1e-6)

    def test_grid_plus_public_stay_within_the_limit_and_bind(self, tmp_path):
        co2_max = 5.0
        flows = _solve(tmp_path, co2_max=co2_max, co2_spec_ext=GRID_FACTOR)
        grid_kwh = flows[("grid", "out")].sum() / 1000.0
        public_kwh = _kwh(flows, "ext_dc") + _kwh(flows, "ext_ac")
        total = (grid_kwh + public_kwh) * GRID_FACTOR
        assert total <= co2_max + 1e-6
        # both grid and public DC are cheaper than the generator, so the limit binds
        assert total == pytest.approx(co2_max, rel=1e-6)

    def test_negative_factor_is_refused(self, tmp_path):
        from tests.fixtures.revoletion_harness import run_scenario

        res = run_scenario(_one_truck_with_public_dc(tmp_path, co2_max=5.0, co2_spec_ext=-0.1), tmp_path / "out")
        assert res.status != "successful"
        assert "co2_spec_ext" in str(res.exception)
