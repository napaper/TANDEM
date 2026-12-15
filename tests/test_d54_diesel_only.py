"""D54 (2026-10-19): the diesel-only counterfactual per depot and the symmetric TCO accounting.

Anna's goal: "If you had kept a pure diesel fleet, total cost would have been X. With the
electrification strategy it is Y." Both runs must use the same model and accounting.

Checks:
1. The switch. fleet_replacement.electrification_scope 'none' puts no truck in scope: the C3
   ramp target is 0 in every stage, and an ICET at its replacement age is renewed as ICET.
2. A stage with zero BET. REVOL-E-TION's SubFleet needs num >= 1 (models.SubFleetModel), so
   the stage scenario drops the Fleet block from scenario,blocks instead of writing num 0.
   The depot energy system (dem, grid, pv, ess) stays and is still optimised.
3. ICET capital. Before D54 the base run charged every BET its stage share of the purchase
   price (REVOL-E-TION, capex_glider_preexisting True, residual value at the stage end) but no
   ICET anything, so a diesel-only run would get its trucks for free. The ICET term charges
   each ICET in a stage exactly like REVOL-E-TION charges a BET glider. Pinned against the
   real bev0 figures of run 2026-10-19_depot_a_base_v1.0.
4. The variants depot_a_diesel_only and depot_b_diesel_only are the base chain plus
   configs/scenarios/diesel_only.yaml, which changes exactly one value.
5. Manifest kpis carry the totals incl. diesel, ICET capital and the TCO.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig, deep_merge
from tandem.plan.fleet_state import BET, ICET, FleetState, VehicleScore, forced_electrification_target

REPO = Path(__file__).resolve().parents[1]
DIESEL_ONLY = "configs/scenarios/diesel_only.yaml"
DEPOTS = {
    "depot_a": ("configs/depots/depot_a.yaml", "data/processed/inputs/depot_a/scenarios/base_180d.csv"),
    "depot_b": ("configs/depots/depot_b_180d.yaml", "data/processed/inputs/depot_b/scenarios/base_180d.csv"),
}


def _base_run(depot):
    """Base run of a depot (D69 a: Depot B is depot_b_charger_50kw), from scripts/run_variant.BASE_RUN."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_variant_base", REPO / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BASE_RUN[depot]


def _variants():
    spec = importlib.util.spec_from_file_location("run_variant_d54", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VARIANTS


def _scores(n, cls=None):
    return [
        VehicleScore(
            vehicle_id=f"bev{i}",
            range_feasible_day_frac=1.0,
            charge_feasible_day_frac=1.0,
            infeasible_day_frac=0.0,
            excluded=False,
            range_margin=1000.0 - i,
            charge_margin=1000.0 - i,
            electrification_class=cls,
        )
        for i in range(n)
    ]


# --- 1. the switch -----------------------------------------------------------------------------


class TestScopeNone:
    def test_no_truck_is_in_scope_and_the_ramp_is_zero(self):
        state = FleetState(_scores(6, cls=1), icet_max_age_stages=2, bet_max_age_stages=2, scope="none")
        assert state.electrifiable_count == 0
        assert not any(state.in_scope(f"bev{i}") for i in range(6))
        for stage in range(6):
            target = forced_electrification_target(stage, 6, state.electrifiable_count)
            assert target == 0
            snapshot = state.advance_stage(stage, target)
            assert set(snapshot.values()) == {ICET}
        assert state.electrified_count() == 0

    def test_icet_at_replacement_age_is_renewed_as_icet(self):
        state = FleetState(_scores(3), icet_max_age_stages=2, bet_max_age_stages=2, scope="none")
        state.advance_stage(0, 0)
        assert all(s.age_stages == 1 for s in state.states.values())
        state.advance_stage(1, 0)
        # Age 2 reached: replaced like-for-like, a new ICET, the age counter starts again.
        assert all(s.powertrain == ICET and s.age_stages == 0 for s in state.states.values())

    def test_scope_none_needs_no_electrification_classes(self):
        FleetState(_scores(2, cls=None), icet_max_age_stages=2, bet_max_age_stages=2, scope="none")

    def test_class_report_names_the_scope(self):
        state = FleetState(_scores(2, cls=1), icet_max_age_stages=2, bet_max_age_stages=2, scope="none")
        state.advance_stage(0, 0)
        report = state.class_report(0)
        assert report["scope"] == "none"
        assert report["class_1"] == {"available": 2, "electrified": 0}

    def test_config_accepts_none(self):
        chain = [
            "configs/base.yaml",
            DEPOTS["depot_a"][0],
            "configs/sensitivity/co2_pathway_none.yaml",
            "configs/sensitivity/diesel_opex_ets2.yaml",
            DIESEL_ONLY,
        ]
        cfg = MultiStageConfig.from_yaml_chain(
            [str(REPO / c) for c in chain] + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")]
        )
        assert cfg.fleet_replacement.electrification_scope == "none"
        assert cfg.fleet_replacement.diesel_opex_in_objective is True

    def test_unknown_scope_still_raises(self):
        with pytest.raises(ValueError):
            FleetState(_scores(1), icet_max_age_stages=2, bet_max_age_stages=2, scope="nothing")


# --- 2. a stage with zero BET ------------------------------------------------------------------


def _builder(tmp_path):
    from tandem.plan.scenario_builder import ScenarioBuilder

    chain = ["configs/base.yaml", DEPOTS["depot_a"][0], "configs/sensitivity/co2_pathway_none.yaml"]
    cfg = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in chain] + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")]
    )
    cfg.stage_scenarios_dir = tmp_path / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True)
    return ScenarioBuilder(REPO / DEPOTS["depot_a"][1], cfg)


def _blocks(df):
    col = [c for c in df.columns if c not in ("block", "key")][0]
    raw = df.loc[(df["block"] == "scenario") & (df["key"] == "blocks"), col].values[0]
    return ast.literal_eval(raw)


@pytest.mark.skipif(not (REPO / DEPOTS["depot_a"][1]).exists(), reason="Depot A template not present")
class TestZeroBetStage:
    def test_zero_bet_drops_the_fleet_block_and_keeps_the_depot(self, tmp_path):
        builder = _builder(tmp_path)
        out = tmp_path / "scenario_stage_2025.csv"
        builder.create_stage_scenario(2025, out, electrified_vehicle_ids=[])
        df = pd.read_csv(out)
        blocks = _blocks(df)
        assert "vehicles" not in blocks
        assert {"dem", "grid", "pv", "ess"} <= set(blocks)
        # No stage log is written for an empty fleet.
        assert not list((tmp_path / "stages").glob("bev_log_stage_*.csv"))

    def test_with_bet_the_fleet_block_stays(self, tmp_path):
        builder = _builder(tmp_path)
        out = tmp_path / "scenario_stage_2025.csv"
        builder.create_stage_scenario(2025, out, electrified_vehicle_ids=["bev0"])
        assert _blocks(pd.read_csv(out))["vehicles"] == "Fleet"


# --- 3. ICET capital, the same formula REVOL-E-TION applies to a BET glider ----------------------


class TestIcetCapital:
    # Run 2026-10-19_depot_a_base_v1.0, stage 2025, summary row bev0: one BET at
    # glider 84,685 + battery 572 kWh x 0.165 EUR/Wh + charge point 25,549 = 204,614 EUR, ls 8,
    # prj 5, WACC 0.063725.
    BET_FIX = 84_685 + 572_000 * 0.165 + 25_549
    BEV0_CAPEX_PRJ = 127_883.75
    BEV0_CAPEX_DIS = 148_273.6187132049

    def test_reproduces_revoletions_bet_figures(self):
        from tandem.plan.diesel_opex import icet_capex_for_stage, icet_capex_for_stage_present_value

        assert icet_capex_for_stage(1, self.BET_FIX, 8, 5) == pytest.approx(self.BEV0_CAPEX_PRJ, rel=1e-12)
        assert icet_capex_for_stage_present_value(1, self.BET_FIX, 8, 5, 0.063725) == pytest.approx(
            self.BEV0_CAPEX_DIS, rel=1e-12
        )

    def test_matches_revoletion_capex_evaluator(self):
        """Against REVOL-E-TION's own cash-flow factors and discount factors, other lifespans too."""
        import numpy as np
        from revoletion.economics.utils import OccursAt, calc_lifetime_remaining, calc_residual_value, discount

        from tandem.plan.diesel_opex import icet_capex_for_stage_present_value

        for ls, prj, wacc in ((8, 5, 0.063725), (3, 5, 0.05), (5, 5, 0.03), (12, 5, 0.0775)):
            factors = np.zeros(prj + 1)
            factors[np.arange(0, prj, ls)] = 1.0
            factors[-1] = -calc_residual_value(calc_lifetime_remaining(prj, ls, 0) / float(ls))
            dis = discount(1.0, np.arange(1, prj + 2), wacc, OccursAt.BEGIN)
            expected = 133_000.0 * 4 * float(np.dot(factors, dis))
            assert icet_capex_for_stage_present_value(4, 133_000.0, ls, prj, wacc) == pytest.approx(
                expected, rel=1e-12
            ), (ls, prj, wacc)

    def test_zero_trucks_cost_nothing(self):
        from tandem.plan.diesel_opex import icet_capex_for_stage, icet_capex_for_stage_present_value

        assert icet_capex_for_stage(0, 133_000.0, 8, 5) == 0.0
        assert icet_capex_for_stage_present_value(0, 133_000.0, 8, 5, 0.06) == 0.0

    def test_fuel_and_maintenance_split_adds_up(self):
        from tandem.plan.diesel_opex import diesel_opex_for_stage_present_value, diesel_opex_split_present_value

        plan = {"bev0": ICET, "bev1": BET, "bev2": ICET}
        km = {"bev0": 50_000.0, "bev1": 80_000.0, "bev2": 30_000.0}
        fuel, maint = diesel_opex_split_present_value(plan, km, 0.4, 5, 0.0637, 18_350.0)
        assert fuel + maint == pytest.approx(
            diesel_opex_for_stage_present_value(plan, km, 0.4, 5, 0.0637, 18_350.0), rel=1e-12
        )

    def test_base_config_carries_the_icet_costs(self):
        cfg = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml")])
        assert cfg.icet_costs is not None
        assert cfg.icet_costs.capex_eur_per_vehicle == 158_840  # D108 (2), ICCT 2023 x CPI
        assert cfg.icet_costs.capex_for(2030) == 162_838  # D108 (2), Hoppe et al. 2026
        assert cfg.icet_costs.ls_years == 8


def _log_present(depot):
    return (REPO / DEPOTS[depot][1]).parent.parent.joinpath("timeseries", "bev_log_365d.csv").is_file()


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
def test_sequential_path_reports_icet_capital_and_tco(tmp_path, depot):
    if not _log_present(depot):
        pytest.skip("365-day log not present")
    from tandem.plan.diesel_opex import icet_capex_for_stage, icet_capex_for_stage_present_value
    from tandem.plan.residual import discount_factor
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    chain = [
        "configs/base.yaml",
        DEPOTS[depot][0],
        "configs/sensitivity/co2_pathway_none.yaml",
        "configs/sensitivity/diesel_opex_ets2.yaml",
    ]
    cfg = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in chain] + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")]
    )
    opt = SequentialStageOptimizer(cfg, REPO / DEPOTS[depot][1], tmp_path / "run")
    opt.fleet_state.advance_stage(0, 1)
    out = opt._diesel_opex_for_stage(0, 2025, {"npv_discounted": -1.0e6})
    n_icet = opt.fleet_state.fleet_size - 1
    ic = cfg.icet_costs
    assert out["icet_capex_eur"] == pytest.approx(
        icet_capex_for_stage(n_icet, ic.capex_eur_per_vehicle, ic.ls_years, 5)
    )
    assert out["icet_capex_discounted_eur"] == pytest.approx(
        icet_capex_for_stage_present_value(n_icet, ic.capex_eur_per_vehicle, ic.ls_years, 5, cfg.wacc)
    )
    assert out["diesel_fuel_discounted_eur"] + out["diesel_maintenance_discounted_eur"] == pytest.approx(
        out["diesel_opex_discounted_eur"]
    )
    # D25: with toll on the TCO also carries the toll of both drivetrains
    assert out["toll_discounted_eur"] == pytest.approx(
        out["toll_diesel_discounted_eur"] + out["toll_bet_discounted_eur"]
    )
    assert out["toll_bet_discounted_eur"] == 0.0  # BET exempt in 2025
    assert out["npv_discounted_tco"] == pytest.approx(
        -1.0e6
        - out["diesel_opex_discounted_eur"]
        - out["icet_capex_discounted_eur"]
        - out["toll_discounted_eur"]
        + out.get("ghg_quota_revenue_discounted_eur", 0.0)
    )  # D124: quota revenue of the BET is on in the base case
    assert out["fleet_annual_km"] == pytest.approx(sum(opt._annual_km.values()))
    later = opt._diesel_opex_for_stage(0, 2030, {"npv_discounted": -1.0})
    # D108 (2): the diesel truck price follows icet_costs.capex_eur_by_year
    assert later["icet_capex_discounted_eur"] == pytest.approx(
        out["icet_capex_discounted_eur"]
        * discount_factor(2030, 2025, cfg.wacc)
        * ic.capex_for(2030)
        / ic.capex_for(2025)
    )


@pytest.mark.skipif(not _log_present("depot_a"), reason="365-day log not present")
def test_diesel_only_optimizer_has_no_truck_in_scope(tmp_path):
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    chain = _variants()["depot_a_diesel_only"]["configs"]
    cfg = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in chain] + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")]
    )
    opt = SequentialStageOptimizer(cfg, REPO / DEPOTS["depot_a"][1], tmp_path / "run")
    assert opt.fleet_state.electrifiable_count == 0
    for idx, year in enumerate(cfg.stages):
        opt._generate_stage_scenario(year, idx)
        opt.stage_results[year] = {}  # no solve here, stage linking reads only optional keys
        assert opt.fleet_state.electrified_count() == 0
        df = pd.read_csv(cfg.stage_scenarios_dir / f"scenario_stage_{year}.csv")
        assert "vehicles" not in _blocks(df)


def _solver_present():
    try:
        import gurobipy  # noqa: F401
    except Exception:
        return False
    return _log_present("depot_a")


@pytest.mark.slow
@pytest.mark.skipif(not _solver_present(), reason="depot data or solver not available")
def test_revoletion_solves_a_stage_without_fleet(tmp_path, monkeypatch):
    """End to end on one week: REVOL-E-TION accepts the stage scenario without the Fleet block
    and still sizes the depot energy system. No vehicle log is copied or read."""
    import shutil

    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    monkeypatch.chdir(REPO)
    chain = _variants()["depot_a_diesel_only"]["configs"]
    cfg = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in chain] + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")]
    )
    run = tmp_path / "run"
    opt = SequentialStageOptimizer(cfg, REPO / DEPOTS["depot_a"][1], run)
    src = (REPO / DEPOTS["depot_a"][1]).parent.parent / "timeseries"
    (run / "timeseries").mkdir()
    for f in src.glob("*.csv"):
        if not f.name.startswith("bev_log"):
            shutil.copy(f, run / "timeseries" / f.name)
    path = opt._generate_stage_scenario(2025, 0)
    df = pd.read_csv(path)
    col = df.columns[-1]
    df.loc[(df["block"] == "scenario") & (df["key"] == "sim_duration"), col] = "7"
    df.to_csv(path, index=False)

    result_dir = opt._run_revoletion(path, 2025)
    parsed = opt.results_parser.parse_stage_results(result_dir, 2025)
    assert parsed["status"] == "successful"
    assert parsed["capex_prj_fleet"] is None  # no 'vehicles' row, the optimizer sets 0.0
    assert parsed["npv"] is not None and parsed["npv"] < 0
    assert parsed["grid_import_sim_kwh"] > 0  # the building load is served


# --- 4. the variants ---------------------------------------------------------------------------


def _merged(chain):
    out = {}
    for rel in chain:
        out = deep_merge(out, yaml.safe_load((REPO / rel).read_text(encoding="utf-8")) or {})
    return out


@pytest.mark.parametrize("depot", list(DEPOTS))
def test_diesel_only_variant_is_the_base_chain_plus_one_file(depot):
    variants = _variants()
    base = variants[_base_run(depot)]
    cf = variants[f"{depot}_diesel_only"]
    assert cf["configs"] == base["configs"] + [DIESEL_ONLY]
    assert cf.get("scenario") == base.get("scenario")


def test_diesel_only_file_changes_exactly_the_scope():
    assert yaml.safe_load((REPO / DIESEL_ONLY).read_text(encoding="utf-8")) == {
        "fleet_replacement": {"electrification_scope": "none"}
    }
    base = _merged(_variants()["depot_a_base"]["configs"])
    cf = _merged(_variants()["depot_a_diesel_only"]["configs"])
    assert base["fleet_replacement"]["electrification_scope"] == "public"
    cf["fleet_replacement"]["electrification_scope"] = "public"
    assert cf == base


# --- 5. manifest kpis --------------------------------------------------------------------------


def _stage(year, npv_dis, diesel, icet, tco, incl):
    return {
        "stage_year": year,
        "status": "successful",
        "npv": npv_dis,
        "npv_discounted": npv_dis,
        "diesel_opex_discounted_eur": diesel,
        "icet_capex_discounted_eur": icet,
        "npv_discounted_incl_diesel": incl,
        "npv_discounted_tco": tco,
        "diesel_icet_count": 3,
        "fleet_size": 3,
        "fleet_electrified": 0,
    }


def test_manifest_kpis_carry_the_totals_incl_diesel_and_tco():
    from tandem.plan.manifest import kpis_from_stage_results

    stages = {"2025": _stage(2025, -10.0, 5.0, 2.0, -17.0, -15.0), "2030": _stage(2030, -4.0, 3.0, 1.0, -8.0, -7.0)}
    kpis = kpis_from_stage_results(stages)
    assert kpis["npv_total_discounted_incl_diesel_eur"] == pytest.approx(-22.0)
    assert kpis["diesel_opex_total_discounted_eur"] == pytest.approx(8.0)
    assert kpis["icet_capex_total_discounted_eur"] == pytest.approx(3.0)
    assert kpis["npv_total_discounted_tco_eur"] == pytest.approx(-25.0)
    assert kpis["per_stage"]["2025"]["npv_discounted_tco_eur"] == pytest.approx(-17.0)
    assert kpis["per_stage"]["2030"]["diesel_icet_count"] == 3


def test_manifest_kpis_without_diesel_fields_stay_as_before():
    from tandem.plan.manifest import kpis_from_stage_results

    stages = {"2025": {"stage_year": 2025, "npv": -1.0, "npv_discounted": -1.0}}
    kpis = kpis_from_stage_results(stages)
    assert "npv_total_discounted_incl_diesel_eur" not in kpis
    assert "npv_total_discounted_tco_eur" not in kpis


def test_schema_documents_the_new_kpis():
    import json

    schema = json.loads((REPO / "docs/manifest.schema.json").read_text(encoding="utf-8"))
    props = schema["properties"]["kpis"]["properties"]
    for name in (
        "npv_total_discounted_incl_diesel_eur",
        "diesel_opex_total_discounted_eur",
        "icet_capex_total_discounted_eur",
        "npv_total_discounted_tco_eur",
    ):
        assert props[name]["type"] == "number"
        assert props[name]["description"]
