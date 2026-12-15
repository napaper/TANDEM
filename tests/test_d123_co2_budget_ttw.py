"""D123 (b): the CO2 budget on Scope 1 plus 2 (emissions.scope 'ttw_grid') as a scenario.

'depot_grid' (default): the stage limit of the emissions pathway is the REVOL-E-TION co2_max of the depot
grid import, the behaviour of every run before D123, unchanged.
'ttw_grid': the limit applies to depot grid plus diesel tailpipe plus public charging (the quantity behind
co2_ttw_grid_project_t). The tailpipe of the trucks still on diesel is fixed by the fleet set before the
LP, so the LP grid cap is the limit minus that part, a set whose tailpipe alone exceeds the limit is
infeasible before any solve. Public charging is decided inside the LP, which does not see it, so it is
checked after the solve and a stage over the limit stops the run. All in kg over the simulated period.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from tandem.plan.co2_accounting import (
    Co2BudgetInfeasible,
    tailpipe_sim_kg,
    ttw_grid_lp_cap_kg,
    ttw_grid_sim_kg,
)
from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.fleet_state import BET, ICET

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


# --- config ----------------------------------------------------------------------------------------


def test_default_scope_is_depot_grid():
    assert _chain().emissions_scope == "depot_grid"
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    assert raw["emissions"]["scope"] == "depot_grid"


def test_d123_file_wins_over_co2_pathway_none_when_listed_after_it():
    cfg = _chain(D123)
    assert cfg.emissions_scope == "ttw_grid"
    assert cfg.emissions_pathway_type == "sbti_aca"
    assert cfg.emissions_annual_reduction_rate == 0.042
    assert cfg.emissions_auto_baseline is True
    assert cfg.calculate_co2_limit(2025) >= 999999999  # stage 1 unconstrained (auto_baseline)
    cfg.emissions_base_limit_kg = 100_000.0
    assert cfg.calculate_co2_limit(2030) == pytest.approx(100_000.0 * (1 - 0.042 * 5))


def test_unknown_scope_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"emissions": {"scope": "scope3"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="emissions.scope"):
        MultiStageConfig.from_yaml_chain([str(REPO / c) for c in BASE_CHAIN] + [str(p)])


def test_ttw_grid_needs_the_tailpipe_block(tmp_path):
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    raw.pop("diesel_tailpipe_co2")
    raw["emissions"]["scope"] = "ttw_grid"
    p = tmp_path / "base_no_tailpipe.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="diesel_tailpipe_co2"):
        MultiStageConfig.from_yaml_chain([str(p)])


def test_variants_exist_for_both_de_depots():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_variant", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for depot, base in (("depot_a", "depot_a_base"), ("depot_b", "depot_b_charger_50kw")):
        v = mod.VARIANTS[f"{depot}_co2_budget_ttw_sbti15"]
        assert v["configs"] == mod.VARIANTS[base]["configs"] + [D123]


# --- arithmetic ------------------------------------------------------------------------------------


def test_tailpipe_sim_is_icet_km_times_factor_over_the_simulated_period():
    plan = {"bev0": BET, "bev1": ICET, "bev2": ICET}
    km = {"bev0": 90_000.0, "bev1": 30_000.0, "bev2": 60_000.0}
    assert tailpipe_sim_kg(plan, km, 0.67, 180.0) == pytest.approx((30_000 + 60_000) * 0.67 * 180 / 365)
    assert tailpipe_sim_kg({v: BET for v in km}, km, 0.67, 180.0) == 0.0
    with pytest.raises(ValueError):
        tailpipe_sim_kg({"bevX": ICET}, km, 0.67, 180.0)


def test_tailpipe_sim_matches_the_reported_project_term_over_the_extrapolation_factor():
    """The pre-LP tailpipe (sim period) and the reported co2_diesel_tailpipe_prj_kg agree."""
    from tandem.plan.co2_accounting import stage_co2_terms

    km = {"bev1": 30_000.0, "bev2": 60_000.0}
    vehicles = [
        {"id": "bev1", "powertrain": "icet", "annual_km": km["bev1"]},
        {"id": "bev2", "powertrain": "icet", "annual_km": km["bev2"]},
    ]
    sim_days, years = 180.0, 5
    factor = years * 365 / sim_days
    stage = {
        "status": "successful",
        "co2_prj_kg": 1000.0 * factor,
        "co2_spec_g2s_kg_per_kwh": 0.3,
        "co2_extrapolation_factor": factor,
    }
    terms = stage_co2_terms(stage, vehicles, years, 0.67)
    assert terms["co2_diesel_tailpipe_prj_kg"] / factor == pytest.approx(
        tailpipe_sim_kg({v: ICET for v in km}, km, 0.67, sim_days)
    )
    assert ttw_grid_sim_kg(dict(stage, **terms)) == pytest.approx(terms["co2_ttw_grid_prj_kg"] / factor)


def test_lp_cap_is_limit_minus_non_lp_part_and_raises_when_negative():
    assert ttw_grid_lp_cap_kg(100.0, 30.0, 2030) == 70.0
    assert ttw_grid_lp_cap_kg(100.0, 100.0, 2030) == 0.0
    with pytest.raises(Co2BudgetInfeasible, match="2035"):
        ttw_grid_lp_cap_kg(100.0, 100.5, 2035)


# --- scenario builder ------------------------------------------------------------------------------


def _builder(scope, limit):
    from tandem.plan.scenario_builder import ScenarioBuilder

    b = ScenarioBuilder.__new__(ScenarioBuilder)
    b.config = SimpleNamespace(emissions_scope=scope, calculate_co2_limit=lambda year: limit)
    return b


def _df():
    # object dtype like a read scenario template (pandas 3 would make an all-string column a strict str dtype)
    return pd.DataFrame({"block": ["scenario"], "key": ["co2_max"], "col": ["None"]}, dtype=object)


def test_depot_grid_writes_the_pathway_limit_unchanged():
    df = _builder("depot_grid", 5000.0)._update_co2_limits(_df(), 2030, "col")
    assert float(df.loc[0, "col"]) == 5000.0
    # the non-LP part is ignored on the default scope
    df = _builder("depot_grid", 5000.0)._update_co2_limits(_df(), 2030, "col", co2_non_lp_sim_kg=1000.0)
    assert float(df.loc[0, "col"]) == 5000.0


def test_ttw_grid_writes_limit_minus_tailpipe_and_records_it():
    b = _builder("ttw_grid", 5000.0)
    df = b._update_co2_limits(_df(), 2030, "col", co2_non_lp_sim_kg=1200.0)
    assert float(df.loc[0, "col"]) == 3800.0
    assert b.last_co2_budget == {
        "co2_budget_scope": "ttw_grid",
        "co2_budget_limit_sim_kg": 5000.0,
        "co2_budget_non_lp_sim_kg": 1200.0,
        "co2_budget_lp_cap_sim_kg": 3800.0,
    }


def test_ttw_grid_without_limit_writes_nothing():
    b = _builder("ttw_grid", 999999999.0)
    df = b._update_co2_limits(_df(), 2025, "col", co2_non_lp_sim_kg=1200.0)
    assert df.loc[0, "col"] == "None"
    assert b.last_co2_budget["co2_budget_limit_sim_kg"] is None


def test_ttw_grid_without_the_non_lp_part_fails_loudly():
    with pytest.raises(ValueError, match="ttw_grid"):
        _builder("ttw_grid", 5000.0)._update_co2_limits(_df(), 2030, "col")


def test_ttw_grid_set_over_the_limit_is_infeasible_before_the_solve():
    with pytest.raises(Co2BudgetInfeasible):
        _builder("ttw_grid", 5000.0)._update_co2_limits(_df(), 2030, "col", co2_non_lp_sim_kg=5001.0)


# --- optimizer -------------------------------------------------------------------------------------


def _stub_optimizer(scope, plan, km, kg_per_km=0.67, sim_days=180.0):
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    opt.config = SimpleNamespace(
        emissions_scope=scope,
        stages=[2025, 2030],
        stage_duration_years=5,
        diesel_tailpipe_co2=SimpleNamespace(kg_per_km_value=lambda: kg_per_km),
    )
    opt.fleet_state = SimpleNamespace(history={0: dict(plan), 1: dict(plan)})
    opt._vehicle_km = dict(km)
    opt._sim_duration_days = sim_days
    return opt


def test_optimizer_non_lp_part_only_on_ttw_grid():
    plan = {"bev0": BET, "bev1": ICET}
    km = {"bev0": 50_000.0, "bev1": 40_000.0}
    assert _stub_optimizer("depot_grid", plan, km)._co2_non_lp_sim_kg(1) is None
    assert _stub_optimizer("ttw_grid", plan, km)._co2_non_lp_sim_kg(1) == pytest.approx(40_000 * 0.67 * 180 / 365)


def test_post_solve_check_flags_public_charging_over_the_limit():
    from tandem.plan.co2_accounting import check_ttw_grid_budget

    factor = 5 * 365 / 180
    stage = {
        "co2_ttw_grid_prj_kg": 1100.0 * factor,
        "co2_extrapolation_factor": factor,
        "co2_public_charging_prj_kg": 150.0 * factor,
    }
    out = check_ttw_grid_budget(stage, 1000.0, 2030)
    assert out["co2_budget_ttw_grid_sim_kg"] == pytest.approx(1100.0)
    assert out["co2_budget_exceeded"] is True
    ok = check_ttw_grid_budget(dict(stage, co2_ttw_grid_prj_kg=1000.0 * factor), 1000.0, 2030)
    assert ok["co2_budget_exceeded"] is False
    none = check_ttw_grid_budget(stage, None, 2025)
    assert none["co2_budget_exceeded"] is False


def test_auto_baseline_takes_the_ttw_grid_emissions_on_that_scope():
    plan = {"bev0": ICET}
    factor = 5 * 365 / 180
    stage = {"co2_sim_kg": 400.0, "co2_ttw_grid_prj_kg": 1000.0 * factor, "co2_extrapolation_factor": factor}
    assert _stub_optimizer("depot_grid", plan, {"bev0": 1.0})._baseline_co2_kg(stage) == 400.0
    assert _stub_optimizer("ttw_grid", plan, {"bev0": 1.0})._baseline_co2_kg(stage) == pytest.approx(1000.0)


def test_diesel_only_under_the_budget_fails_with_a_clear_message():
    """All trucks on diesel: the tailpipe alone is the stage-1 baseline, so the 2030 limit (79 %) is
    below the tailpipe and the stage is refused before the solve with the numbers in the message."""
    km = {"bev0": 50_000.0, "bev1": 40_000.0}
    plan = {v: ICET for v in km}
    opt = _stub_optimizer("ttw_grid", plan, km)
    tailpipe = opt._co2_non_lp_sim_kg(1)
    limit = tailpipe * (1 - 0.042 * 5)
    with pytest.raises(Co2BudgetInfeasible) as err:
        ttw_grid_lp_cap_kg(limit, tailpipe, 2030)
    msg = str(err.value)
    assert "2030" in msg and "tailpipe" in msg
