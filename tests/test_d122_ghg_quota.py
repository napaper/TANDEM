"""D122 (b): German GHG quota (THG-Quote) revenue per registered BET, reported like the toll.

Depot charging counts only through a flat estimate per BET and year (docs/parameters_matrix.csv),
so the revenue is a fixed amount per BET and year, independent of the energy:

    revenue of a stage = BET in the stage x revenue per BET and year (stage year) x stage years

discounted like the BET toll (end of each year inside the stage, then to the base year), positive =
revenue, added to npv_discounted_tco (costs are negative there). Off by default, every existing chain
unchanged. The rate is TODO(param), a run with the quota on refuses to start until it is sourced.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tandem.plan.config_loader import GhgQuotaConfig, MultiStageConfig, TollConfig
from tandem.plan.diesel_opex import acc_discount_factor
from tandem.plan.fleet_state import BET, ICET
from tandem.plan.ghg_quota import (
    ghg_quota_savings_by_vehicle,
    ghg_quota_stage_terms,
    ghg_quota_terms_by_vehicle,
)
from tandem.plan.residual import discount_factor

REPO = Path(__file__).resolve().parents[1]
WACC = 0.063725
STAGES = [2025, 2030, 2035, 2040, 2045, 2050]
BASE_CHAIN = [
    "configs/base.yaml",
    "configs/depots/depot_a.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]
UK_CHAIN = [
    "configs/base.yaml",
    "configs/countries/uk.yaml",
    "configs/depots/uk_depot_c.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]
# Test fixture rates, NOT model values (the model values are in configs/base.yaml since D124,
# docs/parameters_matrix.csv).
RATES = {2025: 1000.0, 2030: 2000.0, 2035: 3000.0, 2040: 4000.0, 2045: 5000.0, 2050: 6000.0}


def _quota(**kw):
    raw = {"enabled": True, "country_scope": "de", "revenue_eur_per_bet_year": dict(RATES)}
    raw.update(kw)
    return GhgQuotaConfig.from_dict(raw)


def _chain(chain, *extra_dicts, tmp_path=None):
    paths = [str(REPO / c) for c in chain]
    for i, d in enumerate(extra_dicts):
        p = tmp_path / f"extra_{i}.yaml"
        p.write_text(yaml.safe_dump(d), encoding="utf-8")
        paths.append(str(p))
    return MultiStageConfig.from_yaml_chain(paths)


# --- config ----------------------------------------------------------------------------------------

BASE_RATES = {2025: 5890, 2030: 9816, 2035: 6135, 2040: 2454, 2045: 2454, 2050: 2454}  # D124 (a)


def test_base_yaml_has_the_block_on_with_the_d124_rates():
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    block = raw["ghg_quota"]
    assert block["enabled"] is True
    assert block["country_scope"] == "de"
    assert block["revenue_eur_per_bet_year"] == BASE_RATES
    text = (REPO / "configs/base.yaml").read_text(encoding="utf-8")
    assert "docs/parameters_matrix.csv" in text


def test_d124_rates_follow_the_documented_formula():
    """54,800 kWh x 0.0036 x multiplier x (94 - 0.4 x 113) kg/GJ x 260 / 1.02 EUR/t, multiplier averaged per stage."""
    kg = 54800 * 0.0036 * (94 - 0.4 * 113)
    price = 260 / 1.02
    mult = {2025: (0 + 0 + 4 + 4 + 4) / 5, 2030: 4, 2035: (3.5 + 3 + 2.5 + 2 + 1.5) / 5, 2040: 1, 2045: 1, 2050: 1}
    for year, rate in BASE_RATES.items():
        assert rate == round(kg * mult[year] / 1000 * price), year


def test_base_chain_loads_with_the_quota_on_and_runnable():
    cfg = _chain(BASE_CHAIN)
    assert cfg.ghg_quota is not None and cfg.ghg_quota.enabled is True
    assert not [k for k in cfg.unsourced_parameters() if k.startswith("ghg_quota")]
    assert cfg.ghg_quota.rate(2030) == 9816
    off = _chain(BASE_CHAIN + ["configs/sensitivity/d124_ghg_quota_off.yaml"])
    assert off.ghg_quota.enabled is False


def test_enabled_with_todo_refuses_the_run(tmp_path):
    todo = {y: "TODO(param)" for y in STAGES}
    cfg = _chain(BASE_CHAIN, {"ghg_quota": {"enabled": True, "revenue_eur_per_bet_year": todo}}, tmp_path=tmp_path)
    missing = cfg.unsourced_parameters()
    assert any(k.startswith("ghg_quota.revenue_eur_per_bet_year") for k in missing)
    with pytest.raises(ValueError, match="ghg_quota"):
        cfg.check_runnable()
    with pytest.raises(ValueError):
        cfg.ghg_quota.rate(2030)


def test_enabled_with_a_missing_stage_year_refuses_the_run():
    q = _quota(revenue_eur_per_bet_year={2025: 1.0, 2030: 2.0})
    assert "ghg_quota.revenue_eur_per_bet_year.2035 (missing)" in q.unsourced(STAGES)


def test_bad_values_are_rejected():
    with pytest.raises(ValueError):
        GhgQuotaConfig.from_dict({"country_scope": "de"})  # no switch
    with pytest.raises(ValueError):
        GhgQuotaConfig.from_dict({"enabled": "yes"})
    with pytest.raises(ValueError):
        _quota(revenue_eur_per_bet_year={2025: -1.0})
    with pytest.raises(ValueError):
        _quota(unknown_key=1)
    with pytest.raises(ValueError):
        _quota(country_scope="")


def test_country_scope_matches_case_insensitive():
    q = _quota()
    assert q.applies_to("DE") and q.applies_to("de")
    assert not q.applies_to("GB")


def test_uk_chain_keeps_the_quota_off(tmp_path):
    cfg = _chain(UK_CHAIN)
    assert cfg.ghg_quota is None or not cfg.ghg_quota.enabled
    # even switched on later in the chain, a GB depot is outside the scope 'de'
    on = _chain(UK_CHAIN, {"ghg_quota": {"enabled": True, "revenue_eur_per_bet_year": dict(RATES)}}, tmp_path=tmp_path)
    assert on.ghg_quota.enabled and on.ghg_quota.country_scope == "de"
    assert not on.ghg_quota.applies_to("GB")


# --- arithmetic ------------------------------------------------------------------------------------


def test_revenue_is_bet_count_times_rate_times_years_discounted_like_the_bet_toll():
    plan = {"bev0": BET, "bev1": ICET, "bev2": BET}
    to_base = discount_factor(2030, 2025, WACC)
    per = ghg_quota_terms_by_vehicle(plan, 2000.0, 5, WACC, to_base)
    st = ghg_quota_stage_terms(per, 2000.0)
    annuity = acc_discount_factor(5, WACC, occurs_at_begin=False)
    assert st["ghg_quota_bet_count"] == 2
    assert st["ghg_quota_revenue_eur"] == pytest.approx(2 * 2000.0 * 5)
    assert st["ghg_quota_revenue_discounted_eur"] == pytest.approx(2 * 2000.0 * annuity * to_base)
    assert per["bev1"]["ghg_quota_revenue_discounted_eur"] == 0.0
    # same discounting as the BET toll: km x share x rate replaced by a fixed amount per year
    from tandem.plan.toll import toll_terms_by_vehicle

    toll = toll_terms_by_vehicle({"bev0": BET}, {"bev0": 1.0}, {"bev0": 1.0}, 0.0, 2000.0, 5, WACC, to_base)
    assert per["bev0"]["ghg_quota_revenue_discounted_eur"] == pytest.approx(toll["bev0"]["toll_bet_discounted_eur"])


def test_saving_per_truck_is_its_revenue_as_bet():
    to_base = discount_factor(2035, 2025, WACC)
    sav = ghg_quota_savings_by_vehicle(["bev0", "bev1"], 3000.0, 5, WACC, to_base)
    as_bet = ghg_quota_terms_by_vehicle({"bev0": BET, "bev1": BET}, 3000.0, 5, WACC, to_base)
    for v in sav:
        assert sav[v] == pytest.approx(as_bet[v]["ghg_quota_revenue_discounted_eur"])


# --- optimizer stage terms -------------------------------------------------------------------------


def _stub_optimizer(plan, km, quota=None, active=None):
    """SequentialStageOptimizer without solver or template, enough for the diesel and quota terms."""
    from tandem.plan.config_loader import IcetCostConfig, VehicleMaintenanceConfig
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    opt.config = SimpleNamespace(
        stages=list(STAGES),
        stage_duration_years=5,
        wacc=WACC,
        fleet_replacement=SimpleNamespace(
            diesel_opex_trajectory={2025: 0.3397, 2030: 0.3769},
            diesel_opex_eur_per_km=0.3397,
            diesel_maintenance_eur_per_year=18350,
        ),
        vehicle_maintenance=VehicleMaintenanceConfig.from_dict(
            {"mode": "per_km", "diesel_eur_per_km": 0.219, "bet_eur_per_km": 0.157}
        ),
        icet_costs=IcetCostConfig(capex_eur_per_vehicle=133_000.0, ls_years=8),
        toll=TollConfig.from_dict({"enabled": False}),
    )
    if quota is not None:
        opt.config.ghg_quota = quota
    opt.fleet_state = SimpleNamespace(history={0: dict(plan), 1: dict(plan)})
    opt._annual_km = dict(km)
    opt._vehicle_km = dict(km)
    opt._toll_shares = None
    if active is not None:
        opt._ghg_quota_active = active
    return opt


KM = {"bev0": 90_000.0, "bev1": 30_000.0, "bev2": 60_000.0}


def test_off_gives_identical_stage_terms():
    plan = {"bev0": BET, "bev1": ICET, "bev2": ICET}
    stage = {"npv_discounted": -1_000_000.0}
    bare = _stub_optimizer(plan, KM)._diesel_opex_for_stage(1, 2030, dict(stage))
    off = _stub_optimizer(
        plan, KM, quota=GhgQuotaConfig.from_dict({"enabled": False}), active=False
    )._diesel_opex_for_stage(1, 2030, dict(stage))
    assert bare == off
    assert not any(k.startswith("ghg_quota") for k in off)
    s_bare = _stub_optimizer(plan, KM)._diesel_savings_by_stage(KM)
    s_off = _stub_optimizer(
        plan, KM, quota=GhgQuotaConfig.from_dict({"enabled": False}), active=False
    )._diesel_savings_by_stage(KM)
    assert s_bare == s_off


@pytest.mark.parametrize("year, idx", [(2025, 0), (2030, 1)])
def test_on_adds_the_revenue_to_the_tco(year, idx):
    plan = {"bev0": BET, "bev1": ICET, "bev2": BET}
    stage = {"npv_discounted": -1_000_000.0}
    off = _stub_optimizer(plan, KM)._diesel_opex_for_stage(idx, year, dict(stage))
    on = _stub_optimizer(plan, KM, quota=_quota(), active=True)._diesel_opex_for_stage(idx, year, dict(stage))
    to_base = discount_factor(year, 2025, WACC)
    annuity = acc_discount_factor(5, WACC, occurs_at_begin=False)
    expected = 2 * RATES[year] * annuity * to_base
    assert on["ghg_quota_revenue_discounted_eur"] == pytest.approx(expected)
    assert on["ghg_quota_revenue_eur"] == pytest.approx(2 * RATES[year] * 5)
    assert on["ghg_quota_bet_count"] == 2
    assert on["npv_discounted_tco"] == pytest.approx(off["npv_discounted_tco"] + expected)
    assert on["npv_discounted_incl_diesel"] == off["npv_discounted_incl_diesel"]  # D41 meaning kept


def test_diesel_only_plan_earns_nothing():
    plan = {v: ICET for v in KM}
    on = _stub_optimizer(plan, KM, quota=_quota(), active=True)._diesel_opex_for_stage(
        1, 2030, {"npv_discounted": -1.0}
    )
    assert on["ghg_quota_revenue_discounted_eur"] == 0.0 and on["ghg_quota_bet_count"] == 0


def test_enabled_but_out_of_scope_country_adds_nothing():
    plan = {"bev0": BET, "bev1": ICET, "bev2": BET}
    stage = {"npv_discounted": -1.0}
    off = _stub_optimizer(plan, KM)._diesel_opex_for_stage(1, 2030, dict(stage))
    out = _stub_optimizer(plan, KM, quota=_quota(), active=False)._diesel_opex_for_stage(1, 2030, dict(stage))
    assert out["npv_discounted_tco"] == off["npv_discounted_tco"]
    assert "ghg_quota_revenue_discounted_eur" not in out


def test_d55_savings_carry_the_revenue_uniformly_so_the_order_is_unchanged():
    plan = {v: ICET for v in KM}
    off = _stub_optimizer(plan, KM)._diesel_savings_by_stage(KM)
    on = _stub_optimizer(plan, KM, quota=_quota(), active=True)._diesel_savings_by_stage(KM)
    annuity = acc_discount_factor(5, WACC, occurs_at_begin=False)
    for idx, year in enumerate(STAGES[:2]):
        q = RATES[year] * annuity * discount_factor(year, 2025, WACC)
        for v in KM:
            assert on[idx][v] == pytest.approx(off[idx][v] + q)
        assert sorted(KM, key=lambda v: on[idx][v]) == sorted(KM, key=lambda v: off[idx][v])


def test_resolve_reads_the_depot_country_from_the_effective_template():
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    opt.config = SimpleNamespace(ghg_quota=_quota())
    assert opt._resolve_ghg_quota(country="DE") is True
    assert opt._resolve_ghg_quota(country="GB") is False
    opt.config = SimpleNamespace(ghg_quota=GhgQuotaConfig.from_dict({"enabled": False}))
    assert opt._resolve_ghg_quota(country="DE") is False
    opt.config = SimpleNamespace()
    assert opt._resolve_ghg_quota(country="DE") is False


# --- manifest --------------------------------------------------------------------------------------


def test_manifest_reports_the_revenue_total_per_stage_and_per_vehicle():
    from tandem.plan.manifest import kpis_from_stage_results, normalised_from_stage_results

    stages = {
        2025: {
            "stage_year": 2025,
            "fleet_size": 10,
            "npv_discounted": -10.0,
            "ghg_quota_revenue_discounted_eur": 3.0,
            "ghg_quota_revenue_eur": 4.0,
        },
        2030: {
            "stage_year": 2030,
            "fleet_size": 10,
            "npv_discounted": -10.0,
            "ghg_quota_revenue_discounted_eur": 7.0,
            "ghg_quota_revenue_eur": 9.0,
        },
    }
    k = kpis_from_stage_results(stages)
    assert k["ghg_quota_revenue_total_discounted_eur"] == 10.0
    assert k["per_stage"]["2030"]["ghg_quota_revenue_discounted_eur"] == 7.0
    assert k["per_stage"]["2030"]["ghg_quota_revenue_eur"] == 9.0
    n = normalised_from_stage_results(stages)
    assert n["per_vehicle"]["ghg_quota_revenue_total_discounted_eur_per_vehicle"] == 1.0
    schema = json.loads((REPO / "docs/manifest.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["kpis"]["properties"]["ghg_quota_revenue_total_discounted_eur"]["description"]
    assert "ghg_quota_revenue_total_discounted_eur" not in kpis_from_stage_results(
        {2025: {"stage_year": 2025, "npv_discounted": -1.0}}
    )
