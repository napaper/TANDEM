"""D115 (a): the decoupled comparison of the hybrid ADP (depot_cost 'decoupled'). Pure, no solver.

The fleet decision is taken without the depot cost term D_k. The BET terms the coupled DP only sees inside D_k
(depot energy at the grid energy price with the charging losses, the GHG quota) enter the fleet cost as a
closed form (FleetViewParams), the depot investment (PV, storage, grid, charging park incl. its maintenance) and the public
charging premium do not. Numbers below are synthetic round numbers for the hand calculation, never model values."""

import math

import numpy as np
import pandas as pd
import pytest

from tandem.plan.config_loader import discount_factor
from tandem.plan.fleet_state import BET
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.hybrid import (FleetViewParams, Period, VehicleCostTable, annual_consumption_kwh_from_bev_log,
                                       build_period_space, build_periods, check_settings, dense_backward_dp,
                                       fleet_only_cost_arrays, fleet_view_bet_cost, fleet_view_params_from_chain,
                                       retime_trucks)
from tests.test_d66_groups import _toy
from tests.test_d97_hybrid import MAX_AGE, YEARS, _params


def _fv(quota=True, price=0.20):
    flat = lambda v: {y: v for y in YEARS}  # noqa: E731
    return FleetViewParams(energy_eur_per_kwh=flat(price), meter_per_consumption=flat(1.25),
                           quota_eur_per_bet_year=flat(3_000.0) if quota else None)


def test_settings_carry_depot_cost_and_the_file_stays_coupled():
    from tandem.plan.timing.hybrid_run import load_hybrid_settings
    s = load_hybrid_settings()
    assert s["depot_cost"] == "coupled"
    check_settings(dict(s, depot_cost="decoupled"))
    with pytest.raises(ValueError):
        check_settings(dict(s, depot_cost="none"))
    missing = dict(s)
    missing.pop("depot_cost")
    with pytest.raises(ValueError):
        check_settings(missing)


def test_fleet_view_bet_cost_matches_hand_calculation():
    q = 1.05
    p = Period(2027, 1, 0)
    df = q ** -2
    c = fleet_view_bet_cost(_params(), _fv(), 40_000.0, p)
    assert c["energy"] == pytest.approx(40_000.0 * 1.25 * 0.20 / q * df, rel=1e-12)   # opex, end of year
    assert c["quota"] == pytest.approx(-3_000.0 / q * df, rel=1e-12)                   # revenue, end of year
    assert c["total"] == pytest.approx(c["energy"] + c["quota"])
    assert "fixed" not in c  # charging point maintenance (bev,mntex_fix_glider) is depot cost
    assert fleet_view_bet_cost(_params(), _fv(quota=False), 40_000.0, p)["quota"] == 0.0


def test_stage_period_quota_is_the_chain_quota():
    """A five-year period books the quota exactly as tandem.plan.ghg_quota does in the chain."""
    from tandem.plan.ghg_quota import ghg_quota_terms_by_vehicle
    pr = _params()
    for k, year in enumerate(YEARS):
        to_base = discount_factor(year, 2025, pr.wacc)
        chain = ghg_quota_terms_by_vehicle({"v": BET}, 3_000.0, 5, pr.wacc, to_base)["v"]
        got = fleet_view_bet_cost(pr, _fv(), 10_000.0, Period(year, 5, k))["quota"]
        assert got == pytest.approx(-chain["ghg_quota_revenue_discounted_eur"], rel=1e-12)


def test_table_adds_the_fleet_view_to_bet_only():
    periods = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, periods), BandRule.single(), tie_break="annual_km_desc")
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    kwh = {v: 1.1 * x for v, x in km.items()}
    share = {v: 0.6 for v in km}
    plain = VehicleCostTable(_params(), groups, periods, km, share)
    fv = VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(), annual_kwh=kwh)
    for i, p in enumerate(periods):
        assert fv.base[i] == pytest.approx(plain.base[i])  # ICET unchanged
        for v in plain.bet[i]:
            extra = fleet_view_bet_cost(_params(), _fv(), kwh[v], p)["total"]
            assert fv.bet[i][v] == pytest.approx(plain.bet[i][v] + extra, rel=1e-12)
    with pytest.raises(ValueError):
        VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(), annual_kwh={"bev0": 1.0})


def test_decoupled_dp_ignores_the_depot_and_reacts_to_energy():
    periods = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, periods), BandRule.single(), tie_break="annual_km_desc")
    space = build_period_space(groups, periods, len(YEARS), "B", c3_floor_in_b=False)
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    kwh = {v: 1.1 * x for v, x in km.items()}
    share = {v: 0.6 for v in km}
    cheap = VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(price=0.0), annual_kwh=kwh)
    dear = VehicleCostTable(_params(), groups, periods, km, share, fleet_view=_fv(price=5.0), annual_kwh=kwh)
    arrays = fleet_only_cost_arrays(space, cheap)
    for i in range(len(periods)):
        expect = np.where(np.isfinite(arrays[i]), cheap.dense(i), math.inf)
        assert np.array_equal(np.isfinite(arrays[i]), np.isfinite(expect))
        assert np.allclose(arrays[i][np.isfinite(arrays[i])], cheap.dense(i)[np.isfinite(arrays[i])])
    early = dense_backward_dp(arrays)
    late = dense_backward_dp(fleet_only_cost_arrays(space, dear))
    assert space.contains_path(early.path) and space.contains_path(late.path)
    assert early.path[-1] == late.path[-1] == groups.sizes
    assert sum(map(sum, late.path)) <= sum(map(sum, early.path))  # dearer energy, never earlier
    assert sum(map(sum, late.path)) < sum(map(sum, early.path))


def test_fleet_view_params_from_chain_reads_the_stage_scenarios():
    class Quota:
        def rate(self, year):
            return {2025: 1.0, 2030: 2.0}[year] * 1000.0

    class Cfg:
        stages = [2025, 2030]
        ghg_quota = Quota()

    vals = {("public", "opex_spec_g2s"): {2025: 0.000134, 2030: 0.000120},
            ("bev", "eff_storage_roundtrip"): {2025: 0.9, 2030: 0.9},
            ("bev", "eff_chg_ac"): {2025: 0.926, 2030: 0.926},
            ("bev", "eff_chg_dc"): {2025: 0.95, 2030: 0.95}}
    read = lambda y, key, block="bev": vals[(block, key)][y]  # noqa: E731
    fv = fleet_view_params_from_chain(Cfg(), read, system="ac", quota_active=True)
    assert fv.energy_eur_per_kwh == {2025: pytest.approx(0.134), 2030: pytest.approx(0.120)}
    assert fv.meter_per_consumption[2025] == pytest.approx(1.0 / (0.9 * 0.926))
    assert fv.quota_eur_per_bet_year == {2025: 1000.0, 2030: 2000.0}
    dc = fleet_view_params_from_chain(Cfg(), read, system="dc", quota_active=False)
    assert dc.meter_per_consumption[2030] == pytest.approx(1.0 / (0.9 * 0.95))
    assert dc.quota_eur_per_bet_year is None


def test_annual_consumption_from_the_log_scales_with_sim_duration(tmp_path):
    idx = pd.date_range("2025-01-06", periods=48, freq="1h", tz="UTC")
    cols = pd.MultiIndex.from_product([["bev0", "bev1"], ["consumption", "dist"]])
    df = pd.DataFrame(0.0, index=idx, columns=cols)
    df[("bev0", "consumption")] = 10_000.0  # W over 48 h = 480 kWh
    df[("bev1", "consumption")] = 5_000.0
    path = tmp_path / "log.csv"
    df.to_csv(path)
    out = annual_consumption_kwh_from_bev_log(path, 2, sim_duration_days=2.0)
    assert out["bev0"] == pytest.approx(480.0 * 365 / 2)
    assert out["bev1"] == pytest.approx(240.0 * 365 / 2)
    with pytest.raises(ValueError):
        annual_consumption_kwh_from_bev_log(path, 3, sim_duration_days=2.0)


def test_decoupled_run_name_is_its_own_folder():
    from tandem.plan.timing.hybrid_run import hybrid_run_name
    assert hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", depot_cost="decoupled") == \
        "depot_a_adp_hybrid_stage_group_decoupled_b_quantile2"
    assert hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group") == \
        "depot_a_adp_hybrid_stage_group_b_quantile2"
    assert hybrid_run_name("depot_b", "B", "quantile2", False, "stage", "group", nodes_suffix=3) == \
        "depot_b_adp_hybrid_stage_group_n3_b_quantile2"


def test_decoupled_dry_run_plans_only_the_two_chains():
    from tandem.plan.timing.hybrid_run import decoupled_plan
    plan = decoupled_plan(6)
    assert plan["lp_total_upper_bound"] == 12 and plan["lp_grid"] == 0 and plan["lp_markov_upper_bound"] == 0
