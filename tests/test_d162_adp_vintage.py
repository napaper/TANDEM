"""D162, review M2: the hybrid ADP on purchase-price (vintage) accounting of the BET, capital_booking 'vintage'.

The DP term must equal what the chain's vintage KPI books for the same truck (tandem.plan.vintage, D76 a, D154 2).
Synthetic round numbers only."""

import pytest

from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.hybrid import (BetVintageParams, VehicleCostTable, bet_vintage_by_switch_stage,
                                       bet_vintage_params_from_chain, bet_vintage_period_terms, build_periods,
                                       check_settings, retime_trucks)
from tandem.plan.vintage import build_bet_vintages, compute_vintage_correction
from tests.test_d66_groups import _toy
from tests.test_d97_hybrid import MAX_AGE, YEARS, _params

BATTERY_WH = 500_000.0
WH_PRICE = {2025: 0.30, 2030: 0.25, 2035: 0.20, 2040: 0.18, 2045: 0.16, 2050: 0.15}
CHARGER = {2025: 20_000.0, 2030: 18_000.0, 2035: 16_000.0, 2040: 15_000.0, 2045: 15_000.0, 2050: 15_000.0}


def _vp(renewal=2, ls=8.0):
    return BetVintageParams(price_eur={y: WH_PRICE[y] * BATTERY_WH + CHARGER[y] for y in YEARS}, ls_years=ls,
                            renewal_stages=renewal)


def _chain_correction(s, renewal=2, ls=8.0):
    """The chain's own vintage KPI for one BET bought in stage s and renewed every `renewal` stages."""
    pr = _params()
    purchases = {y: (1 if (k >= s and (k - s) % renewal == 0) else 0) for k, y in enumerate(YEARS)}
    prices = {y: {"bev_battery": WH_PRICE[y], "bev_charger": CHARGER[y]} for y in YEARS}
    vint = build_bet_vintages(purchases, prices, BATTERY_WH, ls)
    return compute_vintage_correction(vint, YEARS, prices, base_year=2025, wacc=pr.wacc,
                                      stage_duration_years=pr.stage_duration).delta_discounted_eur


def test_settings_vintage_needs_the_stage_grid():
    from tandem.plan.timing.hybrid_run import load_hybrid_settings
    s = load_hybrid_settings()
    assert s["capital_booking"] == "stage_annuity"
    check_settings(dict(s, capital_booking="vintage", resolution="stage", rate_mode="stage_constant"))
    with pytest.raises(ValueError):
        check_settings(dict(s, capital_booking="vintage", resolution="annual"))


@pytest.mark.parametrize("renewal,ls", [(2, 8.0), (1, 5.0), (3, 12.0)])
def test_switch_stage_correction_equals_the_chain_kpi(renewal, ls):
    v = bet_vintage_by_switch_stage(_params(), _vp(renewal, ls))
    for s in range(len(YEARS)):
        assert v[s] == pytest.approx(_chain_correction(s, renewal, ls), rel=1e-12, abs=1e-9)
    if ls > 5:  # carried into a later stage: with falling prices the vintage basis costs more
        assert v[0] > 0
    else:  # bought again every stage, nothing carried over
        assert v == [0.0] * len(YEARS)


def test_period_terms_telescope_to_the_truck_correction():
    periods = build_periods(YEARS, 5, "stage")
    eps = bet_vintage_period_terms(_params(), _vp(), periods)
    v = bet_vintage_by_switch_stage(_params(), _vp())
    for s in range(len(YEARS)):
        assert sum(eps[s:]) == pytest.approx(v[s], rel=1e-12, abs=1e-9)
    with pytest.raises(ValueError):
        bet_vintage_period_terms(_params(), _vp(), build_periods(YEARS, 5, "annual"))


def test_flat_prices_give_no_term():
    flat = BetVintageParams(price_eur={y: 100.0 for y in YEARS}, ls_years=8.0, renewal_stages=2)
    assert bet_vintage_period_terms(_params(), flat, build_periods(YEARS, 5, "stage")) == [0.0] * len(YEARS)


def test_table_adds_the_term_to_every_bet_and_nothing_else():
    periods = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, periods), BandRule.single(), tie_break="annual_km_desc")
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    share = {v: 0.6 for v in km}
    eps = bet_vintage_period_terms(_params(), _vp(), periods)
    plain = VehicleCostTable(_params(), groups, periods, km, share)
    vint = VehicleCostTable(_params(), groups, periods, km, share, bet_extra_by_period=eps)
    for i in range(len(periods)):
        assert vint.base[i] == pytest.approx(plain.base[i], rel=1e-12)
        for v in plain.bet[i]:
            assert vint.bet[i][v] == pytest.approx(plain.bet[i][v] + eps[i], rel=1e-12)
    with pytest.raises(ValueError):
        VehicleCostTable(_params(), groups, periods, km, share, bet_extra_by_period=eps[:2])


def test_params_from_chain_with_and_without_park():
    class Cfg:
        stages = list(YEARS)

    rows = {"capex_spec": WH_PRICE, "size_storage_preexisting": {y: BATTERY_WH for y in YEARS},
            "capex_fix_charger": CHARGER, "ls": {y: 8.0 for y in YEARS}}
    read = lambda y, key: rows[key][y]  # noqa: E731
    no_park = bet_vintage_params_from_chain(Cfg(), read, 2, park=False)
    assert no_park.price_eur[2030] == pytest.approx(0.25 * BATTERY_WH + 18_000.0)
    with_park = bet_vintage_params_from_chain(Cfg(), read, 2, park=True)
    assert with_park.price_eur[2030] == pytest.approx(0.25 * BATTERY_WH)
    with pytest.raises(ValueError):
        bet_vintage_params_from_chain(Cfg(), read, 0, park=True)


def test_vintage_run_name():
    from tandem.plan.timing.hybrid_run import hybrid_run_name
    assert hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", capital_booking="vintage") == \
        "depot_a_adp_hybrid_stage_group_vintage_b_quantile2"
    assert hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group", depot_cost="decoupled",
                           capital_booking="vintage") == "depot_a_adp_hybrid_stage_group_decoupled_vintage_b_quantile2"
