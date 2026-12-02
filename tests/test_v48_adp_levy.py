"""v4.8: the UK HGV levy in the closed-form vehicle cost of the hybrid ADP (ADP Depot C, Anna 2026-11-16).

The stage LP books the levy with the toll (toll_terms_by_vehicle). D_k is the stage LP cost minus the closed form,
so a levy missing in the closed form sat in D_k and the decoupled comparison lost it. With the levy in the closed form
it leaves D_k. The German chain has no levy and must stay bit for bit.
"""
import dataclasses

from tandem.plan.config_loader import discount_factor
from tandem.plan.diesel_opex import acc_discount_factor
from tandem.plan.fleet_state import BET, ICET
from tandem.plan.timing.hybrid import Period, truck_period_cost
from tests.test_d97_hybrid import YEARS, _params


def _with_levy(diesel=697.0, bet=0.0):
    return dataclasses.replace(_params(toll=True), toll_diesel_eur_per_km={y: 0.0 for y in YEARS},
                               toll_bet_eur_per_km={y: 0.0 for y in YEARS},
                               levy_diesel_eur_per_year={y: diesel for y in YEARS},
                               levy_bet_eur_per_year={y: bet for y in YEARS})


def test_levy_adds_the_annuity_of_the_annual_charge_to_the_diesel_truck():
    p = _with_levy()
    no = dataclasses.replace(p, levy_diesel_eur_per_year=None, levy_bet_eur_per_year=None)
    period = Period(2030, 5, 1)
    with_levy = truck_period_cost(p, 50_000.0, 0.0, ICET, period)
    without = truck_period_cost(no, 50_000.0, 0.0, ICET, period)
    expected = 697.0 * acc_discount_factor(5, p.wacc, occurs_at_begin=False) * discount_factor(2030, 2025, p.wacc)
    assert abs((with_levy["toll"] - without["toll"]) - expected) < 1e-6
    assert with_levy["capital"] == without["capital"] and with_levy["fuel"] == without["fuel"]


def test_exempt_bet_pays_no_levy():
    p = _with_levy(bet=0.0)
    assert truck_period_cost(p, 50_000.0, 0.0, BET, Period(2030, 5, 1))["toll"] == 0.0


def test_german_chain_without_levy_unchanged():
    p = _params(toll=True)
    assert p.levy_diesel_eur_per_year is None and p.levy_bet_eur_per_year is None
    for pt in (ICET, BET):
        a = truck_period_cost(p, 40_000.0, 0.6, pt, Period(2035, 5, 2))
        b = truck_period_cost(dataclasses.replace(p, levy_diesel_eur_per_year={y: 0.0 for y in YEARS},
                                                  levy_bet_eur_per_year={y: 0.0 for y in YEARS}),
                              40_000.0, 0.6, pt, Period(2035, 5, 2))
        assert a == b
