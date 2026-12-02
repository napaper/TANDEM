"""
German GHG quota revenue (THG-Quote) per registered BET (docs/archive/decisions_entschieden.md D122 b).

What it is. Under the 38th BImSchV the electricity charged at a non-public depot counts only through a
flat estimate per registered vehicle and year (BAnz AT 28.10.2026 B4, class N3), never metered
(params/thg_quote/NOTES.md Q1, Q6). The certificate revenue of a BET is therefore a fixed amount per
BET and year, independent of the energy it charges:

    revenue of a stage = BET in the fleet of the stage x revenue per BET and year (stage year) x stage years

discounted exactly like the BET toll (tandem.plan.toll): one payment at the end of each year inside the
stage (diesel_opex.acc_discount_factor, OccursAt.END), then to the base year with the caller's `to_base`
(config_loader.discount_factor, the one stage discount formula). Positive = revenue.

Where it goes. Reported only, never into the REVOL-E-TION LP (like the toll):
- stage terms ghg_quota_* and npv_discounted_tco (SequentialStageOptimizer._diesel_opex_for_stage), where
  the revenue is added (costs are negative there); npv_discounted_incl_diesel keeps its D41 meaning;
- the D55 order: a truck's saving as a BET includes its quota revenue (ghg_quota_savings_by_vehicle). The
  amount is the same for every truck of a stage, so it never changes which trucks are chosen, it is
  carried so the saving stays "what the truck saves as a BET" in the same accounting as the stage terms.
Off by default (configs/base.yaml ghg_quota.enabled false), every chain without it is unchanged. Only
depots whose template country (scenario,country) matches ghg_quota.country_scope earn it.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

from .diesel_opex import _whole_years, acc_discount_factor
from .fleet_state import BET, ICET

__all__ = ["GHG_QUOTA_STAGE_FIELDS", "ghg_quota_terms_by_vehicle", "ghg_quota_stage_terms",
           "ghg_quota_savings_by_vehicle"]

GHG_QUOTA_STAGE_FIELDS = ("ghg_quota_revenue_eur", "ghg_quota_revenue_discounted_eur", "ghg_quota_bet_count",
                          "ghg_quota_rate_eur_per_bet_year")


def ghg_quota_terms_by_vehicle(
    plan_stage: Mapping[str, str],
    revenue_eur_per_bet_year: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
) -> Dict[str, Dict[str, float]]:
    """THE quota arithmetic. Per truck of `plan_stage` ({vehicle_id: 'ICET' | 'BET'}): its revenue in the
    stage, undiscounted (rate x stage years) and discounted (end of each year inside the stage, then
    `to_base`), and ghg_quota_bet 1 for a BET. 0 for a truck on diesel."""
    years = _whole_years(stage_duration_years)
    annuity = acc_discount_factor(years, wacc, occurs_at_begin=False)
    rate = float(revenue_eur_per_bet_year)
    out: Dict[str, Dict[str, float]] = {}
    for vid, powertrain in plan_stage.items():
        if powertrain not in (ICET, BET):
            raise ValueError(f"{vid}: unknown powertrain {powertrain!r}")
        bet = powertrain == BET
        out[vid] = {
            "ghg_quota_bet": 1 if bet else 0,
            "ghg_quota_revenue_eur": rate * years if bet else 0.0,
            "ghg_quota_revenue_discounted_eur": rate * annuity * to_base if bet else 0.0,
        }
    return out


def ghg_quota_stage_terms(per_vehicle: Mapping[str, Mapping[str, float]],
                          revenue_eur_per_bet_year: float) -> Dict[str, float]:
    """Stage fields: the sums of ghg_quota_terms_by_vehicle, the BET count and the rate of the stage."""
    return {
        "ghg_quota_revenue_eur": float(sum(v["ghg_quota_revenue_eur"] for v in per_vehicle.values())),
        "ghg_quota_revenue_discounted_eur": float(
            sum(v["ghg_quota_revenue_discounted_eur"] for v in per_vehicle.values())),
        "ghg_quota_bet_count": int(sum(v["ghg_quota_bet"] for v in per_vehicle.values())),
        "ghg_quota_rate_eur_per_bet_year": float(revenue_eur_per_bet_year),
    }


def ghg_quota_savings_by_vehicle(
    vehicle_ids: Sequence[str],
    revenue_eur_per_bet_year: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
) -> Dict[str, float]:
    """D55: what each truck gains in the stage as a BET instead of an ICET, in EUR of the base year, from
    ghg_quota_terms_by_vehicle (the function of the stage terms). Equal for every truck of a stage."""
    as_bet = ghg_quota_terms_by_vehicle({v: BET for v in vehicle_ids}, revenue_eur_per_bet_year,
                                        stage_duration_years, wacc, to_base)
    return {v: as_bet[v]["ghg_quota_revenue_discounted_eur"] for v in vehicle_ids}
