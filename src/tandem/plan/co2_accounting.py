"""
Compute the CO2 headline figure of a run, tank to wheel plus grid (D75 a).

Reported only, the optimisation is untouched (the CO2 limit of the emissions pathway still
acts on the depot grid import alone, as before). Per stage, all in kg over the stage duration:

* co2_depot_grid_prj_kg: the depot's grid import times the stage's grid factor
  grid,co2_spec_g2s, extrapolated to the stage (the existing co2_prj_kg, same number).
* co2_public_charging_prj_kg: the energy the BET draw from public AC and DC charging
  (REVOL-E-TION's energy_ext_ac_yrl and energy_ext_dc_yrl per truck, per year) times the
  same grid factor of the stage, times the stage years. Public chargers draw from the same
  grid, so the same factor applies.
* co2_diesel_tailpipe_prj_kg: annual km of every truck still on ICET times the tailpipe
  factor of the depot (diesel_tailpipe_co2.kg_per_km in configs/depots/, questionnaire
  consumption times 2.67 kg CO2e/l, docs/parameters_matrix.csv), times the stage years. Tank-to-Wheel, no
  upstream chain (D75 option b not chosen).
* co2_ttw_grid_prj_kg: the sum of the three, the D75 headline.

co2_prj_kg (manifest co2_project_t) keeps its old meaning, depot grid import only.

D123 (b) adds the switch emissions.scope 'ttw_grid' (bottom of this module): the pathway limit then
covers the sum above, the tailpipe is subtracted from the LP cap. Since D126 (a) public charging is
inside REVOL-E-TION's CO2 constraint (scenario,co2_spec_ext, ninth adaptation), the check after the
solve is a consistency check that should never fire. With the default 'depot_grid' everything here
stays reported only.
"""

from typing import Dict, List, Mapping, Optional

STAGE_CO2_FIELDS = (
    "co2_depot_grid_prj_kg",
    "co2_public_charging_prj_kg",
    "co2_diesel_tailpipe_prj_kg",
    "co2_ttw_grid_prj_kg",
)


def _bet_public_kwh_per_year(vehicles: List[Mapping]) -> float:
    total = 0.0
    for rec in vehicles:
        if rec.get("powertrain") != "bet":
            continue
        ac, dc = rec.get("ext_ac_kwh_per_year"), rec.get("ext_dc_kwh_per_year")
        if ac is None or dc is None:
            raise ValueError(
                f"D75: BET {rec.get('id')} has no public charging energy in its record "
                "(REVOL-E-TION vehicle block missing), the public charging CO2 is unknown"
            )
        total += float(ac) + float(dc)
    return total


def _icet_km_per_year(vehicles: List[Mapping]) -> float:
    total = 0.0
    for rec in vehicles:
        if rec.get("powertrain") != "icet":
            continue
        km = rec.get("annual_km")
        if km is None:
            raise ValueError(
                f"D75: diesel truck {rec.get('id')} has no annual km in its record, the tailpipe CO2 is unknown"
            )
        total += float(km)
    return total


def stage_co2_terms(
    stage_result: Mapping,
    vehicles: List[Mapping],
    stage_duration_years: float,
    tailpipe_kg_per_km: Optional[float],
) -> Dict[str, Optional[float]]:
    """The D75 terms of one successful stage. `tailpipe_kg_per_km` None means the config has no
    diesel_tailpipe_co2 block (snapshots up to v2.1): the tailpipe term and the total are then
    None, not 0. A stage that did not solve gets None everywhere."""
    if stage_result.get("status") != "successful":
        return {f: None for f in STAGE_CO2_FIELDS}
    depot = stage_result.get("co2_prj_kg")
    factor = stage_result.get("co2_spec_g2s_kg_per_kwh")
    if depot is None or factor is None:
        raise ValueError("D75: successful stage without co2_prj_kg or co2_spec_g2s_kg_per_kwh")
    public = _bet_public_kwh_per_year(vehicles) * float(factor) * stage_duration_years
    tailpipe = None
    if tailpipe_kg_per_km is not None:
        tailpipe = _icet_km_per_year(vehicles) * float(tailpipe_kg_per_km) * stage_duration_years
    total = None if tailpipe is None else float(depot) + public + tailpipe
    return {
        "co2_depot_grid_prj_kg": float(depot),
        "co2_public_charging_prj_kg": public,
        "co2_diesel_tailpipe_prj_kg": tailpipe,
        "co2_ttw_grid_prj_kg": total,
    }


# ---------------------------------------------------------------------------------------------
# D123 (b): CO2 budget on Scope 1 plus 2 (emissions.scope 'ttw_grid')
# ---------------------------------------------------------------------------------------------
#
# The pathway limit (MultiStageConfig.calculate_co2_limit) is in kg over the SIMULATED period, the unit
# of REVOL-E-TION's scenario,co2_max (sum of grid import x co2_spec_g2s over the simulated timesteps).
# Every term here is in that unit. The annualisation factor 365 / sim_duration_days is the one of
# results_parser (co2_extrapolation_factor = stage years x 365 / sim days) and of
# diesel_opex.annual_km_from_bev_log, so a sim-period term times co2_extrapolation_factor is exactly
# the reported *_prj_kg term (Invariant 5).

DAYS_PER_YEAR = 365.0
"""Days per year of the annualisation, the 365 of results_parser and diesel_opex (Invariant 5)."""

CO2_BUDGET_REL_TOL = 1e-6
"""Relative tolerance of the post-solve budget check, the LP's own feasibility tolerance order. A
numerical tolerance, not a model parameter."""


class Co2BudgetInfeasible(RuntimeError):
    """A stage cannot meet the Scope 1 plus 2 limit (D123): the fleet set's tailpipe alone exceeds it,
    found before the solve."""


def tailpipe_sim_kg(
    plan_stage: Mapping[str, str],
    annual_km_by_vehicle: Mapping[str, float],
    tailpipe_kg_per_km: float,
    sim_duration_days: float,
) -> float:
    """Tailpipe CO2 of the trucks on ICET in `plan_stage` over the simulated period: annual km x
    tailpipe factor x sim days / 365. Fixed by the fleet set before the LP (the LP does not see the
    diesel trucks). A truck on ICET without km raises, there is no silent zero."""
    if not sim_duration_days or sim_duration_days <= 0:
        raise ValueError(f"D123: sim_duration_days must be > 0, got {sim_duration_days!r} (Invariant 5)")
    total = 0.0
    for vid, powertrain in plan_stage.items():
        if powertrain != "ICET":
            continue
        if vid not in annual_km_by_vehicle:
            raise ValueError(f"D123: diesel truck {vid} has no annual km, its tailpipe CO2 is unknown")
        total += float(annual_km_by_vehicle[vid])
    return total * float(tailpipe_kg_per_km) * float(sim_duration_days) / DAYS_PER_YEAR


def ttw_grid_lp_cap_kg(limit_kg: float, non_lp_kg: float, year: int) -> float:
    """The LP cap of a 'ttw_grid' stage on depot grid plus public charging (D126 a): the Scope 1 plus 2
    limit minus the part the LP cannot change (tailpipe of the stage's diesel trucks), kg per simulated
    period. A fleet set whose tailpipe
    alone exceeds the limit is infeasible, raised before any solve."""
    limit_kg, non_lp_kg = float(limit_kg), float(non_lp_kg)
    if non_lp_kg > limit_kg:
        raise Co2BudgetInfeasible(
            f"D123 CO2 budget (emissions.scope 'ttw_grid') infeasible in stage {year}: the diesel tailpipe "
            f"of the trucks still on ICET is {non_lp_kg / 1000:,.1f} t per simulated period, the Scope 1 "
            f"plus 2 limit is {limit_kg / 1000:,.1f} t. No depot energy system can close that gap, the "
            "stage would need more BET than the fleet rule (C3) gives. A diesel_only chain is expected "
            "to stop here."
        )
    return limit_kg - non_lp_kg


def ttw_grid_sim_kg(stage_result: Mapping) -> float:
    """Scope 1 plus 2 of a solved stage over the simulated period: co2_ttw_grid_prj_kg divided by the
    stage's co2_extrapolation_factor (results_parser)."""
    total = stage_result.get("co2_ttw_grid_prj_kg")
    factor = stage_result.get("co2_extrapolation_factor")
    if total is None or not factor:
        raise ValueError(
            "D123: stage without co2_ttw_grid_prj_kg or co2_extrapolation_factor, the Scope 1 "
            "plus 2 emissions are unknown (diesel_tailpipe_co2 block missing?)"
        )
    return float(total) / float(factor)


def check_ttw_grid_budget(stage_result: Mapping, limit_kg: Optional[float], year: int) -> Dict[str, object]:
    """After the solve: Scope 1 plus 2 of the stage against its limit, a consistency check. Since D126 (a)
    the LP keeps depot grid plus public charging within limit minus tailpipe (scenario,co2_spec_ext at the
    stage's grid factor, the factor of the reported public term), so co2_budget_exceeded True means the
    LP constraint and the accounting disagree, a defect, not a budget outcome. Returns the stage fields
    co2_budget_ttw_grid_sim_kg, co2_budget_public_charging_sim_kg and co2_budget_exceeded. `limit_kg`
    None = no limit in this stage (stage 1 with auto_baseline, pathway none)."""
    actual = ttw_grid_sim_kg(stage_result)
    factor = float(stage_result["co2_extrapolation_factor"])
    public = stage_result.get("co2_public_charging_prj_kg")
    exceeded = limit_kg is not None and actual > float(limit_kg) * (1.0 + CO2_BUDGET_REL_TOL)
    return {
        "co2_budget_ttw_grid_sim_kg": actual,
        "co2_budget_public_charging_sim_kg": float(public) / factor if public is not None else None,
        "co2_budget_exceeded": bool(exceeded),
    }
