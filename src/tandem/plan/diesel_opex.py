"""
Diesel operating cost for the vehicles a plan has not yet electrified (D10 step 1,
the internal decision log, flag-gated via fleet_replacement.diesel_opex_in_objective).

Why this exists. D10's own measurement (the internal decision log, run
2026-09-03_a3_timing_force) found that the model has no force pulling
electrification earlier: diesel trucks carry no cost in the objective, so
electrifying costs money and not electrifying is free. This module is the first
half of the fix - a term that prices the ICET vehicles a plan still runs, so a
later Greedy pass (not built here) has something real to weigh against the cost
of electrifying sooner. C3's own constraint (100% of the electrifiable subset by
2050, monotonic - once BET, stays BET) is unchanged; only the vehicles still on
diesel in a given stage are costed, never removed from the plan.

What this module is NOT, in this step. It does not read fleet_state.py's
FleetState, it is not called from sequential_optimizer.py or scenario_builder.py,
and it does not touch coupled_search.py/surrogate.py's existing timing search. It
takes an already-computed per-stage powertrain plan and already-computed annual
km per vehicle, and returns a discounted cost - nothing here decides a plan or
runs REVOL-E-TION. Wiring it into an actual objective is deliberately left for a
later, explicitly-approved step; today's production path
(fleet_replacement.diesel_opex_in_objective defaults to False) calls none of this.

Where the km figure comes from (see annual_km_from_bev_log), and a unit bug found
getting there. Every vehicle's own duty cycle is already read once, from the
stage-1 bev_log, by fleet_state.compute_electrification_scores() - the same file,
the same per-timestep granularity. REVOL-E-TION's own bev_log carries a "dist"
column alongside "consumption". Its cost parameter, opex_spec_dist, is documented
as "cost in currency per driven distance in km" - but that describes the cost
rate's intended unit, not what unit the telematics-derived "dist" column actually
holds, and those turn out to disagree. Summing "dist" as-is and dividing by the
summed energy ("consumption" x timestep hours) gives 0.00115 kWh/km for a real
Depot A vehicle - physically meaningless. Dividing the same "dist" sum by 1000
first gives 1.149 kWh/km, matching the DT-TECH-sourced consumption figure in
docs/parameters_matrix.csv (BET Glider row, ~1.19 kWh/km) to within real-world
driving-cycle variation. "dist" is in meters, not km, despite the parameter
description it feeds; annual_km_from_bev_log converts explicitly rather than
assuming the column name matches the model parameter's documented unit. This is
latent, not yet a live bug: opex_spec_dist is 0 for every SubFleet in the current
scenario (no diesel or BET distance cost is charged today), so nothing downstream
has used "dist" as a distance in cost terms until this module.

Summed over the representative period and extrapolated to a full year with the
same (365 / sim_duration_days) factor results_parser.py already uses to
extrapolate CO2 from the simulation period to the project year (Invariant 5),
this gives one annual-km figure per real vehicle, constant across stages because
the duty cycle itself does not change stage to stage in this model
(fleet_state.py scores each vehicle once, from stage 1, for the same reason).

Discounting matches residual.py's own convention exactly (same discount_factor,
reused here rather than re-derived) so a diesel-cost figure and a residual-credit
figure discount to the same base year the same way.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .fleet_state import ICET
from .residual import discount_factor

__all__ = [
    "DieselOpexReport",
    "annual_km_from_bev_log",
    "diesel_opex_for_stage",
    "compute_diesel_opex",
    "diesel_opex_for_stage_present_value",
    "diesel_opex_split_present_value",
    "icet_capex_for_stage",
    "icet_capex_for_stage_present_value",
    "diesel_savings_by_vehicle",
    "diesel_terms_by_vehicle",
]


METERS_PER_KM = 1000.0


def annual_km_from_bev_log(
    bev_log_path: Path,
    num_vehicles: int,
    sim_duration_days: float,
    *,
    dist_unit: str = "m",
) -> Dict[str, float]:
    """Annual km per real vehicle, from the stage-1 bev_log's own "dist" column.

    `dist_unit` is the unit of that column in this log, "m" or "km". It differs
    between logs (measured 2026-10-01: Depot A metres, Depot B km, the D20 builder
    writes km), so it is a depot setting (`demand.bev_log_dist_unit`) and never
    assumed. The default "m" keeps the historical Depot A behaviour.

    "dist" is in meters, not km, despite its cost parameter (opex_spec_dist) being
    documented in EUR/km - see module docstring for the cross-check against the
    DT-TECH consumption figure that found this. Summed per vehicle over the
    representative period, converted to km, and extrapolated to a full year with
    the same (365 / sim_duration_days) factor results_parser.py uses for CO2
    (Invariant 5). Reads the same file fleet_state.compute_electrification_scores()
    does, so a caller already holding that path does not need a second source of
    vehicle ids.
    """
    if dist_unit not in ("m", "km"):
        raise ValueError(f"dist_unit must be 'm' or 'km', got {dist_unit!r}")
    divisor = METERS_PER_KM if dist_unit == "m" else 1.0
    df = pd.read_csv(bev_log_path, header=[0, 1], index_col=0)
    available_vehicles = set(df.columns.get_level_values(0))
    factor = 365.0 / sim_duration_days

    annual_km: Dict[str, float] = {}
    for i in range(num_vehicles):
        vehicle_id = f"bev{i}"
        if vehicle_id not in available_vehicles:
            raise ValueError(
                f"Vehicle '{vehicle_id}' not found in {bev_log_path} "
                f"(expected {num_vehicles} vehicles, bev0..bev{num_vehicles - 1})"
            )
        sim_km = float(df[(vehicle_id, "dist")].astype(float).sum()) / divisor
        annual_km[vehicle_id] = sim_km * factor

    return annual_km


def diesel_opex_for_stage(
    plan_stage: Dict[str, str],
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    maintenance_eur_per_year: float = 0.0,
    *,
    maintenance_eur_per_km: float = 0.0,
) -> float:
    """Undiscounted diesel operating cost for one stage: sum over vehicles still on
    ICET of (annual_km * diesel_opex_eur_per_km + maintenance_eur_per_year) *
    stage_duration_years, plus annual_km * maintenance_eur_per_km * stage_duration_years
    with per-km maintenance (D74 b, config_loader.VehicleMaintenanceConfig). The two
    maintenance forms are alternatives, the caller passes one of them and 0 for the other.

    `plan_stage` is one stage's powertrain snapshot, e.g. FleetState.history[i]:
    {vehicle_id: "ICET" | "BET"}. A vehicle missing from `annual_km_by_vehicle` is
    treated as 0 km rather than raising, so a caller can pass a partial map (e.g.
    while testing) without every vehicle needing a duty cycle. Its maintenance still
    counts, the truck exists whether or not its duty cycle is known.

    `maintenance_eur_per_year` (D26, the internal decision log): fixed diesel maintenance per
    vehicle and year, fleet_replacement.diesel_maintenance_eur_per_year. It is kept
    apart from the km rate because the km rate carries fuel only since D26. The
    default 0.0 reproduces the behaviour before this argument existed.
    """
    _check_maintenance_forms(maintenance_eur_per_year, maintenance_eur_per_km)
    total = sum(
        (annual_km_by_vehicle.get(vehicle_id, 0.0) * diesel_opex_eur_per_km + maintenance_eur_per_year)
        * stage_duration_years
        for vehicle_id, powertrain in plan_stage.items()
        if powertrain == ICET
    )
    if maintenance_eur_per_km:
        # Kept apart so that the lump sum path (per km 0) is bit for bit the v2.1 sum.
        total += (
            sum(
                annual_km_by_vehicle.get(vehicle_id, 0.0)
                for vehicle_id, powertrain in plan_stage.items()
                if powertrain == ICET
            )
            * maintenance_eur_per_km
            * stage_duration_years
        )
    return total


def _check_maintenance_forms(per_year: float, per_km: float) -> None:
    """D74: maintenance is either per year (lump sum) or per km, never both on one truck."""
    if per_year and per_km:
        raise ValueError(
            "diesel maintenance given both per year and per km, the forms are alternatives "
            "(D74, vehicle_maintenance.mode)"
        )


def acc_discount_factor(years: int, wacc: float, occurs_at_begin: bool) -> float:
    """Present value at stage start of 1 EUR per year over `years` years, the same formula
    as REVOL-E-TION's economics.utils.acc_discount (OccursAt.BEGIN = 1, END = 0). The one
    annuity of TANDEM, analysis/tco_comparison.py calls it (review 2026-10-27)."""
    if wacc == 0:
        return float(years)
    q = 1.0 + wacc
    return (q ** (1.0 if occurs_at_begin else 0.0)) * (1.0 - q**-years) / wacc


_acc_discount_factor = acc_discount_factor  # name used before 2026-10-27


def diesel_opex_for_stage_present_value(
    plan_stage: Dict[str, str],
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    wacc: float,
    maintenance_eur_per_year: float = 0.0,
    *,
    maintenance_eur_per_km: float = 0.0,
) -> float:
    """Diesel operating cost of one stage as a present value at the start of the stage,
    discounted year by year inside the stage the way REVOL-E-TION discounts its own cost
    types (decision D41 b): fuel like opex at the end of each year, maintenance
    like mntex at the beginning (economics/abstractclasses.py, CostType OPEX and MNTEX).
    Multiply by residual.discount_factor(stage_year, base_year, wacc) to reach the base
    year, as for the stage NPV.

    diesel_opex_for_stage (undiscounted, annual cost x stage years) is left unchanged
    for coupled_search, whose pinned D8-R2 results depend on it.
    """
    fuel, maintenance = diesel_opex_split_present_value(
        plan_stage,
        annual_km_by_vehicle,
        diesel_opex_eur_per_km,
        stage_duration_years,
        wacc,
        maintenance_eur_per_year,
        maintenance_eur_per_km=maintenance_eur_per_km,
    )
    return fuel + maintenance


def _whole_years(stage_duration_years: float) -> int:
    years = int(round(stage_duration_years))
    if abs(years - stage_duration_years) > 1e-9:
        raise ValueError(f"stage_duration_years must be whole years, got {stage_duration_years}")
    return years


def diesel_opex_split_present_value(
    plan_stage: Dict[str, str],
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    wacc: float,
    maintenance_eur_per_year: float = 0.0,
    *,
    maintenance_eur_per_km: float = 0.0,
) -> tuple:
    """(fuel, maintenance) of diesel_opex_for_stage_present_value, apart, for the cost
    breakdown of D54 (analysis/tco_comparison.py). Their sum is that function's value.

    Lump sum maintenance (per truck and year) is discounted like mntex, at the begin of each
    year (D41 b). Per-km maintenance (D74 b) is discounted at the end of each year, like the
    fuel and like REVOL-E-TION's bev,opex_spec_dist (CostType OPEX), so that diesel and BET
    maintenance per km carry the same timing."""
    _check_maintenance_forms(maintenance_eur_per_year, maintenance_eur_per_km)
    years = _whole_years(stage_duration_years)
    icet = [v for v, p in plan_stage.items() if p == ICET]
    km = sum(annual_km_by_vehicle.get(v, 0.0) for v in icet)
    fuel = km * diesel_opex_eur_per_km
    maintenance = len(icet) * maintenance_eur_per_year
    maintenance_pv = maintenance * _acc_discount_factor(years, wacc, occurs_at_begin=True)
    if maintenance_eur_per_km:
        maintenance_pv += km * maintenance_eur_per_km * _acc_discount_factor(years, wacc, occurs_at_begin=False)
    return (fuel * _acc_discount_factor(years, wacc, occurs_at_begin=False), maintenance_pv)


def _icet_capex_factors(ls_years: int, stage_duration_years: float):
    """Cash-flow factors of one truck over the stage, years 0 to the stage end, exactly as
    REVOL-E-TION's CapexEvaluator._calc_cashflow_factors builds them for a component with
    consider_preexisting True and age 0 (economics/evaluators.py): the price at year 0 and at
    every multiple of the lifespan inside the stage, minus the linear residual value of what is
    left of the lifespan at the stage end (calc_lifetime_remaining, calc_residual_value with
    residual_at_ls 0). Cost change ratio 1, as icev,ccr in chapter 4."""
    years = _whole_years(stage_duration_years)
    if int(ls_years) != ls_years or ls_years < 1:
        raise ValueError(f"ls_years must be a whole number >= 1, got {ls_years}")
    factors = [0.0] * (years + 1)
    for year in range(0, years, int(ls_years)):
        factors[year] = 1.0
    remaining = (-years) % int(ls_years)
    factors[-1] = -remaining / float(ls_years)
    return factors


def icet_capex_for_stage(
    n_icet: int, capex_eur_per_vehicle: float, ls_years: int, stage_duration_years: float
) -> float:
    """ICET capital of one stage, undiscounted, purchase minus residual value, the same
    quantity as REVOL-E-TION's capex_prj for a BET (D54). Every truck on ICET in the stage
    is charged, as every BET in a stage is charged by REVOL-E-TION
    (bev,capex_glider_preexisting True), so the two powertrains are booked alike."""
    return n_icet * capex_eur_per_vehicle * sum(_icet_capex_factors(ls_years, stage_duration_years))


def icet_capex_for_stage_present_value(
    n_icet: int, capex_eur_per_vehicle: float, ls_years: int, stage_duration_years: float, wacc: float
) -> float:
    """icet_capex_for_stage as a present value at the start of the stage, discounted like
    REVOL-E-TION discounts capex (OccursAt.BEGIN, factor 1 / (1 + wacc)^t for year t), the
    quantity of capex_dis. Multiply by residual.discount_factor(stage_year, base_year, wacc)
    to reach the base year, as for the stage NPV."""
    factors = _icet_capex_factors(ls_years, stage_duration_years)
    pv = sum(f / (1.0 + wacc) ** t for t, f in enumerate(factors))
    return n_icet * capex_eur_per_vehicle * pv


def diesel_savings_by_vehicle(
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
    maintenance_eur_per_year: float = 0.0,
    icet_capex_eur_per_vehicle: Optional[float] = None,
    icet_ls_years: Optional[int] = None,
    *,
    maintenance_eur_per_km: float = 0.0,
) -> Dict[str, float]:
    """D55 (a): what each truck saves on the diesel side in one stage if it runs as a BET,
    in EUR of the base year. Exactly the share of that truck in what the series books for the
    trucks on ICET (SequentialStageOptimizer._diesel_opex_for_stage): fuel and maintenance
    discounted inside the stage as in D41 (b), plus the ICET capital of D54 when
    `icet_capex_eur_per_vehicle` and `icet_ls_years` are given, times `to_base`
    (residual.discount_factor of the stage year). Lump sum maintenance and capital are the
    same for every truck, per-km maintenance (D74 b) grows with the km like the fuel, so the
    ranking follows the annual km either way."""
    capex = 0.0
    if icet_capex_eur_per_vehicle is not None and icet_ls_years is not None:
        capex = icet_capex_for_stage_present_value(
            1, icet_capex_eur_per_vehicle, icet_ls_years, stage_duration_years, wacc
        )
    out: Dict[str, float] = {}
    for vehicle_id in annual_km_by_vehicle:
        fuel, maintenance = diesel_opex_split_present_value(
            {vehicle_id: ICET},
            annual_km_by_vehicle,
            diesel_opex_eur_per_km,
            stage_duration_years,
            wacc,
            maintenance_eur_per_year,
            maintenance_eur_per_km=maintenance_eur_per_km,
        )
        out[vehicle_id] = (fuel + maintenance + capex) * to_base
    return out


def diesel_terms_by_vehicle(
    plan_stage: Dict[str, str],
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    wacc: float,
    to_base: float,
    maintenance_eur_per_year: float = 0.0,
    icet_capex_eur_per_vehicle: Optional[float] = None,
    icet_ls_years: Optional[int] = None,
    *,
    maintenance_eur_per_km: float = 0.0,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Per-vehicle record view (D58, v2.0): for every truck on ICET in `plan_stage`, its own
    share of each diesel term the series books for the stage
    (SequentialStageOptimizer._diesel_opex_for_stage), computed with the same functions, so
    that the shares sum to the stage totals. Keys: diesel_fuel_discounted_eur,
    diesel_maintenance_discounted_eur, diesel_opex_discounted_eur, diesel_opex_eur
    (undiscounted), and, with ICET capital configured (D54), icet_capex_discounted_eur and
    icet_capex_eur (undiscounted), else None. No allocation rule is needed, each term is a
    sum over trucks."""
    capex_pv = capex_undisc = None
    if icet_capex_eur_per_vehicle is not None and icet_ls_years is not None:
        capex_pv = (
            icet_capex_for_stage_present_value(1, icet_capex_eur_per_vehicle, icet_ls_years, stage_duration_years, wacc)
            * to_base
        )
        capex_undisc = icet_capex_for_stage(1, icet_capex_eur_per_vehicle, icet_ls_years, stage_duration_years)
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for vehicle_id, powertrain in plan_stage.items():
        if powertrain != ICET:
            continue
        single = {vehicle_id: ICET}
        fuel, maintenance = diesel_opex_split_present_value(
            single,
            annual_km_by_vehicle,
            diesel_opex_eur_per_km,
            stage_duration_years,
            wacc,
            maintenance_eur_per_year,
            maintenance_eur_per_km=maintenance_eur_per_km,
        )
        out[vehicle_id] = {
            "diesel_fuel_discounted_eur": fuel * to_base,
            "diesel_maintenance_discounted_eur": maintenance * to_base,
            "diesel_opex_discounted_eur": (fuel + maintenance) * to_base,
            "diesel_opex_eur": diesel_opex_for_stage(
                single,
                annual_km_by_vehicle,
                diesel_opex_eur_per_km,
                stage_duration_years,
                maintenance_eur_per_year,
                maintenance_eur_per_km=maintenance_eur_per_km,
            ),
            "icet_capex_discounted_eur": capex_pv,
            "icet_capex_eur": capex_undisc,
        }
    return out


@dataclass
class DieselOpexReport:
    """Discounted diesel operating cost of the ICET vehicles a plan still runs,
    stage by stage. Positive number, a cost - not a credit, unlike
    residual.ResidualReport."""

    base_year: int
    wacc: float
    stage_duration_years: float
    diesel_opex_eur_per_km: float
    total_discounted_eur: float
    by_stage_discounted_eur: Dict[int, float] = field(default_factory=dict)
    by_stage_undiscounted_eur: Dict[int, float] = field(default_factory=dict)
    rate_by_year: Optional[Dict[int, float]] = None
    """D15 rising arm: the per-stage {year: EUR/km} actually applied, when a
    trajectory was passed. None means the flat diesel_opex_eur_per_km was used at
    every stage (D10 step 1 without D15)."""
    maintenance_eur_per_year: float = 0.0
    """D26: fixed maintenance per ICET vehicle and year included in the totals."""
    maintenance_eur_per_km: float = 0.0
    """D74 (b): maintenance per ICET km included in the totals, the alternative to the lump sum."""

    def to_dict(self) -> Dict:
        """Return the report as a JSON-ready dict with a definition text, the inputs and the discounted totals."""
        return {
            "definition": (
                "Diesel operating cost of the vehicles a plan has not yet "
                "electrified in a given stage, discounted to the base year at the "
                "real WACC. A cost, added to the plan's total, not a credit."
            ),
            "base_year": self.base_year,
            "wacc": self.wacc,
            "stage_duration_years": self.stage_duration_years,
            "diesel_opex_eur_per_km": self.diesel_opex_eur_per_km,
            "maintenance_eur_per_year": self.maintenance_eur_per_year,
            "maintenance_eur_per_km": self.maintenance_eur_per_km,
            "rate_by_year": self.rate_by_year,
            "total_discounted_eur": self.total_discounted_eur,
            "by_stage_discounted_eur": self.by_stage_discounted_eur,
            "by_stage_undiscounted_eur": self.by_stage_undiscounted_eur,
        }


def compute_diesel_opex(
    plan: Dict[int, Dict[str, str]],
    stage_years: List[int],
    annual_km_by_vehicle: Dict[str, float],
    diesel_opex_eur_per_km: float,
    stage_duration_years: float,
    base_year: int,
    wacc: float,
    rate_by_year: Optional[Dict[int, float]] = None,
    maintenance_eur_per_year: float = 0.0,
    maintenance_eur_per_km: float = 0.0,
) -> DieselOpexReport:
    """Total discounted diesel operating cost of a plan across every stage it
    covers.

    `plan` maps stage_index -> that stage's powertrain snapshot (see
    diesel_opex_for_stage), `stage_years[stage_index]` gives the calendar year
    discount_factor needs. Pure: no file I/O, no REVOL-E-TION call, no mutation of
    its inputs - a caller decides where the plan and the km figures came from.

    `rate_by_year` (D15 rising arm, decision D15): an optional
    {stage_year: EUR/km} trajectory. When given, each stage is costed at that
    year's rate (falling back to the flat diesel_opex_eur_per_km for any year the
    map omits); when None, the flat rate applies at every stage, exactly as before
    this argument existed - a caller passing None gets byte-identical output.

    `maintenance_eur_per_year` (D26): see diesel_opex_for_stage. Discounted exactly
    like the fuel term. Default 0.0 keeps the output byte-identical to before.
    `maintenance_eur_per_km` (D74 b): the per-km alternative, see diesel_opex_for_stage.
    """
    by_stage_discounted: Dict[int, float] = {}
    by_stage_undiscounted: Dict[int, float] = {}
    total = 0.0

    for stage_index, plan_stage in plan.items():
        stage_year = stage_years[stage_index]
        stage_rate = (
            rate_by_year.get(stage_year, diesel_opex_eur_per_km) if rate_by_year is not None else diesel_opex_eur_per_km
        )
        undiscounted = diesel_opex_for_stage(
            plan_stage,
            annual_km_by_vehicle,
            stage_rate,
            stage_duration_years,
            maintenance_eur_per_year,
            maintenance_eur_per_km=maintenance_eur_per_km,
        )
        discounted = undiscounted * discount_factor(stage_year, base_year, wacc)
        total += discounted
        by_stage_undiscounted[stage_year] = undiscounted
        by_stage_discounted[stage_year] = discounted

    return DieselOpexReport(
        base_year=base_year,
        wacc=wacc,
        stage_duration_years=stage_duration_years,
        diesel_opex_eur_per_km=diesel_opex_eur_per_km,
        rate_by_year=rate_by_year,
        maintenance_eur_per_year=maintenance_eur_per_year,
        maintenance_eur_per_km=maintenance_eur_per_km,
        total_discounted_eur=total,
        by_stage_discounted_eur=by_stage_discounted,
        by_stage_undiscounted_eur=by_stage_undiscounted,
    )
