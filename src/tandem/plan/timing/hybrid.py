"""Hybrid ADP of D97 (b): annual fleet decision, depot LP per five-year stage (the internal project notes
section 12). Pure building blocks, no solver.

Two time grids. Periods p for the fleet: the years 2025 to 2049 with one year each and the last stage
year 2050 with the stage duration, so the periods cover exactly the horizon of the stage chain. Stages
k for the depot: the REVOL-E-TION stage LP of section 2. Period p belongs to stage k(p). With
resolution 'stage' the periods are the stages themselves, the five-year grid of the exact DP.

- build_periods, due_periods, retime_trucks: the period grid and the age rule D80 (a) on it (the
  production rule fleet_state.first_replacement_stages evaluated per period start).
- PeriodSpace: DecisionSpace over the periods, the C3 floor of stage k(p) in every period of the stage.
- VehicleCostParams, truck_period_cost, VehicleCostTable: the closed-form vehicle cost f_p(n) per truck
  and period, purchase and residual value (production booking per stage, spread evenly over the
  stage's years), diesel fuel, maintenance per km (D74 b) or lump sum, toll (D25, D31). Every term
  through the production function of its term (diesel_opex, toll), discounted with the one discount
  factor (config_loader.discount_factor) and the one annuity (diesel_opex.acc_discount_factor).
  For a fleet that is constant within each stage the period costs sum to the stage figures of the
  chain exactly.
- DepotGrid: the depot cost D_k(m) on a grid of BET counts per class (or per group), multilinear
  interpolation in between, the error metrics against exact LPs at intermediate points.
- depot_cost_at_node: D_k of one solved stage LP, the stage cost -npv_discounted_tco minus the
  closed-form vehicle cost of exactly the trucks of that LP at stage resolution.
- period_cost_arrays, dense_backward_dp: the DP over the dense state grid, value and policy equal to
  dp.backward_dp (same tie-break), fast enough for depot_b.
- stage_assignment: the policy's switch period per truck mapped to the stage of the exact
  recomputation through the stage chain (section 10).

Design switches (section 12, points 1 to 4) are validated by check_settings and documented there.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..config_loader import discount_factor, interpolate_path
from ..diesel_opex import acc_discount_factor, diesel_opex_split_present_value, icet_capex_for_stage_present_value
from ..fleet_state import BET, ICET, forced_electrification_target
from ..utils import infer_freq_str
from .groups import GroupSet, Truck
from .space import DecisionSpace

State = Tuple[int, ...]

RESOLUTIONS = ("annual", "stage")
DEPOT_FLEETS = ("bet_years", "stage_end")
BET_ENERGY = ("lp",)
GRID_AXES = ("class", "group")
INTERPOLATIONS = ("multilinear",)
INHERITANCES = ("reference",)
RATE_MODES = ("stage_constant", "linear", "linear_legal_toll")
"""Prices of the years inside a stage (section 12, D99 question 1). 'linear_legal_toll' (D99 (b+)): every path linear
between the stage points, the BET toll per year by the legal exemption date
(VehicleCostParams.bet_toll_rate)."""
CAPITAL_BOOKINGS = ("stage_annuity", "vintage")
"""'stage_annuity': the chain's replacement booking, every stage charges the capital at its own price (Eq. 2 of the
paper). 'vintage' (D162, review M2): on top of it, every BET carries the vintage correction of its battery (and of
its charge point when the chain has no charging park) exactly as the chain's vintage KPI books it (D76 a, D154 2,
tandem.plan.vintage_run), so the DP decides on purchase-price accounting of the vehicles. Stage grid only. The depot
components inside D_k (PV, storage, grid, charging park) stay on the replacement booking, the policy chain reports
the full vintage TCO (tco_vintage_eur)."""
DEPOT_COSTS = ("coupled", "decoupled", "decoupled_mix")
"""D115 (a). 'coupled': the fleet decision carries the depot cost D_k of the stage LPs (D97 b).
'decoupled': the fleet decision without D_k, from the closed-form vehicle cost plus the fleet view of the BET
(FleetViewParams: depot energy at the grid energy price with the charging losses, GHG quota), no grid LP. The
depot is then sized and every cost evaluated by the exact stage chain for exactly that fleet path (policy chain).
'decoupled_mix' (D162, review M1): as 'decoupled', but each BET's energy is split into its own depot and public
share (PublicChargingParams, resolve_public_shares) and the public share is priced at the public charging price of
the stage. Still without PV, storage, grid connection and charging park, so coupled minus decoupled_mix is the
value of the depot investment and decoupled_mix minus decoupled the value of the charging price information."""
PUBLIC_SPLIT_SOURCES = ("reference", "screen", "screen_capped")
"""Where decoupled_mix takes each truck's public share from (D163 as revised 2026-11-18: 'reference' is the reported
value, 'screen' and 'screen_capped' give the range). 'reference': the reference chain's LP split
(reference_cell_shares) in every stage the truck is a BET there, the mean of those stages elsewhere, the screen for
trucks the reference chain never electrifies. 'screen': the window model of the depot charging heuristic on the
truck's own log (public_cell_shares), the physical minimum of public charging (full depot refill at every kept
stay), the reference chain only where the screen gives none (no charging park block, no share columns in the log,
no draw). 'screen_capped': as 'screen', with the depot refill of each window capped at the stay times the largest
depot charging class (charging_points.charging_windows, depot_cap_kw)."""
DEFAULT_PUBLIC_SPLIT = "reference"

HYBRID_SETTINGS_KEYS = (
    "resolution",
    "depot_fleet",
    "bet_energy",
    "grid_axes",
    "grid_max_nodes_per_axis",
    "interpolation",
    "validation_points_per_stage",
    "inheritance",
    "rate_mode",
    "capital_booking",
    "depot_cost",
)


OPEN_ALLOWED = ("rate_mode",)
"""Keys that the settings file may leave open (null) while a decision is pending (section 12). A dry run
counts without them, require_decided refuses a solve."""


def require_decided(settings: Mapping) -> None:
    """Raise ValueError if a key of OPEN_ALLOWED is still None in the settings, so no solve runs undecided."""
    open_keys = [k for k in OPEN_ALLOWED if settings.get(k) is None]
    if open_keys:
        raise ValueError(
            f"timing_hybrid: {open_keys} still open (the internal project notes, "
            "decision open), set it in the settings file or per run on the CLI"
        )


def check_settings(settings: Mapping) -> Dict:
    """The hybrid block of configs/checks/timing_hybrid.yaml, every key required, no default."""
    missing = [k for k in HYBRID_SETTINGS_KEYS if k not in settings]
    unknown = sorted(set(settings) - set(HYBRID_SETTINGS_KEYS))
    if missing or unknown:
        raise ValueError(f"timing_hybrid: missing keys {missing}, unknown keys {unknown}")
    allowed = {
        "resolution": RESOLUTIONS,
        "depot_fleet": DEPOT_FLEETS,
        "bet_energy": BET_ENERGY,
        "grid_axes": GRID_AXES,
        "interpolation": INTERPOLATIONS,
        "inheritance": INHERITANCES,
        "rate_mode": RATE_MODES,
        "capital_booking": CAPITAL_BOOKINGS,
        "depot_cost": DEPOT_COSTS,
    }
    for key, values in allowed.items():
        if key in OPEN_ALLOWED and settings[key] is None:
            continue  # open decision, require_decided refuses a solve
        if settings[key] not in values:
            raise ValueError(f"timing_hybrid.{key} must be one of {values}, got {settings[key]!r}")
    nodes = settings["grid_max_nodes_per_axis"]
    if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 2:
        raise ValueError(f"timing_hybrid.grid_max_nodes_per_axis must be a whole number >= 2, got {nodes!r}")
    val = settings["validation_points_per_stage"]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"timing_hybrid.validation_points_per_stage must be a whole number >= 0, got {val!r}")
    if settings["capital_booking"] == "vintage" and settings["resolution"] != "stage":
        # The vintage correction is booked per stage by the chain (one vintage per purchase stage). On the annual
        # grid a switch inside a stage has no purchase stage of its own, the reduction is exact only per stage.
        raise ValueError("timing_hybrid: capital_booking 'vintage' needs resolution 'stage'")
    if settings["resolution"] == "stage" and settings["rate_mode"] == "linear_legal_toll":
        # On the stage grid every period is a whole stage. The legal step books the year of the period start
        # (2030: exempt) for all five years, the chain books the stage's time-weighted rate (0.7 x the full
        # rate). The DP would then miss the BET toll of the 2030 stage. The reduction to the five-year DP is
        # exact only with stage_constant (the internal project notes, D107).
        raise ValueError(
            "timing_hybrid: resolution 'stage' with rate_mode 'linear_legal_toll' books the 2030 "
            "stage without BET toll, use rate_mode 'stage_constant' on the stage grid"
        )
    return dict(settings)


# --- periods ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    """One period of the decision grid: start year, duration in years and index of the stage it belongs to."""

    year: int
    duration: int
    stage_index: int


def build_periods(stage_years: Sequence[int], stage_duration: int, resolution: str) -> Tuple[Period, ...]:
    """'stage': one period per stage. 'annual': every year of every stage but the last, the last stage
    as one period of the stage duration (its year is the terminal year of the fleet decision, D97)."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {RESOLUTIONS}, got {resolution!r}")
    years = [int(y) for y in stage_years]
    dur = int(stage_duration)
    if dur != stage_duration or dur < 1:
        raise ValueError(f"stage duration must be whole years >= 1, got {stage_duration}")
    if any(b - a != dur for a, b in zip(years, years[1:])):
        raise ValueError(f"stage years {years} are not spaced by the stage duration {dur}")
    if resolution == "stage":
        return tuple(Period(y, dur, k) for k, y in enumerate(years))
    out: List[Period] = []
    for k, y in enumerate(years):
        if k == len(years) - 1:
            out.append(Period(y, dur, k))
        else:
            out.extend(Period(y + j, 1, k) for j in range(dur))
    return tuple(out)


def stage_periods(periods: Sequence[Period], stage_index: int) -> List[int]:
    """Return the indices of the periods that belong to stage ``stage_index``."""
    return [i for i, p in enumerate(periods) if p.stage_index == stage_index]


def depot_weights(periods: Sequence[Period], depot_fleet: str, wacc: float) -> Tuple[float, ...]:
    """Weight of D_k(p) in period p (design point 1). D_k is the present value of the stage at its
    start year. 'bet_years': each period carries its share of the stage's present value, the annuity of
    its years discounted to the stage start over the annuity of the stage (diesel_opex.acc_discount_factor,
    config_loader.discount_factor), so the depot is charged for the fleet of every year with the weight
    that year has in the stage LP. 'stage_end': the whole D_k on the last period of the stage, the fleet
    at the stage end (monotonicity). The weights of a stage sum to 1."""
    if depot_fleet not in DEPOT_FLEETS:
        raise ValueError(f"depot_fleet must be one of {DEPOT_FLEETS}, got {depot_fleet!r}")
    out = []
    for i, p in enumerate(periods):
        idx = stage_periods(periods, p.stage_index)
        if depot_fleet == "bet_years":
            start = periods[idx[0]].year
            total = acc_discount_factor(sum(periods[j].duration for j in idx), wacc, occurs_at_begin=True)
            out.append(
                acc_discount_factor(p.duration, wacc, occurs_at_begin=True)
                * discount_factor(p.year, start, wacc)
                / total
            )
        else:
            out.append(1.0 if i == idx[-1] else 0.0)
    return tuple(out)


def due_periods(start_ages: Mapping[str, float], max_age_years: float, periods: Sequence[Period]) -> Dict[str, int]:
    """First period p with start age + (year_p - base year) >= max age (D80 a), the rule of
    fleet_state.first_replacement_stages evaluated at every period start. len(periods) when the truck
    is not due inside the horizon. On the stage grid this is first_replacement_stages."""
    if not max_age_years > 0:
        raise ValueError("max_age_years must be > 0")
    base = periods[0].year
    out = {}
    for vid, age in start_ages.items():
        if not (math.isfinite(age) and age >= 0):
            raise ValueError(f"start age of {vid} must be finite and >= 0, got {age!r}")
        out[vid] = next((i for i, p in enumerate(periods) if age + (p.year - base) >= max_age_years), len(periods))
    return out


def retime_trucks(trucks: Sequence[Truck], max_age_years: float, periods: Sequence[Period]) -> List[Truck]:
    """The trucks with due_stage replaced by the due period on `periods`."""
    due = due_periods({t.vehicle_id: t.start_age_years for t in trucks}, max_age_years, periods)
    return [replace(t, due_stage=due[t.vehicle_id]) for t in trucks]


class PeriodSpace(DecisionSpace):
    """DecisionSpace over periods. Space A: due trucks (on the period grid) BET from their due period.
    The C3 floor of stage k(p) binds in every period of that stage, the stage LP of the chain holds its
    fleet for all years of the stage. Last period: every truck in scope BET (A and B)."""

    def __init__(self, groups: GroupSet, periods: Sequence[Period], num_stages: int, space: str, c3_floor_in_b: bool):
        super().__init__(groups, len(periods), space, c3_floor_in_b)
        self.periods = tuple(periods)
        self.num_depot_stages = int(num_stages)
        size = groups.scope_size
        self._c3 = tuple(
            forced_electrification_target(p.stage_index, self.num_depot_stages, size) for p in self.periods
        )


def build_period_space(
    groups: GroupSet, periods: Sequence[Period], num_stages: int, space: str, *, c3_floor_in_b: bool
) -> PeriodSpace:
    """Build the PeriodSpace for the given groups, periods, number of stages and decision space."""
    return PeriodSpace(groups, periods, num_stages, space, c3_floor_in_b)


# --- vehicle cost per truck and period ---------------------------------------------------------


@dataclass(frozen=True)
class VehicleCostParams:
    """Every number of the closed-form vehicle cost, read from the chain (vehicle_cost_params_from_chain),
    never typed in. Paths are {stage year: value}. Toll None means no toll in the chain."""

    base_year: int
    wacc: float
    stage_years: Tuple[int, ...]
    stage_duration: int
    icet_capex_eur: Union[float, Mapping[int, float]]
    """Diesel truck price per stage year {year: EUR}, icet_costs.capex_for(year) like the chain books it
    (D154 1). A plain number is a flat price in every stage (synthetic tests, configs without a path)."""
    icet_ls_years: int
    diesel_fuel_eur_per_km: Mapping[int, float]
    diesel_maintenance_eur_per_km: float
    diesel_maintenance_eur_per_year: float
    bet_capex_eur: Mapping[int, float]
    bet_ls_years: int
    bet_maintenance_eur_per_km: Mapping[int, float]
    toll_diesel_eur_per_km: Optional[Mapping[int, float]]
    toll_bet_eur_per_km: Optional[Mapping[int, float]]
    rate_mode: str = "stage_constant"
    toll_bet_exempt_until: Optional[str] = None
    """toll.bet_exempt_until (ISO date, last day of the exemption), read only with 'linear_legal_toll'."""
    levy_diesel_eur_per_year: Optional[Mapping[int, float]] = None
    levy_bet_eur_per_year: Optional[Mapping[int, float]] = None
    """Time-based charge per truck and year (UK HGV levy, toll.diesel_levy / toll.bet_levy), booked with the toll
    like in toll_terms_by_vehicle. None or 0 in the German chain, which stays bit for bit (v4.8, ADP Depot C)."""

    def __post_init__(self):
        if self.rate_mode not in RATE_MODES:
            raise ValueError(f"rate_mode must be one of {RATE_MODES}, got {self.rate_mode!r}")
        if (self.toll_diesel_eur_per_km is None) != (self.toll_bet_eur_per_km is None):
            raise ValueError("toll rates come as a pair, both drivetrains or none")
        if self.diesel_maintenance_eur_per_km and self.diesel_maintenance_eur_per_year:
            raise ValueError("diesel maintenance per km and per year are alternatives (D74)")
        if self.rate_mode == "linear_legal_toll" and self.toll_bet_eur_per_km is not None:
            self._exemption()  # fail early on a missing or unusable date

    def rate(self, path: Mapping[int, float], period: Period, what: str) -> float:
        """Value of a stage path in `period`. 'stage_constant': the value of the period's stage year,
        as the stage chain charges it for every year of the stage. 'linear': the production
        interpolation between the sourced stage points (config_loader.interpolate_path)."""
        stage_year = self.stage_years[period.stage_index]
        if self.rate_mode == "stage_constant":
            if stage_year not in path:
                raise ValueError(f"{what}: no value for the stage year {stage_year}")
            return float(path[stage_year])
        return interpolate_path(dict(path), period.year, what)

    def _exemption(self):
        """(last exempt day, first stage year that starts after it). The date must be the last day of a
        month, so that the paying share of its year is a whole number of months, the convention of
        docs/parameters_matrix.csv (1.5 years exempt in the stage 2030)."""
        import calendar
        from datetime import date

        if not self.toll_bet_exempt_until:
            raise ValueError("rate_mode 'linear_legal_toll' needs toll.bet_exempt_until")
        end = date.fromisoformat(str(self.toll_bet_exempt_until))
        if end.day != calendar.monthrange(end.year, end.month)[1]:
            raise ValueError(f"toll.bet_exempt_until {end} is not the last day of a month")
        later = [y for y in self.stage_years if date(y, 1, 1) > end]
        if not later:
            raise ValueError(f"no stage starts after the BET toll exemption ({end})")
        return end, later[0]

    def bet_toll_rate(self, period: Period) -> float:
        """BET toll EUR/km of `period`. Without 'linear_legal_toll' the stage path as rate(). With it, the
        legal step (D99 (b+)): 0 in every year before the year the exemption ends, in that year the rate
        of the first stage that starts after the exemption times the paying share of the year (whole
        months after the last exempt day), the same rate in the years up to that stage, from that stage
        on the path linear between its stage points like every other path. Rates and date from the
        toll block of the config, nothing typed in."""
        path = self.toll_bet_eur_per_km
        if self.rate_mode != "linear_legal_toll":
            return self.rate(path, period, "BET toll")
        end, first_paying = self._exemption()
        full = float(path[first_paying])
        y = period.year
        if y < end.year:
            return 0.0
        if y == end.year:
            return full * (12 - end.month) / 12.0
        if y < first_paying:
            return full
        return interpolate_path(dict(path), y, "BET toll")

    def to_dict(self) -> Dict:
        """Return all fields as a dict, stage paths as {int year: float value}."""

        def plain(v):
            return {int(k): float(x) for k, x in v.items()} if isinstance(v, Mapping) else v

        return {k: plain(getattr(self, k)) for k in self.__dataclass_fields__}


def _capital_spread(ls_years: int, params: VehicleCostParams, period: Period) -> float:
    """PV factor at the period start of one truck's capital in `period`: the production booking of a
    stage (purchase at the stage start, linear residual value at the stage end, as
    diesel_opex.icet_capex_for_stage_present_value and REVOL-E-TION with capex_*_preexisting True)
    spread over the stage's years as equal amounts at the begin of each year (capital_booking
    'stage_annuity'). A stage-long period gets the stage booking itself."""
    dur = params.stage_duration
    stage_pv = icet_capex_for_stage_present_value(1, 1.0, ls_years, dur, params.wacc)
    if period.duration == dur:
        return stage_pv
    per_year = stage_pv / acc_discount_factor(dur, params.wacc, occurs_at_begin=True)
    return per_year * acc_discount_factor(period.duration, params.wacc, occurs_at_begin=True)


def truck_period_cost(
    params: VehicleCostParams, annual_km: float, tolled_share: Optional[float], powertrain: str, period: Period
) -> Dict[str, float]:
    """Cost of one truck in one period on `powertrain`, EUR of the base year, positive = cost.
    Components: capital, fuel (diesel only, BET energy stays in the depot LP, design point 2),
    maintenance, toll."""
    if powertrain not in (ICET, BET):
        raise ValueError(f"unknown powertrain {powertrain!r}")
    to_base = discount_factor(period.year, params.base_year, params.wacc)
    km = float(annual_km)
    if powertrain == ICET:
        if isinstance(params.icet_capex_eur, Mapping):
            price = params.rate(params.icet_capex_eur, period, "ICET capex")
        else:
            price = float(params.icet_capex_eur)
        capital = price * _capital_spread(params.icet_ls_years, params, period)
        fuel, maintenance = diesel_opex_split_present_value(
            {"t": ICET},
            {"t": km},
            params.rate(params.diesel_fuel_eur_per_km, period, "diesel fuel"),
            period.duration,
            params.wacc,
            params.diesel_maintenance_eur_per_year,
            maintenance_eur_per_km=params.diesel_maintenance_eur_per_km,
        )
    else:
        capital = params.rate(params.bet_capex_eur, period, "BET capex") * _capital_spread(
            params.bet_ls_years, params, period
        )
        fuel = 0.0
        maintenance = (
            km
            * params.rate(params.bet_maintenance_eur_per_km, period, "BET maintenance")
            * acc_discount_factor(period.duration, params.wacc, occurs_at_begin=False)
        )
    toll = 0.0
    if params.toll_diesel_eur_per_km is not None:
        from ..toll import toll_terms_by_vehicle

        if tolled_share is None:
            raise ValueError("toll is on, every truck needs its tolled share")
        levy_d = (
            params.rate(params.levy_diesel_eur_per_year, period, "diesel levy")
            if params.levy_diesel_eur_per_year is not None
            else 0.0
        )
        levy_b = (
            params.rate(params.levy_bet_eur_per_year, period, "BET levy")
            if params.levy_bet_eur_per_year is not None
            else 0.0
        )
        terms = toll_terms_by_vehicle(
            {"t": powertrain},
            {"t": km},
            {"t": float(tolled_share)},
            params.rate(params.toll_diesel_eur_per_km, period, "diesel toll"),
            params.bet_toll_rate(period),
            period.duration,
            params.wacc,
            1.0,
            diesel_levy=levy_d,
            bet_levy=levy_b,
        )["t"]
        toll = terms["toll_diesel_discounted_eur"] + terms["toll_bet_discounted_eur"]
    out = {
        "capital": capital * to_base,
        "fuel": fuel * to_base,
        "maintenance": maintenance * to_base,
        "toll": toll * to_base,
    }
    out["total"] = sum(out.values())
    return out


@dataclass(frozen=True)
class FleetViewParams:
    """D115 (a): what a fleet planner who ignores the depot charges a BET on top of the closed-form vehicle
    cost, all read from the chain (fleet_view_params_from_chain), never typed in. Paths are {stage year: value}.
    In the coupled DP these terms sit inside D_k (the stage LP books them, the closed form does not).

    energy_eur_per_kwh      grid energy price of the stage (public,opex_spec_g2s), the depot purchase price
    meter_per_consumption   grid-side kWh per kWh consumed, 1 / (eff_storage_roundtrip x eff_chg) as in the
                            LP's vehicle physics (fleet_state.OptimizerVehiclePhysics: cell per consumption
                            1 / sqrt(eta_rt), depot to cell eff_chg x sqrt(eta_rt))
    quota_eur_per_bet_year  ghg_quota rate per BET and year when the depot earns it (D122 b), else None

    Not in the fleet view, by definition depot cost: PV, storage, grid connection and its capacity charge, the
    charging park (bev,capex_fix_charger and bev,mntex_fix_glider, which is charging point maintenance in TANDEM,
    docs/parameters_matrix.csv, scaled by the park in the chain), the public charging premium over the depot
    price."""

    energy_eur_per_kwh: Mapping[int, float]
    meter_per_consumption: Mapping[int, float]
    quota_eur_per_bet_year: Optional[Mapping[int, float]] = None

    def to_dict(self) -> Dict:
        """Return all fields as a dict, stage paths as {int year: float value}."""

        def plain(v):
            return {int(k): float(x) for k, x in v.items()} if isinstance(v, Mapping) else v

        return {k: plain(getattr(self, k)) for k in self.__dataclass_fields__}


def fleet_view_bet_cost(
    params: VehicleCostParams, fv: FleetViewParams, annual_kwh: float, period: Period
) -> Dict[str, float]:
    """Fleet-view cost of one BET in one period, EUR of the base year, positive = cost (D115 a). Prices by
    params.rate (the rate mode of the vehicle cost). Discounting as REVOL-E-TION and the chain book them:
    energy and the quota at the end of each year (OPEX, tandem.plan.ghg_quota)."""
    to_base = discount_factor(period.year, params.base_year, params.wacc)
    end = acc_discount_factor(period.duration, params.wacc, occurs_at_begin=False)
    meter = float(annual_kwh) * params.rate(fv.meter_per_consumption, period, "meter per consumption")
    energy = meter * params.rate(fv.energy_eur_per_kwh, period, "grid energy price") * end
    quota = 0.0
    if fv.quota_eur_per_bet_year is not None:
        quota = -params.rate(fv.quota_eur_per_bet_year, period, "GHG quota") * end
    out = {"energy": energy * to_base, "quota": quota * to_base}
    out["total"] = sum(out.values())
    return out


def fleet_view_params_from_chain(config, stage_value, system: str, quota_active: bool) -> FleetViewParams:
    """FleetViewParams from the chain's own sources. `stage_value(year, key, block)`: the value of a row of the
    stage scenario of that stage year as ScenarioBuilder wrote it (the reference chain's stage scenarios).
    `system`: vehicles,system of the template ('ac' or 'dc', which charging efficiency the depot uses).
    `quota_active`: the optimizer's own resolution of ghg_quota for the depot country. Nothing has a default."""
    if system not in ("ac", "dc"):
        raise ValueError(f"vehicles,system must be 'ac' or 'dc', got {system!r}")
    years = tuple(int(y) for y in config.stages)
    price, meter = {}, {}
    for y in years:
        price[y] = float(stage_value(y, "opex_spec_g2s", "public")) * 1000.0  # EUR/Wh to EUR/kWh
        eff_chg = float(stage_value(y, "eff_chg_ac" if system == "ac" else "eff_chg_dc", "bev"))
        eff_rt = float(stage_value(y, "eff_storage_roundtrip", "bev"))
        if not (0 < eff_chg <= 1 and 0 < eff_rt <= 1):
            raise ValueError(f"charging efficiencies of {y} out of (0, 1]: {eff_chg}, {eff_rt}")
        meter[y] = 1.0 / (eff_rt * eff_chg)
    quota = {y: float(config.ghg_quota.rate(y)) for y in years} if quota_active else None
    return FleetViewParams(energy_eur_per_kwh=price, meter_per_consumption=meter, quota_eur_per_bet_year=quota)


@dataclass(frozen=True)
class PublicChargingParams:
    """decoupled_mix (D162, review M1): the public charging terms of the fleet view, read from the chain's stage
    scenarios (public_charging_params_from_chain), never typed in. Paths are {stage year: value}.

    dc_eur_per_kwh                 public DC price of the stage, bev,opex_spec_ext_dc
    ac_eur_per_kwh                 public AC price of the stage, bev,opex_spec_ext_ac, None when the stage scenarios
                                   carry no such row (then no truck may draw public AC)
    dc_meter_per_cell              billed public DC kWh per kWh into the cell, 1 / sqrt(eta_rt) (R5 of
                                   fleet_state.OptimizerVehiclePhysics: conversion factor 1, then the cell)
    ac_meter_per_cell              billed public AC kWh per kWh into the cell, 1 / (eff_chg_ac x sqrt(eta_rt))
    cell_per_consumption           kWh into the cell per kWh consumed, 1 / sqrt(eta_rt) (R6)"""

    dc_eur_per_kwh: Mapping[int, float]
    ac_eur_per_kwh: Optional[Mapping[int, float]]
    dc_meter_per_cell: Mapping[int, float]
    ac_meter_per_cell: Mapping[int, float]
    cell_per_consumption: Mapping[int, float]

    def to_dict(self) -> Dict:
        """Return all fields as a dict, stage paths as {int year: float value}."""

        def plain(v):
            return {int(k): float(x) for k, x in v.items()} if isinstance(v, Mapping) else v

        return {k: plain(getattr(self, k)) for k in self.__dataclass_fields__}


def public_charging_params_from_chain(config, stage_value) -> PublicChargingParams:
    """PublicChargingParams from the stage scenarios of the reference chain, `stage_value(year, key, block)` as in
    fleet_view_params_from_chain. A missing public AC price row in any stage leaves ac_eur_per_kwh None."""
    years = tuple(int(y) for y in config.stages)
    dc, ac, dc_m, ac_m, cpc = {}, {}, {}, {}, {}
    ac_missing = False
    for y in years:
        dc[y] = float(stage_value(y, "opex_spec_ext_dc", "bev")) * 1000.0  # EUR/Wh to EUR/kWh
        try:
            ac[y] = float(stage_value(y, "opex_spec_ext_ac", "bev")) * 1000.0
        except ValueError:
            ac_missing = True
        eff_rt = float(stage_value(y, "eff_storage_roundtrip", "bev"))
        eff_ac = float(stage_value(y, "eff_chg_ac", "bev"))
        if not (0 < eff_rt <= 1 and 0 < eff_ac <= 1):
            raise ValueError(f"charging efficiencies of {y} out of (0, 1]: {eff_rt}, {eff_ac}")
        eta_cell = math.sqrt(eff_rt)
        dc_m[y] = 1.0 / eta_cell
        ac_m[y] = 1.0 / (eff_ac * eta_cell)
        cpc[y] = 1.0 / eta_cell
    return PublicChargingParams(
        dc_eur_per_kwh=dc,
        ac_eur_per_kwh=None if ac_missing else ac,
        dc_meter_per_cell=dc_m,
        ac_meter_per_cell=ac_m,
        cell_per_consumption=cpc,
    )


def check_cell_share(vid: str, ac: float, dc: float) -> Tuple[float, float]:
    """A truck's public share of its cell energy (AC, DC), each >= 0 and together <= 1."""
    ac, dc = float(ac), float(dc)
    if not (math.isfinite(ac) and math.isfinite(dc)) or ac < -1e-12 or dc < -1e-12 or ac + dc > 1 + 1e-9:
        raise ValueError(f"public share of {vid} must be two numbers >= 0 summing to <= 1, got AC {ac}, DC {dc}")
    return max(ac, 0.0), max(dc, 0.0)


def fleet_view_mix_bet_cost(
    params: VehicleCostParams,
    fv: FleetViewParams,
    pc: PublicChargingParams,
    annual_kwh: float,
    public_share: Tuple[float, float],
    period: Period,
) -> Dict[str, float]:
    """decoupled_mix fleet-view cost of one BET in one period, EUR of the base year, positive = cost. The truck's
    cell energy (annual_kwh x cell_per_consumption) comes to `public_share` = (AC, DC) shares from public charging,
    billed at the public prices of the stage with the public meter factors, the rest from the depot at the depot
    energy price with the depot charging losses (FleetViewParams, as fleet_view_bet_cost). The GHG quota and the
    discounting (OPEX at the end of each year) as fleet_view_bet_cost. With a public share of 0 the cost equals
    fleet_view_bet_cost."""
    s_ac, s_dc = check_cell_share("truck", *public_share)
    to_base = discount_factor(period.year, params.base_year, params.wacc)
    end = acc_discount_factor(period.duration, params.wacc, occurs_at_begin=False)
    kwh = float(annual_kwh)
    depot = (
        (1.0 - s_ac - s_dc)
        * kwh
        * params.rate(fv.meter_per_consumption, period, "meter per consumption")
        * params.rate(fv.energy_eur_per_kwh, period, "grid energy price")
    )
    cell = kwh * params.rate(pc.cell_per_consumption, period, "cell per consumption")
    public = (
        s_dc
        * cell
        * params.rate(pc.dc_meter_per_cell, period, "public DC meter")
        * params.rate(pc.dc_eur_per_kwh, period, "public DC price")
    )
    if s_ac > 0:
        if pc.ac_eur_per_kwh is None:
            raise ValueError("a truck draws public AC but the stage scenarios carry no bev,opex_spec_ext_ac")
        public += (
            s_ac
            * cell
            * params.rate(pc.ac_meter_per_cell, period, "public AC meter")
            * params.rate(pc.ac_eur_per_kwh, period, "public AC price")
        )
    quota = 0.0
    if fv.quota_eur_per_bet_year is not None:
        quota = -params.rate(fv.quota_eur_per_bet_year, period, "GHG quota") * end
    out = {"energy": depot * end * to_base, "public": public * end * to_base, "quota": quota * to_base}
    out["total"] = sum(out.values())
    return out


def public_cell_shares(
    log, vehicle_ids: Sequence[str], phys, min_window_h: float, depot_cap_kw: Optional[float] = None
) -> Dict[str, Optional[Tuple[float, float]]]:
    """Screen source of decoupled_mix: per truck the (AC, DC) shares of its cell energy that come from public
    charging, from the window model of the depot charging heuristic (charging_points.charging_windows, the LP's
    vehicle physics, depot refill to the top of the window at every kept depot stay, public charging on the way
    only as much as needed to stay above the reserve). The cell energy of the windows is the public energy plus the
    depot need times depot_to_cell. None for a truck without the D39 share columns or without any draw.
    depot_cap_kw caps the depot refill per window ('screen_capped'), None is the plain screen."""
    from ..charging_points import charging_windows

    out: Dict[str, Optional[Tuple[float, float]]] = {}
    for vid in vehicle_ids:
        if (vid, "atbase_share") not in log.columns:
            out[vid] = None
            continue
        w = charging_windows(log, [vid], phys, min_window_h, depot_cap_kw=depot_cap_kw)
        ac, dc = float(w["public_ac_cell_kwh"].sum()), float(w["public_dc_cell_kwh"].sum())
        total = ac + dc + float(w["need_kwh"].sum()) * phys.depot_to_cell
        out[vid] = check_cell_share(vid, ac / total, dc / total) if total > 0 else None
    return out


def reference_cell_shares(
    stage_vehicles: Mapping[int, Sequence[Mapping]], annual_kwh: Mapping[str, float], pc: PublicChargingParams
) -> Dict[str, Dict[int, Tuple[float, float]]]:
    """Reference source of decoupled_mix: per truck and stage year in which the truck is a BET in the reference
    chain, the (AC, DC) shares of its cell energy that the stage LP drew from public charging. The LP's public
    energy is billed energy (vehicle records ext_ac_kwh_per_year, ext_dc_kwh_per_year, D58), into the cell it is
    that over the public meter factor, the cell energy is the annual consumption times cell_per_consumption. A sum
    above 1 (the LP charges more over the year than the truck consumes) is scaled down to 1."""
    out: Dict[str, Dict[int, Tuple[float, float]]] = {}
    for year, vehicles in stage_vehicles.items():
        y = int(year)
        for rec in vehicles:
            if rec.get("powertrain") != "bet":
                continue
            vid = rec["id"]
            ac, dc = rec.get("ext_ac_kwh_per_year"), rec.get("ext_dc_kwh_per_year")
            if ac is None or dc is None:
                raise ValueError(f"reference stage {y}: BET {vid} has no public charging energy in its record")
            cell = float(annual_kwh[vid]) * float(pc.cell_per_consumption[y])
            if cell <= 0:
                continue
            s_ac = float(ac) / float(pc.ac_meter_per_cell[y]) / cell
            s_dc = float(dc) / float(pc.dc_meter_per_cell[y]) / cell
            tot = s_ac + s_dc
            if tot > 1.0:
                s_ac, s_dc = s_ac / tot, s_dc / tot
            out.setdefault(vid, {})[y] = check_cell_share(vid, s_ac, s_dc)
    return out


def resolve_public_shares(
    trucks: Sequence[str],
    years: Sequence[int],
    source: str,
    screen: Mapping[str, Optional[Tuple[float, float]]],
    reference: Mapping[str, Mapping[int, Tuple[float, float]]],
) -> Tuple[Dict[str, Dict[int, Tuple[float, float]]], Dict[str, str]]:
    """Per truck and stage year the (AC, DC) public share decoupled_mix prices, and per truck where it came from
    ('screen', 'reference', 'reference_mean'). See PUBLIC_SPLIT_SOURCES. A truck neither source covers raises."""
    if source not in PUBLIC_SPLIT_SOURCES:
        raise ValueError(f"public split source must be one of {PUBLIC_SPLIT_SOURCES}, got {source!r}")
    shares: Dict[str, Dict[int, Tuple[float, float]]] = {}
    origin: Dict[str, str] = {}
    for vid in trucks:
        ref = reference.get(vid) or {}
        scr = screen.get(vid)
        if source in ("screen", "screen_capped") and scr is not None:
            shares[vid] = {int(y): scr for y in years}
            origin[vid] = "screen"
        elif ref:
            mean = (float(np.mean([v[0] for v in ref.values()])), float(np.mean([v[1] for v in ref.values()])))
            shares[vid] = {int(y): ref.get(int(y), mean) for y in years}
            origin[vid] = "reference" if all(int(y) in ref for y in years) else "reference_mean"
        elif scr is not None:
            shares[vid] = {int(y): scr for y in years}
            origin[vid] = "screen"
        else:
            raise ValueError(
                f"decoupled_mix: no public share for {vid}, neither the screen nor the reference chain gives one"
            )
    return shares, origin


def annual_consumption_kwh_from_bev_log(bev_log_path, num_vehicles: int, sim_duration_days: float) -> Dict[str, float]:
    """Annual consumption kWh per truck from the log's 'consumption' column (W per step, as
    fleet_state.compute_electrification_scores reads it), extrapolated with 365 / sim_duration_days as
    diesel_opex.annual_km_from_bev_log does (Invariant 5)."""
    import pandas as pd

    if not sim_duration_days or sim_duration_days <= 0:
        raise ValueError(f"sim_duration_days must be > 0, got {sim_duration_days!r}")
    df = pd.read_csv(bev_log_path, header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    freq = infer_freq_str(df.index)
    if freq is None:
        raise ValueError(f"{bev_log_path}: no regular timestep")
    dt_h = pd.Timedelta(freq if freq[0].isdigit() else "1" + freq).total_seconds() / 3600.0
    have = set(df.columns.get_level_values(0))
    out = {}
    for i in range(num_vehicles):
        v = f"bev{i}"
        if v not in have:
            raise ValueError(f"vehicle {v!r} not in {bev_log_path}")
        out[v] = float(df[(v, "consumption")].astype(float).sum() * dt_h / 1000.0 * 365.0 / sim_duration_days)
    return out


@dataclass(frozen=True)
class BetVintageParams:
    """capital_booking 'vintage' (D162 M2): what the chain's vintage KPI books per BET purchase, read from the
    chain (bet_vintage_params_from_chain), never typed in.

    price_eur              {stage year: EUR per BET of the components with a vintage}, the battery
                           (bev,capex_spec x bev,size_storage_preexisting) plus the charge point
                           (bev,capex_fix_charger) when the chain has no charging park (vintage_run)
    ls_years               bev,ls, the vintage is on the books in the stages with year < purchase year + ls
    renewal_stages         FleetState.bet_max_age_stages, a BET is bought again every that many stages (D76 a)"""

    price_eur: Mapping[int, float]
    ls_years: float
    renewal_stages: int

    def to_dict(self) -> Dict:
        """Return price path, lifespan in years and renewal stages as a JSON-ready dict."""
        return {
            "price_eur": {int(k): float(v) for k, v in self.price_eur.items()},
            "ls_years": float(self.ls_years),
            "renewal_stages": int(self.renewal_stages),
        }


def bet_vintage_params_from_chain(config, stage_value, renewal_stages: int, park: bool) -> BetVintageParams:
    """BetVintageParams from the stage scenarios of the reference chain, `stage_value(year, key)` of row bev,<key>
    as in vehicle_cost_params_from_chain. `park`: the chain has the D71 charging park, its charge points are
    depot vintages (vintage_run.build_park_vintages) and stay inside D_k."""
    years = tuple(int(y) for y in config.stages)
    price, ls = {}, set()
    for y in years:
        price[y] = float(stage_value(y, "capex_spec")) * float(stage_value(y, "size_storage_preexisting"))
        if not park:
            price[y] += float(stage_value(y, "capex_fix_charger"))
        ls.add(float(stage_value(y, "ls")))
    if len(ls) != 1:
        raise ValueError(f"bev,ls must be one number over the stages, got {sorted(ls)}")
    if isinstance(renewal_stages, bool) or int(renewal_stages) != renewal_stages or renewal_stages < 1:
        raise ValueError(f"renewal_stages must be a whole number >= 1, got {renewal_stages!r}")
    return BetVintageParams(price_eur=price, ls_years=next(iter(ls)), renewal_stages=int(renewal_stages))


def bet_vintage_by_switch_stage(params: VehicleCostParams, vp: BetVintageParams) -> List[float]:
    """V(s): the vintage correction (EUR of the base year, positive = vintage costs more) of one BET that switches
    in stage s, for every s, as tandem.plan.vintage.compute_vintage_correction books it: one purchase in s and in
    every renewal_stages-th stage after it, each purchase on the books while the stage year is below its year plus
    ls, and in every such later stage k the stage share (residual.stage_charge_fraction, the capex_dis share of
    D154 2) times (price of the purchase stage minus price of stage k), discounted to the base year."""
    from ..residual import stage_charge_fraction

    years = [int(y) for y in params.stage_years]
    n = len(years)
    share = stage_charge_fraction(vp.ls_years, params.stage_duration, params.wacc)

    def purchase(p):
        out = 0.0
        for k in range(p + 1, n):
            if years[k] >= years[p] + vp.ls_years:
                break
            out += (
                share
                * (float(vp.price_eur[years[p]]) - float(vp.price_eur[years[k]]))
                * discount_factor(years[k], params.base_year, params.wacc)
            )
        return out

    return [sum(purchase(p) for p in range(s, n, vp.renewal_stages)) for s in range(n)]


def bet_vintage_period_terms(params: VehicleCostParams, vp: BetVintageParams, periods: Sequence[Period]) -> List[float]:
    """The per-period term every BET carries under capital_booking 'vintage': eps_t = V(t) - V(t + 1), V(n) = 0.
    A truck that switches in stage s is a BET in every stage from s on (monotone paths), so its terms sum to V(s),
    the correction of its own purchases. The term depends on the period only, so the DP state stays the counts.
    Stage grid only (check_settings)."""
    if any(p.duration != params.stage_duration for p in periods) or len(periods) != len(params.stage_years):
        raise ValueError("capital_booking 'vintage' needs the stage grid (one period per stage)")
    v = bet_vintage_by_switch_stage(params, vp) + [0.0]
    return [v[t] - v[t + 1] for t in range(len(periods))]


class VehicleCostTable:
    """f_p(n) for every period: all trucks (in and out of scope) on ICET, plus per group the prefix
    sums of BET minus ICET cost in the group order (oldest first, GroupSet.vehicles_for_counts)."""

    def __init__(
        self,
        params: VehicleCostParams,
        groups: GroupSet,
        periods: Sequence[Period],
        annual_km: Mapping[str, float],
        tolled_share: Optional[Mapping[str, float]] = None,
        *,
        fleet_view: Optional["FleetViewParams"] = None,
        annual_kwh: Optional[Mapping[str, float]] = None,
        public_charging: Optional["PublicChargingParams"] = None,
        public_shares: Optional[Mapping[str, Mapping[int, Tuple[float, float]]]] = None,
        bet_extra_by_period: Optional[Sequence[float]] = None,
    ):
        """`fleet_view` (D115 a, decoupled only): every BET also carries fleet_view_bet_cost with its annual
        consumption `annual_kwh`. None keeps the table of the coupled DP unchanged. With `public_charging` and
        `public_shares` (decoupled_mix, D162 M1) the BET carries fleet_view_mix_bet_cost instead, with the public
        share of its truck and stage year. `bet_extra_by_period` (capital_booking 'vintage', D162 M2): a term per
        period every BET carries (bet_vintage_period_terms). None keeps the table unchanged."""
        self.params = params
        self.groups = groups
        self.periods = tuple(periods)
        ids = sorted(annual_km)
        missing = [v for g in groups.groups for v in g.members if v not in annual_km]
        missing += [v for v in groups.out_of_scope if v not in annual_km]
        if missing:
            raise ValueError(f"no annual km for {missing}")
        share = tolled_share or {}
        if fleet_view is not None:
            no_kwh = [v for g in groups.groups for v in g.members if v not in (annual_kwh or {})]
            if no_kwh:
                raise ValueError(f"fleet view (D115 a): no annual consumption for {no_kwh}")
        if (public_charging is None) != (public_shares is None):
            raise ValueError("decoupled_mix needs both the public charging params and the public shares")
        if public_charging is not None:
            if fleet_view is None:
                raise ValueError("decoupled_mix needs the fleet view (depot energy price, quota)")
            no_share = [v for g in groups.groups for v in g.members if v not in public_shares]
            if no_share:
                raise ValueError(f"decoupled_mix: no public share for {no_share}")
        if bet_extra_by_period is not None and len(bet_extra_by_period) != len(self.periods):
            raise ValueError("bet_extra_by_period needs one value per period")
        self.fleet_view = fleet_view
        self.public_charging = public_charging
        self.bet_extra_by_period = (
            tuple(float(x) for x in bet_extra_by_period) if bet_extra_by_period is not None else None
        )

        def view(v, p):
            if fleet_view is None:
                return 0.0
            if public_charging is None:
                return fleet_view_bet_cost(params, fleet_view, annual_kwh[v], p)["total"]
            share_vp = public_shares[v][int(params.stage_years[p.stage_index])]
            return fleet_view_mix_bet_cost(params, fleet_view, public_charging, annual_kwh[v], share_vp, p)["total"]

        self.icet: List[Dict[str, float]] = []
        self.bet: List[Dict[str, float]] = []
        for i, p in enumerate(self.periods):
            self.icet.append({v: truck_period_cost(params, annual_km[v], share.get(v), ICET, p)["total"] for v in ids})
            scope = [v for g in groups.groups for v in g.members]
            extra = self.bet_extra_by_period[i] if self.bet_extra_by_period is not None else 0.0
            self.bet.append(
                {
                    v: truck_period_cost(params, annual_km[v], share.get(v), BET, p)["total"] + view(v, p) + extra
                    for v in scope
                }
            )
        self.base = [float(sum(d.values())) for d in self.icet]
        self.prefix: List[List[np.ndarray]] = []
        for pi in range(len(self.periods)):
            per_group = []
            for g in groups.groups:
                delta = [self.bet[pi][v] - self.icet[pi][v] for v in g.members]
                per_group.append(np.concatenate([[0.0], np.cumsum(delta)]))
            self.prefix.append(per_group)

    def fleet_cost(self, period: int, n: Sequence[int]) -> float:
        """Fleet cost f_p(n) of period ``period`` in EUR of the base year for group counts ``n``.

        The oldest n trucks of every group are BET, all other trucks ICET.
        """
        n = self.groups._check_counts(n)
        return self.base[period] + float(sum(pre[c] for pre, c in zip(self.prefix[period], n)))

    def set_cost(self, period: int, bet_ids: Iterable[str]) -> float:
        """Cost of an arbitrary BET set (not only oldest first), e.g. the trucks of one stage LP."""
        bet = set(bet_ids)
        unknown = sorted(bet - set(self.bet[period]))
        if unknown:
            raise ValueError(f"trucks {unknown} are not in the electrification scope")
        return float(sum(self.bet[period][v] if v in bet else c for v, c in self.icet[period].items()))

    def dense(self, period: int) -> np.ndarray:
        """Return f_p(n) of period ``period`` as an array over all group counts, one axis per group."""
        dims = tuple(s + 1 for s in self.groups.sizes)
        out = np.full(dims, self.base[period], dtype=float)
        for gi, pre in enumerate(self.prefix[period]):
            shape = [1] * len(dims)
            shape[gi] = dims[gi]
            out = out + pre.reshape(shape)
        return out


def stage_vehicle_table(
    params: VehicleCostParams,
    groups: GroupSet,
    stage_years: Sequence[int],
    stage_duration: int,
    annual_km: Mapping[str, float],
    tolled_share: Optional[Mapping[str, float]] = None,
) -> VehicleCostTable:
    """The vehicle cost of the trucks of a stage LP as the stage chain books it, the table that
    depot_cost_at_node subtracts from the LP cost. Always 'stage_constant': the chain charges every year of a
    stage with the stage year's value of every path, so does REVOL-E-TION in the stage LP. With the rate mode
    of the period grid instead, 'linear_legal_toll' books the 2030 stage without BET toll (the year 2030 is
    exempt) while the chain books its time-weighted 2030 rate. D_2030 then kept the chain's BET toll and f_p
    charged the legal toll of 2031 to 2034 a second time (D107, about 56,500 EUR at Depot A in v3.9). On the
    stage grid 'linear' equals 'stage_constant', so only the toll changes."""
    stage = replace(params, rate_mode="stage_constant")
    return VehicleCostTable(stage, groups, build_periods(stage_years, stage_duration, "stage"), annual_km, tolled_share)


# --- depot grid ------------------------------------------------------------------------------


def axes_of(groups: GroupSet, grid_axes: str) -> Tuple[Tuple[int, ...], ...]:
    """Group indices per axis: one axis per D37 class ('class', D97) or per group ('group')."""
    if grid_axes not in GRID_AXES:
        raise ValueError(f"grid_axes must be one of {GRID_AXES}, got {grid_axes!r}")
    if grid_axes == "group":
        return tuple((gi,) for gi in range(len(groups.groups)))
    classes = sorted({g.key[0] for g in groups.groups})
    return tuple(tuple(gi for gi, g in enumerate(groups.groups) if g.key[0] == c) for c in classes)


def aggregate(n: Sequence[int], axes: Sequence[Sequence[int]]) -> State:
    """Sum the group counts ``n`` per axis and return the axis counts."""
    return tuple(int(sum(n[gi] for gi in ax)) for ax in axes)


def fill_axis(groups: GroupSet, axes: Sequence[Sequence[int]], m: Sequence[int]) -> State:
    """Group counts for axis counts m: inside an axis the BET are spread over its groups in proportion
    to the group sizes (largest remainder, ties in group order), oldest first inside every group. The
    truck set of a grid LP is GroupSet.vehicles_for_counts of the result."""
    sizes = groups.sizes
    out = [0] * len(sizes)
    for ax, total in zip(axes, m):
        cap = sum(sizes[gi] for gi in ax)
        if not 0 <= total <= cap:
            raise ValueError(f"axis count {total} outside 0..{cap}")
        quotas = [total * sizes[gi] / cap if cap else 0.0 for gi in ax]
        base = [int(math.floor(q)) for q in quotas]
        rest = total - sum(base)
        order = sorted(range(len(ax)), key=lambda i: (-(quotas[i] - base[i]), i))
        for i in order[:rest]:
            base[i] += 1
        for gi, c in zip(ax, base):
            out[gi] = c
    return tuple(out)


def node_trucks(groups: GroupSet, axes: Sequence[Sequence[int]], node: Sequence[int]) -> frozenset:
    """The trucks of the grid LP at `node`. With group axes the node is a DP state and these are exactly the
    trucks the DP electrifies there (oldest first in every group, GroupSet.vehicles_for_counts). With class
    axes fill_axis spreads the class count over the bands, so the LP can hold other trucks than a DP state
    with the same class counts. Then D_k is the depot of the LP's trucks and f_p the vehicle cost of the DP's
    trucks (D107 diagnosis 1)."""
    return groups.vehicles_for_counts(fill_axis(groups, axes, node))


def grid_exact_at_states(
    space: DecisionSpace, periods: Sequence[Period], grid: "DepotGrid", weights: Sequence[float]
) -> List[bool]:
    """Per stage: is D_k an LP of exactly the DP's trucks at every state the DP can charge it at? True when
    every axis is one group and every integer of the axis range (build_depot_grid) is a node. The multilinear
    interpolation is then the identity at those states, no D_k value is interpolated (D107 (a), Depot A with
    group axes). False with class axes or with fewer nodes than integers on an axis (Depot B, D107 (i))."""
    one_group = all(len(ax) == 1 for ax in grid.axes)
    out = []
    for k in range(grid.num_stages):
        idx = [i for i in stage_periods(periods, k) if weights[i] > 0]
        ok = one_group and bool(idx)
        for ax, nodes in zip(grid.axes, grid.nodes_by_stage[k]):
            if not ok:
                break
            lo = min(space.lower(i)[ax[0]] for i in idx)
            ok = tuple(nodes) == tuple(range(lo, space.upper()[ax[0]] + 1))
        out.append(ok)
    return out


def axis_nodes(lo: int, hi: int, max_nodes: int) -> Tuple[int, ...]:
    """Grid nodes of one axis on [lo, hi]: every integer when there are at most max_nodes, else
    max_nodes equidistant points including both ends, rounded half up."""
    if hi < lo:
        raise ValueError(f"empty axis range {lo}..{hi}")
    if hi - lo + 1 <= max_nodes:
        return tuple(range(lo, hi + 1))
    return tuple(sorted({int(math.floor(x + 0.5)) for x in np.linspace(lo, hi, max_nodes)}))  # half up


class DepotGrid:
    """Nodes of D_k per stage, one tuple of axis values per axis, and multilinear interpolation."""

    def __init__(self, axes: Sequence[Sequence[int]], nodes_by_stage: Sequence[Sequence[Sequence[int]]]):
        self.axes = tuple(tuple(a) for a in axes)
        self.nodes_by_stage = tuple(tuple(tuple(int(x) for x in ax) for ax in st) for st in nodes_by_stage)
        for k, st in enumerate(self.nodes_by_stage):
            if len(st) != len(self.axes):
                raise ValueError(f"stage {k}: need nodes for {len(self.axes)} axes")
            for ax in st:
                if not ax or list(ax) != sorted(set(ax)):
                    raise ValueError(f"stage {k}: axis nodes must be strictly increasing, got {ax}")

    @property
    def num_stages(self) -> int:
        """Number of stages of the grid."""
        return len(self.nodes_by_stage)

    def nodes(self, stage: int) -> List[State]:
        """Return all grid nodes of stage ``stage`` as tuples, the product of the axis nodes."""
        import itertools

        return [tuple(n) for n in itertools.product(*self.nodes_by_stage[stage])]

    # the duck type dp.markov_sample and dp.markov_check need
    def iter_states(self, stage: int):
        """Iterate over the grid nodes of stage ``stage``."""
        return iter(self.nodes(stage))

    def count(self) -> List[int]:
        """Return the number of grid nodes per stage."""
        return [len(self.nodes(k)) for k in range(self.num_stages)]

    def table(self, stage: int, values: Mapping[State, float]) -> np.ndarray:
        """Arrange the depot costs ``values`` of stage ``stage`` as an array over the axis nodes.

        Raises ValueError if a node has no value.
        """
        dims = tuple(len(ax) for ax in self.nodes_by_stage[stage])
        arr = np.empty(dims, dtype=float)
        index = [{v: i for i, v in enumerate(ax)} for ax in self.nodes_by_stage[stage]]
        for node in self.nodes(stage):
            if node not in values:
                raise ValueError(f"stage {stage}: no depot cost at node {node}")
            arr[tuple(index[a][x] for a, x in enumerate(node))] = float(values[node])
        return arr

    def interpolate(self, stage: int, values: Mapping[State, float], points: np.ndarray) -> np.ndarray:
        """Multilinear interpolation at `points` (shape (N, axes)). No extrapolation, a point outside the
        node range raises. A corner with weight 0 does not contribute, so an infinite node value (LP
        without solution) only spreads into the cells around it."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        arr = self.table(stage, values)
        lo_idx, frac = [], []
        for a, ax in enumerate(self.nodes_by_stage[stage]):
            x = pts[:, a]
            nodes = np.asarray(ax, dtype=float)
            if (x < nodes[0] - 1e-9).any() or (x > nodes[-1] + 1e-9).any():
                raise ValueError(f"stage {stage}, axis {a}: point outside the grid {ax[0]}..{ax[-1]}")
            if len(nodes) == 1:
                lo_idx.append(np.zeros(len(x), dtype=int))
                frac.append(np.zeros(len(x)))
                continue
            i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
            lo_idx.append(i)
            frac.append((x - nodes[i]) / (nodes[i + 1] - nodes[i]))
        out = np.zeros(len(pts))
        import itertools

        for corner in itertools.product((0, 1), repeat=len(lo_idx)):
            w = np.ones(len(pts))
            idx = []
            for a, c in enumerate(corner):
                if len(self.nodes_by_stage[stage][a]) == 1:
                    if c == 1:
                        w = np.zeros(len(pts))
                    idx.append(lo_idx[a])
                else:
                    w = w * (frac[a] if c else 1.0 - frac[a])
                    idx.append(lo_idx[a] + c)
            vals = arr[tuple(idx)]
            hit = w > 0
            out[hit] += w[hit] * vals[hit]
        return out


def build_depot_grid(
    space: DecisionSpace, periods: Sequence[Period], num_stages: int, axes, weights: Sequence[float], max_nodes: int
) -> DepotGrid:
    """Nodes per stage on the range of the axis counts the DP can ask for in that stage: from the
    smallest lower bound to the upper bound over the periods of the stage with a depot weight."""
    nodes = []
    for k in range(num_stages):
        idx = [i for i in stage_periods(periods, k) if weights[i] > 0]
        if not idx:
            raise ValueError(f"stage {k} has no period with a depot weight")
        st = []
        for ax in axes:
            lo = min(sum(space.lower(i)[gi] for gi in ax) for i in idx)
            hi = sum(space.upper()[gi] for gi in ax)
            st.append(axis_nodes(lo, hi, max_nodes))
        nodes.append(st)
    return DepotGrid(axes, nodes)


def depot_cost_at_node(
    stage_cost_eur: Optional[float], bet_ids: Iterable[str], table: VehicleCostTable, stage_index: int
) -> float:
    """D_k at one node: the stage LP's cost (-npv_discounted_tco) minus the closed-form vehicle cost of
    exactly its trucks, `table` at stage resolution. What stays is REVOL-E-TION's depot (PV, storage,
    grid, charging park, depot and public charging energy) and the gap between REVOL-E-TION's BET
    booking and the closed form, which is linear in the BET and interpolates with them."""
    if stage_cost_eur is None or not float(stage_cost_eur) < math.inf:
        return math.inf
    if table.periods[stage_index].duration != table.params.stage_duration:
        raise ValueError("depot_cost_at_node needs the vehicle table at stage resolution")
    return float(stage_cost_eur) - table.set_cost(stage_index, bet_ids)


def interpolation_error(
    grid: DepotGrid,
    stage: int,
    values: Mapping[State, float],
    exact: Mapping[State, float],
    *,
    threshold_eur: float,
    threshold_pct: float,
) -> Dict:
    """Error of the interpolated D_k against exact values at points that are not nodes. Percent of the
    exact stage cost when given as `exact` stage costs, here of the exact D_k (the conservative base).
    Verdict per point and overall by the D8 staffel (order_check.d8_verdict)."""
    from ..order_check import d8_verdict

    pts = sorted(exact)
    if not pts:
        return {"points": [], "max_abs_eur": None, "max_pct": None, "verdict": "not evaluable"}
    approx = grid.interpolate(stage, values, np.asarray(pts, dtype=float))
    rows = []
    for p, a in zip(pts, approx):
        e = float(exact[p])
        err = float(a) - e
        pct = 100.0 * abs(err) / abs(e) if e else math.inf
        rows.append(
            {
                "point": list(p),
                "exact_eur": e,
                "interpolated_eur": float(a),
                "error_eur": err,
                "error_pct": pct,
                "verdict": d8_verdict(pct, abs(err), threshold_pct, threshold_eur),
            }
        )
    worst_abs = max(abs(r["error_eur"]) for r in rows)
    worst_pct = max(r["error_pct"] for r in rows)
    return {
        "points": rows,
        "max_abs_eur": worst_abs,
        "max_pct": worst_pct,
        "mean_abs_eur": float(np.mean([abs(r["error_eur"]) for r in rows])),
        "verdict": (
            "below both thresholds"
            if all(r["verdict"] == "below both thresholds" for r in rows)
            else "above a threshold"
        ),
        "threshold_eur": threshold_eur,
        "threshold_pct": threshold_pct,
    }


def coarse_grid(grid: DepotGrid, max_nodes: int) -> DepotGrid:
    """A coarser grid on the same ranges, for the error of a node count measured on a full grid
    without a single extra LP (Depot A with every integer as a node)."""
    return DepotGrid(grid.axes, [[axis_nodes(ax[0], ax[-1], max_nodes) for ax in st] for st in grid.nodes_by_stage])


def validation_points(grid: DepotGrid, stage: int, count: int, seed: int) -> List[State]:
    """Up to `count` integer points per stage that are not nodes, the rounded centres of seeded cells."""
    import itertools

    axes = grid.nodes_by_stage[stage]
    cells = []
    for lo in itertools.product(*[range(len(ax) - 1) if len(ax) > 1 else [0] for ax in axes]):
        centre = tuple((ax[i] + ax[i + 1]) // 2 if len(ax) > 1 else ax[0] for ax, i in zip(axes, lo))
        if centre not in set(grid.nodes(stage)):
            cells.append(centre)
    cells = sorted(set(cells))
    rng = random.Random(seed + stage)
    return sorted(rng.sample(cells, min(count, len(cells))))


# --- the DP over the dense grid --------------------------------------------------------------


def admissible_mask(space: DecisionSpace, t: int) -> np.ndarray:
    """Boolean array over all group counts: True where the counts meet the lower bounds and the floor of period t."""
    dims = tuple(h + 1 for h in space.upper())
    grid = np.indices(dims)
    mask = grid.sum(axis=0) >= space.floor(t)
    for gi, lo in enumerate(space.lower(t)):
        mask &= grid[gi] >= lo
    return mask


def period_cost_arrays(
    space: DecisionSpace,
    table: VehicleCostTable,
    grid: DepotGrid,
    depot_values: Sequence[Mapping[State, float]],
    weights: Sequence[float],
) -> List[np.ndarray]:
    """c_p(n) = f_p(n) + w_p D_k(p)(m(n)) on the dense grid of group counts, inf where n is not
    admissible in period p."""
    periods = table.periods
    dims = tuple(h + 1 for h in space.upper())
    flat = np.indices(dims).reshape(len(dims), -1).T
    agg = np.stack([flat[:, list(ax)].sum(axis=1) for ax in grid.axes], axis=1) if grid.axes else flat
    out = []
    for i, p in enumerate(periods):
        c = table.dense(i)
        mask = admissible_mask(space, i)
        if weights[i] > 0:
            sel = mask.reshape(-1)
            depot = np.full(flat.shape[0], math.inf)
            depot[sel] = grid.interpolate(p.stage_index, depot_values[p.stage_index], agg[sel])
            c = c + weights[i] * depot.reshape(dims)
        out.append(np.where(mask, c, math.inf))
    return out


def fleet_only_cost_arrays(space: DecisionSpace, table: VehicleCostTable) -> List[np.ndarray]:
    """D115 (a): c_p(n) = f_p(n) without the depot term, inf where n is not admissible in period p. With a
    fleet-view table (VehicleCostTable(fleet_view=...)) f_p carries the BET energy and quota."""
    return [np.where(admissible_mask(space, i), table.dense(i), math.inf) for i in range(len(table.periods))]


@dataclass
class DenseDPResult:
    """Result of the dense backward DP: optimal value, path of states per period and cost per period."""

    value: float
    path: Tuple[State, ...]
    cost_by_period: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Return value, path as lists and cost per period as a JSON-ready dict."""
        return {"value": self.value, "path": [list(n) for n in self.path], "cost_by_period": self.cost_by_period}


def _suffix_min(v: np.ndarray) -> np.ndarray:
    """W(n) = min over m >= n componentwise of v(m)."""
    w = v
    for axis in range(v.ndim):
        w = np.flip(np.minimum.accumulate(np.flip(w, axis=axis), axis=axis), axis=axis)
    return w


def dense_backward_dp(costs: Sequence[np.ndarray]) -> DenseDPResult:
    """Exact backward recursion over monotone paths on the dense grid (inf = not admissible). Same
    value and same tie-break as dp.backward_dp: the lexicographically first state among the minima,
    at the start and for every successor."""
    T = len(costs)
    value = [None] * T
    value[T - 1] = np.asarray(costs[T - 1], dtype=float)
    for t in range(T - 2, -1, -1):
        value[t] = costs[t] + _suffix_min(value[t + 1])
    v0 = value[0]
    if not np.isfinite(v0).any():
        raise ValueError("no feasible path: every path meets a state without a finite cost")
    dims = v0.shape
    start = np.unravel_index(int(np.argmin(v0)), dims)  # argmin returns the first in C order
    path = [tuple(int(x) for x in start)]
    grid = np.indices(dims)
    for t in range(1, T):
        n = path[-1]
        ge = np.ones(dims, dtype=bool)
        for gi, x in enumerate(n):
            ge &= grid[gi] >= x
        cand = np.where(ge, value[t], math.inf)
        best = cand.min()
        path.append(tuple(int(x) for x in np.unravel_index(int(np.flatnonzero(cand == best)[0]), dims)))
    per = [float(costs[t][path[t]]) for t in range(T)]
    return DenseDPResult(value=float(v0[start]), path=tuple(path), cost_by_period=per)


def costs_as_dicts(space: DecisionSpace, arrays: Sequence[np.ndarray]) -> List[Dict[State, float]]:
    """The dense cost arrays as dp.StageCosts, for dp.backward_dp on small cases."""
    return [{n: float(arrays[t][n]) for n in space.iter_states(t)} for t in range(space.num_stages)]


# --- policy to the stage chain -----------------------------------------------------------------


def switch_periods(groups: GroupSet, path: Sequence[State]) -> Dict[str, Optional[int]]:
    """Return the period in which each truck switches to BET along ``path``, None if it never switches."""
    return groups.electrification_stages(path)


def stage_assignment(
    switch: Mapping[str, Optional[int]], periods: Sequence[Period], weights: Sequence[float]
) -> Dict[str, int]:
    """Electrification stage per truck for the exact recomputation through the stage chain
    (PathFleetState): the first stage, from the stage of the switch period on, in which the truck carries
    at least half of the stage's depot weight as a BET. With 'stage_end' weights that is the stage of the
    switch period (the truck is BET in the LP of the stage it switches in). With 'bet_years' weights it is
    the integer fleet nearest to the BET years the DP charged D_k with."""
    out = {}
    for vid, p in switch.items():
        if p is None:
            continue
        k = periods[p].stage_index
        share = sum(weights[i] for i in stage_periods(periods, k) if i >= p)
        if share < 0.5 - 1e-12:
            k += 1
        out[vid] = k
    return out


def depot_gap_decomposition(
    groups: GroupSet,
    grid: DepotGrid,
    depot_values: Sequence[Mapping[State, float]],
    stages_of: Mapping[str, int],
    depot_dp_by_stage: Sequence[float],
    depot_chain_by_stage: Sequence[float],
) -> Dict:
    """Split the gap recomputed minus DP value per stage. Both sides carry the same vehicle cost (f_p on the
    DP path), so the gap is the depot terms only, and per stage k:

    - weighting: D_k at the stage fleet of the recomputation (stage_assignment, the integer fleet per stage)
      minus the weighted D_k the DP charged over the periods of the stage. With 'bet_years' the DP charges the
      fleet of every year with its present-value share, the chain holds one fleet per stage. D107 (ii) reports
      this term separately from the TCO comparison. It is 0 on the stage grid (one period, weight 1).
    - chain_minus_grid: the chain's depot cost of that fleet minus D_k on the grid at it. The policy chain
      inherits its own previous stage, the grid LPs the reference chain's (design point 4, the Markov term),
      plus the interpolation error where the grid is not exact at that fleet.

    weighting + chain_minus_grid = depot_chain - depot_dp per stage. None where the stage fleet lies outside
    the grid."""
    num = grid.num_stages
    at_fleet, weighting, chain_minus = [], [], []
    for k in range(num):
        n = groups.counts_for_vehicles([v for v, s in stages_of.items() if s <= k])
        try:
            d = float(grid.interpolate(k, depot_values[k], [aggregate(n, grid.axes)])[0])
        except ValueError:
            d = None
        at_fleet.append(d)
        weighting.append(None if d is None else d - float(depot_dp_by_stage[k]))
        chain_minus.append(None if d is None else float(depot_chain_by_stage[k]) - d)

    def total(xs):
        return None if any(x is None for x in xs) else float(sum(xs))

    return {
        "depot_at_stage_fleet_eur": at_fleet,
        "weighting_gap_by_stage_eur": weighting,
        "weighting_gap_eur": total(weighting),
        "chain_minus_grid_by_stage_eur": chain_minus,
        "chain_minus_grid_eur": total(chain_minus),
    }


def stage_counts(
    path: Sequence[State], periods: Sequence[Period], axes, weights: Sequence[float], num_stages: int
) -> List[Tuple[float, ...]]:
    """Axis counts m_k the DP charged D_k at: the weighted mean over the stage's periods."""
    out = []
    for k in range(num_stages):
        idx = [i for i in stage_periods(periods, k) if weights[i] > 0]
        tot = sum(weights[i] for i in idx)
        out.append(tuple(sum(weights[i] * aggregate(path[i], axes)[a] for i in idx) / tot for a in range(len(axes))))
    return out


# --- parameters from the chain -----------------------------------------------------------------


BET_SCENARIO_ROWS = ("capex_fix_glider", "capex_spec", "size_storage_preexisting", "ls", "ccr", "opex_spec_dist")


def vehicle_cost_params_from_chain(config, stage_scenario_value, rate_mode: str) -> VehicleCostParams:
    """VehicleCostParams from the chain's own sources. `config`: MultiStageConfig of the depot's base
    chain (WACC, stages, icet_costs, diesel path, maintenance mode, toll). `stage_scenario_value(year,
    key)`: the value of row bev,<key> in the stage scenario of that stage year as ScenarioBuilder wrote
    it (in a run: the reference chain's stage scenarios), so glider, battery price and size, lifespan and
    BET maintenance per km are exactly what REVOL-E-TION read. Nothing has a default here."""
    years = tuple(int(y) for y in config.stages)
    fr = config.fleet_replacement
    ic = config.icet_costs
    if ic is None:
        raise ValueError("the hybrid vehicle cost needs icet_costs (D54)")
    vm = config.vehicle_maintenance
    per_km = vm.diesel_rate_eur_per_km()
    per_year = vm.diesel_eur_per_year(fr)
    fuel = {y: float((fr.diesel_opex_trajectory or {}).get(y, fr.diesel_opex_eur_per_km)) for y in years}
    bet_capex, bet_mnt, ls = {}, {}, set()
    for y in years:
        ccr = float(stage_scenario_value(y, "ccr"))
        if ccr != 1.0:
            raise NotImplementedError(f"bev,ccr {ccr} in {y}: the closed form books like ccr 1 (chapter 4)")
        bet_capex[y] = float(stage_scenario_value(y, "capex_fix_glider")) + float(
            stage_scenario_value(y, "capex_spec")
        ) * float(stage_scenario_value(y, "size_storage_preexisting"))
        bet_mnt[y] = float(stage_scenario_value(y, "opex_spec_dist"))
        ls.add(float(stage_scenario_value(y, "ls")))
    if len(ls) != 1 or int(next(iter(ls))) != next(iter(ls)):
        raise ValueError(f"bev,ls must be one whole number over the stages, got {sorted(ls)}")
    toll = config.toll
    toll_d = toll_b = levy_d = levy_b = None
    if toll is not None and toll.enabled:
        toll_d = {y: toll.diesel_rate(y) for y in years}
        toll_b = {y: toll.bet_rate(y) for y in years}
        # UK HGV levy (time-based, per truck and year), exactly the amounts the stage LP books with the toll.
        # Left None when it is 0 in every stage, so the German closed form is unchanged.
        ld = {y: float(toll.diesel_levy(y)) for y in years}
        lb = {y: float(toll.bet_levy(y)) for y in years}
        if any(ld.values()) or any(lb.values()):
            levy_d, levy_b = ld, lb
    return VehicleCostParams(
        base_year=min(years),
        wacc=float(config.wacc),
        stage_years=years,
        stage_duration=int(config.stage_duration_years),
        icet_capex_eur={y: float(ic.capex_for(y)) for y in years},
        icet_ls_years=ic.ls_years,
        diesel_fuel_eur_per_km=fuel,
        diesel_maintenance_eur_per_km=per_km,
        diesel_maintenance_eur_per_year=per_year,
        bet_capex_eur=bet_capex,
        bet_ls_years=int(next(iter(ls))),
        bet_maintenance_eur_per_km=bet_mnt,
        toll_diesel_eur_per_km=toll_d,
        toll_bet_eur_per_km=toll_b,
        rate_mode=rate_mode,
        toll_bet_exempt_until=(toll.bet_exempt_until if toll_b is not None else None),
        levy_diesel_eur_per_year=levy_d,
        levy_bet_eur_per_year=levy_b,
    )


def lp_plan(
    grid: DepotGrid, validation_per_stage: int, markov_extra: int, markov_max_pred: Optional[int], num_stages: int
) -> Dict:
    """LP count of every step of a hybrid run (upper bound for the Markov check)."""
    nodes = grid.count()
    val = []
    for k in range(num_stages):
        val.append(len(validation_points(grid, k, validation_per_stage, 0)))
    markov = 0
    for k in range(1, num_stages):
        markov += min(nodes[k], 1 + markov_extra) * (
            min(nodes[k - 1], markov_max_pred) if markov_max_pred else nodes[k - 1]
        )
    return {
        "grid_nodes_per_stage": nodes,
        "lp_grid": sum(nodes),
        "lp_validation": sum(val),
        "lp_reference_chain": num_stages,
        "lp_recomputation": num_stages,
        "lp_markov_upper_bound": markov,
        "lp_total_upper_bound": sum(nodes) + sum(val) + 2 * num_stages + markov,
    }
