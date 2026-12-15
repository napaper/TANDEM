"""
Load and merge the YAML config chain of a multi-stage run into one MultiStageConfig.

Loads YAML configuration files with validation and type safety.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
import yaml


# ---------------------------------------------------------------------------
# Charging infrastructure scenario (decision D21)
# ---------------------------------------------------------------------------

TODO_PARAM = "TODO(param)"
"""Literal placeholder for an unsourced parameter (project rule 3). Never replaced
by a default number anywhere in this module."""

LOCATION_CLASSES = ("motorway", "site", "other")
"""Stop location classes away from the depot. Derived from the flags of the track
that ends at the stop, see preprocessing/bev_log_builder.py."""

CHANNELS = ("ac", "dc", "none")
"""REVOL-E-TION's external charging channels. Each fleet has exactly one
pwr_ext_ac_max and one pwr_ext_dc_max (and one opex_spec_ext_ac/dc), so every
location mapped onto the same channel must share one power and one price."""

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

REVOLETION_SOLVERS = ("gurobi", "highs", "cbc")
"""Values of revoletion.solver (D159), the oemof solvers REVOL-E-TION accepts on --solver
(revoletion.optimization Solver, VALID_OEMOF_SOLVERS)."""

ParamValue = Union[float, str]


def discount_factor(from_year: int, base_year: int, wacc: float) -> float:
    """Real discount factor from `from_year` back to `base_year` (Invariant 4, the model invariants).

    THE one formula of the stage discounting. MultiStageConfig.get_discount_factor,
    residual.discount_factor, vintage.compute_vintage_correction and the analysis scripts
    call this, nothing else writes 1 / (1 + wacc) ** t for a stage year (the internal project notes R1,
    review 2026-10-27). The annuity inside a stage is diesel_opex.acc_discount_factor."""
    return 1 / ((1 + wacc) ** (from_year - base_year))


def _is_todo(value: Any) -> bool:
    return isinstance(value, str) and value.strip() == TODO_PARAM


def _number_or_todo(value: Any, what: str, allow_zero: bool) -> ParamValue:
    """Accept a finite number or the literal TODO(param); reject anything else."""
    if _is_todo(value):
        return TODO_PARAM
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"charging_infrastructure: {what} must be a number or the literal '{TODO_PARAM}', got {value!r}"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"charging_infrastructure: {what} must be {bound}, got {value}")
    return value


@dataclass(frozen=True)
class ChargingLocation:
    """Charging availability at one stop location class away from the depot."""

    channel: str = "none"
    power_kw: Optional[float] = None
    price_eur_per_kwh: Optional[ParamValue] = None
    """Number or the literal TODO(param). Required (explicitly) whenever channel is
    'ac' or 'dc', never defaulted to a number."""

    @property
    def is_external(self) -> bool:
        """True for a public AC or DC charging channel."""
        return self.channel in ("ac", "dc")


@dataclass(frozen=True)
class ChargingInfrastructure:
    """
    Optional charging infrastructure scenario (decision D21).

    Absent from the config (None on MultiStageConfig) means legacy behavior: the
    scenario template's own bev,pwr_chg_max / pwr_ext_ac_max / pwr_ext_dc_max /
    opex_spec_ext_* are used untouched and C2 scores exactly as before.

    When present it is read in three places with one meaning:
    - preprocessing/bev_log_builder.py: which stops get atac/atdc,
    - ScenarioBuilder: bev,pwr_chg_max and pwr_ext_ac_max / pwr_ext_dc_max,
    - fleet_state.compute_electrification_scores: depot and external chargeable energy.

    Power levels are scenario definitions, not sourced parameters. Prices,
    c_rate_max and min_stop_h are parameters: they accept the literal TODO(param),
    and check_runnable() refuses to build a run that would need one of them while it
    is still TODO(param).
    """

    name: str
    depot_power_kw: float
    locations: Dict[str, ChargingLocation]
    c_rate_max: Optional[ParamValue] = None
    min_stop_h: Optional[ParamValue] = None

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "ChargingInfrastructure":
        """Build the charging infrastructure from its config mapping.

        Raises ValueError for unknown keys, a missing or invalid name, or a missing or non-positive depot power.
        """
        if not isinstance(cfg, dict):
            raise ValueError(f"charging_infrastructure must be a mapping, got {type(cfg).__name__}")
        known = {"name", "depot_power_kw", "locations", "c_rate_max", "min_stop_h"}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"charging_infrastructure: unknown key(s) {sorted(unknown)}")

        name = cfg.get("name")
        if not isinstance(name, str) or not _NAME_PATTERN.match(name):
            raise ValueError(
                "charging_infrastructure: 'name' is required and may only contain letters, "
                f"digits, '_', '-' and '.' (it goes into the run name), got {name!r}"
            )

        if "depot_power_kw" not in cfg:
            raise ValueError("charging_infrastructure: 'depot_power_kw' is required")
        depot_power_kw = cfg["depot_power_kw"]
        if (
            isinstance(depot_power_kw, bool)
            or not isinstance(depot_power_kw, (int, float))
            or not math.isfinite(depot_power_kw)
            or depot_power_kw <= 0
        ):
            raise ValueError(f"charging_infrastructure: depot_power_kw must be a number > 0, got {depot_power_kw!r}")

        raw_locations = cfg.get("locations") or {}
        if not isinstance(raw_locations, dict):
            raise ValueError("charging_infrastructure: 'locations' must be a mapping")
        unknown_classes = set(raw_locations) - set(LOCATION_CLASSES)
        if unknown_classes:
            raise ValueError(
                f"charging_infrastructure: unknown location class(es) {sorted(unknown_classes)}, "
                f"known: {list(LOCATION_CLASSES)}"
            )

        locations: Dict[str, ChargingLocation] = {}
        for loc_class in LOCATION_CLASSES:
            entry = raw_locations.get(loc_class)
            if entry is None:
                locations[loc_class] = ChargingLocation()
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"charging_infrastructure: locations.{loc_class} must be a mapping")
            unknown_keys = set(entry) - {"channel", "power_kw", "price_eur_per_kwh"}
            if unknown_keys:
                raise ValueError(
                    f"charging_infrastructure: locations.{loc_class} has unknown key(s) {sorted(unknown_keys)}"
                )
            channel = entry.get("channel", "none")
            if channel not in CHANNELS:
                raise ValueError(
                    f"charging_infrastructure: locations.{loc_class}.channel must be one of "
                    f"{list(CHANNELS)}, got {channel!r}"
                )
            if channel == "none":
                if entry.get("power_kw") not in (None, 0):
                    raise ValueError(
                        f"charging_infrastructure: locations.{loc_class} has channel 'none' "
                        "but a power_kw; set a channel or drop the power"
                    )
                locations[loc_class] = ChargingLocation()
                continue
            power_kw = entry.get("power_kw")
            if (
                isinstance(power_kw, bool)
                or not isinstance(power_kw, (int, float))
                or not math.isfinite(power_kw)
                or power_kw <= 0
            ):
                raise ValueError(
                    f"charging_infrastructure: locations.{loc_class}.power_kw must be a number > 0 "
                    f"for channel '{channel}', got {power_kw!r}"
                )
            if "price_eur_per_kwh" not in entry:
                raise ValueError(
                    f"charging_infrastructure: locations.{loc_class}.price_eur_per_kwh is required "
                    f"for channel '{channel}'. Give a sourced value or the literal '{TODO_PARAM}', "
                    "there is no default price."
                )
            price = _number_or_todo(
                entry["price_eur_per_kwh"], f"locations.{loc_class}.price_eur_per_kwh", allow_zero=True
            )
            locations[loc_class] = ChargingLocation(channel=channel, power_kw=float(power_kw), price_eur_per_kwh=price)

        c_rate_max = cfg.get("c_rate_max")
        if c_rate_max is not None:
            c_rate_max = _number_or_todo(c_rate_max, "c_rate_max", allow_zero=False)
        min_stop_h = cfg.get("min_stop_h")
        if min_stop_h is not None:
            min_stop_h = _number_or_todo(min_stop_h, "min_stop_h", allow_zero=True)

        infra = cls(
            name=name,
            depot_power_kw=float(depot_power_kw),
            locations=locations,
            c_rate_max=c_rate_max,
            min_stop_h=min_stop_h,
        )
        infra.validate()
        return infra

    def validate(self) -> None:
        """One power and one price per channel (one pwr_ext_*_max per fleet)."""
        for channel in ("ac", "dc"):
            members = {c: loc for c, loc in self.locations.items() if loc.channel == channel}
            powers = {loc.power_kw for loc in members.values()}
            if len(powers) > 1:
                raise ValueError(
                    f"charging_infrastructure: locations {sorted(members)} share channel '{channel}' "
                    f"but have different powers {sorted(powers)} kW. REVOL-E-TION has one "
                    f"pwr_ext_{channel}_max per fleet, so one channel carries one power."
                )
            prices = {loc.price_eur_per_kwh for loc in members.values()}
            if len(prices) > 1:
                raise ValueError(
                    f"charging_infrastructure: locations {sorted(members)} share channel '{channel}' "
                    f"but have different prices {sorted(map(str, prices))}. REVOL-E-TION has one "
                    f"opex_spec_ext_{channel} per fleet, so one channel carries one price."
                )

    # -- derived views ------------------------------------------------------

    @property
    def depot_power_w(self) -> float:
        """Depot charging power in W."""
        return self.depot_power_kw * 1000.0

    @property
    def external_channels(self) -> List[str]:
        """Sorted public charging channels used by any location."""
        return sorted({loc.channel for loc in self.locations.values() if loc.is_external})

    @property
    def uses_external(self) -> bool:
        """True if any location uses public charging."""
        return bool(self.external_channels)

    def channel_power_w(self, channel: str) -> float:
        """Power of an external channel in W, 0.0 if no location uses it."""
        if channel not in ("ac", "dc"):
            raise ValueError(f"unknown external channel {channel!r}")
        for loc in self.locations.values():
            if loc.channel == channel:
                return float(loc.power_kw) * 1000.0
        return 0.0

    def channel_price(self, channel: str) -> Optional[ParamValue]:
        """Price of an external channel in EUR/kWh, TODO(param), or None if unused."""
        for loc in self.locations.values():
            if loc.channel == channel:
                return loc.price_eur_per_kwh
        return None

    def check_runnable(self) -> None:
        """
        Raise if a run built from this scenario would need an unsourced value.

        Called when a run is built (ScenarioBuilder, build_fleet_state) and by the
        bev_log builder. Depot-only scenarios need none of the parameters below.
        """
        if not self.uses_external:
            return
        missing = []
        for channel in self.external_channels:
            if _is_todo(self.channel_price(channel)):
                missing.append(f"price_eur_per_kwh for channel '{channel}'")
        if self.c_rate_max is None or _is_todo(self.c_rate_max):
            missing.append("c_rate_max")
        if self.min_stop_h is None or _is_todo(self.min_stop_h):
            missing.append("min_stop_h")
        if missing:
            raise ValueError(
                f"charging_infrastructure '{self.name}' uses external charging "
                f"({', '.join(self.external_channels)}) but these are not set: {', '.join(missing)}. "
                f"No value is invented for a {TODO_PARAM}; source it in params/ and "
                "docs/parameters_matrix.csv first."
            )


def interpolate_path(path: Dict[int, float], year: int, what: str) -> float:
    """Value of a {year: value} path in ``year``: the point itself, linear between two
    points, and an error outside the path. No extrapolation, a stage outside the sourced
    path must not silently run on a held or extended value."""
    if year in path:
        return float(path[year])
    years = sorted(path)
    if year < years[0] or year > years[-1]:
        raise ValueError(f"{what}: year {year} is outside the configured path {years[0]}..{years[-1]}")
    lo = max(y for y in years if y < year)
    hi = min(y for y in years if y > year)
    frac = (year - lo) / (hi - lo)
    return float(path[lo]) + frac * (float(path[hi]) - float(path[lo]))


def _parse_year_path(raw: Any, what: str) -> Optional[Dict[int, float]]:
    """{year: value} from YAML, keys as int, values as finite positive floats. None stays None."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{what} must be a non-empty mapping year -> value, got {raw!r}")
    path = {}
    for year, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{what}: value for {year} must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{what}: value for {year} must be positive, got {value}")
        path[int(year)] = value
    return path


@dataclass
class TechCostConfig:
    """Technology cost evolution configuration.

    Two ways to describe the cost over the stages:

    * ``cost_by_year`` (D44 A7 for PV, D46 for the BET battery share 'bev', whose values are
      still TODO(param) in configs/base.yaml): sourced stage values {year: cost}. The path is used
      as a SHAPE anchored on ``base_cost``: get_cost(year) = path[year] x base_cost /
      path[base_year]. With the base config both are equal and the path values come out
      unchanged. A sensitivity or scenario that only sets the base cost (pv_capex_low/high,
      bet_battery_capex_low/high, configs/scenarios/*) therefore scales the whole path by the same ratio and keeps its
      effect. Years between two points are interpolated linearly, years outside raise.
      ``cost_by_year: null`` in a later config of the chain switches the path off again
      (configs/no_tech_learning.yaml does that to keep the frozen reference case frozen).
    * otherwise the exponential fallback base_cost x (1 - annual_decline_rate)^(year -
      base_year), unchanged.
    """

    base_year: int
    base_cost: float  # $/W or $/Wh
    annual_decline_rate: float
    cost_by_year: Optional[Dict[int, float]] = None

    def get_cost(self, year: int) -> float:
        """Cost in ``year`` from the stage path if configured, else exponential decline."""
        years_elapsed = year - self.base_year
        if years_elapsed < 0:
            raise ValueError(f"Year {year} is before base year {self.base_year}")
        if self.cost_by_year:
            anchor = self.cost_by_year.get(self.base_year)
            if anchor is None:
                raise ValueError(f"cost_by_year has no value for the base year {self.base_year}")
            shape = interpolate_path(self.cost_by_year, year, "technology_costs.cost_by_year")
            return shape * self.base_cost / anchor
        return self.base_cost * ((1 - self.annual_decline_rate) ** years_elapsed)


@dataclass
class ChargerCostTrajectory:
    """Cost path of the depot charge point bev,capex_fix_charger (D44 A6, D108 (1)).

    Two forms, the same factor(year) for the caller:
    * ``index_by_year`` (D108 (1), the base case since 2026-11-10): an index on ``base_year``
      ({year: index}, exactly 1 in the base year), here EC SWD(2021) 631 Table 47. Years between
      two points are linear (interpolate_path), years outside the path raise. Only the table
      years are configured, the stages between them are derived by that rule.
    * otherwise the D44 A6 rate form, (1 - annual_decline_rate) ^ (min(year, decline_until_year)
      - base_year), constant after decline_until_year, unchanged bit for bit.

    The factor scales whatever 2025 charge point cost the stage runs with (the template value or
    a charging-level override), see ScenarioBuilder._update_charger_capex. Maintenance
    (bev,mntex_fix_glider) does not follow it, it stays real constant
    (docs/parameters_matrix.csv). ``index_by_year: null`` in a later config switches the
    index off again (configs/no_tech_learning.yaml).
    """

    base_year: int
    annual_decline_rate: float = 0.0
    decline_until_year: Optional[int] = None
    index_by_year: Optional[Dict[int, float]] = None

    def factor(self, year: int) -> float:
        """Charger price index of the given year relative to the base year.

        Interpolates index_by_year when given, else applies the annual decline up to decline_until_year.
        Raises ValueError for a year before the base year.
        """
        if year < self.base_year:
            raise ValueError(f"charger_cost_trajectory: year {year} is before base year {self.base_year}")
        if self.index_by_year:
            return interpolate_path(self.index_by_year, year, "charger_cost_trajectory.index_by_year")
        until = self.base_year if self.decline_until_year is None else self.decline_until_year
        return (1.0 - self.annual_decline_rate) ** (min(year, until) - self.base_year)

    @classmethod
    def from_dict(cls, raw: Any) -> "ChargerCostTrajectory":
        """Build the charger cost trajectory from its config mapping, raise ValueError if invalid."""
        allowed = ("base_year", "annual_decline_rate", "decline_until_year", "index_by_year")
        if not isinstance(raw, dict) or "base_year" not in raw or set(raw) - set(allowed):
            raise ValueError(f"charger_cost_trajectory needs base_year and only the keys {allowed}, got {raw!r}")
        base_year = int(raw["base_year"])
        index = _parse_year_path(raw.get("index_by_year"), "charger_cost_trajectory.index_by_year")
        if index is not None:
            if index.get(base_year) is None or abs(index[base_year] - 1.0) > 1e-12:
                raise ValueError(
                    f"charger_cost_trajectory.index_by_year must be 1 in the base year "
                    f"{base_year}, got {index.get(base_year)!r}"
                )
            rate = float(raw.get("annual_decline_rate") or 0.0)
            until = raw.get("decline_until_year")
            return cls(
                base_year=base_year,
                annual_decline_rate=rate,
                decline_until_year=None if until is None else int(until),
                index_by_year=index,
            )
        missing = [k for k in ("annual_decline_rate", "decline_until_year") if raw.get(k) is None]
        if missing:
            raise ValueError(f"charger_cost_trajectory without index_by_year needs {missing}, got {raw!r}")
        traj = cls(
            base_year=base_year,
            annual_decline_rate=float(raw["annual_decline_rate"]),
            decline_until_year=int(raw["decline_until_year"]),
        )
        if not 0 <= traj.annual_decline_rate < 1:
            raise ValueError(
                f"charger_cost_trajectory.annual_decline_rate must be in [0, 1), got {traj.annual_decline_rate}"
            )
        if traj.decline_until_year < traj.base_year:
            raise ValueError("charger_cost_trajectory.decline_until_year is before base_year")
        return traj


ELECTRICITY_PRICE_ROWS = {
    "energy_eur_per_wh": ("public", "opex_spec_g2s"),
    "peak_eur_per_w_year": ("grid", "opex_spec_peak"),
}
"""D44 A3 (b): key of electricity_price_trajectory -> scenario row it is written to."""

ELECTRICITY_PRICE_ANCHOR = "anchor"
"""D48 (b): key under electricity_price_trajectory that scales a path to another level."""


def _apply_electricity_price_anchor(
    trajectory: Optional[Dict[str, Dict[int, float]]], raw_anchor: Any
) -> Optional[Dict[str, Dict[int, float]]]:
    """D48 (b): scale electricity price paths to the level a sensitivity sets.

    ``electricity_price_trajectory.anchor`` maps a path key (ELECTRICITY_PRICE_ROWS) to the
    value that path takes in its FIRST year. The whole path is used as a shape, the same rule
    as the PV stage path (TechCostConfig.get_cost):

        value(year) = path[year] x anchor / path[first year]

    so a sensitivity changes the level and keeps the form of the path. The sourced low and high
    bounds of configs/sensitivity/grid_tariff_low.yaml and grid_tariff_high.yaml are such
    anchors, the factor follows from them. Paths without an anchor stay as they are. ``anchor:
    null`` or a missing key means no scaling. A path a later config switched off cannot be
    anchored, that raises instead of silently running the template price.
    """
    if raw_anchor is None:
        return trajectory
    what = f"electricity_price_trajectory.{ELECTRICITY_PRICE_ANCHOR}"
    if not isinstance(raw_anchor, dict) or not raw_anchor:
        raise ValueError(
            f"{what} must be a mapping of {sorted(ELECTRICITY_PRICE_ROWS)} to the "
            f"value in the first year of the path, got {raw_anchor!r}"
        )
    unknown = set(raw_anchor) - set(ELECTRICITY_PRICE_ROWS)
    if unknown:
        raise ValueError(f"{what}: unknown keys {sorted(unknown)}, allowed {sorted(ELECTRICITY_PRICE_ROWS)}")
    scaled = dict(trajectory or {})
    for key, value in raw_anchor.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{what}.{key} must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{what}.{key} must be positive, got {value}")
        path = scaled.get(key)
        if not path:
            raise ValueError(f"{what}.{key}: there is no electricity_price_trajectory.{key} path to scale")
        first = min(path)
        factor = value / path[first]
        scaled[key] = {year: v * factor for year, v in path.items()}
    return scaled or None


@dataclass
class BlockConfig:
    """Configuration for a single block (investable or demand)."""

    name: str
    cost_param: Optional[str] = None
    size_param: Optional[str] = None
    consumption_param: Optional[str] = None
    size_preexisting_key: str = "size_preexisting"
    """
    CSV key under which REVOL-E-TION reads this block's preexisting installed size for
    stage-linking. Varies by block/POI type (e.g. 'size_block_preexisting' for
    PVSource/ControllableSource, 'size_storage_preexisting' for StationaryBattery) -
    verified against src/revoletion/blocks/blocks.py and models.py, never guessed.
    """


@dataclass
class IcetCostConfig:
    """Capital cost of a diesel truck (block `icet_costs` of configs/base.yaml, D54).

    Charged per stage for every truck on ICET exactly like REVOL-E-TION charges a BET
    glider (tandem.plan.diesel_opex.icet_capex_for_stage_present_value): the purchase
    price at the start of the stage, the linear residual value over `ls_years` credited
    at its end. Since D108 (2) the price follows ``capex_eur_by_year`` (Hoppe et al. 2026 from 2030,
    ICCT 2023 for 2025, EUR2025, docs/parameters_matrix.csv: capex_for(year) reads the
    path, linear between its points (interpolate_path), and falls back to the flat
    ``capex_eur_per_vehicle`` without a path (every snapshot up to D108, and
    configs/no_tech_learning.yaml, which sets the path to null). ``capex_eur_per_vehicle`` is the
    value of the first path year then. Reported only, never in the REVOL-E-TION objective.
    """

    capex_eur_per_vehicle: float
    ls_years: int
    capex_eur_by_year: Optional[Dict[int, float]] = None

    def capex_for(self, year: int) -> float:
        """Purchase price of a diesel truck bought at the start of the stage ``year``."""
        if self.capex_eur_by_year:
            return interpolate_path(self.capex_eur_by_year, year, "icet_costs.capex_eur_by_year")
        return self.capex_eur_per_vehicle

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["IcetCostConfig"]:
        """None when the block or one of its two keys is absent: then no ICET capital is
        reported at all, and analysis/tco_comparison.py refuses such a run."""
        if not raw:
            return None
        capex = raw.get("capex_eur_per_vehicle")
        ls = raw.get("ls_years")
        if capex is None or ls is None:
            return None
        if float(ls) != int(ls) or int(ls) < 1:
            raise ValueError(f"icet_costs.ls_years must be a whole number of years >= 1, got {ls!r}")
        if float(capex) < 0:
            raise ValueError(f"icet_costs.capex_eur_per_vehicle must not be negative, got {capex!r}")
        path = _parse_year_path(raw.get("capex_eur_by_year"), "icet_costs.capex_eur_by_year")
        if path is not None and abs(path[min(path)] - float(capex)) > 1e-9:
            raise ValueError(
                f"icet_costs.capex_eur_per_vehicle ({capex}) must equal the first value of "
                f"capex_eur_by_year ({min(path)}: {path[min(path)]}), one 2025 price only"
            )
        return cls(capex_eur_per_vehicle=float(capex), ls_years=int(ls), capex_eur_by_year=path)


def parse_scenario_paths(raw: Any) -> Optional[Dict[Tuple[str, str], Dict[int, float]]]:
    """D108 (2) and (5): block `scenario_paths` of the config chain, {"block,key": {year: value}}.

    One stage path per row of the scenario template, written into that row in every stage by
    ScenarioBuilder._apply_scenario_paths (linear between the points, an error outside them). A
    mapping and not a list, so that a later config of the chain replaces or switches off
    (null) one row without dropping the others (config_loader.deep_merge replaces lists).
    None = block absent or every entry null."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"scenario_paths must map 'block,key' to a year path, got {raw!r}")
    out: Dict[Tuple[str, str], Dict[int, float]] = {}
    for row, path in raw.items():
        parts = [p.strip() for p in str(row).split(",")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"scenario_paths: key {row!r} must be 'block,key'")
        parsed = _parse_year_path(path, f"scenario_paths.{row}")
        if parsed is not None:
            out[(parts[0], parts[1])] = parsed
    return out or None


MAINTENANCE_MODES = ("per_km", "lump_sum")
"""vehicle_maintenance.mode (D74). 'per_km' (D74 b): diesel and BET
maintenance both in EUR/km per drivetrain from this block. 'lump_sum': the accounting up to
v2.1, diesel fleet_replacement.diesel_maintenance_eur_per_year per truck and year, BET the
scenario template's bev,opex_spec_dist, both untouched (configs/sensitivity/maintenance_lump_sum.yaml)."""


def _maintenance_rate(value: Any, what: str) -> ParamValue:
    """EUR/km >= 0 or the literal TODO(param), nothing else, never a default number."""
    if _is_todo(value):
        return TODO_PARAM
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"vehicle_maintenance.{what} must be a number in EUR/km or the literal "
            f"'{TODO_PARAM}', got {value!r} (decision D74)"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"vehicle_maintenance.{what} must be finite and >= 0, got {value}")
    return value


@dataclass(frozen=True)
class VehicleMaintenanceConfig:
    """Vehicle maintenance per drivetrain (block `vehicle_maintenance` of configs/base.yaml, D74).

    'per_km' (D74 b): diesel maintenance is annual km x diesel_eur_per_km per truck on ICET,
    reported in the diesel term (tandem.plan.diesel_opex) and discounted like fuel (end of each
    year, OccursAt.END), the timing REVOL-E-TION applies to the BET's per-km cost. BET maintenance
    is bet_eur_per_km, written into bev,opex_spec_dist of every stage scenario
    (ScenarioBuilder._apply_vehicle_maintenance), so both drivetrains read one block. The
    lump sum fleet_replacement.diesel_maintenance_eur_per_year is then not used.

    'lump_sum' (default when the block is absent, every config snapshot up to v2.1): diesel
    fleet_replacement.diesel_maintenance_eur_per_year per truck and year, discounted like
    mntex (begin of each year, D41 b), BET the template's own bev,opex_spec_dist. Bit for bit
    the accounting of v2.1.

    Values are a number or the literal TODO(param) (project rule 3). A TODO(param) loads, so
    that configs/base.yaml stays readable while the source is open, but check_runnable() and
    every accessor that would put it into a number raise. Evidence: docs/parameters_matrix.csv
    section D74.
    """

    mode: str = "lump_sum"
    diesel_eur_per_km: Optional[ParamValue] = None
    bet_eur_per_km: Optional[ParamValue] = None

    @classmethod
    def from_dict(cls, raw: Any) -> "VehicleMaintenanceConfig":
        """Build the maintenance config from its mapping, the default config when raw is None.

        In lump_sum mode the per-km rates are ignored. Raises ValueError for unknown keys, an unknown mode
        or a missing rate.
        """
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("vehicle_maintenance must be a mapping (configs/base.yaml, D74)")
        unknown = set(raw) - {"mode", "diesel_eur_per_km", "bet_eur_per_km"}
        if unknown:
            raise ValueError(f"vehicle_maintenance: unknown keys {sorted(unknown)} (D74)")
        mode = str(raw.get("mode", "")).strip()
        if mode not in MAINTENANCE_MODES:
            raise ValueError(f"vehicle_maintenance.mode must be one of {MAINTENANCE_MODES}, got {mode!r} (D74)")
        if mode == "lump_sum":
            # The per-km values are not read in this mode. A chain that switches a per_km base to
            # the lump sum keeps the base's keys, they are dropped here rather than half used.
            return cls(mode=mode)
        missing = [k for k in ("diesel_eur_per_km", "bet_eur_per_km") if raw.get(k) is None]
        if missing:
            raise ValueError(
                f"vehicle_maintenance.mode 'per_km' needs {missing}, a number or "
                f"'{TODO_PARAM}', never left empty (D74, project rule 3)"
            )
        return cls(
            mode=mode,
            diesel_eur_per_km=_maintenance_rate(raw["diesel_eur_per_km"], "diesel_eur_per_km"),
            bet_eur_per_km=_maintenance_rate(raw["bet_eur_per_km"], "bet_eur_per_km"),
        )

    def todo_keys(self) -> List[str]:
        """Config keys still at TODO(param) that the mode would use."""
        if self.mode != "per_km":
            return []
        return [
            f"vehicle_maintenance.{k}" for k in ("diesel_eur_per_km", "bet_eur_per_km") if _is_todo(getattr(self, k))
        ]

    def check_runnable(self) -> None:
        """Raise ValueError if per_km mode still has a TODO rate."""
        todo = self.todo_keys()
        if todo:
            raise ValueError(
                f"vehicle_maintenance.mode 'per_km' (D74 b) but {todo} are still {TODO_PARAM}. A run "
                "with an unsourced maintenance rate is refused. Enter the sourced values in "
                "configs/base.yaml (docs/parameters_matrix.csv or run the lump sum "
                "sensitivity configs/sensitivity/maintenance_lump_sum.yaml."
            )

    def diesel_eur_per_year(self, fleet_replacement: "FleetReplacementConfig") -> float:
        """Lump sum per ICET and year of this mode: the v2.1 value with 'lump_sum', 0 with 'per_km'."""
        if self.mode == "lump_sum":
            return float(fleet_replacement.diesel_maintenance_eur_per_year)
        return 0.0

    def diesel_rate_eur_per_km(self) -> float:
        """Diesel maintenance EUR/km of this mode, 0 with 'lump_sum'. Raises at TODO(param)."""
        if self.mode == "lump_sum":
            return 0.0
        self.check_runnable()
        return float(self.diesel_eur_per_km)

    def bet_opex_spec_dist(self) -> Optional[float]:
        """Value for bev,opex_spec_dist in EUR/km, None with 'lump_sum' (template value stays).
        Raises at TODO(param)."""
        if self.mode == "lump_sum":
            return None
        self.check_runnable()
        return float(self.bet_eur_per_km)

    def to_manifest(self) -> Dict[str, Any]:
        """Return mode and per-km rates as a mapping for the run manifest."""
        return {"mode": self.mode, "diesel_eur_per_km": self.diesel_eur_per_km, "bet_eur_per_km": self.bet_eur_per_km}


@dataclass(frozen=True)
class DieselTailpipeCo2Config:
    """Tailpipe CO2 of a diesel truck of this depot per km (block `diesel_tailpipe_co2`, D75 a).

    One value per depot, set in configs/depots/<depot>.yaml: the diesel consumption from the
    depot's questionnaire times 2.67 kg CO2e per litre (GLEC v2.0), confirmed on
    2026-10-27 (decision D75 addendum, docs/parameters_matrix.csv). configs/base.yaml
    carries TODO(param), so a depot without a sourced value cannot run. Reported only
    (tandem.plan.co2_accounting), never in the optimisation. Block absent (snapshots up to
    v2.1): no tailpipe term, MultiStageConfig.diesel_tailpipe_co2 is None. The duty-profile
    table of the first v3.0 draft is gone, the depot value replaces it."""

    kg_per_km: ParamValue

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["DieselTailpipeCo2Config"]:
        """Build the tailpipe CO2 config from its mapping, None when raw is None.

        The value is kg CO2 per km or the TODO marker. Raises ValueError for unknown keys, retired keys or an
        invalid value.
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("diesel_tailpipe_co2 must be a mapping (D75)")
        if "duty_profile" in raw or "kg_per_km_by_duty_profile" in raw:
            raise ValueError(
                "diesel_tailpipe_co2: duty profiles were replaced by one value per depot "
                "(kg_per_km in configs/depots/, D75 addendum 2026-10-27)"
            )
        unknown = set(raw) - {"kg_per_km"}
        if unknown:
            raise ValueError(f"diesel_tailpipe_co2: unknown keys {sorted(unknown)} (D75)")
        value = raw.get("kg_per_km")
        if value is None:
            raise ValueError(f"diesel_tailpipe_co2.kg_per_km is missing, a number or '{TODO_PARAM}' (D75)")
        if _is_todo(value):
            return cls(kg_per_km=TODO_PARAM)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"diesel_tailpipe_co2.kg_per_km must be a number >= 0 or '{TODO_PARAM}', got {value!r}")
        return cls(kg_per_km=float(value))

    def todo_keys(self) -> List[str]:
        """Return the keys still marked TODO, empty when the factor is set."""
        return ["diesel_tailpipe_co2.kg_per_km"] if _is_todo(self.kg_per_km) else []

    def check_runnable(self) -> None:
        """Raise ValueError if the tailpipe factor is still TODO."""
        todo = self.todo_keys()
        if todo:
            raise ValueError(
                f"diesel_tailpipe_co2 (D75 a): {todo} still {TODO_PARAM}. A run without a "
                "sourced tailpipe factor would report a CO2 headline without the diesel "
                "trucks, it is refused (docs/parameters_matrix.csv)."
            )

    def kg_per_km_value(self) -> float:
        """Tailpipe CO2 in kg per km, after check_runnable."""
        self.check_runnable()
        return float(self.kg_per_km)


@dataclass(frozen=True)
class VehicleStartAgeConfig:
    """Start age distribution of the existing diesel fleet (block `vehicle_start_age` of
    configs/base.yaml, D25, D44 B6). Read only with fleet_replacement.start_age
    'distribution', see fleet_state.assign_start_ages.

    `stock_by_registration_year` is the stock on 1 January of `stock_reference_year` by
    registration year, so registration year y has the mean age stock_reference_year - y - 0.5
    on the stock date. Years at or above `truncate_at_years` are dropped (an operator who
    replaces at that age has no older truck). `source` names the evidence per depot (D25: the
    depot config sets it, RUN.md reports it). Evidence and values:
    docs/parameters_matrix.csv, master docs/parameters_matrix.csv.
    """

    source: str
    truncate_at_years: float
    assignment: str
    stock_reference_year: int
    stock_by_registration_year: Dict[int, int]

    REQUIRED = ("source", "truncate_at_years", "assignment", "stock_reference_year", "stock_by_registration_year")

    @classmethod
    def from_dict(cls, raw: Any) -> "VehicleStartAgeConfig":
        """Build the start age config from its mapping, raise ValueError for missing keys."""
        if not isinstance(raw, dict):
            raise ValueError("vehicle_start_age must be a mapping (configs/base.yaml, D25)")
        missing = [k for k in cls.REQUIRED if raw.get(k) is None]
        if missing:
            raise ValueError(f"vehicle_start_age misses {missing} (configs/base.yaml, D25, D44 B6)")
        stock = raw["stock_by_registration_year"]
        if not isinstance(stock, dict):
            raise ValueError("vehicle_start_age.stock_by_registration_year must map year -> count")
        return cls(
            source=str(raw["source"]).strip(),
            truncate_at_years=float(raw["truncate_at_years"]),
            assignment=str(raw["assignment"]).strip(),
            stock_reference_year=int(raw["stock_reference_year"]),
            stock_by_registration_year={int(y): int(c) for y, c in stock.items()},
        )


# ---------------------------------------------------------------------------
# D73 (d): feed-in, export cap and roof limit
# ---------------------------------------------------------------------------

GRID_EXPORT_CAPS = ("preexisting",)
"""grid_export.s2g_max (D73 d, part c). 'preexisting': the export power (grid,size_s2g)
is capped at the connection the depot already has in the scenario template, so the
connection is never expanded for export alone. None keeps the upstream coupling
(invest_s2g 'equal', export can drive the expansion), the behaviour up to v2.1."""


def _year_path_or_todo(raw: Any, what: str) -> Union[str, Dict[int, ParamValue]]:
    """{year: number or TODO(param)} or the literal TODO(param) for the whole path."""
    if _is_todo(raw):
        return TODO_PARAM
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{what} must be a mapping year -> value or '{TODO_PARAM}', got {raw!r}")
    path: Dict[int, ParamValue] = {}
    for year, value in raw.items():
        if _is_todo(value):
            path[int(year)] = TODO_PARAM
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{what}: value for {year} must be a number >= 0 or '{TODO_PARAM}', got {value!r}")
        path[int(year)] = float(value)
    return path


@dataclass(frozen=True)
class PvFeedinTariff:
    """D73 (d) part (b): price of exported PV energy per stage, EUR/kWh.

    Written as -price/1000 into pv_feedin,opex_spec_s2g (EUR/Wh, negative = revenue) by
    ScenarioBuilder._update_pv_feedin_tariff. One value per stage for every plant size: the
    annual solar market value (netztransparenz.de, JW Solar 2025, real constant,
    decision D73 addendum and D81), so the size-class structure of the energy branch
    is gone and the LP needs no size-dependent tariff. Every value may be the literal
    TODO(param), MultiStageConfig.check_runnable refuses a run that would read one.
    """

    eur_per_kwh: Union[str, Dict[int, ParamValue]]

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["PvFeedinTariff"]:
        """Build the PV feed-in tariff from its mapping, None when raw is None.

        Raises ValueError for unknown keys and for the removed size classes.
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("pv_feedin_tariff must be a mapping")
        if "class" in raw or "classes" in raw:
            raise ValueError(
                "pv_feedin_tariff: size classes ('class', 'classes') were removed with "
                "D81 (one solar market value for all sizes), use eur_per_kwh: {year: value}"
            )
        unknown = set(raw) - {"eur_per_kwh"}
        if unknown:
            raise ValueError(f"pv_feedin_tariff: unknown key(s) {sorted(unknown)}")
        return cls(eur_per_kwh=_year_path_or_todo(raw.get("eur_per_kwh"), "pv_feedin_tariff.eur_per_kwh"))

    def price_eur_per_kwh(self, year: int) -> ParamValue:
        """Price in `year`, or TODO(param) while unsourced. A stage year missing from a sourced
        path is an error, no interpolation of a tariff."""
        if _is_todo(self.eur_per_kwh):
            return TODO_PARAM
        if year not in self.eur_per_kwh:
            raise ValueError(f"pv_feedin_tariff.eur_per_kwh has no value for {year}")
        return self.eur_per_kwh[year]

    def unsourced(self, years: List[int]) -> List[str]:
        """Return the tariff keys that are TODO or missing for the given years."""
        if _is_todo(self.eur_per_kwh):
            return ["pv_feedin_tariff.eur_per_kwh"]
        out = []
        for year in years:
            if year not in self.eur_per_kwh:
                out.append(f"pv_feedin_tariff.eur_per_kwh.{year} (missing)")
            elif _is_todo(self.eur_per_kwh[year]):
                out.append(f"pv_feedin_tariff.eur_per_kwh.{year}")
        return out


# ---------------------------------------------------------------------------
# D25, D31: German truck toll per truck and drivetrain (reported, and in the D55 order)
# ---------------------------------------------------------------------------

TOLL_SHARE_COLUMNS = ("tolled_share", "p05", "p95")
"""Columns of the per-truck toll share file (scripts/toll_share_from_db.py) a run may read:
the ratio estimate and the bounds of its bootstrap 90 % interval (toll_share_low/_high.yaml)."""

TOLL_MISSING_TRUCK_RULES = ("raise", "depot_mean")
"""What a run does with a model truck that has no row in the share file. 'raise' (default): the
run stops. 'depot_mean': the unweighted mean of the share column over the trucks in the file,
only when set explicitly in a config and reported per truck (tandem.plan.toll)."""


@dataclass(frozen=True)
class TollConfig:
    """Block `toll` (configs/base.yaml rates, configs/depots/<depot>.yaml share source, D25, D26,
    D31, D44 A4). Read by tandem.plan.toll.

    toll per truck and stage = annual km x tolled share of the truck x rate of its drivetrain in
    the stage year, over the stage years, discounted like the diesel fuel (D41 b). Reported as
    separate diesel and BET terms and in npv_discounted_tco, and part of the D55 savings. Never in
    the REVOL-E-TION LP. `enabled` false (configs/sensitivity/toll_off.yaml) = no toll anywhere,
    the accounting of v2.1. Block absent (snapshots up to v2.1) = None, no toll.

    The rates and the share source may carry TODO(param), check_runnable refuses a run with toll
    that would read one (project rule 3). Evidence: docs/parameters_matrix.csv.

    Time-based road user charge (UK HGV Road User Levy, docs/parameters_matrix.csv: an
    amount per truck and year of its drivetrain, `diesel_eur_per_vehicle_year` and
    `bet_eur_per_vehicle_year_trajectory`. It is added to the per-year toll of the truck and from
    there follows exactly the toll accounting (terms, records, D55 order). Absent = 0, the German
    case of every run up to v3.8, bit for bit. A country without a distance toll sets both per-km
    rates to 0 and `forwarder` and `tolled_share_file` to null: no share file is read, every truck
    gets the share 0 (refused while a per-km rate is not 0)."""

    enabled: bool
    diesel_eur_per_km: ParamValue = TODO_PARAM
    bet_eur_per_km_trajectory: Union[str, Dict[int, ParamValue]] = TODO_PARAM
    bet_exempt_until: Optional[str] = None
    forwarder: Optional[ParamValue] = TODO_PARAM
    tolled_share_file: Optional[ParamValue] = TODO_PARAM
    share_column: str = "tolled_share"
    missing_truck: str = "raise"
    diesel_eur_per_vehicle_year: ParamValue = 0.0
    bet_eur_per_vehicle_year_trajectory: Optional[Union[str, Dict[int, ParamValue]]] = None

    KEYS = (
        "enabled",
        "diesel_eur_per_km",
        "bet_eur_per_km_trajectory",
        "bet_exempt_until",
        "forwarder",
        "tolled_share_file",
        "share_column",
        "missing_truck",
        "diesel_eur_per_vehicle_year",
        "bet_eur_per_vehicle_year_trajectory",
    )

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["TollConfig"]:
        """Build the toll config from its mapping, None when raw is None.

        Returns None for a config snapshot with the old tolled_km_share and no enabled key, which carried no
        toll. Raises ValueError for unknown or retired keys and invalid values.
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("toll must be a mapping (configs/base.yaml, D25)")
        if "tolled_km_share" in raw:
            if "enabled" not in raw:
                # Config snapshot up to v2.1: the block was a parameter store read by no code. Such a
                # run had no toll, and reloading its chain (global_optimum, D58 checks) keeps that.
                return None
            raise ValueError(
                "toll.tolled_km_share was replaced by a share per truck: toll.tolled_share_file "
                "and toll.forwarder in configs/depots/<depot>.yaml (D31, docs/parameters_matrix.csv)"
            )
        unknown = set(raw) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"toll: unknown keys {sorted(unknown)}")
        if "enabled" not in raw or not isinstance(raw["enabled"], bool):
            raise ValueError("toll.enabled must be given as true or false, no default (D25)")
        if not raw["enabled"]:
            return cls(enabled=False)
        diesel = raw.get("diesel_eur_per_km", TODO_PARAM)
        if not _is_todo(diesel):
            if (
                isinstance(diesel, bool)
                or not isinstance(diesel, (int, float))
                or not math.isfinite(diesel)
                or diesel < 0
            ):
                raise ValueError(f"toll.diesel_eur_per_km must be a number >= 0 or '{TODO_PARAM}', got {diesel!r}")
            diesel = float(diesel)
        bet = _year_path_or_todo(raw.get("bet_eur_per_km_trajectory", TODO_PARAM), "toll.bet_eur_per_km_trajectory")
        forwarder = raw.get("forwarder", TODO_PARAM)
        share_file = raw.get("tolled_share_file", TODO_PARAM)
        if (forwarder is None) != (share_file is None):
            raise ValueError(
                "toll.forwarder and toll.tolled_share_file are null together (no distance toll) or set together"
            )
        if forwarder is not None:
            forwarder = TODO_PARAM if _is_todo(forwarder) else str(forwarder).strip()
            share_file = TODO_PARAM if _is_todo(share_file) else str(share_file).strip()
            if not forwarder or not share_file:
                raise ValueError(
                    "toll.forwarder and toll.tolled_share_file must not be empty, a value, "
                    f"'{TODO_PARAM}' or null (no distance toll)"
                )
        levy = raw.get("diesel_eur_per_vehicle_year", 0.0)
        if not _is_todo(levy):
            if isinstance(levy, bool) or not isinstance(levy, (int, float)) or not math.isfinite(levy) or levy < 0:
                raise ValueError(
                    f"toll.diesel_eur_per_vehicle_year must be a number >= 0 or '{TODO_PARAM}', got {levy!r}"
                )
            levy = float(levy)
        bet_levy = raw.get("bet_eur_per_vehicle_year_trajectory")
        if bet_levy is not None:
            bet_levy = _year_path_or_todo(bet_levy, "toll.bet_eur_per_vehicle_year_trajectory")
        column = str(raw.get("share_column", "tolled_share"))
        if column not in TOLL_SHARE_COLUMNS:
            raise ValueError(f"toll.share_column must be one of {TOLL_SHARE_COLUMNS}, got {column!r}")
        missing = str(raw.get("missing_truck", "raise"))
        if missing not in TOLL_MISSING_TRUCK_RULES:
            raise ValueError(f"toll.missing_truck must be one of {TOLL_MISSING_TRUCK_RULES}, got {missing!r}")
        exempt = raw.get("bet_exempt_until")
        return cls(
            enabled=True,
            diesel_eur_per_km=diesel,
            bet_eur_per_km_trajectory=bet,
            bet_exempt_until=str(exempt) if exempt is not None else None,
            forwarder=forwarder,
            tolled_share_file=share_file,
            share_column=column,
            missing_truck=missing,
            diesel_eur_per_vehicle_year=levy,
            bet_eur_per_vehicle_year_trajectory=bet_levy,
        )

    @property
    def reads_shares(self) -> bool:
        """False when the config declares no distance toll (forwarder and share file null)."""
        return self.forwarder is not None

    def unsourced(self, years: List[int]) -> List[str]:
        """Keys a run with toll would read and that are still TODO(param), and a missing share
        source while a per-km rate is not 0."""
        if not self.enabled:
            return []
        out = [f"toll.{k}" for k in ("diesel_eur_per_km", "diesel_eur_per_vehicle_year") if _is_todo(getattr(self, k))]
        if self.reads_shares:
            out += [f"toll.{k}" for k in ("forwarder", "tolled_share_file") if _is_todo(getattr(self, k))]
        for name in ("bet_eur_per_km_trajectory", "bet_eur_per_vehicle_year_trajectory"):
            path = getattr(self, name)
            if path is None:
                continue
            if _is_todo(path):
                out.append(f"toll.{name}")
                continue
            for year in years:
                if year not in path:
                    out.append(f"toll.{name}.{year} (missing)")
                elif _is_todo(path[year]):
                    out.append(f"toll.{name}.{year}")
        if not self.reads_shares and not out:
            path = self.bet_eur_per_km_trajectory
            km_rates = [self.diesel_eur_per_km] + list(path.values())
            if any(float(r) != 0.0 for r in km_rates):
                out.append("toll.tolled_share_file (null, but a per-km toll rate is not 0)")
        return out

    def _require(self) -> None:
        if not self.enabled:
            raise ValueError("toll is disabled, no rate is read")
        todo = self.unsourced([])
        if todo:
            raise ValueError(f"toll: {todo} still {TODO_PARAM} (project rule 3)")

    def diesel_rate(self, year: int) -> float:
        """Diesel toll EUR/km in `year`, real constant (docs/parameters_matrix.csv)."""
        self._require()
        return float(self.diesel_eur_per_km)

    def bet_rate(self, year: int) -> float:
        """BET toll EUR/km of the stage `year` (D44 A4 path). A stage year missing from the path is
        an error, no interpolation."""
        self._require()
        path = self.bet_eur_per_km_trajectory
        if year not in path or _is_todo(path[year]):
            raise ValueError(f"toll.bet_eur_per_km_trajectory has no sourced value for {year}")
        return float(path[year])

    def diesel_levy(self, year: int) -> float:
        """Time-based charge EUR per diesel truck and year (UK HGV levy), real constant, 0 if absent."""
        self._require()
        return float(self.diesel_eur_per_vehicle_year)

    def bet_levy(self, year: int) -> float:
        """Time-based charge EUR per BET and year of the stage `year`, 0 if the path is absent. A stage
        year missing from a given path is an error, no interpolation."""
        self._require()
        path = self.bet_eur_per_vehicle_year_trajectory
        if path is None:
            return 0.0
        if year not in path or _is_todo(path[year]):
            raise ValueError(f"toll.bet_eur_per_vehicle_year_trajectory has no sourced value for {year}")
        return float(path[year])

    def to_manifest(self) -> Dict[str, Any]:
        """Return the toll settings as a mapping for the run manifest.

        The per-vehicle-year keys appear only when a time-based charge is set.
        """
        out = {
            "enabled": self.enabled,
            "diesel_eur_per_km": self.diesel_eur_per_km,
            "bet_eur_per_km_trajectory": self.bet_eur_per_km_trajectory,
            "forwarder": self.forwarder,
            "tolled_share_file": self.tolled_share_file,
            "share_column": self.share_column,
            "missing_truck": self.missing_truck,
        }
        # only with a time-based charge, so the manifests of the DE runs keep their keys
        if self.diesel_eur_per_vehicle_year != 0.0 or self.bet_eur_per_vehicle_year_trajectory is not None:
            out["diesel_eur_per_vehicle_year"] = self.diesel_eur_per_vehicle_year
            out["bet_eur_per_vehicle_year_trajectory"] = self.bet_eur_per_vehicle_year_trajectory
        return out


# ---------------------------------------------------------------------------
# D122 (b): German GHG quota revenue per registered BET (reported, and in the D55 order)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GhgQuotaConfig:
    """Block `ghg_quota` (configs/base.yaml, D122 b). Read by tandem.plan.ghg_quota.

    revenue of a stage = BET in the stage x revenue_eur_per_bet_year of the stage year x stage years,
    discounted like the BET toll, added to npv_discounted_tco. A fixed amount per BET and year because
    depot charging counts only through the flat estimate per registered vehicle (38th BImSchV,
    docs/parameters_matrix.csv). Never in the REVOL-E-TION LP.

    `enabled` false (base.yaml) = no revenue anywhere, every run before D122. `country_scope`: ISO 3166
    alpha-2 code of the country whose law grants the quota ('de'), compared with the depot template's
    scenario,country, a depot of another country earns nothing even with the block on. Block absent =
    None, no revenue. The rates may carry TODO(param), a run with the quota on refuses them
    (unsourced, project rule 3)."""

    enabled: bool
    country_scope: str = "de"
    revenue_eur_per_bet_year: Union[str, Dict[int, ParamValue]] = TODO_PARAM

    KEYS = ("enabled", "country_scope", "revenue_eur_per_bet_year")

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["GhgQuotaConfig"]:
        """Build the GHG quota config from its mapping, None when raw is None.

        Raises ValueError for unknown keys, a missing enabled flag or an empty country scope.
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("ghg_quota must be a mapping (configs/base.yaml, D122)")
        unknown = set(raw) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"ghg_quota: unknown keys {sorted(unknown)}")
        if "enabled" not in raw or not isinstance(raw["enabled"], bool):
            raise ValueError("ghg_quota.enabled must be given as true or false, no default (D122)")
        scope = raw.get("country_scope", "de")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError(f"ghg_quota.country_scope must be an ISO 3166 alpha-2 code such as 'de', got {scope!r}")
        rates = _year_path_or_todo(
            raw.get("revenue_eur_per_bet_year", TODO_PARAM), "ghg_quota.revenue_eur_per_bet_year"
        )
        return cls(enabled=raw["enabled"], country_scope=scope.strip().lower(), revenue_eur_per_bet_year=rates)

    def applies_to(self, country: Any) -> bool:
        """True when the quota is on and `country` (the template's scenario,country) is in scope."""
        return bool(self.enabled) and str(country).strip().lower() == self.country_scope

    def unsourced(self, years: List[int]) -> List[str]:
        """Keys a run with the quota on would read and that are still TODO(param) or missing."""
        if not self.enabled:
            return []
        path = self.revenue_eur_per_bet_year
        if _is_todo(path):
            return ["ghg_quota.revenue_eur_per_bet_year"]
        out = []
        for year in years:
            if year not in path:
                out.append(f"ghg_quota.revenue_eur_per_bet_year.{year} (missing)")
            elif _is_todo(path[year]):
                out.append(f"ghg_quota.revenue_eur_per_bet_year.{year}")
        return out

    def rate(self, year: int) -> float:
        """Revenue EUR per BET and year of the stage `year`. No interpolation, no default."""
        if not self.enabled:
            raise ValueError("ghg_quota is disabled, no rate is read")
        path = self.revenue_eur_per_bet_year
        if _is_todo(path) or year not in path or _is_todo(path[year]):
            raise ValueError(
                f"ghg_quota.revenue_eur_per_bet_year has no sourced value for {year} "
                f"(still {TODO_PARAM}, docs/parameters_matrix.csv, project rule 3)"
            )
        return float(path[year])

    def to_manifest(self) -> Dict[str, Any]:
        """Return the GHG quota settings as a mapping for the run manifest."""
        return {
            "enabled": self.enabled,
            "country_scope": self.country_scope,
            "revenue_eur_per_bet_year": self.revenue_eur_per_bet_year,
        }


EMISSIONS_SCOPES = ("depot_grid", "ttw_grid")
"""emissions.scope (D123 b). 'depot_grid': the pathway limit is REVOL-E-TION's co2_max on the depot grid
import, every run before D123. 'ttw_grid': the limit covers Scope 1 plus 2, depot grid plus diesel
tailpipe plus public charging (co2_accounting, the quantity behind co2_ttw_grid_project_t)."""


# ---------------------------------------------------------------------------
# D71 (a): charging point park per stage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChargingParkConfig:
    """D71 (a): the depot charging points of a stage come
    from a preprocessing heuristic (tandem.plan.charging_points), not from one point per BET.

    Point classes and their cost are depot_charging_levels (configs/base.yaml), the penalty for
    energy the park does not serve is the public DC price of the stage scenario
    (bev,opex_spec_ext_dc, D34), never a separate number here.
    """

    enabled: bool
    moves_per_point_per_day: int
    """K, how many charging windows one point may serve per operating day (D71:
    2 as base, 1 and 3 as band)."""
    min_window_h: ParamValue
    """Shorter depot stays are not planned as charging windows (pre-analysis assumption)."""
    operating_day_start_hour: ParamValue
    """Start of the operating day that K counts in (pre-analysis assumption, noon to noon)."""

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["ChargingParkConfig"]:
        """Build the charging park config from its mapping, None when raw is None.

        All keys are required. Raises ValueError for unknown or missing keys and invalid values.
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("charging_park must be a mapping")
        known = {"enabled", "moves_per_point_per_day", "min_window_h", "operating_day_start_hour"}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"charging_park: unknown key(s) {sorted(unknown)}")
        missing = known - set(raw)
        if missing:
            raise ValueError(f"charging_park: missing key(s) {sorted(missing)}")
        k = raw["moves_per_point_per_day"]
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"charging_park.moves_per_point_per_day must be an integer >= 1, got {k!r}")
        min_window = _number_or_todo(raw["min_window_h"], "charging_park.min_window_h", allow_zero=True)
        start = _number_or_todo(
            raw["operating_day_start_hour"], "charging_park.operating_day_start_hour", allow_zero=True
        )
        if not _is_todo(start) and not 0 <= start < 24:
            raise ValueError(f"charging_park.operating_day_start_hour must be in [0, 24), got {start}")
        return cls(
            enabled=bool(raw["enabled"]),
            moves_per_point_per_day=int(k),
            min_window_h=min_window,
            operating_day_start_hour=start,
        )

    def unsourced(self) -> List[str]:
        """Return the keys still marked TODO, empty when the charging park is disabled."""
        if not self.enabled:
            return []
        return [
            f"charging_park.{key}"
            for key in ("min_window_h", "operating_day_start_hour")
            if _is_todo(getattr(self, key))
        ]


def unsourced_parameters(config: "MultiStageConfig") -> List[str]:
    """Module-level alias of MultiStageConfig.unsourced_parameters (D73 d tests and scripts)."""
    return config.unsourced_parameters()


@dataclass
class FleetReplacementConfig:
    """
    Single-vehicle powertrain replacement parameters (since 2026-09-02).

    See the internal decision log C2 for the electrifiability score and docs/parameters_matrix.csv for
    the sourcing status of each threshold below - all four are TODO(param) except
    bet_max_age_years, which reuses the scenario CSV's own bev,ls (already sourced for
    REVOL-E-TION's own capex depreciation).
    """

    pathway_type: str = "forced"
    """
    'forced': 100% of the fleet electrified by the final stage (C3 baseline), linear
    ramp across the intermediate stages. This is the only pathway implemented by this
    interim, rule-based driver. 'economic' and 'policy' are already-decided scenario
    types but need the endogenous
    decision of D8 (economic) or a sourced national mandate timeline (policy) to mean
    anything concrete - selecting them raises NotImplementedError rather than guessing
    a schedule.
    """

    icet_max_age_years: float = 7.7
    """
    Age at which the operator replaces a truck, in years. Sourced: mean age of a truck
    with payload >= 9000 kg at change of keeper, KBA FZ 16 (2021) Tab. 4 p.9. The
    authoritative copy of this value is docs/parameters_matrix.csv, propagated into
    configs/base.yaml by scripts/apply_parameters.py; the default here only matters for
    configs that omit the key and is kept identical so the two cannot diverge.
    Evidence: docs/parameters_matrix.csv, decision D16.
    """

    bet_max_age_years: Optional[float] = None
    """
    If None (default), read from the scenario template's own `bev,ls` value instead of
    duplicating it here - see FleetState construction in sequential_optimizer.py.
    """

    start_age: str = "zero"
    """
    Start age of the diesel fleet in the first stage (D25, D44 B6). 'zero' (default): every
    truck starts with the age counter 0, the behaviour of every run up to v2.1 bit for bit,
    so a config snapshot without the key reproduces its run. With the counter convention of
    FleetState.advance_stage that is the same as every truck in age stage 1 in 2025, all
    reach icet_max_age_years together in 2030 (D16, D25). 'distribution': each truck gets
    an age from the block `vehicle_start_age` (KBA FZ 15 2022 Tab. 13, quantile by vehicle
    id, fleet_state.assign_start_ages), replaced in the first stage where start age plus
    elapsed years reach icet_max_age_years (fleet_state.first_replacement_stages, D80 a).
    configs/base.yaml sets 'distribution'. configs/sensitivity/start_age_zero.yaml restores
    'zero'.
    """

    soc_buffer_frac: float = 0.0
    """
    TODO(param): fraction of nominal battery capacity held back as an SOC window buffer
    when checking range feasibility. 0.0 (no buffer, full nominal capacity usable) is a
    neutral placeholder, not a sourced value. See REQUESTS.md.
    """

    max_infeasible_day_frac: float = 0.05
    """
    TODO(param): share of a vehicle's simulated days that may fail range or charge
    feasibility before the vehicle is hard-excluded from electrification (C2). See
    REQUESTS.md.
    """

    soc_mode: str = "calendar"
    """
    How C2 judges feasibility (the internal decision log C2, D20). 'calendar' (default) is
    today's production criterion, bit-identical: each calendar day on its own, battery
    against the day's energy and same-day chargeable energy against the day's energy,
    failure share over all simulated days. 'continuous' carries the state of charge
    through the whole log, resets it to full after a failed day, and counts the
    failure share over driving days only (the internal archive
    raw_tracks_3.py, c2_soc).
    """

    c2_view: str = "legacy"
    """
    Which physics C2 judges with (decision D35 part 1). 'legacy' (default) is
    the pre-D35 screen bit for bit: the bev_log at its own resolution, no losses, window
    from soc_buffer_frac. 'optimizer' mirrors REVOL-E-TION: the log resampled to the
    scenario timestep exactly as blocks.Fleet.read_logfile does, the charging and
    battery efficiencies, self-discharge and SOC window of the scenario template
    (fleet_state.OptimizerVehiclePhysics). soc_buffer_frac is not read then. Needs
    soc_mode 'continuous'. configs/base.yaml sets 'optimizer'.
    """

    c2_backup: str = "none"
    """
    D35 part 2. 'none' (default): only criterion (i), depot-only failed driving days
    <= max_infeasible_day_frac. 'strict', option (a): additionally no failed day at all
    with the external charging the log flags (public DC per D34) at the template's
    powers. Needs c2_view 'optimizer'. 'priced' is reserved for option (b) and raises
    NotImplementedError. configs/base.yaml sets 'strict'.
    """

    electrification_scope: str = "depot"
    """
    D37 (the internal decision log), which trucks the C3 ramp may electrify. 'depot' (default):
    the C2 mask, today's behaviour. 'public', option (C): electrification classes 1
    (C2 a) and 2 (no failed day with public DC at real stops), class 1 first, class 3
    is never electrified and reported per stage. Needs c2_view 'optimizer' and
    c2_backup 'strict'. 'adaptation' is reserved for option (B) and raises
    NotImplementedError. configs/base.yaml sets 'public'. 'none' (D54): no truck is in
    scope, the fleet stays diesel in every stage and an ICET at its replacement age is
    renewed as ICET, the diesel-only counterfactual (configs/scenarios/diesel_only.yaml).
    """

    priority: str = "c2_margin"
    """
    D55 (the internal decision log), which eligible trucks fill the C3 target of a stage, the count
    is the same under both values. 'c2_margin' (default): the tighter C2 margin first, the
    order of every run before D55 and of v1.0, bit-identical, so a config snapshot without
    the key reproduces its run. 'diesel_savings', D55 (a), set in configs/base.yaml: the
    diesel cost a truck saves in that stage first (fuel plus maintenance as in D41 b, plus
    the ICET capital of icet_costs, D54), ties by C2 margin, then vehicle number. Under both
    the C2 mask and the D37 class rule come first. Read independently of
    diesel_opex_in_objective, the savings come from the same prices (diesel_opex_trajectory,
    diesel_maintenance_eur_per_year, icet_costs). Master: docs/parameters_matrix.csv.
    """

    diesel_opex_in_objective: bool = False
    """
    D10 step 1 (the internal decision log), flag-gated, off by default. When True, a caller
    may cost the remaining ICET vehicles' diesel operating expense per stage via
    tandem.plan.diesel_opex, so that electrifying earlier has something to weigh
    against. False (the default) is today's production behavior: this flag and
    diesel_opex_eur_per_km are read by no production code path yet - see
    diesel_opex.py's module docstring for what is and is not wired up.
    """

    diesel_opex_eur_per_km: float = 0.308
    """
    Diesel FUEL cost per km, without maintenance (D26). Master:
    docs/parameters_matrix.csv, "Diesel-Kraftstoff (opex)", chapter 4 value, mean of
    Moll 2020 and Basma 2021. Until D26 this was 0.49 EUR/km and carried fuel 0.31 plus
    maintenance 0.18 EUR/km (ICCT HDV-TCO). Maintenance now sits in
    diesel_maintenance_eur_per_year and must not be added to this rate again. The
    default only matters for configs that omit the key and is kept identical to the
    master. Only consulted when diesel_opex_in_objective is True.
    """

    diesel_maintenance_eur_per_year: float = 18350.0
    """
    D26: fixed diesel maintenance per ICET vehicle and year, added to the diesel term
    by tandem.plan.diesel_opex. Master: docs/parameters_matrix.csv, "Diesel-Wartung",
    18,350 EUR/a (Syre 2025 via chapter 4), set in configs/base.yaml. The default is
    kept identical to the master like diesel_opex_eur_per_km, so that a config without
    the key cannot silently price diesel as fuel only. Only consulted when
    diesel_opex_in_objective is True.
    """

    diesel_opex_trajectory: Optional[Dict[int, float]] = None
    """
    D10 step 1 + D15 (decision D15): optional per-stage diesel operating
    cost, {stage_year: EUR/km}. The RISING diesel arm D15 requires - the flat
    fuel rate (0.308 EUR/km since D26) escalated by the carbon price (ICET CO2 intensity x ETS2/BEHG price,
    see configs/base.yaml where the six values and their derivation live, and
    configs/trends_2050.yaml icet_co2_intensitaet / ets2_co2_preis). Consulted only
    when a caller passes it AND diesel_opex_in_objective is True; None (default) and
    the flag off keep the flat rate, so base.yaml, the golden baseline and every
    cached evaluation are byte-identical to before this field existed.
    """


@dataclass
class MultiStageConfig:
    """Complete multi-stage optimization configuration."""

    # Stage configuration
    stages: List[int]
    stage_duration_years: int

    # Technology costs
    tech_costs: Dict[str, TechCostConfig]

    # Demand configuration
    demand_base_year: int
    demand_base_num_vehicles: int
    demand_annual_growth_rate: float

    # Emissions configuration
    emissions_pathway_type: str  # 'linear', 'sbti_aca', or 'none'
    emissions_base_year: int
    emissions_base_limit_kg: float
    emissions_final_year: int
    emissions_final_limit_kg: float

    # Economics
    wacc: float

    # Block definitions
    investable_blocks: List[BlockConfig]
    demand_blocks: List[BlockConfig]

    # REVOLETION paths
    revoletion_settings_path: Path
    revoletion_results_base_dir: Path

    # Output paths
    stage_scenarios_dir: Path
    summary_output_dir: Path

    # Fields with defaults must come last
    demand_bev_log_dist_unit: str = "m"  # unit of the bev_log "dist" column, "m" or "km" (diesel_opex)
    # D39: 'flag' charges on whole flagged steps (pre-D39), 'share' on the exact share of each
    # step from the log's share columns, in C2 and REVOL-E-TION alike (fleet_state.AVAILABILITY_MODES)
    demand_bev_log_availability: str = "flag"
    # D37 sensitivity: another log of the same depot, relative to the depot input directory and
    # without .csv, e.g. timeseries/bev_log_365d_dc_motorway. None = the template's vehicles,filename.
    # A dedicated key instead of a scenario_overrides entry, see ScenarioBuilder._apply_bev_log_file.
    demand_bev_log_file: Optional[str] = None
    # D44 B4 (a): there is no investment budget any more. economics.invest_budget_per_kwh
    # and the 15,000 kWh per vehicle behind it were unsourced and are gone together with
    # ScenarioBuilder._update_invest_max. scenario,invest_max of the template is passed
    # through unchanged (empty = no limit in REVOL-E-TION).
    scenario_overrides: Optional[List[Dict[str, Any]]] = None  # Config-based scenario parameter overrides
    emissions_annual_reduction_rate: Optional[float] = None  # LARR for sbti_aca (e.g., 0.042 for 1.5°C)
    # D126 (a): lower bound of the sbti_aca path as a share of the base, E(t) = E(base) x max(floor,
    # 1 - LARR x (t - base_year)). None = no floor, the path max(0, ...) of every run before D126.
    emissions_final_floor_share: Optional[float] = None
    grid_co2_trajectory: Optional[Dict[int, float]] = None  # Year -> kg CO2/kWh (e.g., {2025: 0.35, 2050: 0.029})
    # D44 A3 (b): {key of ELECTRICITY_PRICE_ROWS: {year: value}}, written per stage by
    # ScenarioBuilder._update_electricity_price. None = the template's prices in every stage.
    # A configured anchor (D48 b) is already applied here, the paths are the scaled ones.
    electricity_price_trajectory: Optional[Dict[str, Dict[int, float]]] = None
    # D44 A6: decline of bev,capex_fix_charger. None = template value in every stage.
    charger_cost_trajectory: Optional[ChargerCostTrajectory] = None
    # D108 (2), (5): stage paths of single template rows, {(block, key): {year: value}}, written by
    # ScenarioBuilder._apply_scenario_paths before the overrides. None = template values.
    scenario_paths: Optional[Dict[Tuple[str, str], Dict[int, float]]] = None
    # D23 / D44 A5: the depot charging levels of configs/base.yaml, {kW: {capex_eur, ...,
    # mntex_eur_per_year}}, and the level a run declares (configs/charging_levels/*.yaml).
    # With a declared level the stage gets that level's charge point maintenance, see
    # ScenarioBuilder._apply_charging_level. None = the template's own maintenance.
    depot_charging_levels: Optional[Dict[int, Dict[str, float]]] = None
    depot_charging_level_kw: Optional[int] = None
    emissions_auto_baseline: bool = False  # If True: stage 1 unconstrained, actual CO2 becomes baseline for stages 2+
    # D123 (b): what the pathway limit covers, EMISSIONS_SCOPES. 'depot_grid' = every run before D123.
    emissions_scope: str = "depot_grid"

    # Single-vehicle powertrain replacement (since 2026-09-02). See
    # src/tandem/plan/fleet_state.py and the internal decision log C2. Replaces the removed
    # fleet-growth/bev_log-cloning mechanism (formerly fleet_scaler.py).
    fleet_replacement: "FleetReplacementConfig" = field(default_factory=lambda: FleetReplacementConfig())

    # D54: capital cost of the ICET trucks, reported next to the diesel operating cost.
    # None = no ICET capital reported (block or a key absent).
    icet_costs: Optional[IcetCostConfig] = None

    # D25 / D44 B6: start age distribution of the diesel fleet. Parsed only with
    # fleet_replacement.start_age 'distribution', None otherwise (the block is then not read,
    # as in every run up to v2.1).
    vehicle_start_age: Optional[VehicleStartAgeConfig] = None

    # D74: vehicle maintenance per drivetrain. Default 'lump_sum' = every snapshot up to v2.1.
    vehicle_maintenance: VehicleMaintenanceConfig = field(default_factory=VehicleMaintenanceConfig)

    # D75 (a): diesel tailpipe CO2 per km of the depot's duty profile. None = block absent
    # (snapshots up to v2.1), no tailpipe term is reported then.
    diesel_tailpipe_co2: Optional[DieselTailpipeCo2Config] = None

    # D25, D31: German truck toll per truck and drivetrain, reported and in the D55 order
    # (tandem.plan.toll). None = block absent (snapshots up to v2.1), no toll.
    toll: Optional[TollConfig] = None

    # D122 (b): German GHG quota revenue per BET and year (tandem.plan.ghg_quota). None = block absent,
    # enabled false = off. Both mean no revenue, every run before D122.
    ghg_quota: Optional[GhgQuotaConfig] = None

    # Optional charging infrastructure scenario (decision D21). None keeps
    # the legacy behavior number for number.
    charging_infrastructure: Optional[ChargingInfrastructure] = None

    # D73 (d). grid_export.s2g_max (GRID_EXPORT_CAPS or None = upstream coupling), the feed-in
    # price per stage (solar market value, all sizes), and the roof limit of the depot (kWp, number or
    # TODO(param), None = no limit). See ScenarioBuilder._apply_grid_export_cap,
    # _update_pv_feedin_tariff and _apply_pv_roof_limit.
    grid_export_s2g_max: Optional[str] = None
    pv_feedin_tariff: Optional[PvFeedinTariff] = None
    pv_roof_size_block_max_kwp: Optional[ParamValue] = None
    # D84: PV already on the depot roof in kWp (number or TODO(param), None = no
    # existing plant). Enters stage 1 as pre-existing size without investment cost, chained like
    # every pre-existing size (ScenarioBuilder._apply_pv_preexisting).
    pv_preexisting_size_kwp: Optional[ParamValue] = None

    # D71 (a): charging point park per stage (tandem.plan.charging_points). None or
    # enabled false = one point per BET at bev,pwr_chg_max, the behaviour up to v2.1.
    charging_park: Optional[ChargingParkConfig] = None

    # D71 (7): keep the depot and charging time series of every stage in the run folder
    # (output.save_timeseries, tandem.plan.timeseries_export).
    save_timeseries: bool = False

    # D96 (V7): every stage runs REVOL-E-TION with --debugmode True (revoletion.debugmode), so the
    # solver log and its LP status land in the stage folder and the stage JSON (solver_stats).
    # The LP dump debug mode writes is deleted after the stage unless revoletion.keep_lp_dump.
    revoletion_debugmode: bool = False
    revoletion_keep_lp_dump: bool = False
    # D159: solver of the REVOL-E-TION subprocess (revoletion.solver: gurobi, highs or cbc). None, the
    # default, passes no --solver flag, so REVOL-E-TION keeps its own default (Gurobi) and every run
    # before D159 is unchanged. The synthetic example depot sets highs, which needs no licence.
    revoletion_solver: Optional[str] = None

    @classmethod
    def from_yaml_chain(cls, config_paths: List[str]) -> "MultiStageConfig":
        """
        Load configuration from multiple YAML files, merging in order.

        Parameters
        ----------
        config_paths : List[str]
            Paths to config files. First is base, subsequent override.

        Returns
        -------
        MultiStageConfig
            Merged and validated configuration
        """
        if not config_paths:
            raise ValueError("At least one config file required")

        # Load first config as base
        with open(config_paths[0], "r") as f:
            config_dict = yaml.safe_load(f)

        # Merge subsequent configs
        for path in config_paths[1:]:
            with open(path, "r") as f:
                override = yaml.safe_load(f)
            if override:
                config_dict = deep_merge(config_dict, override)

        return cls._from_dict(config_dict)

    @classmethod
    def from_yaml(
        cls, config_path: Optional[str] = None, default_config_path: Optional[str] = None
    ) -> "MultiStageConfig":
        """
        Load configuration from YAML file(s).

        Parameters
        ----------
        config_path : str, optional
            Path to user configuration file (overrides defaults)
        default_config_path : str, optional
            Path to default configuration file

        Returns
        -------
        MultiStageConfig
            Loaded and validated configuration
        """
        # Load default config
        if default_config_path is None:
            # Try new location first (configs/), then old location (tandem.plan/config/)
            repo_root = Path(__file__).parent.parent
            new_path = repo_root / "configs" / "default.yaml"
            old_path = Path(__file__).parent / "config" / "default.yaml"
            if new_path.exists():
                default_config_path = new_path
            elif old_path.exists():
                default_config_path = old_path
            else:
                raise FileNotFoundError(f"Default config not found at {new_path} or {old_path}")

        with open(default_config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        # Merge with user config if provided
        if config_path is not None:
            with open(config_path, "r") as f:
                user_config = yaml.safe_load(f)
            config_dict = deep_merge(config_dict, user_config)

        # Parse into dataclass
        return cls._from_dict(config_dict)

    @classmethod
    def _from_dict(cls, cfg: Dict[str, Any]) -> "MultiStageConfig":
        """Parse dictionary into MultiStageConfig dataclass."""

        # Determine repo root (relative paths are resolved relative to this).
        # Path.cwd() rather than Path(__file__).parent.parent: __file__ resolves to
        # wherever this module was installed from (e.g. an editable-install build
        # copy), not necessarily the repo tree tandem.plan is actually invoked from.
        repo_root = Path.cwd()

        # Parse technology costs
        tech_costs = {}
        for tech_name, tech_cfg in cfg["technology_costs"].items():
            if tech_name == "pv":
                base_cost = tech_cfg["base_cost_per_w"]
            elif tech_name == "ess":
                base_cost = tech_cfg["base_cost_per_wh"]
            else:
                # Generic fallback so that a new technology (e.g. 'bev', the BET
                # battery share) does not silently parse to a base cost of zero.
                # Order matters only in that exactly one of these keys is expected.
                base_cost = (
                    tech_cfg.get("base_cost_per_wh") or tech_cfg.get("base_cost_per_w") or tech_cfg.get("base_cost", 0)
                )

            tech_costs[tech_name] = TechCostConfig(
                base_year=tech_cfg["base_year"],
                base_cost=base_cost,
                annual_decline_rate=tech_cfg["annual_decline_rate"],
                cost_by_year=_parse_year_path(
                    tech_cfg.get("cost_by_year"), f"technology_costs.{tech_name}.cost_by_year"
                ),
            )

        # Parse investable blocks
        investable_blocks = [BlockConfig(**block_cfg) for block_cfg in cfg["blocks"]["investable"]]

        # Parse demand blocks
        demand_blocks = [BlockConfig(**block_cfg) for block_cfg in cfg["blocks"]["demand"]]

        # Helper to resolve paths (relative paths are resolved relative to repo root)
        def resolve_path(path_str: str) -> Path:
            p = Path(path_str)
            if p.is_absolute():
                return p
            else:
                return (repo_root / p).resolve()

        # economics.invest_budget_per_kwh is no longer read (D44 B4 a). Config snapshots of
        # runs before D44 still carry it, they must keep loading (global_optimum reloads a
        # reference run's chain), so the key is ignored rather than rejected.

        # D44 A3 (b): electricity price path, one {year: value} path per scenario row.
        # D48 (b): an optional 'anchor' scales a path to another level, see
        # _apply_electricity_price_anchor.
        price_raw = cfg.get("electricity_price_trajectory")
        electricity_price_trajectory = None
        if price_raw is not None:
            if not isinstance(price_raw, dict) or not price_raw:
                raise ValueError(
                    f"electricity_price_trajectory must be a mapping of {sorted(ELECTRICITY_PRICE_ROWS)} to year paths"
                )
            unknown = set(price_raw) - set(ELECTRICITY_PRICE_ROWS) - {ELECTRICITY_PRICE_ANCHOR}
            if unknown:
                raise ValueError(
                    f"electricity_price_trajectory: unknown keys {sorted(unknown)}, "
                    f"allowed {sorted(ELECTRICITY_PRICE_ROWS)} and "
                    f"'{ELECTRICITY_PRICE_ANCHOR}'"
                )
            electricity_price_trajectory = {
                key: _parse_year_path(path, f"electricity_price_trajectory.{key}")
                for key, path in price_raw.items()
                if key != ELECTRICITY_PRICE_ANCHOR and path is not None
            } or None
            electricity_price_trajectory = _apply_electricity_price_anchor(
                electricity_price_trajectory, price_raw.get(ELECTRICITY_PRICE_ANCHOR)
            )

        # D44 A6: charge point cost path.
        charger_raw = cfg.get("charger_cost_trajectory")
        charger_cost_trajectory = ChargerCostTrajectory.from_dict(charger_raw) if charger_raw is not None else None

        # D23 / D44 A5: charging levels and the level a run declares.
        levels_raw = cfg.get("depot_charging_levels")
        depot_charging_levels = {int(kw): dict(values) for kw, values in levels_raw.items()} if levels_raw else None
        level_kw = cfg.get("depot_charging_level_kw")
        depot_charging_level_kw = int(level_kw) if level_kw is not None else None

        # Single-vehicle powertrain replacement. Defaults come from
        # FleetReplacementConfig itself, not duplicated here.
        fleet_replacement_cfg = cfg.get("fleet_replacement", {}) or {}
        fleet_replacement = FleetReplacementConfig(**fleet_replacement_cfg)

        # D25 / D44 B6: the start age block is read only when the switch asks for it, so a
        # snapshot up to v2.1 (block present, unwired, no switch) loads and runs as before.
        vehicle_start_age = None
        if fleet_replacement.start_age == "distribution":
            if cfg.get("vehicle_start_age") is None:
                raise ValueError(
                    "fleet_replacement.start_age 'distribution' needs the block "
                    "vehicle_start_age (configs/base.yaml, D25, D44 B6)"
                )
            vehicle_start_age = VehicleStartAgeConfig.from_dict(cfg["vehicle_start_age"])

        # Optional charging infrastructure (D21). Absent or null = legacy behavior.
        infra_cfg = cfg.get("charging_infrastructure")
        charging_infrastructure = ChargingInfrastructure.from_dict(infra_cfg) if infra_cfg is not None else None

        # D73 (d)
        export_raw = cfg.get("grid_export") or {}
        if set(export_raw) - {"s2g_max"}:
            raise ValueError(f"grid_export: unknown key(s) {sorted(set(export_raw) - {'s2g_max'})}")
        grid_export_s2g_max = export_raw.get("s2g_max")
        if grid_export_s2g_max is not None and grid_export_s2g_max not in GRID_EXPORT_CAPS:
            raise ValueError(
                f"grid_export.s2g_max must be one of {GRID_EXPORT_CAPS} or null, got {grid_export_s2g_max!r}"
            )
        roof_raw = cfg.get("pv_roof") or {}
        if set(roof_raw) - {"size_block_max_kwp"}:
            raise ValueError(f"pv_roof: unknown key(s) {sorted(set(roof_raw) - {'size_block_max_kwp'})}")
        roof_kwp = roof_raw.get("size_block_max_kwp")
        if roof_kwp is not None:
            roof_kwp = _number_or_todo(roof_kwp, "pv_roof.size_block_max_kwp", allow_zero=True)
        # D84
        existing_raw = cfg.get("pv_preexisting") or {}
        if set(existing_raw) - {"size_kwp"}:
            raise ValueError(f"pv_preexisting: unknown key(s) {sorted(set(existing_raw) - {'size_kwp'})}")
        existing_kwp = existing_raw.get("size_kwp")
        if existing_kwp is not None:
            existing_kwp = _number_or_todo(existing_kwp, "pv_preexisting.size_kwp", allow_zero=True)

        output_cfg = cfg.get("output") or {}

        # D96 (V7): run switches of the REVOL-E-TION subprocess, real booleans only
        revoletion_cfg = cfg.get("revoletion") or {}
        revoletion_flags = {}
        for key in ("debugmode", "keep_lp_dump"):
            value = revoletion_cfg.get(key, False)
            if not isinstance(value, bool):
                raise ValueError(f"revoletion.{key} must be true or false, got {value!r}")
            revoletion_flags[key] = value
        # D159: opt-in solver choice, see MultiStageConfig.revoletion_solver
        revoletion_solver = revoletion_cfg.get("solver")
        if revoletion_solver is not None and (
            not isinstance(revoletion_solver, str) or revoletion_solver not in REVOLETION_SOLVERS
        ):
            raise ValueError(
                f"revoletion.solver must be one of {list(REVOLETION_SOLVERS)} or absent, got {revoletion_solver!r}"
            )

        # Create config object
        config = cls(
            stages=cfg["stages"]["years"],
            stage_duration_years=cfg["stages"]["duration_years"],
            tech_costs=tech_costs,
            demand_base_year=cfg["demand"]["base_year"],
            demand_base_num_vehicles=cfg["demand"]["base_num_vehicles"],
            demand_annual_growth_rate=cfg["demand"]["annual_growth_rate"],
            demand_bev_log_dist_unit=cfg["demand"].get("bev_log_dist_unit", "m"),
            demand_bev_log_availability=cfg["demand"].get("bev_log_availability", "flag"),
            demand_bev_log_file=cfg["demand"].get("bev_log_file", None),
            fleet_replacement=fleet_replacement,
            emissions_pathway_type=cfg["emissions"]["pathway_type"],
            emissions_base_year=cfg["emissions"].get("base_year", 2025),
            emissions_base_limit_kg=cfg["emissions"].get("base_limit_kg", 999999999),
            emissions_final_year=cfg["emissions"].get("final_year", 2050),
            emissions_final_limit_kg=cfg["emissions"].get("final_limit_kg", 999999999),
            emissions_annual_reduction_rate=cfg["emissions"].get("annual_reduction_rate", None),
            emissions_final_floor_share=cfg["emissions"].get("final_floor_share", None),
            wacc=cfg["economics"]["wacc"],
            investable_blocks=investable_blocks,
            demand_blocks=demand_blocks,
            revoletion_settings_path=resolve_path(cfg["revoletion"]["settings_path"]),
            revoletion_results_base_dir=resolve_path(cfg["revoletion"]["results_base_dir"]),
            stage_scenarios_dir=resolve_path(cfg["output"]["stage_scenarios_dir"]),
            summary_output_dir=resolve_path(cfg["output"]["summary_output_dir"]),
            scenario_overrides=cfg.get("scenario_overrides", None),
            grid_co2_trajectory=cfg.get("grid_co2_trajectory", None),
            electricity_price_trajectory=electricity_price_trajectory,
            charger_cost_trajectory=charger_cost_trajectory,
            scenario_paths=parse_scenario_paths(cfg.get("scenario_paths")),
            depot_charging_levels=depot_charging_levels,
            depot_charging_level_kw=depot_charging_level_kw,
            emissions_auto_baseline=cfg["emissions"].get("auto_baseline", False),
            emissions_scope=cfg["emissions"].get("scope", "depot_grid"),
            charging_infrastructure=charging_infrastructure,
            icet_costs=IcetCostConfig.from_dict(cfg.get("icet_costs")),
            vehicle_start_age=vehicle_start_age,
            vehicle_maintenance=VehicleMaintenanceConfig.from_dict(cfg.get("vehicle_maintenance")),
            diesel_tailpipe_co2=DieselTailpipeCo2Config.from_dict(cfg.get("diesel_tailpipe_co2")),
            toll=TollConfig.from_dict(cfg.get("toll")),
            ghg_quota=GhgQuotaConfig.from_dict(cfg.get("ghg_quota")),
            grid_export_s2g_max=grid_export_s2g_max,
            pv_feedin_tariff=PvFeedinTariff.from_dict(cfg.get("pv_feedin_tariff")),
            pv_roof_size_block_max_kwp=roof_kwp,
            pv_preexisting_size_kwp=existing_kwp,
            charging_park=ChargingParkConfig.from_dict(cfg.get("charging_park")),
            save_timeseries=bool(output_cfg.get("save_timeseries", False)),
            revoletion_debugmode=revoletion_flags["debugmode"],
            revoletion_keep_lp_dump=revoletion_flags["keep_lp_dump"],
            revoletion_solver=revoletion_solver,
        )

        # Validate
        config.validate()

        return config

    def validate(self):
        """Validate configuration consistency."""

        # Check stages are sorted and >= base_year
        if not all(self.stages[i] < self.stages[i + 1] for i in range(len(self.stages) - 1)):
            raise ValueError("Stages must be in ascending order")

        # Check final year >= max(stages) (only for 'linear' pathway)
        if self.emissions_pathway_type == "linear":
            if self.emissions_final_year < max(self.stages):
                raise ValueError(
                    f"Emissions final year ({self.emissions_final_year}) must be >= last stage ({max(self.stages)})"
                )

        # Check annual_reduction_rate is set for sbti_aca
        if self.emissions_pathway_type == "sbti_aca":
            if self.emissions_annual_reduction_rate is None:
                raise ValueError("sbti_aca pathway requires 'annual_reduction_rate' in emissions config")

        # D126 (a): floor of the budget path, a share of the base in [0, 1], only for sbti_aca.
        if self.emissions_final_floor_share is not None:
            if self.emissions_pathway_type != "sbti_aca":
                raise ValueError(
                    "emissions.final_floor_share (D126) is defined for pathway_type 'sbti_aca' only, "
                    f"got {self.emissions_pathway_type!r}"
                )
            floor = self.emissions_final_floor_share
            if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= float(floor) <= 1.0:
                raise ValueError(f"emissions.final_floor_share (D126) must be a number in [0, 1], got {floor!r}")

        # D123 (b): scope of the pathway limit. Scope 1 plus 2 needs the tailpipe factor of the depot.
        if self.emissions_scope not in EMISSIONS_SCOPES:
            raise ValueError(f"emissions.scope must be one of {EMISSIONS_SCOPES}, got {self.emissions_scope!r} (D123)")
        if self.emissions_scope == "ttw_grid" and self.diesel_tailpipe_co2 is None:
            raise ValueError(
                "emissions.scope 'ttw_grid' (D123) needs the block diesel_tailpipe_co2, the "
                "tailpipe of the diesel trucks is part of the limited quantity"
            )

        # Check decline rates in valid range
        for tech_name, tech_config in self.tech_costs.items():
            if not (0 <= tech_config.annual_decline_rate < 1):
                raise ValueError(f"{tech_name} decline rate must be in [0, 1), got {tech_config.annual_decline_rate}")
            if tech_config.cost_by_year and tech_config.base_year not in tech_config.cost_by_year:
                raise ValueError(
                    f"technology_costs.{tech_name}.cost_by_year has no value for the "
                    f"base year {tech_config.base_year}, the path cannot be anchored"
                )

        # D44 A5: a declared charging level must exist and carry its maintenance.
        if self.depot_charging_level_kw is not None:
            levels = self.depot_charging_levels or {}
            level = levels.get(self.depot_charging_level_kw)
            if level is None:
                raise ValueError(
                    f"depot_charging_level_kw {self.depot_charging_level_kw} is not one of "
                    f"depot_charging_levels {sorted(levels)}"
                )
            for key in ("capex_eur", "mntex_eur_per_year"):
                if key not in level:
                    raise ValueError(
                        f"depot_charging_level_kw {self.depot_charging_level_kw}: depot_charging_levels has no {key}"
                    )

        # Check demand growth rate is non-negative
        if self.demand_annual_growth_rate < 0:
            raise ValueError(f"Demand growth rate must be non-negative, got {self.demand_annual_growth_rate}")

        # Check WACC is positive
        if self.wacc <= 0:
            raise ValueError(f"WACC must be positive, got {self.wacc}")

        if self.fleet_replacement.soc_mode not in ("calendar", "continuous"):
            raise ValueError(
                "fleet_replacement.soc_mode must be 'calendar' or 'continuous', "
                f"got {self.fleet_replacement.soc_mode!r}"
            )

        # D35. The value sets live in fleet_state, imported here to keep one source.
        from .fleet_state import (
            AVAILABILITY_MODES,
            C2_BACKUP_RESERVED,
            C2_BACKUPS,
            C2_VIEWS,
            ELECTRIFICATION_SCOPE_RESERVED,
            ELECTRIFICATION_SCOPES,
            PRIORITY_RULES,
            START_AGE_MODES,
        )

        fr = self.fleet_replacement
        if fr.start_age not in START_AGE_MODES:
            raise ValueError(
                f"fleet_replacement.start_age must be one of {START_AGE_MODES}, got "
                f"{fr.start_age!r} (decision D25, D44 B6)"
            )
        if fr.start_age == "distribution" and self.vehicle_start_age is None:
            raise ValueError(
                "fleet_replacement.start_age 'distribution' needs the block vehicle_start_age "
                "(configs/base.yaml, D25, D44 B6)"
            )
        if fr.priority not in PRIORITY_RULES:
            raise ValueError(
                f"fleet_replacement.priority must be one of {PRIORITY_RULES}, got {fr.priority!r} (decision D55)"
            )
        if fr.c2_view not in C2_VIEWS:
            raise ValueError(f"fleet_replacement.c2_view must be one of {C2_VIEWS}, got {fr.c2_view!r}")
        if fr.c2_backup not in C2_BACKUPS + C2_BACKUP_RESERVED:
            raise ValueError(f"fleet_replacement.c2_backup must be one of {C2_BACKUPS}, got {fr.c2_backup!r}")
        if fr.c2_view == "legacy" and fr.c2_backup != "none":
            raise ValueError("fleet_replacement.c2_backup needs c2_view 'optimizer' (decision D35)")
        if fr.c2_view == "optimizer" and fr.soc_mode != "continuous":
            raise ValueError("fleet_replacement.c2_view 'optimizer' needs soc_mode 'continuous'")
        # D39 and D37
        if self.demand_bev_log_availability not in AVAILABILITY_MODES:
            raise ValueError(
                f"demand.bev_log_availability must be one of {AVAILABILITY_MODES}, "
                f"got {self.demand_bev_log_availability!r}"
            )
        if self.demand_bev_log_availability == "share" and fr.c2_view != "optimizer":
            raise ValueError(
                "demand.bev_log_availability 'share' needs fleet_replacement.c2_view 'optimizer', "
                "the legacy C2 screen knows only the booleans (decision D39)"
            )
        if fr.electrification_scope not in ELECTRIFICATION_SCOPES + ELECTRIFICATION_SCOPE_RESERVED:
            raise ValueError(
                f"fleet_replacement.electrification_scope must be one of "
                f"{ELECTRIFICATION_SCOPES}, got {fr.electrification_scope!r}"
            )
        if fr.electrification_scope == "public" and fr.c2_backup != "strict":
            raise ValueError("fleet_replacement.electrification_scope 'public' needs c2_backup 'strict' (decision D37)")

        # D74: with per-km maintenance the BET rate comes from vehicle_maintenance only. A
        # scenario override of the same row would be a second source, which one wins would
        # depend on the order of the builder steps.
        if self.vehicle_maintenance.mode == "per_km":
            for ov in self.scenario_overrides or []:
                if ov.get("block") == "bev" and ov.get("key") == "opex_spec_dist":
                    raise ValueError(
                        "scenario_overrides sets bev,opex_spec_dist while vehicle_maintenance.mode is "
                        "'per_km' (D74 b), the BET maintenance must come from "
                        "vehicle_maintenance.bet_eur_per_km only"
                    )

        # Check block names are unique
        all_block_names = [b.name for b in self.investable_blocks] + [b.name for b in self.demand_blocks]
        if len(all_block_names) != len(set(all_block_names)):
            raise ValueError("Block names must be unique")

    def unsourced_parameters(self) -> List[str]:
        """Every wired key that is still TODO(param) and would be read by a run of this config.

        The one TODO(param) guard of v3.0 (project rule 3): D74 vehicle_maintenance, D75
        diesel_tailpipe_co2, D25 toll, D73 (d) pv_feedin_tariff and pv_roof, D84 pv_preexisting, D71 (a)
        charging_park and D21 charging_infrastructure. Loading a config with placeholders is allowed, so that
        configs/base.yaml stays readable while a source is open, check_runnable() refuses the
        run. ScenarioBuilder leaves the scenario row of such a key untouched (self.unsourced),
        so tests and probes can still build single stages."""
        out: List[str] = list(self.vehicle_maintenance.todo_keys())
        if self.diesel_tailpipe_co2 is not None:
            out += self.diesel_tailpipe_co2.todo_keys()
        if self.toll is not None:
            out += self.toll.unsourced(list(self.stages))
        if self.ghg_quota is not None:
            out += self.ghg_quota.unsourced(list(self.stages))
        if self.pv_feedin_tariff is not None:
            out += self.pv_feedin_tariff.unsourced(list(self.stages))
        if _is_todo(self.pv_roof_size_block_max_kwp):
            out.append("pv_roof.size_block_max_kwp")
        if _is_todo(self.pv_preexisting_size_kwp):
            out.append("pv_preexisting.size_kwp")
        if self.charging_park is not None:
            out += self.charging_park.unsourced()
        if self.charging_infrastructure is not None:
            try:
                self.charging_infrastructure.check_runnable()
            except ValueError as exc:
                out.append(f"charging_infrastructure ({exc})")
        # a scenario override is written into every stage scenario as is
        for item in self.scenario_overrides or []:
            if isinstance(item, dict) and _is_todo(item.get("value")):
                out.append(f"scenario_overrides {item.get('block')},{item.get('key')}")
        return out

    def check_runnable(self) -> None:
        """Refuse a run that would use a TODO(param) value (project rule 3), listing every
        such key at once. Called by tandem.plan.main right after loading a run's chain and by
        SequentialStageOptimizer, the entry of every run (main, order_check, global_optimum),
        before any folder is written."""
        missing = self.unsourced_parameters()
        if missing:
            raise ValueError(
                f"Config chain still has unsourced parameters ({TODO_PARAM}), run refused: "
                + "; ".join(missing)
                + ". Source them in docs/parameters_matrix.csv and the configs (docs/parameters_matrix.csv), "
                "or use a sensitivity config that does not read them."
            )

    def calculate_co2_limit(self, year: int) -> float:
        """
        Calculate CO2 limit for a given year based on pathway.

        Supported pathway types:
        - 'none': No constraint (returns very high value)
        - 'linear': Linear interpolation between base_limit and final_limit
        - 'sbti_aca': SBTi Absolute Contraction Approach using LARR

        Parameters
        ----------
        year : int
            Year to calculate limit for

        Returns
        -------
        float
            CO2 limit in kg
        """
        if self.emissions_pathway_type == "none":
            # No constraint
            return 999999999.0

        # Auto-baseline: first stage (base year) runs unconstrained
        if self.emissions_auto_baseline and year <= self.emissions_base_year:
            return 999999999.0

        elif self.emissions_pathway_type == "linear":
            # Linear interpolation between base and final limits
            if year <= self.emissions_base_year:
                return self.emissions_base_limit_kg
            elif year >= self.emissions_final_year:
                return self.emissions_final_limit_kg
            else:
                fraction = (year - self.emissions_base_year) / (self.emissions_final_year - self.emissions_base_year)
                return self.emissions_base_limit_kg + fraction * (
                    self.emissions_final_limit_kg - self.emissions_base_limit_kg
                )

        elif self.emissions_pathway_type == "sbti_aca":
            # SBTi Absolute Contraction Approach
            # Formula from SBTi Methods Doc (Eq 4.1, p.25):
            #   E(t) = E(base) × [1 - LARR × (t - base_year)]
            # Where LARR = Linear Annual Reduction Rate (e.g., 0.042 for 1.5°C)
            if self.emissions_annual_reduction_rate is None:
                raise ValueError("sbti_aca pathway requires 'annual_reduction_rate' in config")

            if year <= self.emissions_base_year:
                return self.emissions_base_limit_kg

            years_elapsed = year - self.emissions_base_year
            reduction_factor = self.emissions_annual_reduction_rate * years_elapsed

            if self.emissions_final_floor_share is not None:
                # D126 (a): the path stops at floor x base (SBTi Net Zero residual share,
                # docs/parameters_matrix.csv), E(t) = E(base) x max(floor, 1 - LARR x years)
                share = max(float(self.emissions_final_floor_share), 1 - reduction_factor)
                return self.emissions_base_limit_kg * share

            limit = self.emissions_base_limit_kg * (1 - reduction_factor)

            # Ensure non-negative (net-zero floor)
            return max(0.0, limit)

        else:
            raise NotImplementedError(
                f"Pathway type '{self.emissions_pathway_type}' not implemented. Use 'none', 'linear', or 'sbti_aca'."
            )

    def calculate_fleet_size(self, year: int) -> int:
        """
        Fleet size for a given year: fixed at the real depot size for every stage.

        The single-vehicle replacement (2026-09-02) replaced the exponential fleet-growth/cloning model
        of the earlier code (formerly `demand_base_num_vehicles * (1 + demand_annual_growth_rate) **
        years_elapsed`) with a fixed-size fleet: the vehicle count never changes, only
        each real vehicle's own powertrain state (ICET/BET) does - see
        src/tandem/plan/fleet_state.py and the internal decision log C2. `year` is kept as a
        parameter for interface stability (some callers still pass it) and to validate
        it is one of the configured stages.
        """
        if year < self.demand_base_year:
            raise ValueError(f"Year {year} is before base year {self.demand_base_year}")
        return self.demand_base_num_vehicles

    def get_discount_factor(self, year: int) -> float:
        """Calculate NPV discount factor for a given year."""
        return discount_factor(year, min(self.stages), self.wacc)


def deep_merge(base: Dict, override: Dict) -> Dict:
    """
    Deep merge two dictionaries (override values into base).

    Parameters
    ----------
    base : dict
        Base dictionary
    override : dict
        Override dictionary (takes precedence)

    Returns
    -------
    dict
        Merged dictionary
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value

    return result
