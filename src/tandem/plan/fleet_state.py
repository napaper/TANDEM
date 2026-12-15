"""
Track the powertrain state of every truck and replace trucks stage by stage (since 2026-09-02).

Replaces the fleet-growth/bev_log-cloning model of the earlier code (formerly fleet_scaler.py,
config_loader.calculate_fleet_size's exponential growth, and
scenario_builder._scale_bev_log_for_stage): the fleet size is fixed at the real depot
size for every stage. What changes across stages is which of the depot's REAL vehicles
(the actual bev0..bevN-1 columns in the stage-1 bev_log, one per real truck) run as
ICET or BET.

This is an INTERIM, rule-based swap driver (the internal decision log D-T1/C2). The coupled
design of D8 replaces the stage-by-stage target/priority selection below with an endogenous MILP
decision; the electrifiability score and hard exclusion mask (C2) are expected to
survive into that model as a fixed vehicle parameter, not as an optimization variable.

Terminology: "powertrain" is one of "ICET" (internal combustion engine truck) or "BET"
(battery electric truck), matching the dissertation's own vocabulary
(the internal project notes), not REVOL-E-TION's own type_unit values ("icev"/"ev").
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import pandas as pd

try:
    from .utils import infer_freq_str
except ImportError:  # loaded as a standalone file (tests/test_stage1_override.py)
    from tandem.plan.utils import infer_freq_str

if TYPE_CHECKING:
    from .config_loader import ChargingInfrastructure, FleetReplacementConfig, VehicleStartAgeConfig

ICET = "ICET"
BET = "BET"


@dataclass
class VehicleScore:
    """C2 electrifiability score for one real vehicle, computed once from stage-1 data."""

    vehicle_id: str
    range_feasible_day_frac: float
    charge_feasible_day_frac: float
    infeasible_day_frac: float
    excluded: bool
    range_margin: float
    charge_margin: float
    # Optimizer view only (decision D35), None on the legacy path so that the
    # legacy scores stay field for field what they were.
    depot_failed_days: Optional[int] = None
    """Failed driving days with depot charging only, criterion (i)."""
    backup_failed_days: Optional[int] = None
    """Failed days of any kind with the external charging the log flags added, criterion
    (ii). None unless c2_backup is 'strict'."""
    driving_days: Optional[int] = None
    """Days with consumption > 0 in the optimizer view. None on the legacy path."""
    electrification_class: Optional[int] = None
    """D37, None unless c2_backup is 'strict'. 1: C2 (a), depot-chargeable with public DC
    as backup. 2: not class 1, but no failed day with public DC at real stops. 3: the rest,
    needs an adapted tour on some days."""
    adaptation_day_frac: Optional[float] = None
    """D37: failed days with public DC over driving days, the share of driving days that
    would need an adapted tour. 0 for classes 1 and 2. None unless c2_backup is 'strict'."""

    @property
    def priority_margin(self) -> float:
        """Soft-ranking margin: the tighter of the two feasibility margins."""
        return min(self.range_margin, self.charge_margin)


def _infer_timestep_hours(index: pd.DatetimeIndex) -> float:
    freq = infer_freq_str(index)
    if freq is None:
        raise ValueError("Could not infer a regular timestep from the log's timestamps")
    td = pd.Timedelta(freq if freq[0].isdigit() else "1" + freq)
    return td.total_seconds() / 3600


def compute_electrification_scores(
    bev_log_path: Path,
    num_vehicles: int,
    usable_battery_capacity_wh: float,
    depot_charge_power_w: float,
    max_infeasible_day_frac: float,
    *,
    soc_mode: str = "calendar",
    battery_capacity_wh: Optional[float] = None,
    ext_ac_power_w: float = 0.0,
    ext_dc_power_w: float = 0.0,
    c_rate_max: Optional[float] = None,
) -> List[VehicleScore]:
    """
    Compute the C2 electrifiability score for each of the depot's real vehicles.

    Reads the stage-1 (unmodified, unscaled) bev_log so every real truck is scored
    from its own actual duty cycle, not a cloned/synthetic one.

    With every keyword argument at its default this is exactly the production
    criterion as of 2026-10-01, bit for bit (tests/test_charging_infrastructure.py
    compares it against a frozen copy): atac/atdc are not read, only depot charging
    while atbase counts, and each calendar day is judged on its own.

    Parameters
    ----------
    bev_log_path : Path
        Stage-1 bev_log CSV (two-level header: vehicle id, attribute).
    num_vehicles : int
        Expected number of real vehicles (the fixed fleet size).
    usable_battery_capacity_wh : float
        Nominal battery capacity already reduced by the SOC buffer (the internal decision log C2).
    depot_charge_power_w : float
        Nominal depot charging power available while a vehicle is at base.
    max_infeasible_day_frac : float
        Share of days a vehicle may fail before hard exclusion. In 'calendar' mode the
        share is over all simulated days, in 'continuous' mode over driving days.
    soc_mode : {'calendar', 'continuous'}
        'calendar' (default): today's criterion. 'continuous': the state of charge is
        carried step by step through the whole log (charge, then discharge), a day
        fails if the SOC drops below the reserve (nominal minus usable capacity) at
        any step of that day, the SOC is then reset to full. Days are calendar days of
        the log's UTC index, as in 'calendar' mode.
    battery_capacity_wh : float, optional
        Nominal battery capacity. Used as the full SOC in 'continuous' mode and as
        the C-rate reference. None means usable_battery_capacity_wh (no reserve).
    ext_ac_power_w, ext_dc_power_w : float
        External charging power on steps flagged atac / atdc (decision D21).
        0.0 (default) means atac/atdc are ignored, which is the legacy behavior: the
        legacy logs carry atdc = not atbase on every step away from the depot,
        including driving, so they must not be read as charging opportunities.
    c_rate_max : float, optional
        Caps each external channel's power at c_rate_max x battery capacity. Required
        whenever an external power is > 0. The depot power is not capped, so that C2
        sees the same depot power REVOL-E-TION's pwr_chg_max does.

    Returns
    -------
    list of VehicleScore, one per vehicle_id "bev0".."bev{num_vehicles-1}".

    In 'continuous' mode the two margins both carry the mean SOC headroom over the
    non-failed driving days ((daily minimum SOC - reserve) / usable capacity), since
    range and charging are not separable once the SOC is carried over. The two
    *_feasible_day_frac fields stay the calendar-day diagnostics in both modes.
    """
    if soc_mode not in ("calendar", "continuous"):
        raise ValueError(f"soc_mode must be 'calendar' or 'continuous', got {soc_mode!r}")
    if ext_ac_power_w < 0 or ext_dc_power_w < 0:
        raise ValueError("external charging powers must be >= 0")
    use_external = ext_ac_power_w > 0 or ext_dc_power_w > 0
    full_capacity_wh = (
        float(battery_capacity_wh) if battery_capacity_wh is not None else float(usable_battery_capacity_wh)
    )
    if full_capacity_wh < usable_battery_capacity_wh:
        raise ValueError("battery_capacity_wh must be >= usable_battery_capacity_wh")
    if use_external:
        if c_rate_max is None or not (c_rate_max > 0):
            raise ValueError("c_rate_max (> 0) is required when an external charging power is given")
        power_cap_w = float(c_rate_max) * full_capacity_wh  # C-rate x Wh = W
        ext_ac_power_w = min(float(ext_ac_power_w), power_cap_w)
        ext_dc_power_w = min(float(ext_dc_power_w), power_cap_w)

    df = pd.read_csv(bev_log_path, header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    dt_hours = _infer_timestep_hours(df.index)

    available_vehicles = set(df.columns.get_level_values(0))
    scores = []
    for i in range(num_vehicles):
        vehicle_id = f"bev{i}"
        if vehicle_id not in available_vehicles:
            raise ValueError(
                f"Vehicle '{vehicle_id}' not found in {bev_log_path} "
                f"(expected {num_vehicles} vehicles, bev0..bev{num_vehicles - 1})"
            )

        # "consumption" is a power-like rate (W), not energy-per-timestep - see
        # the internal decision log D-T1/C2 for the empirical check against a known daily total.
        consumption_w = df[(vehicle_id, "consumption")].astype(float)
        daily_energy_wh = (consumption_w * dt_hours).resample("1D").sum()

        atbase = df[(vehicle_id, "atbase")].astype(bool)
        if not use_external:
            # Legacy expression, kept verbatim so the default stays bit-identical.
            chargeable_wh_per_step = atbase.astype(float) * depot_charge_power_w * dt_hours
        else:
            # One charger at a time: the step's power is the best available source.
            atac = df[(vehicle_id, "atac")].astype(bool)
            atdc = df[(vehicle_id, "atdc")].astype(bool)
            if ((atac | atdc) & (consumption_w > 0)).any():
                # A log from preprocessing/bev_log_builder.py never flags a driving
                # step. The legacy logs do (atdc = not atbase), and counting those
                # steps as charging would make every vehicle look electrifiable.
                raise ValueError(
                    f"{bev_log_path}: vehicle '{vehicle_id}' has atac/atdc on steps with "
                    "consumption > 0. External charging in C2 needs a log built with the "
                    "same charging infrastructure (preprocessing/bev_log_builder.py), not a "
                    "legacy log."
                )
            step_power_w = pd.concat(
                [
                    atbase.astype(float) * depot_charge_power_w,
                    atac.astype(float) * ext_ac_power_w,
                    atdc.astype(float) * ext_dc_power_w,
                ],
                axis=1,
            ).max(axis=1)
            chargeable_wh_per_step = step_power_w * dt_hours
        daily_chargeable_wh = chargeable_wh_per_step.resample("1D").sum()

        range_feasible = daily_energy_wh <= usable_battery_capacity_wh
        charge_feasible = daily_chargeable_wh >= daily_energy_wh

        if soc_mode == "calendar":
            feasible = range_feasible & charge_feasible

            infeasible_day_frac = float(1.0 - feasible.mean())
            excluded = infeasible_day_frac > max_infeasible_day_frac

            if feasible.any():
                range_margin = float(
                    ((usable_battery_capacity_wh - daily_energy_wh[feasible]) / usable_battery_capacity_wh).mean()
                )
                charge_margin = float(
                    ((daily_chargeable_wh[feasible] - daily_energy_wh[feasible]) / daily_chargeable_wh[feasible]).mean()
                )
            else:
                # No feasible day at all: rank last, unambiguously, without dividing by zero.
                range_margin = float("-inf")
                charge_margin = float("-inf")
        else:
            infeasible_day_frac, headroom = _continuous_soc_check(
                consumption_wh=consumption_w * dt_hours,
                chargeable_wh=chargeable_wh_per_step,
                full_capacity_wh=full_capacity_wh,
                usable_capacity_wh=float(usable_battery_capacity_wh),
            )
            excluded = infeasible_day_frac > max_infeasible_day_frac
            range_margin = headroom
            charge_margin = headroom

        scores.append(
            VehicleScore(
                vehicle_id=vehicle_id,
                range_feasible_day_frac=float(range_feasible.mean()),
                charge_feasible_day_frac=float(charge_feasible.mean()),
                infeasible_day_frac=infeasible_day_frac,
                excluded=excluded,
                range_margin=range_margin,
                charge_margin=charge_margin,
            )
        )

    return scores


def _continuous_soc_check(
    consumption_wh: pd.Series,
    chargeable_wh: pd.Series,
    full_capacity_wh: float,
    usable_capacity_wh: float,
) -> Tuple[float, float]:
    """
    Carried-SOC feasibility, as c2_soc in the internal archive
    raw_tracks_3.py: per step charge first (capped at full), then discharge; a step
    below the reserve fails its calendar day and resets the SOC to full.

    Returns (failed driving days / driving days, mean SOC headroom over non-failed
    driving days). A driving day is a day with consumption > 0. Without driving days
    the share is 0.0 and the headroom 1.0 (the battery is never touched).
    """
    reserve_wh = full_capacity_wh - usable_capacity_wh
    day_codes, day_labels = pd.factorize(consumption_wh.index.floor("1D"), sort=True)
    n_days = len(day_labels)
    cons = consumption_wh.to_numpy(dtype=float)
    chg = chargeable_wh.to_numpy(dtype=float)

    failed = np.zeros(n_days, dtype=bool)
    min_soc = np.full(n_days, full_capacity_wh)
    soc = full_capacity_wh
    for k in range(len(cons)):
        d = day_codes[k]
        soc = min(full_capacity_wh, soc + chg[k])
        soc -= cons[k]
        if soc < reserve_wh:
            failed[d] = True
            soc = full_capacity_wh
        elif soc < min_soc[d]:
            min_soc[d] = soc

    daily_energy = np.bincount(day_codes, weights=cons, minlength=n_days)
    driving = daily_energy > 0
    if not driving.any():
        return 0.0, 1.0
    ok = driving & ~failed
    headroom = float(((min_soc[ok] - reserve_wh) / usable_capacity_wh).mean()) if ok.any() else float("-inf")
    return float(failed[driving].mean()), headroom


# ---------------------------------------------------------------------------
# C2 in the optimizer's view (decision D35)
#
# Everything below restates what the vendored REVOL-E-TION does with a vehicle in a
# 'go' run with mode_scheduling 'oc' and a fleet read from a log. Source lines, as of
# the vendored copy in src/revoletion/:
#
#   R1 log reading: utils.py read_timeseries (index parsed as UTC, then tz_convert to the
#      scenario timezone), blocks.py Fleet.read_logfile (resampling to the scenario
#      timestep when the log's frequency differs: consumption mean, dist sum, every other
#      column resample().ffill(), i.e. the value at the start of each step, then the
#      window df.loc[scenario.times.sim.dti]).
#   R2 simulation window: time.py SimulationTimes.create_from_plain and
#      TimeFrame.create_from_start_timestamp (starttime parsed by parse_datetime_str,
#      localised, floored to the timestep, duration = sim_duration days floored to the
#      timestep, dti = [start, start + duration) at the timestep).
#   R3 timezone: location.py Location.create_from_lat_lon (timezonefinder
#      certain_timezone_at, default Europe/Berlin if none is found).
#   R4 depot charging: oemof constructor _visit_storage_block "inflow" converter,
#      nominal pwr_chg_max on the grid side, maximum = atbase, conversion eff["chg_int"],
#      which is eff_chg_ac or eff_chg_dc by the Fleet's system (blocks.py
#      ElectricFleetUnit.initialize_efficiencies).
#   R5 external charging: oemof constructor visit_electric_fleet_unit, src_ext_ac
#      (nominal pwr_ext_ac_max, maximum = atac, then eff["chg_ac"]) and src_ext_dc
#      (nominal pwr_ext_dc_max, maximum = atdc, conversion factor 1, "billed energy is
#      already dc"). All channels may run in the same step.
#   R6 driving: a Sink on the unit's internal bus, fixed to the log's consumption. It is
#      served from the storage outflow (equal_flows constraint "charging": everything
#      charged goes into the storage), so eff_dis_ac/eff_dis_dc do NOT act on driving,
#      they belong to the V2G outflow converter (pwr_dis_max).
#   R7 cell: GenericStorage with inflow and outflow conversion factor
#      sqrt(eff_storage_roundtrip), loss_rate = loss_rate_per_hour from sdr (blocks.py
#      StorageBlock.__init__ calc_loss_rate_per_period, 30 days per month), applied as
#      (1 - loss_rate) ** timeincrement (oemof GenericInvestmentStorageBlock balance).
#   R8 SOC window: min/max_storage_level = soc_min/soc_max narrowed by capacity fade
#      (blocks.py StorageBlock.update_soc_limits at the evaluation start, SOH =
#      1 - q_loss_cal_init - q_loss_cyc_init). In 'go' there is one horizon, so the
#      window is constant over the run. Bounds hold at every time point, not inside a
#      step, so charging and driving in one step net out.
#   R9 start: initial_storage_level = median(soc_init, soc_min, soc_max). No end
#      condition (storage_balanced False).
#   Not used in 'go': dsoc_buffer (rolling horizon only), soc_target and soc_return
#   (rule-based a priori dispatch only, dispatch.py).
# ---------------------------------------------------------------------------

C2_VIEWS = ("legacy", "optimizer")
"""fleet_replacement.c2_view. 'legacy': the pre-D35 screen, bit for bit. 'optimizer':
REVOL-E-TION's physics on REVOL-E-TION's grid (D35 part 1)."""

C2_BACKUPS = ("none", "strict")
"""fleet_replacement.c2_backup. 'none': criterion (i) only. 'strict': D35 (a), also no
failed day with external charging. D35 (b), priced unmet energy, will be a third value
('priced') that keeps (i) and replaces (ii) by a penalty in the optimizer. It is not
built and raises NotImplementedError."""

C2_BACKUP_RESERVED = ("priced",)

AVAILABILITY_MODES = ("flag", "share")
"""demand.bev_log_availability (D39). 'flag': charging is available on a whole step or not
at all, from the booleans atbase/atac/atdc, the pre-D39 behaviour; stage logs handed to
REVOL-E-TION carry no share columns. 'share': the exact share of each step from the D39
share columns, in C2 and in REVOL-E-TION alike (the log must carry them)."""

SHARE_OF = {"atbase": "atbase_share", "atac": "atac_share", "atdc": "atdc_share"}
"""Boolean flag -> D39 share column. The same names as tandem.prepare.bev_log_builder.SHARE_OF
and revoletion.events.SHARE_COLUMNS (tests/test_availability_shares.py checks all three)."""

ELECTRIFICATION_SCOPES = ("depot", "public", "none")
"""fleet_replacement.electrification_scope (D37). 'depot': the C3 ramp runs over C2 (a),
today's behaviour. 'public', option (C): over classes 1 and 2, class 1 first, class 3 is
never electrified and reported per stage. 'none' (D54): no truck may become a BET, the C3
ramp target is 0 in every stage and every ICET at its replacement age is renewed as an ICET.
The diesel-only counterfactual of a depot (configs/scenarios/diesel_only.yaml)."""

ELECTRIFICATION_SCOPE_RESERVED = ("adaptation",)
"""Option (B) of D37, class 3 included with priced unmet energy (D35 b). Not built, raises."""

PRIORITY_RULES = ("c2_margin", "diesel_savings")
"""fleet_replacement.priority (D55), which eligible trucks fill the C3 target of a stage. The
count is the same under both, only the choice differs. 'c2_margin': the tighter C2 margin
first, the order of every run before D55 and of v1.0, bit-identical. 'diesel_savings', D55 (a):
the diesel cost the truck saves in that stage first (fuel and maintenance discounted as in D41 b,
plus the ICET capital of D54, FleetState.set_diesel_savings), ties by C2 margin, then by vehicle
number. Under both the C2 mask and the D37 class rule (class 1 before class 2) come first."""


def _vehicle_number(vehicle_id: str) -> int:
    """'bev12' -> 12, the last tie-break of the diesel_savings order."""
    try:
        return int(vehicle_id[len("bev") :])
    except ValueError:
        return 10**9


# R3: REVOL-E-TION's fallback when timezonefinder finds no zone (location.py, Location
# field default). Restated here because REVOL-E-TION is run as a subprocess and not
# imported by TANDEM (see revoletion_env.py). Not a model parameter.
_REVOLETION_DEFAULT_TIMEZONE = "Europe/Berlin"


def _template_raw(template: pd.DataFrame, column: str, block: str, key: str):
    mask = (template["block"] == block) & (template["key"] == key)
    if not mask.any():
        raise ValueError(f"Scenario template has no '{block},{key}' row (C2 optimizer view)")
    return template.loc[mask, column].values[0]


def _is_none(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "None"


def _template_float(template: pd.DataFrame, column: str, block: str, key: str) -> float:
    value = _template_raw(template, column, block, key)
    if _is_none(value):
        raise ValueError(f"Scenario template '{block},{key}' is None, the C2 optimizer view needs a number")
    return float(value)


def _timestep_from_str(value: str) -> pd.Timedelta:
    text = str(value).strip()
    return pd.Timedelta(text if text[0].isdigit() else "1" + text)


def _scenario_timezone(latitude: float, longitude: float):
    """R3, as Location.create_from_lat_lon resolves it."""
    import zoneinfo

    import timezonefinder

    name = timezonefinder.TimezoneFinder().certain_timezone_at(lat=latitude, lng=longitude)
    return zoneinfo.ZoneInfo(name if name is not None else _REVOLETION_DEFAULT_TIMEZONE)


def _parse_starttime(value) -> pd.Timestamp:
    """R2, time.py parse_datetime_str: the same four formats, strictly."""
    for fmt in ("%d.%m.%Y %H:%M", "%d.%m.%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return pd.to_datetime(str(value), format=fmt, errors="raise")
        except ValueError:
            continue
    raise ValueError(f"Invalid scenario,starttime {value!r}")


@dataclass(frozen=True)
class OptimizerVehiclePhysics:
    """The vehicle physics REVOL-E-TION's oemof model enforces, read from a scenario template.

    Build it with from_template(); every value comes from the template (pass the
    effective template, so that sensitivity overrides and the charging infrastructure
    block reach C2 exactly as they reach the dispatch). See R1 to R9 above for where
    each rule lives in REVOL-E-TION.
    """

    timestep: pd.Timedelta
    timezone: object
    sim_start: pd.Timestamp
    sim_duration: pd.Timedelta
    capacity_wh: float
    soc_lo: float
    soc_hi: float
    soc_start: float
    depot_power_w: float
    ext_ac_power_w: float
    ext_dc_power_w: float
    depot_to_cell: float
    ext_ac_to_cell: float
    ext_dc_to_cell: float
    cell_per_consumption: float
    loss_rate_per_hour: float

    @property
    def sim_dti(self) -> pd.DatetimeIndex:
        """R2, TimeFrame.dti."""
        return pd.date_range(
            start=self.sim_start,
            end=self.sim_start + self.sim_duration,
            freq=self.timestep,
            inclusive="left",
            name="time",
        )

    @property
    def timestep_hours(self) -> float:
        """Simulation time step in hours."""
        return self.timestep.total_seconds() / 3600

    @classmethod
    def from_template(cls, template: pd.DataFrame, column: str) -> "OptimizerVehiclePhysics":
        """Read the vehicle physics from one column of a REVOL-E-TION scenario template.

        Raises ValueError for settings this view does not mirror, for example a strategy other than 'go' or a
        scheduling mode other than 'oc'.
        """

        def raw(block, key):
            return _template_raw(template, column, block, key)

        def num(block, key):
            return _template_float(template, column, block, key)

        # Refuse what this mirror does not cover, rather than judging with the wrong rules.
        strategy = str(raw("scenario", "strategy")).strip()
        if strategy != "go":
            raise ValueError(
                f"C2 optimizer view mirrors scenario,strategy 'go' only, got {strategy!r}. In 'rh' "
                "REVOL-E-TION adds the dsoc_buffer rule and updates the SOC window per horizon."
            )
        mode = str(raw("bev", "mode_scheduling")).strip()
        if mode != "oc":
            raise ValueError(
                f"C2 optimizer view mirrors bev,mode_scheduling 'oc' only, got {mode!r}. The a priori "
                "modes dispatch by rule (soc_target, soc_return), not by optimization."
            )
        data_source = str(raw("vehicles", "data_source")).strip()
        if data_source not in ("log", "logfile"):
            raise ValueError(f"C2 optimizer view needs vehicles,data_source 'log', got {data_source!r}")
        if not _is_none(raw("vehicles", "pwr_lim_s2f")):
            raise ValueError(
                "vehicles,pwr_lim_s2f is set: a fleet-wide charging limit couples the vehicles, which "
                "a per-vehicle C2 check cannot judge."
            )

        system = str(raw("vehicles", "system")).strip()
        if system not in ("ac", "dc"):
            raise ValueError(f"vehicles,system must be 'ac' or 'dc', got {system!r}")

        timestep = _timestep_from_str(raw("scenario", "timestep"))
        timezone = _scenario_timezone(num("scenario", "latitude"), num("scenario", "longitude"))
        freqstr = pd.tseries.frequencies.to_offset(timestep).freqstr
        start = _parse_starttime(raw("scenario", "starttime"))
        start = (
            start.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
            if start.tz is None
            else start.tz_convert(timezone)
        ).floor(freqstr)
        duration = pd.Timedelta(num("scenario", "sim_duration"), unit="day").floor(freqstr)

        # R8: SOC window, capacity fade applied as update_soc_limits does.
        soc_min = 0.0 if _is_none(raw("bev", "soc_min")) else num("bev", "soc_min")
        soc_max = 1.0 if _is_none(raw("bev", "soc_max")) else num("bev", "soc_max")
        if soc_min >= soc_max:
            raise ValueError(f"bev soc_min ({soc_min}) must be smaller than soc_max ({soc_max})")
        soh = 1.0 - num("bev", "q_loss_cal_init") - num("bev", "q_loss_cyc_init")
        aging_lo = (1.0 - soh) / 2
        lo, hi = max(aging_lo, soc_min), min(1.0 - aging_lo, soc_max)
        if lo >= hi:
            lo, hi = aging_lo, 1.0 - aging_lo  # REVOL-E-TION ignores the user window then
        soc_start = float(np.median([num("bev", "soc_init"), lo, hi]))  # R9

        eta_cell = math.sqrt(num("bev", "eff_storage_roundtrip"))  # R7
        eff_chg_ac = num("bev", "eff_chg_ac")
        eff_depot = eff_chg_ac if system == "ac" else num("bev", "eff_chg_dc")  # R4
        sdr = num("bev", "sdr")
        loss_rate_per_hour = 1 - (1 - sdr) ** (pd.Timedelta(hours=1) / pd.Timedelta("30 days"))

        return cls(
            timestep=timestep,
            timezone=timezone,
            sim_start=start,
            sim_duration=duration,
            capacity_wh=num("bev", "size_storage_preexisting"),
            soc_lo=lo,
            soc_hi=hi,
            soc_start=soc_start,
            depot_power_w=num("bev", "pwr_chg_max"),
            ext_ac_power_w=num("bev", "pwr_ext_ac_max"),
            ext_dc_power_w=num("bev", "pwr_ext_dc_max"),
            depot_to_cell=eff_depot * eta_cell,
            ext_ac_to_cell=eff_chg_ac * eta_cell,  # R5
            ext_dc_to_cell=1.0 * eta_cell,  # R5, conversion factor 1 in REVOL-E-TION
            cell_per_consumption=1.0 / eta_cell,  # R6
            loss_rate_per_hour=loss_rate_per_hour,
        )


def load_log_in_optimizer_view(bev_log_path: Path, physics: OptimizerVehiclePhysics) -> pd.DataFrame:
    """The bev_log as REVOL-E-TION's Fleet sees it (R1, R2): read, timezone converted,
    resampled to the scenario timestep with REVOL-E-TION's rules (D39 share columns
    averaged like consumption), cut to the simulation window.
    tests/test_c2_optimizer_view.py and tests/test_availability_shares.py compare this
    against blocks.Fleet.read_logfile itself."""
    df = pd.read_csv(bev_log_path, header=[0, 1])
    df = df.set_index(pd.to_datetime(df.iloc[:, 0], utc=True)).drop(df.columns[0], axis=1)
    df = df.tz_convert(physics.timezone)
    for unit in df.columns.get_level_values(0).unique():
        _has_shares(df[unit].columns, unit)

    freq_log = infer_freq_str(df.index)
    if freq_log is None:
        raise ValueError(f"Could not infer a regular timestep from {bev_log_path}")
    freq_log = freq_log.lower()
    if pd.Timedelta(freq_log if freq_log[0].isdigit() else "1" + freq_log) != physics.timestep:
        cols = df.columns
        cols_consumption = df.columns[df.columns.get_level_values(1) == "consumption"]
        cols_dist = df.columns[df.columns.get_level_values(1) == "dist"]
        cols_share = df.columns[df.columns.get_level_values(1).isin(list(SHARE_OF.values()))]
        cols_bool = df.columns.difference(cols_consumption).difference(cols_dist).difference(cols_share)
        td = physics.timestep
        df = pd.concat(
            [
                df[cols_consumption].resample(td).mean().ffill().bfill(),
                df[cols_dist].resample(td).sum().ffill().bfill(),
                df[cols_bool].resample(td).ffill().bfill(),
                df[cols_share].resample(td).mean().ffill().bfill(),  # D39, as blocks.py
            ],
            axis=1,
        )[cols]

    dti = physics.sim_dti
    if not dti.isin(df.index).all():
        raise ValueError(f"{bev_log_path} does not cover the simulation window {dti[0]} to {dti[-1]}")
    return df.loc[dti]


def _has_shares(attributes, unit: str = "") -> bool:
    """True if a unit's attributes carry all D39 share columns, False if none, raises on
    a partial set (as revoletion.events.check_share_columns)."""
    present = [c for c in SHARE_OF.values() if c in set(attributes)]
    if present and len(present) != len(SHARE_OF):
        raise ValueError(f"log of {unit!r} carries only some D39 share columns {present}")
    return bool(present)


def _availability(df: pd.DataFrame, vehicle_id: str, flag: str, availability: str) -> np.ndarray:
    """Available fraction of each step for one charging channel (R4, R5 with D39):
    the share column in mode 'share', the boolean as 0/1 in mode 'flag'."""
    if availability == "share":
        if not _has_shares(df[vehicle_id].columns, vehicle_id):
            raise ValueError(
                f"demand.bev_log_availability is 'share' but the log of {vehicle_id!r} has no D39 "
                "share columns. Rebuild the log with src/tandem/prepare/bev_log_builder.py or set "
                "bev_log_availability: flag."
            )
        return df[(vehicle_id, SHARE_OF[flag])].to_numpy(dtype=float)
    return df[(vehicle_id, flag)].to_numpy(dtype=bool).astype(float)


def _greedy_cell_check(
    draw_wh: np.ndarray,
    charge_wh: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    lo_wh: float,
    hi_wh: float,
    start_wh: float,
    decay: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Carried cell content under the oemof balance (R7, R8), charging as much as allowed.

    Charging as early and as much as allowed maximises the content at every later time
    point, so a vehicle is feasible for the optimizer if and only if this greedy path
    never drops below the lower bound. Per step:
        content = min(hi, content * decay + charge - draw)
    and the step fails if content < lo. C2 convention as in _continuous_soc_check: a
    failure marks its day and resets the content to the upper bound.

    Returns (failed per day, minimum content per day).
    """
    failed = np.zeros(n_days, dtype=bool)
    min_content = np.full(n_days, hi_wh)
    content = start_wh
    for k in range(len(draw_wh)):
        d = day_codes[k]
        content = min(hi_wh, content * decay + charge_wh[k] - draw_wh[k])
        if content < lo_wh:
            failed[d] = True
            content = hi_wh
        elif content < min_content[d]:
            min_content[d] = content
    return failed, min_content


def compute_electrification_scores_optimizer_view(
    bev_log_path: Path,
    num_vehicles: int,
    physics: OptimizerVehiclePhysics,
    max_infeasible_day_frac: float,
    *,
    backup: str = "none",
    availability: str = "flag",
) -> List[VehicleScore]:
    """
    C2 in the optimizer's view (decision D35).

    `availability` (D39, demand.bev_log_availability): 'flag' charges on whole steps
    flagged atbase/atac/atdc, 'share' charges the D39 share of each step, exactly what
    REVOL-E-TION's oemof model bounds the flows with (revoletion.events.availability).

    Criterion (i), always: with depot charging only, at most max_infeasible_day_frac of
    the driving days fail. Criterion (ii), backup 'strict' (D35 a): with the external
    charging REVOL-E-TION allows on the log's atac/atdc steps (template powers
    pwr_ext_ac_max / pwr_ext_dc_max, D34 public DC), not a single day fails, so the
    vehicle can never make a stage infeasible on its own.

    Days are calendar days in the scenario timezone (the log builder maps days by local
    time too, src/tandem/prepare/year_profile.py). A driving day has consumption > 0.

    The margins carry the mean cell headroom of criterion (i) over the non-failed
    driving days, (daily minimum content - lower bound) / window, as in 'continuous'
    mode. The *_feasible_day_frac fields are calendar-day diagnostics over all days in
    the optimizer view: range = the day's draw fits the window, charge = the day's depot
    charge reaches the day's draw.
    """
    if backup in C2_BACKUP_RESERVED:
        raise NotImplementedError(
            f"c2_backup {backup!r} is option (b) of decision D35 (priced unmet energy), "
            "decided for later and not built yet."
        )
    if backup not in C2_BACKUPS:
        raise ValueError(f"c2_backup must be one of {C2_BACKUPS}, got {backup!r}")
    if availability not in AVAILABILITY_MODES:
        raise ValueError(f"availability must be one of {AVAILABILITY_MODES}, got {availability!r}")

    df = load_log_in_optimizer_view(bev_log_path, physics)
    dt_h = physics.timestep_hours
    cap = physics.capacity_wh
    lo_wh, hi_wh = physics.soc_lo * cap, physics.soc_hi * cap
    start_wh = physics.soc_start * cap
    window_wh = hi_wh - lo_wh
    decay = (1 - physics.loss_rate_per_hour) ** dt_h
    day_codes, day_labels = pd.factorize(df.index.normalize(), sort=True)
    n_days = len(day_labels)

    available = set(df.columns.get_level_values(0))
    scores = []
    for i in range(num_vehicles):
        vehicle_id = f"bev{i}"
        if vehicle_id not in available:
            raise ValueError(
                f"Vehicle '{vehicle_id}' not found in {bev_log_path} "
                f"(expected {num_vehicles} vehicles, bev0..bev{num_vehicles - 1})"
            )

        consumption_w = df[(vehicle_id, "consumption")].to_numpy(dtype=float)
        draw = consumption_w * dt_h * physics.cell_per_consumption
        depot = _availability(df, vehicle_id, "atbase", availability) * (
            physics.depot_power_w * dt_h * physics.depot_to_cell
        )

        failed, min_content = _greedy_cell_check(draw, depot, day_codes, n_days, lo_wh, hi_wh, start_wh, decay)
        daily_draw = np.bincount(day_codes, weights=draw, minlength=n_days)
        daily_depot = np.bincount(day_codes, weights=depot, minlength=n_days)
        driving = np.bincount(day_codes, weights=consumption_w, minlength=n_days) > 0

        n_driving = int(driving.sum())
        depot_failed_days = int(failed[driving].sum())
        infeasible_day_frac = depot_failed_days / n_driving if n_driving else 0.0
        ok = driving & ~failed
        if not n_driving:
            headroom = 1.0
        elif ok.any():
            headroom = float(((min_content[ok] - lo_wh) / window_wh).mean())
        else:
            headroom = float("-inf")
        excluded = infeasible_day_frac > max_infeasible_day_frac

        backup_failed_days = None
        electrification_class = None
        adaptation_day_frac = None
        if backup == "strict":
            atac = _availability(df, vehicle_id, "atac", availability)
            atdc = _availability(df, vehicle_id, "atdc", availability)
            external = atac * (physics.ext_ac_power_w * dt_h * physics.ext_ac_to_cell) + atdc * (
                physics.ext_dc_power_w * dt_h * physics.ext_dc_to_cell
            )
            failed_ext, _ = _greedy_cell_check(draw, depot + external, day_codes, n_days, lo_wh, hi_wh, start_wh, decay)
            backup_failed_days = int(failed_ext.sum())
            excluded = excluded or backup_failed_days > 0
            # D37 classes, from the same two criteria
            if not excluded:
                electrification_class = 1
            elif backup_failed_days == 0:
                electrification_class = 2
            else:
                electrification_class = 3
            adaptation_day_frac = backup_failed_days / n_driving if n_driving else 0.0

        scores.append(
            VehicleScore(
                vehicle_id=vehicle_id,
                range_feasible_day_frac=float((daily_draw <= window_wh).mean()),
                charge_feasible_day_frac=float((daily_depot >= daily_draw).mean()),
                infeasible_day_frac=float(infeasible_day_frac),
                excluded=bool(excluded),
                range_margin=headroom,
                charge_margin=headroom,
                depot_failed_days=depot_failed_days,
                backup_failed_days=backup_failed_days,
                driving_days=n_driving,
                electrification_class=electrification_class,
                adaptation_day_frac=adaptation_day_frac,
            )
        )
    return scores


def select_and_rename_vehicles(
    base_log_path: Path,
    output_path: Path,
    electrified_vehicle_ids: List[str],
    drop_attributes: Sequence[str] = (),
) -> Path:
    """
    Extract the given real vehicles' own columns from the stage-1 bev_log and rename
    them sequentially bev0..bev{N-1}, in the order given. Attributes in
    `drop_attributes` are left out (D39: the share columns in availability mode 'flag').

    No cloning, no synthetic data: each electrified vehicle keeps its own real duty
    cycle from the base log. Renaming (rather than keeping the original ids) matches
    what REVOL-E-TION's SubFleet expects (unit names derived from the block's own name
    and count), not what the source data happened to call them - see
    ScenarioBuilder._apply_fleet_state().

    Parameters
    ----------
    base_log_path : Path
        Stage-1 (unmodified) bev_log CSV.
    output_path : Path
        Where to write the stage's bev_log CSV.
    electrified_vehicle_ids : list of str
        Real vehicle ids (e.g. "bev5") to include, in the desired output order.

    Returns
    -------
    Path to the written file.
    """
    # Read exactly the way revoletion.utils.read_timeseries() does (no index_col: the
    # first column is a plain ("time", "time") pair, taken positionally, not by name)
    # so the vehicle-selection round trip reproduces the identical file structure.
    df = pd.read_csv(base_log_path, header=[0, 1])
    time_col = df.columns[0]

    available = set(df.columns.get_level_values(0))
    missing = [vid for vid in electrified_vehicle_ids if vid not in available]
    if missing:
        raise ValueError(f"Vehicle id(s) {missing} not found in {base_log_path}")

    selected = pd.DataFrame({time_col: df[time_col]})
    for new_index, source_vehicle in enumerate(electrified_vehicle_ids):
        new_vehicle_id = f"bev{new_index}"
        for attribute in df[source_vehicle].columns:
            if attribute in drop_attributes:
                continue
            selected[(new_vehicle_id, attribute)] = df[(source_vehicle, attribute)].values

    selected.columns = pd.MultiIndex.from_tuples(selected.columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)
    return output_path


def forced_electrification_target(stage_index: int, num_stages: int, reference_size: int) -> int:
    """
    C3 baseline pathway: 100% of the depot-chargeable subset electrified by the final
    stage, linear ramp across the intermediate stages. The only pathway this interim
    driver implements - see FleetReplacementConfig.pathway_type.

    `reference_size` is the number of vehicles in the electrification scope
    (FleetState.electrifiable_count): the C2-feasible vehicles (decision D17,
    option a), or classes 1 and 2 with electrification_scope 'public' (D37, option C). Rounding is half-up, not
    Python's half-to-even: for 9 vehicles over 6 stages this gives [2, 3, 5, 6, 8, 9],
    the ramp stated in D17.

    The start ages (D25, D44 B6) do not enter here: they change when trucks age out in
    FleetState.advance_stage, which may push the fleet above this floor, not the floor itself.
    """
    if num_stages < 1:
        raise ValueError("num_stages must be >= 1")
    return math.floor(reference_size * (stage_index + 1) / num_stages + 0.5)


START_AGE_MODES = ("zero", "distribution")
"""fleet_replacement.start_age (D25, D44 B6). 'zero': every truck starts with the age counter 0,
every run up to v2.1 bit for bit. 'distribution': start ages from the block vehicle_start_age
(assign_start_ages)."""

START_AGE_ASSIGNMENTS = ("quantile_by_vehicle_id",)
"""vehicle_start_age.assignment. 'quantile_by_vehicle_id' (D44 B6): trucks sorted by vehicle
number, truck i of n gets the age at the quantile (i - 0.5) / n. The fixed permutations and the
uniform distribution of NOTES section 4 are sensitivities and not built."""


def assign_start_ages(vehicle_ids: Sequence[str], cfg) -> Dict[str, float]:
    """Start age in years of every truck in `vehicle_ids` (D25, D44 B6).

    `cfg` is a config_loader.VehicleStartAgeConfig. The distribution is the stock by
    registration year, each year at its mean age on the stock date (stock on 1 January of
    stock_reference_year: registration year y is stock_reference_year - y - 0.5 years old),
    truncated at truncate_at_years and renormalised. Assignment 'quantile_by_vehicle_id':
    the trucks sorted by vehicle number (bev2 before bev10), truck i of n (1-based) gets the
    youngest age whose cumulative share reaches (i - 0.5) / n. The comparison is done in
    integers, so a quantile that falls exactly on a class boundary is not subject to
    rounding. The stock is a stationary age profile, it is not aged from the stock date to
    the first stage (NOTES section 6).
    """
    if cfg.assignment not in START_AGE_ASSIGNMENTS:
        raise NotImplementedError(
            f"vehicle_start_age.assignment {cfg.assignment!r} is not built, only {START_AGE_ASSIGNMENTS} "
            "(docs/parameters_matrix.csv"
        )
    if not cfg.source:
        raise ValueError("vehicle_start_age.source is empty, D25 requires the source per depot")
    bins = []
    for year, count in cfg.stock_by_registration_year.items():
        if count < 0:
            raise ValueError(f"vehicle_start_age.stock_by_registration_year.{year} is negative")
        age = cfg.stock_reference_year - int(year) - 0.5
        if age < 0:
            raise ValueError(
                f"vehicle_start_age: registration year {year} is not before the stock "
                f"date 1 January {cfg.stock_reference_year}"
            )
        if age < cfg.truncate_at_years and count > 0:
            bins.append((age, int(count)))
    if not bins:
        raise ValueError("vehicle_start_age: no stock below truncate_at_years, no start age can be assigned")
    bins.sort()
    total = sum(c for _, c in bins)
    ids = sorted(vehicle_ids, key=_vehicle_number)
    n = len(ids)
    ages: Dict[str, float] = {}
    for i, vid in enumerate(ids, start=1):
        # (i - 0.5) / n <= cum / total  <=>  (2i - 1) * total <= 2n * cum
        cum = 0
        for age, count in bins:
            cum += count
            if (2 * i - 1) * total <= 2 * n * cum:
                ages[vid] = age
                break
    return ages


def first_replacement_stages(
    ages_years: Dict[str, float], max_age_years: float, stage_duration_years: float
) -> Dict[str, int]:
    """Stage index in which each truck of the existing diesel fleet reaches its maximum age
    (D80 a): the first stage k >= 0 with start_age + k * stage_duration_years
    >= max_age_years. Continuous in the start age, no rounding of the age to the stage grid.

    This replaces the floor(age / stage_duration_years) start age stage of the branch
    model/kba-start-ages, which with ceil(7.7 / 5) = 2 age stages replaced a truck with 0.5 to
    4.5 years in 2025 only in 2035, at 10.5 to 14.5 years (decisions D80). The comparison is
    done exactly as written, a truck exactly at max_age_years is due in that stage."""
    if not stage_duration_years > 0:
        raise ValueError("stage_duration_years must be > 0")
    if not max_age_years > 0:
        raise ValueError("max_age_years must be > 0")
    out: Dict[str, int] = {}
    for vid, age in ages_years.items():
        if not (math.isfinite(age) and age >= 0):
            raise ValueError(f"start age of {vid} must be finite and >= 0, got {age!r}")
        k = 0
        while age + k * stage_duration_years < max_age_years:
            k += 1
        out[vid] = k
    return out


@dataclass
class VehicleState:
    """State of one truck in the fleet: ID, powertrain and age in stages."""

    vehicle_id: str
    powertrain: str = ICET
    age_stages: int = 0
    """Age in whole stages at the stage last advanced: 0 for a truck new in that stage. Before
    the first advance_stage it is 0, advance_stage ages first, so every truck of the v2.1 fleet
    is in age stage 1 in 2025. With start ages (D80 a) the counter of a truck still on its
    original diesel is not used, FleetState.first_replacement_stage decides instead."""


class FleetState:
    """
    Tracks each real vehicle's powertrain state across stages.

    Monotonic per vehicle (ICET -> BET only), with age-triggered replacement at end of
    life: a BET vehicle at max age is renewed (stays BET, age resets). An ICET vehicle
    at max age is replaced by a new ICET (age resets, powertrain unchanged) if it is
    C2 hard-excluded, since that mask means "never BET" for every stage, including an
    age-triggered one; otherwise it is replaced by a BET (the internal decision log C2).
    """

    def __init__(
        self,
        scores: List[VehicleScore],
        icet_max_age_stages: int,
        bet_max_age_stages: int,
        scope: str = "depot",
        priority: str = "c2_margin",
        first_replacement_stage: Optional[Dict[str, int]] = None,
    ):
        """`first_replacement_stage` (D25, D44 B6, D80 a): {vehicle_id: stage index in which
        the truck's original diesel reaches icet_max_age_years}, from assign_start_ages and
        first_replacement_stages. Until that replacement the stage counter of the truck is not
        used. The replacement itself (BET if in scope, renewed ICET otherwise) resets the
        counter to 0 and from then on the stage counters apply as before. None (default) is
        fleet_replacement.start_age 'zero', the v2.1 behaviour bit for bit: every counter
        starts at 0, which is age stage 1 for every truck in 2025."""
        if icet_max_age_stages < 1 or bet_max_age_stages < 1:
            raise ValueError("Max age must be at least one stage")
        if priority not in PRIORITY_RULES:
            raise ValueError(f"fleet_replacement.priority must be one of {PRIORITY_RULES}, got {priority!r}")
        if scope in ELECTRIFICATION_SCOPE_RESERVED:
            raise NotImplementedError(
                f"electrification_scope {scope!r} is option (B) of decision D37 (class 3 "
                "with priced unmet energy, together with D35 b), not built yet."
            )
        if scope not in ELECTRIFICATION_SCOPES:
            raise ValueError(f"electrification_scope must be one of {ELECTRIFICATION_SCOPES}, got {scope!r}")
        if scope == "public" and any(s.electrification_class is None for s in scores):
            raise ValueError(
                "electrification_scope 'public' needs the D37 classes, i.e. c2_view 'optimizer' with c2_backup 'strict'"
            )

        self.scores: Dict[str, VehicleScore] = {s.vehicle_id: s for s in scores}
        self.icet_max_age_stages = icet_max_age_stages
        self.bet_max_age_stages = bet_max_age_stages
        self.scope = scope
        self.priority = priority
        # D55: {stage_index: {vehicle_id: EUR}} for priority 'diesel_savings', set by the caller
        # that knows km, prices and the WACC (SequentialStageOptimizer). None until then.
        self._diesel_savings: Optional[Dict[int, Dict[str, float]]] = None

        # The scope in C2-margin order: vehicles in scope only, most feasibility headroom
        # first (the internal decision log C2). With scope 'public' (D37 C) class 1 comes before
        # class 2, each class in margin order (stable sort). This is the order of the rule
        # 'c2_margin', and the set the rule 'diesel_savings' reorders (stage_order, D55).
        self._priority_order = sorted(
            (s.vehicle_id for s in scores if self.in_scope(s.vehicle_id)),
            key=lambda vid: self.scores[vid].priority_margin,
            reverse=True,
        )
        if scope == "public":
            self._priority_order = sorted(self._priority_order, key=lambda vid: self.scores[vid].electrification_class)

        self.states: Dict[str, VehicleState] = {s.vehicle_id: VehicleState(s.vehicle_id) for s in scores}
        # D25 / D44 B6 / D80 a. None keeps the v2.1 counters (all 0) untouched.
        self.first_replacement_stage: Optional[Dict[str, int]] = None
        # Trucks still on their original diesel while first_replacement_stage is set.
        self._original_icet: set = set()
        if first_replacement_stage is not None:
            if set(first_replacement_stage) != set(self.states):
                raise ValueError(
                    "first_replacement_stage must name exactly the trucks of the fleet, "
                    f"missing {sorted(set(self.states) - set(first_replacement_stage))}, "
                    f"unknown {sorted(set(first_replacement_stage) - set(self.states))}"
                )
            bad = {vid: s for vid, s in first_replacement_stage.items() if int(s) != s or s < 0}
            if bad:
                raise ValueError(f"first replacement stages must be whole numbers >= 0, got {bad}")
            self.first_replacement_stage = {vid: int(s) for vid, s in first_replacement_stage.items()}
            self._original_icet = set(self.states)
        self.history: Dict[int, Dict[str, str]] = {}
        # D76 (a): per stage index the trucks for which a BET is bought in that stage, newly
        # electrified or renewed at bet_max_age. Read by the vintage correction, decides nothing.
        self.bet_purchases: Dict[int, List[str]] = {}
        # Highest pathway target seen so far, for the monotonic-target check in
        # advance_stage. Not the achieved count - see that method's docstring.
        self._previous_target: int = 0
        # Exact stage-1 electrification set (building block A, docs decisions D8 exact);
        # None keeps the greedy priority-margin production behavior.
        self._stage1_override: Optional[List[str]] = None

    def set_diesel_savings(self, savings_by_stage: Dict[int, Dict[str, float]]) -> None:
        """D55: per stage index, the diesel cost each truck saves in that stage if it runs as a
        BET instead of an ICET (tandem.plan.diesel_opex.diesel_savings_by_vehicle). Read only by
        the rule 'diesel_savings'. Every truck in scope needs a finite value in every stage given."""
        checked: Dict[int, Dict[str, float]] = {}
        for stage_index, savings in savings_by_stage.items():
            missing = [vid for vid in self._priority_order if vid not in savings]
            if missing:
                raise ValueError(f"D55 diesel savings of stage {stage_index} miss trucks in scope: {missing}")
            bad = [vid for vid in self._priority_order if not math.isfinite(float(savings[vid]))]
            if bad:
                raise ValueError(f"D55 diesel savings of stage {stage_index} must be finite, not for {bad}")
            checked[int(stage_index)] = {vid: float(v) for vid, v in savings.items()}
        self._diesel_savings = checked

    def stage_order(self, stage_index: int) -> List[str]:
        """The trucks in scope in the order the configured rule fills the C3 target of this
        stage (D55). 'c2_margin' is _priority_order itself. 'diesel_savings' keeps the class
        rule (scope 'public': class 1 before class 2), then the highest saving of this stage,
        then the larger C2 margin (NaN last), then the vehicle number."""
        if self.priority == "c2_margin":
            return list(self._priority_order)
        if self._diesel_savings is None or stage_index not in self._diesel_savings:
            raise ValueError(
                f"Stage {stage_index}: fleet_replacement.priority 'diesel_savings' (D55) needs the diesel "
                "savings per truck of this stage (FleetState.set_diesel_savings), none were set. "
                "No silent fall-back to the C2 margin."
            )
        savings = self._diesel_savings[stage_index]

        def key(vid: str):
            score = self.scores[vid]
            cls = score.electrification_class if self.scope == "public" else 0
            margin = score.priority_margin
            margin = -math.inf if margin is None or math.isnan(margin) else margin
            return (cls, -savings[vid], -margin, _vehicle_number(vid))

        return sorted(self._priority_order, key=key)

    def in_scope(self, vehicle_id: str) -> bool:
        """May this vehicle ever become a BET (C2 mask, widened to classes 1 and 2 by D37 C,
        nobody with scope 'none', D54)."""
        score = self.scores[vehicle_id]
        if self.scope == "none":
            return False
        if self.scope == "public":
            return score.electrification_class in (1, 2)
        return not score.excluded

    def class_report(self, stage_index: int) -> Optional[Dict[str, Dict]]:
        """D37 per stage: per class the trucks in the fleet ('available') and those running
        as BET ('electrified'), for class 3 also the median and maximum share of driving
        days that would need an adapted tour. None when the classes are not known
        (c2_backup other than 'strict'). Counts and shares only, no vehicle ids."""
        if any(s.electrification_class is None for s in self.scores.values()):
            return None
        snapshot = self.history.get(stage_index)
        if snapshot is None:
            raise KeyError(f"Stage {stage_index} has not been advanced yet")
        report: Dict[str, Dict] = {}
        for cls in (1, 2, 3):
            ids = [vid for vid, s in self.scores.items() if s.electrification_class == cls]
            entry = {
                "available": len(ids),
                "electrified": sum(1 for vid in ids if snapshot[vid] == BET),
            }
            if cls == 3:
                fracs = np.array([self.scores[vid].adaptation_day_frac for vid in ids], dtype=float)
                entry["adaptation_day_frac_median"] = float(np.median(fracs)) if len(fracs) else None
                entry["adaptation_day_frac_max"] = float(fracs.max()) if len(fracs) else None
            report[f"class_{cls}"] = entry
        report["scope"] = self.scope
        return report

    def start_age_report(self) -> Optional[Dict[str, int]]:
        """D25, D80 a: number of trucks per stage index of the first diesel replacement
        ({'1': 10, '2': 8}), aggregates only. None with fleet_replacement.start_age 'zero'."""
        if self.first_replacement_stage is None:
            return None
        out: Dict[str, int] = {}
        for s in sorted(set(self.first_replacement_stage.values())):
            out[str(s)] = sum(1 for v in self.first_replacement_stage.values() if v == s)
        return out

    def icet_ages_out(self, vehicle_id: str, stage_index: int) -> bool:
        """Does the ICET `vehicle_id` reach its maximum age in `stage_index`, judged before
        advance_stage of that stage (the rule advance_stage applies). A truck still on its
        original diesel with start ages (D80 a) is due from its first_replacement_stage on,
        every other ICET when its counter reaches icet_max_age_stages after ageing."""
        if vehicle_id in self._original_icet:
            return stage_index >= self.first_replacement_stage[vehicle_id]
        return self.states[vehicle_id].age_stages + 1 >= self.icet_max_age_stages

    @property
    def fleet_size(self) -> int:
        """Number of trucks in the fleet."""
        return len(self.states)

    @property
    def electrifiable_count(self) -> int:
        """Vehicles in the electrification scope, the reference set of the C3 ramp
        (decision D17, D37)."""
        return len(self._priority_order)

    def electrified_count(self) -> int:
        """Number of trucks on the BET powertrain."""
        return sum(1 for s in self.states.values() if s.powertrain == BET)

    def advance_stage(self, stage_index: int, target_electrified_count: int) -> Dict[str, str]:
        """
        Age every vehicle by one stage, apply forced age-replacement, then electrify
        additional vehicles by priority order up to `target_electrified_count`.

        `target_electrified_count` is a FLOOR, not a cap. Age-triggered replacement
        runs first and can legitimately push the fleet past it: once an ICET truck
        reaches end of life it is replaced by a BET if C2 allows, whatever the C3
        ramp asks for in that stage. Overshoot is therefore a normal outcome, not an
        error, and the driver simply electrifies nobody extra.

        Before 2026-09-28 this method rejected any stage whose target was below the
        already-electrified count. That guard sat BEFORE the ageing step, so it
        accepted the overshoot in one stage and rejected the identical overshoot one
        stage later, purely as an artefact of where it was placed. It aborted
        `depot_a_run_c2tol_high` in stage 2035 (11 electrified against a target of 9)
        while letting the same 9-against-6 overshoot pass in 2030. The invariant it
        claimed to protect - a BET vehicle never reverting to ICET - is structural:
        no branch in this method ever writes ICET over BET. What is checked instead
        is that the caller's target sequence does not decrease, which is the thing
        that would really indicate a broken pathway, plus the post-condition below.

        Start ages (D25, D44 B6, D80 a): with fleet_replacement.start_age 'distribution' each
        original diesel is due in its own first_replacement_stage (start age plus elapsed
        years reach icet_max_age_years), so the age replacement is spread over the stages
        instead of hitting every truck in 2030. The C3 target (forced_electrification_target)
        stays the floor and is not touched. With start ages the stage indices must run
        0, 1, 2, ... without gaps, because the due stage is an absolute stage index.

        Returns
        -------
        dict mapping vehicle_id -> "ICET" or "BET", the state snapshot for this stage.
        """
        if target_electrified_count < self._previous_target:
            raise ValueError(
                f"Stage {stage_index}: pathway target {target_electrified_count} is lower than "
                f"the previous stage's target {self._previous_target} - the forced "
                "electrification pathway is monotonic and cannot ask for fewer BET vehicles."
            )
        if self.first_replacement_stage is not None and stage_index != len(self.history):
            raise ValueError(
                f"Stage {stage_index}: with start ages (D80 a) the stages must be advanced as "
                f"0, 1, 2, ... without gaps, {len(self.history)} stages are done."
            )
        self._previous_target = target_electrified_count
        electrified_before = self.electrified_count()

        # Judged before ageing, with the rule icet_ages_out shares with order_check.
        icet_due = {
            vid for vid, st in self.states.items() if st.powertrain == ICET and self.icet_ages_out(vid, stage_index)
        }

        for state in self.states.values():
            state.age_stages += 1

        # Forced age-replacement: ICET ages out into BET (if C2-feasible), BET ages out
        # into a renewed BET (state unchanged, only the age counter resets). An
        # excluded ICET vehicle ages out into a renewed ICET instead of BET - C2's hard
        # exclusion means "never BET" for every stage, including an age-triggered one,
        # so the fleet still replaces the physical truck at end of life, just not with
        # a BET (the internal decision log C2).
        forced_to_bet = []
        purchased: List[str] = []  # D76: BET bought this stage
        for vehicle_id, state in self.states.items():
            if state.powertrain == ICET and vehicle_id in icet_due:
                self._original_icet.discard(vehicle_id)
                if not self.in_scope(vehicle_id):
                    state.age_stages = 0  # renewal: replaced by another ICET
                else:
                    forced_to_bet.append(vehicle_id)
            elif state.powertrain == BET and state.age_stages >= self.bet_max_age_stages:
                state.age_stages = 0  # renewal: same powertrain, reset age
                purchased.append(vehicle_id)

        for vehicle_id in forced_to_bet:
            self.states[vehicle_id].powertrain = BET
            self.states[vehicle_id].age_stages = 0
            purchased.append(vehicle_id)

        current = self.electrified_count()
        if current < target_electrified_count:
            need = target_electrified_count - current
            # D55: which trucks, by the configured rule. An exact stage-1 override needs no
            # order (it only checks membership), so it does not need the savings either.
            override = stage_index == 0 and getattr(self, "_stage1_override", None) is not None
            order = self._priority_order if override else self.stage_order(stage_index)
            candidates = [vid for vid in order if self.states[vid].powertrain == ICET]
            if need > len(candidates):
                # Since D17 (a) the ramp is computed against the C2-feasible subset, so
                # the target can never exceed what C2 allows. Before 2026-09-30 this
                # branch silently capped a ramp computed against the whole fleet; a
                # target above the ceiling now means the caller passed the wrong
                # reference size, and that must not be papered over.
                raise ValueError(
                    f"Stage {stage_index}: pathway target {target_electrified_count} BET exceeds "
                    f"the {current + len(candidates)} vehicles electrifiable under the C2 mask. "
                    "The C3 ramp must be computed against electrifiable_count "
                    "(decision D17)."
                )
            for vehicle_id in self._select_for_electrification(stage_index, candidates, need):
                self.states[vehicle_id].powertrain = BET
                self.states[vehicle_id].age_stages = 0
                self._original_icet.discard(vehicle_id)
                purchased.append(vehicle_id)

        # Post-condition for the invariant the removed guard was meant to protect:
        # the electrified count is monotonic across stages, whatever the target did.
        if self.electrified_count() < electrified_before:
            raise AssertionError(
                f"Stage {stage_index}: electrified count fell from {electrified_before} to "
                f"{self.electrified_count()} - a BET vehicle reverted to ICET, which no branch "
                "of advance_stage may do."
            )

        snapshot = {vid: state.powertrain for vid, state in self.states.items()}
        self.history[stage_index] = snapshot
        self.bet_purchases[stage_index] = sorted(purchased, key=_vehicle_number)
        return snapshot

    def set_stage1_electrification(self, vehicle_ids: Optional[List[str]]) -> None:
        """Fix the exact set of vehicles electrified in stage 1 (building block A).

        Overrides the greedy priority-margin pick for the FIRST stage only; the
        age-forced replacement and the C3 floor are untouched, and every later
        stage still follows the production path. The set comes from the exact
        coupled search (coupled_search.py). Passing None restores greedy behavior.
        """
        self._stage1_override = list(vehicle_ids) if vehicle_ids is not None else None

    def _select_for_electrification(self, stage_index: int, candidates: List[str], need: int) -> List[str]:
        """Which of the feasible ICET `candidates` to electrify this stage.

        Stage 1 with an exact override set returns exactly that set (validated);
        every other case returns the greedy priority-ordered `candidates[:need]`.
        """
        override = getattr(self, "_stage1_override", None)
        if stage_index == 0 and override is not None:
            chosen = [v for v in override if v in candidates]
            missing = [v for v in override if v not in candidates]
            if missing:
                raise ValueError(
                    f"stage-1 electrification override {override} lists vehicles that are "
                    f"not electrifiable ICET candidates this stage: {missing}"
                )
            if len(chosen) != need:
                raise ValueError(
                    f"stage-1 electrification override has {len(chosen)} vehicles but the stage-1 target needs {need}"
                )
            return chosen
        return candidates[:need]

    def electrified_vehicle_ids(self, stage_index: int) -> List[str]:
        """Real vehicle ids (e.g. 'bev5') electrified in the given (already-advanced) stage."""
        snapshot = self.history.get(stage_index)
        if snapshot is None:
            raise KeyError(f"Stage {stage_index} has not been advanced yet")
        return sorted(
            (vid for vid, powertrain in snapshot.items() if powertrain == BET),
            key=lambda vid: int(vid[len("bev") :]),
        )


def _get_template_value(template: pd.DataFrame, column: str, block: str, key: str) -> str:
    mask = (template["block"] == block) & (template["key"] == key)
    if not mask.any():
        raise ValueError(f"Scenario template has no '{block},{key}' row")
    return template.loc[mask, column].values[0]


def build_fleet_state(
    template: pd.DataFrame,
    template_path: Path,
    column: str,
    replacement_config: "FleetReplacementConfig",
    stage_duration_years: float,
    stage1_electrified_override: Optional[List[str]] = None,
    charging_infrastructure: Optional["ChargingInfrastructure"] = None,
    availability: str = "flag",
    vehicle_start_age: Optional["VehicleStartAgeConfig"] = None,
) -> FleetState:
    """
    Construct a FleetState from the scenario template, scoring every real vehicle from
    its stage-1 bev_log (the depot's real, unmodified duty cycle - never a cloned one).

    All values used to build the score come from the template itself (num, battery
    size, charging power, lifespan) rather than being duplicated in
    FleetReplacementConfig, so they cannot drift out of sync with the scenario CSV
    scenario_builder.py otherwise reads.

    `charging_infrastructure` (decision D21) is None in legacy mode, and then
    nothing below differs from before. When given, the depot power comes from the
    infrastructure (the same value ScenarioBuilder writes into bev,pwr_chg_max), and
    atac/atdc steps count at their channel power, capped by c_rate_max. The
    infrastructure is checked for unsourced values first.

    `replacement_config.c2_view` selects the screen (decision D35). 'legacy'
    (the dataclass default) is the path above, unchanged. 'optimizer' judges with
    REVOL-E-TION's own physics (OptimizerVehiclePhysics, everything from `template`), and
    `c2_backup` 'strict' adds criterion (ii). In the optimizer view external charging
    always counts at the template's pwr_ext_ac_max / pwr_ext_dc_max, which is what the
    dispatch uses, with or without a charging_infrastructure block.

    `availability` is demand.bev_log_availability (D39): 'share' needs c2_view
    'optimizer', the legacy screen knows only the booleans.
    `replacement_config.electrification_scope` (D37) decides the vehicles the ramp may
    electrify: 'depot' the C2 mask, 'public' classes 1 and 2 (needs c2_backup 'strict').
    `replacement_config.start_age` (D25, D44 B6): 'zero' ignores `vehicle_start_age` and
    builds the v2.1 state, 'distribution' needs `vehicle_start_age`
    (MultiStageConfig.vehicle_start_age) and gives every truck its first replacement stage
    (first_replacement_stages, continuous rule D80 a).
    """
    num_vehicles = int(float(_get_template_value(template, column, "bev", "num")))
    battery_capacity_wh = float(_get_template_value(template, column, "bev", "size_storage_preexisting"))
    depot_charge_power_w = float(_get_template_value(template, column, "bev", "pwr_chg_max"))
    bev_ls_years = float(_get_template_value(template, column, "bev", "ls"))
    base_log_filename = _get_template_value(template, column, "vehicles", "filename")

    usable_battery_capacity_wh = battery_capacity_wh * (1 - replacement_config.soc_buffer_frac)
    base_log_path = template_path.parent.parent / f"{base_log_filename}.csv"

    soc_mode = getattr(replacement_config, "soc_mode", "calendar")
    c2_view = getattr(replacement_config, "c2_view", "legacy")
    c2_backup = getattr(replacement_config, "c2_backup", "none")
    if c2_view not in C2_VIEWS:
        raise ValueError(f"fleet_replacement.c2_view must be one of {C2_VIEWS}, got {c2_view!r}")
    if c2_view == "legacy" and c2_backup != "none":
        raise ValueError("fleet_replacement.c2_backup needs c2_view 'optimizer' (decision D35)")
    if availability not in AVAILABILITY_MODES:
        raise ValueError(f"demand.bev_log_availability must be one of {AVAILABILITY_MODES}, got {availability!r}")
    if availability == "share" and c2_view != "optimizer":
        raise ValueError(
            "demand.bev_log_availability 'share' needs fleet_replacement.c2_view 'optimizer' (decision D39)"
        )
    scope = getattr(replacement_config, "electrification_scope", "depot")
    if scope in ELECTRIFICATION_SCOPE_RESERVED:
        raise NotImplementedError(
            f"electrification_scope {scope!r} is option (B) of decision D37 (class 3 with "
            "priced unmet energy, together with D35 b), not built yet."
        )
    if scope == "public" and c2_backup != "strict":
        raise ValueError("electrification_scope 'public' needs c2_backup 'strict' (decision D37)")

    if c2_view == "optimizer":
        # D35 part 1: REVOL-E-TION's physics on REVOL-E-TION's grid, all read from the
        # template (pass the effective template, as SequentialOptimizer does). The SOC
        # window is bev,soc_min/soc_max itself, so soc_buffer_frac is not used here.
        if soc_mode != "continuous":
            raise ValueError(
                "fleet_replacement.c2_view 'optimizer' carries the SOC through the log, it needs soc_mode 'continuous'"
            )
        physics = OptimizerVehiclePhysics.from_template(template, column)
        if charging_infrastructure is not None:
            charging_infrastructure.check_runnable()
            if physics.depot_power_w != float(charging_infrastructure.depot_power_w):
                raise ValueError(
                    "C2 optimizer view: the template's bev,pwr_chg_max differs from the charging "
                    "infrastructure's depot power. Pass ScenarioBuilder.effective_template(), which "
                    "carries the infrastructure the dispatch runs with."
                )
        scores = compute_electrification_scores_optimizer_view(
            bev_log_path=base_log_path,
            num_vehicles=num_vehicles,
            physics=physics,
            max_infeasible_day_frac=replacement_config.max_infeasible_day_frac,
            backup=c2_backup,
            availability=availability,
        )
    elif charging_infrastructure is None:
        # Legacy call, unchanged apart from the soc_mode switch (default 'calendar').
        scores = compute_electrification_scores(
            bev_log_path=base_log_path,
            num_vehicles=num_vehicles,
            usable_battery_capacity_wh=usable_battery_capacity_wh,
            depot_charge_power_w=depot_charge_power_w,
            max_infeasible_day_frac=replacement_config.max_infeasible_day_frac,
            soc_mode=soc_mode,
            battery_capacity_wh=battery_capacity_wh,
        )
    else:
        charging_infrastructure.check_runnable()
        uses_external = charging_infrastructure.uses_external
        scores = compute_electrification_scores(
            bev_log_path=base_log_path,
            num_vehicles=num_vehicles,
            usable_battery_capacity_wh=usable_battery_capacity_wh,
            depot_charge_power_w=charging_infrastructure.depot_power_w,
            max_infeasible_day_frac=replacement_config.max_infeasible_day_frac,
            soc_mode=soc_mode,
            battery_capacity_wh=battery_capacity_wh,
            ext_ac_power_w=charging_infrastructure.channel_power_w("ac"),
            ext_dc_power_w=charging_infrastructure.channel_power_w("dc"),
            c_rate_max=float(charging_infrastructure.c_rate_max) if uses_external else None,
        )

    bet_max_age_years = (
        replacement_config.bet_max_age_years if replacement_config.bet_max_age_years is not None else bev_ls_years
    )

    def _max_age_stages(max_age_years: float) -> int:
        return max(1, math.ceil(max_age_years / stage_duration_years))

    start_age = getattr(replacement_config, "start_age", "zero")
    if start_age not in START_AGE_MODES:
        raise ValueError(f"fleet_replacement.start_age must be one of {START_AGE_MODES}, got {start_age!r}")
    first_replacement = None
    if start_age == "distribution":
        if vehicle_start_age is None:
            raise ValueError(
                "fleet_replacement.start_age 'distribution' needs vehicle_start_age "
                "(MultiStageConfig.vehicle_start_age, D25). No silent fall-back to age 0."
            )
        # D80 a: continuous rule, no rounding of the start age to the stage grid.
        first_replacement = first_replacement_stages(
            assign_start_ages([s.vehicle_id for s in scores], vehicle_start_age),
            max_age_years=replacement_config.icet_max_age_years,
            stage_duration_years=stage_duration_years,
        )

    state = FleetState(
        scores=scores,
        icet_max_age_stages=_max_age_stages(replacement_config.icet_max_age_years),
        bet_max_age_stages=_max_age_stages(bet_max_age_years),
        scope=scope,
        # D55. 'diesel_savings' needs set_diesel_savings before the first choice, the caller
        # with km, prices and WACC does that (SequentialStageOptimizer).
        priority=getattr(replacement_config, "priority", "c2_margin"),
        first_replacement_stage=first_replacement,
    )
    state.set_stage1_electrification(stage1_electrified_override)
    return state
