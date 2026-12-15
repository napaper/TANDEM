"""
Traction energy per driving track from a longitudinal vehicle model, rebuilt one to one from the
eTransportation feasibility study (D92 (c)).

The feasibility study (section 3.2.1 and Appendix C) computes the traction energy of every driving track with the
BET.OS prediction on 1 Hz speed and altitude. Decision 2026-10-01: that logic is rebuilt
inside TANDEM, BET.OS is not imported. The reference implementation is
the code of the eTransportation feasibility study (read only), and this module follows it
step by step, vectorised over a track instead of the reference loops:

1. ``distance_profile`` = ``M31_CreateTracks.get_tracks`` (lines 45 to 155):
   Savitzky-Golay filter of the altitude in time, slope in percent per 1 s step, standstill
   rule, trapezoidal distance, nearest-sample map onto a 1 m grid, Savitzky-Golay filter of
   the speed in distance, creep speed floor.
2. ``vehicle_mass_kg`` = ``M4_Veh_Static.static_vehicle_model`` (lines 22 to 53).
3. ``traction_energy_ws`` = ``M91_Prediction.betos_prediction_energy_consumption``
   (lines 32 to 57): quasi-static force balance per metre, battery power with the
   drivetrain efficiency as divisor (traction) or factor (recuperation, no limit).
4. ``track_energy`` = the final sums of ``Simulation_Energy_Consumption.sim_energy_con``
   (lines 109 and 112).

Two settings follow the reference code, because the results of the feasibility study and the German logs of
Depot A and B come from it. Both are switchable and documented in ``docs/parameters_matrix.csv``:

* ``grade_formula: reference_code`` uses ``sin(arctan(s) / 100)`` and ``cos(arctan(s) / 100)``
  with s the slope in percent (M91 lines 46 and 48). ``exact`` uses ``arctan(s / 100)``.
* ``aux_kw`` is 0 as in the reference code, whose prediction has no auxiliary term.

Every parameter is an input. Nothing is defaulted here, values live in
``configs/preprocessing/longitudinal_model.yaml`` with their source.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np
import yaml
from scipy.signal import savgol_filter

GRADE_FORMULAS = ("reference_code", "exact")


class VehicleParams(NamedTuple):
    """Driving resistance and drivetrain parameters of the longitudinal model.

    Drag coefficient, frontal area in m2, air density in kg/m3, gravity in m/s2, rolling resistance coefficient,
    rotating mass factor, gear, motor and power electronics efficiencies, auxiliary power in kW and the grade
    formula ('reference_code' or 'exact').
    """

    c_d: float
    a_front_m2: float
    rho_air_kg_m3: float
    g_m_s2: float
    c_rr: float
    rotating_mass_factor: float
    eta_gear: float
    eta_em: float
    eta_pe: float
    aux_kw: float
    grade_formula: str


@dataclass(frozen=True)
class MassParams:
    """Inputs of the static vehicle mass model: trailer, tractor, payload in t and powertrain sizing values."""

    trailer_kg: float
    tractor_without_powertrain_kg: float
    payload_t: float
    battery_kwh: float
    battery_pack_wh_per_kg: float
    em_power_kw: float
    em_kg_per_kw: float
    pe_kw_per_kg: float
    gear_ratio: float
    em_torque_max_nm: float
    gear_mass_coefficient: float
    gear_mass_exponent: float


@dataclass(frozen=True)
class ProfileParams:
    """Settings of the speed and slope profile: sample step in s, filter windows and orders, standstill rule
    and creep speed floor in m/s.
    """

    dt_s: float
    altitude_savgol_window: int
    altitude_savgol_polyorder: int
    standstill_speed_m_s: float
    max_standstill_share: float
    slope_min_speed_m_s: float
    speed_savgol_window_m: int
    speed_savgol_polyorder: int
    min_speed_m_s: float


@dataclass(frozen=True)
class TrackFilter:
    """Minimum modelled track length in km and maximum tolerated sampling gap in s."""

    min_track_km: float
    max_gap_s: float


@dataclass(frozen=True)
class ModelParams:
    """Complete parameter set of the longitudinal model: vehicle, mass, profile and track filter."""

    vehicle: VehicleParams
    mass: MassParams
    profile: ProfileParams
    track_filter: TrackFilter


class DistanceProfile(NamedTuple):
    """Filtered speed in m/s and slope in percent on the 1 m grid, plus the standstill share."""

    speed_m_s: np.ndarray  # filtered speed on the 1 m grid
    slope_pct: np.ndarray  # slope in percent on the 1 m grid
    zero_share: float  # share of standstill samples after the standstill rule


class TrackEnergy(NamedTuple):
    """Energy result of one track: status, battery energy in kWh, grid length in m and kWh per km."""

    status: str  # ok, mostly_standstill, too_short_for_filter
    energy_kwh: Optional[float]  # battery energy of the track
    steps_m: int  # length of the 1 m grid (= modelled distance in m)
    kwh_per_km_model: Optional[float]  # energy over the modelled distance


# --------------------------------------------------------------------------- configuration


def _block(raw: dict, name: str, cls):
    if name not in raw or not isinstance(raw[name], dict):
        raise ValueError(f"model config lacks block {name!r}")
    block = raw[name]
    names = list(cls._fields) if hasattr(cls, "_fields") else [f.name for f in fields(cls)]
    out = {}
    for key in names:
        if key not in block:
            raise ValueError(f"model config {name}.{key} is missing, no value is invented")
        value = block[key]
        if value is None or (isinstance(value, str) and value.strip().startswith("TODO")):
            raise ValueError(f"model config {name}.{key} is {value!r} (TODO(param)), no value is invented")
        out[key] = value
    return out


def model_params_from_dict(raw: dict) -> ModelParams:
    """Build ModelParams from a parsed model config dict.

    Every field must be present and set. A missing value, None or a TODO string raises ValueError, as does an
    unknown grade formula.
    """
    v = _block(raw, "vehicle", VehicleParams)
    if v["grade_formula"] not in GRADE_FORMULAS:
        raise ValueError(f"vehicle.grade_formula must be one of {GRADE_FORMULAS}, got {v['grade_formula']!r}")
    vehicle = VehicleParams(**{k: (val if k == "grade_formula" else float(val)) for k, val in v.items()})
    mass = MassParams(**{k: float(val) for k, val in _block(raw, "mass", MassParams).items()})
    p = _block(raw, "profile", ProfileParams)
    ints = {"altitude_savgol_window", "altitude_savgol_polyorder", "speed_savgol_window_m", "speed_savgol_polyorder"}
    profile = ProfileParams(**{k: (int(val) if k in ints else float(val)) for k, val in p.items()})
    track_filter = TrackFilter(**{k: float(val) for k, val in _block(raw, "track_filter", TrackFilter).items()})
    return ModelParams(vehicle, mass, profile, track_filter)


def load_model_config(path: Path) -> ModelParams:
    """Read a longitudinal model YAML file and return its ModelParams."""
    return model_params_from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- mass (M4)


def vehicle_mass_kg(m: MassParams) -> float:
    """Total mass of tractor, trailer and payload as M4_Veh_Static lines 22 to 53. The
    trailing factor ``1 ** 0.342`` of the gear mass (M4 line 35) is one and omitted."""
    gear = m.gear_mass_coefficient * (m.gear_ratio * m.em_torque_max_nm) ** m.gear_mass_exponent
    battery = m.battery_kwh * 1000.0 / m.battery_pack_wh_per_kg
    em = m.em_kg_per_kw * m.em_power_kw
    pe = m.em_power_kw / m.pe_kw_per_kg
    tractor = m.tractor_without_powertrain_kg + gear + em + battery + pe
    return m.trailer_kg + m.payload_t * 1000.0 + tractor


# --------------------------------------------------------------------------- profile (M31)


def _standstill(speed: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised form of the standstill loop of M31 lines 70 to 78.

    The loop sets ``s[i]`` and ``s[i+1]`` to zero when both are at most ``threshold`` and in
    the same iteration adds ``(s[i] + s[i+1]) / 2`` to the distance. Because a value is only
    zeroed when it is already low, ``low = s <= threshold`` on the input decides everything.
    Returns the final speed and the value of ``s[i+1]`` the distance step i used (it can be
    zeroed later by step i+1)."""
    s = np.asarray(speed, dtype=float)
    low = s <= threshold
    pair = low[:-1] & low[1:]
    zero = np.zeros(len(s), dtype=bool)
    zero[:-1] |= pair
    zero[1:] |= pair
    out = np.where(zero, 0.0, s)
    used_next = np.where(pair, 0.0, s[1:])
    return out, used_next


def distance_profile(speed_m_s: np.ndarray, altitude_m: np.ndarray, p: ProfileParams) -> Optional[DistanceProfile]:
    """Speed and slope on a 1 m grid from a uniformly sampled track, M31 lines 45 to 155.

    Returns None if at least ``max_standstill_share`` of the samples are standstill after the
    standstill rule (M31 line 83, the reference then skips the track) and raises ValueError if
    the track is shorter than a filter window (the reference would fail in savgol_filter)."""
    s = np.asarray(speed_m_s, dtype=float)
    h = np.asarray(altitude_m, dtype=float)
    if s.shape != h.shape or s.ndim != 1:
        raise ValueError("speed and altitude must be 1-d arrays of equal length")
    if len(s) < p.altitude_savgol_window:
        raise ValueError(
            f"track has {len(s)} samples, fewer than the altitude filter window {p.altitude_savgol_window}"
        )
    dt = p.dt_s
    h_f = savgol_filter(h, window_length=p.altitude_savgol_window, polyorder=p.altitude_savgol_polyorder)
    v1, v2 = s[:-1], s[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where((v2 + v1) != 0, ((h_f[1:] - h_f[:-1]) / (((v2 + v1) / 2) * dt)) * 100, 0)
    alpha = np.nan_to_num(np.concatenate([alpha, [0.0]]))

    s_out, used_next = _standstill(s, p.standstill_speed_m_s)
    zero_share = float(np.sum(s_out == 0) / len(s_out))
    if zero_share >= p.max_standstill_share:
        return None
    dist = np.concatenate([[0.0], np.cumsum((used_next + s_out[:-1]) / 2 * dt)])
    dist_floor = np.floor(dist)
    n_m = int(dist_floor[-1])
    if n_m < p.speed_savgol_window_m:
        raise ValueError(f"track has {n_m} m, fewer than the speed filter window {p.speed_savgol_window_m} m")
    # metre m takes the first sample k whose floored distance exceeds m (M31 lines 130 to 139)
    k = np.searchsorted(dist_floor, np.arange(n_m), side="right")
    speed_1m = s_out[k]
    slope_1m = np.where(speed_1m <= p.slope_min_speed_m_s, 0.0, alpha[k])
    speed_1m = savgol_filter(speed_1m, window_length=p.speed_savgol_window_m, polyorder=p.speed_savgol_polyorder)
    speed_1m = np.maximum(speed_1m, 0)
    speed_1m[speed_1m == 0] = p.min_speed_m_s
    return DistanceProfile(speed_1m, slope_1m, zero_share)


# --------------------------------------------------------------------------- energy (M91)


def traction_energy_ws(speed_1m: np.ndarray, slope_pct_1m: np.ndarray, v: VehicleParams, mass_kg: float) -> np.ndarray:
    """Battery energy in Ws of each 1 m step, M91 lines 32 to 57 (length n - 1).

    a = (v2^2 - v1^2) / 2 per metre, dt = 1 m / mean speed, force = drag (at v1) + rolling +
    acceleration (times the rotating mass factor) + grade, power at the wheel = force x v1,
    battery power = wheel power / eta for traction and x eta for recuperation (eta = gear x
    motor x power electronics, no recuperation limit), plus ``aux_kw`` over dt (0 in the
    reference code). The reference goes through torque and wheel speed (M91 lines 50 to 53),
    the dynamic radius cancels and is not needed."""
    sp = np.asarray(speed_1m, dtype=float)
    slope = np.asarray(slope_pct_1m, dtype=float)[:-1]
    v1, v2 = sp[:-1], sp[1:]
    dv = v2 - v1
    a = 0.5 * (dv * dv) + v1 * dv
    t = 1 / ((v2 + v1) / 2)
    if v.grade_formula == "reference_code":
        angle = np.arctan(slope) / 100
    elif v.grade_formula == "exact":
        angle = np.arctan(slope / 100)
    else:
        raise ValueError(f"grade_formula must be one of {GRADE_FORMULAS}, got {v.grade_formula!r}")
    force = (
        0.5 * v.c_d * v.rho_air_kg_m3 * v.a_front_m2 * (v1 * v1)
        + mass_kg * v.c_rr * v.g_m_s2 * np.cos(angle)
        + mass_kg * a * v.rotating_mass_factor
        + mass_kg * v.g_m_s2 * np.sin(angle)
    )
    p_wheel = force * v1
    p_bat = p_wheel / ((v.eta_gear * v.eta_em * v.eta_pe) ** np.sign(force))
    return p_bat * t + v.aux_kw * 1000.0 * t


def track_energy(speed_m_s: np.ndarray, altitude_m: np.ndarray, model: ModelParams) -> TrackEnergy:
    """Energy of one uniformly sampled track (sim_energy_con, lines 109 and 112)."""
    try:
        prof = distance_profile(speed_m_s, altitude_m, model.profile)
    except ValueError:
        return TrackEnergy("too_short_for_filter", None, 0, None)
    if prof is None:
        return TrackEnergy("mostly_standstill", None, 0, None)
    e = traction_energy_ws(prof.speed_m_s, prof.slope_pct, model.vehicle, vehicle_mass_kg(model.mass))
    total = float(np.sum(e))
    steps = len(prof.speed_m_s)
    return TrackEnergy("ok", total / 3.6e6, steps, total / steps / 3600)
