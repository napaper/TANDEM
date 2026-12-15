"""
Stage 3 of the generic chain (D186): traction energy of every trip from the raw speed and altitude with
the longitudinal model of the eTransportation feasibility study, then the vehicle log of the plan stage.

Input: the trip table of stage 1 (``tandem.prepare.telematics``, row i is trip i) and the raw samples. Per trip:

1. The raw samples from start to stop of the trip. Samples without altitude are dropped (as the Depot C chain).
2. Gaps. ``gap_handling: reject_trip`` is the rule of the feasibility study (R/energy_sim_functions.py:99): with
   ``gap = step - dt_s`` the trip is not modelled if its largest gap exceeds ``track_filter.max_gap_s`` or the sum
   of gaps over the trip duration exceeds ``max_gap_ratio``. ``split_pieces`` is the Depot C rule
   (``tandem.electrify.uk_depot_c.prepare_pieces``): the trip is cut at steps longer than ``max_gap_s`` and every
   piece is modelled on its own.
3. Every piece (the whole trip under reject_trip) on the 1 s grid of the model (``profile.dt_s``): speed and
   altitude linearly interpolated between the samples, an identity for a clean 1 Hz series. Without a speed
   channel the speed is the distance over a centred baseline of ``speed_baseline_s`` (the Depot C method).
4. Pieces of at most ``track_filter.min_track_km`` are not modelled (the feasibility study models tracks longer than 5
   km,
   R/energy_sim_functions.py:222), the model itself skips mostly standstill pieces and pieces shorter than a
   filter window (``longitudinal.track_energy``).
5. A trip with at least one modelled piece gets kWh/km = energy of its modelled pieces over their distance, and
   kWh = that rate x the trip distance of stage 1. For a trip modelled as one piece this is the model energy.
6. Fallback, as in the feasibility study (R/energy_sim_functions.py:310 to 322,
   ``uk_depot_c.fleet_fallback_kwh_per_km``): a
   trip without a modelled piece gets the unweighted mean kWh/km of all modelled pieces of the fleet times its
   distance. The reason is recorded per trip.

The vehicle log is built by the production builder and the D29 year profile (``bev_log_builder``,
``year_profile``): the observed whole weeks are cycled onto the simulated period of the depot's scenario
template, holidays get the Sunday profile, the checks of the docstring of tandem.prepare.year_profile run on every
build and a failed check stops the build.

Parameters come from ``configs/preprocessing/telematics.yaml`` and the model config it names, the depot
settings (time zone, holidays, external charging, observed window, vehicle map label) from ``depot.yaml``.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tandem.electrify import longitudinal as lon
from tandem.prepare.bev_log_builder import ENERGY_COLUMN, write_bev_log, write_vehicle_map
from tandem.prepare.telematics import Segmentation, cumulative_km, vehicle_ids_sorted

GAP_MODES = ("reject_trip", "split_pieces")
TRIP_ENERGY_COLUMNS = [
    "trip",
    "vehicle_id",
    "start_time",
    "stop_time",
    "km",
    "kwh",
    "kwh_per_km",
    "method",
    "reason",
    "samples",
    "pieces",
    "pieces_ok",
    "km_model",
    "kwh_model",
    "largest_gap_s",
    "gap_ratio",
]
REASONS = ("no_samples", "no_altitude", "gap", "short", "mostly_standstill", "too_short_for_filter")


# --------------------------------------------------------------------------- settings


def energy_settings(cfg: dict) -> dict:
    """Return a validated copy of the ``energy`` block of the settings.

    gap_handling must be one of GAP_MODES, max_gap_ratio and speed_baseline_s are converted to float. A missing,
    boolean or TODO value raises ValueError.
    """
    block = dict(cfg.get("energy") or {})
    mode = block.get("gap_handling")
    if mode not in GAP_MODES:
        raise ValueError(f"energy.gap_handling must be one of {GAP_MODES}, got {mode!r}")
    for key in ("max_gap_ratio", "speed_baseline_s"):
        value = block.get(key)
        if value is None or isinstance(value, bool) or (isinstance(value, str) and value.startswith("TODO")):
            raise ValueError(f"energy.{key} is {value!r}; no value is invented")
        block[key] = float(value)
    return block


# --------------------------------------------------------------------------- per trip


def _grid(t: np.ndarray, dt_s: float) -> np.ndarray:
    return t[0] + np.arange(0.0, np.floor((t[-1] - t[0]) / dt_s) + 1.0) * dt_s


def piece_series(
    t: np.ndarray, speed_kmh: np.ndarray, altitude: np.ndarray, km: np.ndarray, dt_s: float, speed_baseline_s: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Speed in m/s and altitude on the 1 s grid of one piece (module doc, step 3)."""
    grid = _grid(t, dt_s)
    if np.isfinite(speed_kmh).all():
        speed = np.interp(grid, t, speed_kmh) / 3.6
    else:
        half = speed_baseline_s / 2.0
        dist_m = km * 1000.0
        speed = (np.interp(grid + half, t, dist_m) - np.interp(grid - half, t, dist_m)) / speed_baseline_s
    return np.maximum(speed, 0.0), np.interp(grid, t, altitude)


def gap_measures(t: np.ndarray, duration_s: float, dt_s: float) -> Tuple[float, float]:
    """Largest gap and gap ratio as chapter 3 measures them (step minus the nominal step)."""
    if len(t) < 2 or duration_s <= 0:
        return 0.0, 0.0
    adjusted = np.diff(t) - dt_s
    return float(max(adjusted.max(), 0.0)), float(np.clip(adjusted, 0, None).sum() / duration_s)


def trip_energy(
    samples: pd.DataFrame,
    trip_km: float,
    duration_s: float,
    model: lon.ModelParams,
    settings: dict,
    max_step_speed_m_s: float,
) -> dict:
    """Energy of one trip from its raw samples (module doc, steps 1 to 5). Returns a row of the energy table
    without identifiers and without the fallback (kwh is None when no piece is modelled)."""
    row = {
        "samples": int(len(samples)),
        "pieces": 0,
        "pieces_ok": 0,
        "km_model": 0.0,
        "kwh_model": 0.0,
        "sum_piece_kwh_per_km": 0.0,
        "largest_gap_s": np.nan,
        "gap_ratio": np.nan,
        "reason": "",
        "kwh": None,
        "kwh_per_km": None,
    }
    if len(samples) < 2:
        row["reason"] = "no_samples"
        return row
    km_all, _ = cumulative_km(samples, max_step_speed_m_s)
    t_all = samples["t_s"].to_numpy(dtype=float)
    largest, ratio = gap_measures(t_all, duration_s, model.profile.dt_s)
    row["largest_gap_s"], row["gap_ratio"] = largest, ratio
    keep = np.isfinite(samples["altitude_m"].to_numpy(dtype=float))
    if keep.sum() < 2:
        row["reason"] = "no_altitude"
        return row
    s = samples[keep]
    t = s["t_s"].to_numpy(dtype=float)
    v = s["speed_kmh"].to_numpy(dtype=float)
    h = s["altitude_m"].to_numpy(dtype=float)
    km = km_all[keep]
    max_gap = model.track_filter.max_gap_s
    if settings["gap_handling"] == "reject_trip":
        if largest > max_gap or ratio > settings["max_gap_ratio"]:
            row["reason"] = "gap"
            return row
        bounds = [0, len(t)]
    else:
        cut = np.flatnonzero(np.diff(t) > max_gap)
        bounds = list(np.concatenate([[0], cut + 1, [len(t)]]))
    reasons = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        row["pieces"] += 1
        piece_km = float(km[b - 1] - km[a])
        if piece_km <= model.track_filter.min_track_km:
            reasons.append("short")
            continue
        speed, alt = piece_series(t[a:b], v[a:b], h[a:b], km[a:b], model.profile.dt_s, settings["speed_baseline_s"])
        res = lon.track_energy(speed, alt, model)
        if res.status != "ok":
            reasons.append(res.status)
            continue
        row["pieces_ok"] += 1
        row["km_model"] += piece_km
        row["kwh_model"] += res.energy_kwh
        row["sum_piece_kwh_per_km"] += res.energy_kwh / piece_km
    if row["pieces_ok"]:
        rate = row["kwh_model"] / row["km_model"]
        row["kwh_per_km"] = rate
        row["kwh"] = rate * trip_km
    else:
        row["reason"] = reasons[0] if reasons else "no_samples"
    return row


def fleet_fallback_kwh_per_km(table: pd.DataFrame) -> float:
    """Unweighted mean kWh/km over every modelled piece of the fleet, the fill value of chapter 3."""
    n = table["pieces_ok"].sum()
    if n <= 0:
        raise ValueError(
            "no trip could be modelled, there is no fallback value. Run `tandem check-data` "
            "and see DATA.md for the data the model needs"
        )
    return float(table["sum_piece_kwh_per_km"].sum() / n)


def energy_table(
    trips: pd.DataFrame,
    raw: pd.DataFrame,
    model: lon.ModelParams,
    settings: dict,
    seg: Segmentation,
    negative_energy: str = "error",
) -> Tuple[pd.DataFrame, float]:
    """One row per trip (``TRIP_ENERGY_COLUMNS``) and the fleet fallback kWh/km."""
    by_vid = {str(v): g.reset_index(drop=True) for v, g in raw.groupby("vehicle_id", sort=False)}
    rows = []
    for i, trip in enumerate(trips.itertuples(index=False)):
        a = pd.Timestamp(trip.start_time)
        b = pd.Timestamp(trip.stop_time)
        g = by_vid.get(str(trip.vehicle_id))
        if g is None:
            samples = raw.iloc[0:0]
        else:
            t = g["t_s"].to_numpy(dtype=float)
            lo, hi = np.searchsorted(t, a.timestamp(), "left"), np.searchsorted(t, b.timestamp(), "right")
            samples = g.iloc[lo:hi]
        res = trip_energy(
            samples, float(trip.distance_km), (b - a).total_seconds(), model, settings, seg.max_step_speed_m_s
        )
        rows.append(
            {
                "trip": i,
                "vehicle_id": str(trip.vehicle_id),
                "start_time": trip.start_time,
                "stop_time": trip.stop_time,
                "km": float(trip.distance_km),
                **res,
            }
        )
    table = pd.DataFrame(rows)
    fallback = fleet_fallback_kwh_per_km(table)
    model_rows = table["pieces_ok"] > 0
    table["method"] = np.where(model_rows, "model", "fallback")
    table.loc[~model_rows, "kwh_per_km"] = fallback
    table.loc[~model_rows, "kwh"] = table.loc[~model_rows, "km"] * fallback
    table["kwh"] = table["kwh"].astype(float)
    table["kwh_per_km"] = table["kwh_per_km"].astype(float)
    negative = table["kwh"] < 0
    if negative.any():
        if negative_energy != "zero":
            raise ValueError(
                f"{int(negative.sum())} trip(s) have negative energy (net recuperation). Pass "
                "--negative-energy zero to set them to zero, as the builder CLI offers"
            )
        table.loc[negative, "kwh"] = 0.0
        table.loc[negative, "reason"] = "negative_set_to_zero"
    return table[TRIP_ENERGY_COLUMNS + ["sum_piece_kwh_per_km"]], fallback


def trips_with_energy(trips: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the trips with the energy column set from the energy table, rounded to six decimals."""
    out = trips.copy()
    out[ENERGY_COLUMN] = table["kwh"].round(6).to_numpy()
    return out


def energy_summary(table: pd.DataFrame, fallback: float, settings: dict) -> dict:
    """Summarize an energy table: trip counts, model share by trips and km, fallback reasons and kWh per km.

    Returns a dict with fleet and per-vehicle kWh per km and the fallback value passed in.
    """
    model_rows = table["method"] == "model"
    km = float(table["km"].sum())
    return {
        "gap_handling": settings["gap_handling"],
        "trips": int(len(table)),
        "trips_model": int(model_rows.sum()),
        "trips_fallback": int((~model_rows).sum()),
        "model_share_trips": float(model_rows.mean()) if len(table) else 0.0,
        "model_share_km": float(table.loc[model_rows, "km"].sum() / km) if km > 0 else 0.0,
        "fallback_reasons": {k: int(v) for k, v in table.loc[~model_rows, "reason"].value_counts().items()},
        "fallback_kwh_per_km": fallback,
        "fleet_kwh_per_km": float(table["kwh"].sum() / km) if km > 0 else None,
        "per_vehicle_kwh_per_km": {
            str(v): float(g["kwh"].sum() / g["km"].sum())
            for v, g in table.groupby("vehicle_id", sort=False)
            if g["km"].sum() > 0
        },
    }


# --------------------------------------------------------------------------- depot settings


def scenario_period(template: Path, tz: str) -> Tuple[pd.Timestamp, int]:
    """Simulation start (local midnight) and days from ``scenario,starttime`` and ``scenario,sim_duration``."""
    with Path(template).open(newline="", encoding="utf-8") as f:
        rows = {(r[0].strip(), r[1].strip()): r[2].strip() for r in csv.reader(f) if len(r) >= 3 and r[0]}
    try:
        start = pd.Timestamp(datetime.strptime(rows[("scenario", "starttime")], "%d.%m.%Y")).tz_localize(tz)
        days = float(rows[("scenario", "sim_duration")])
    except KeyError as exc:
        raise ValueError(f"{template} lacks the row {exc.args[0]}, the simulated period is not invented") from None
    if days != int(days) or days <= 0:
        raise ValueError(f"scenario,sim_duration of {template} must be a whole number of days, got {days}")
    return start, int(days)


def holidays_for(settings: dict, start, end) -> Dict:
    """{date: name} of the depot's holidays in [start, end), from depot.yaml ``holidays``.

    ``holidays: {country: DE, region: <Land>, optional: [...]}`` or ``{country: GB, region: england_wales}``, or
    ``holidays: none`` for a depot without holiday rules (stated explicitly, never assumed)."""
    spec = settings.get("holidays")
    if spec is None:
        raise ValueError(
            "depot.yaml has no 'holidays' entry. Give {country: DE, region: <Land>}, "
            "{country: GB, region: england_wales} or none (D29: holidays get the Sunday profile)"
        )
    if isinstance(spec, str) and spec.strip().lower() == "none":
        return {}
    country = str(spec.get("country", "")).upper()
    if country == "DE":
        from tandem.prepare.holidays_de import holidays_between

        return holidays_between(start, end, spec["region"], spec.get("optional") or [])
    if country in ("GB", "UK"):
        from tandem.prepare.holidays_uk import holidays_between

        return holidays_between(start, end, spec["region"])
    raise ValueError(f"holidays.country {country!r} not supported (DE, GB)")


def infrastructure_from(settings: dict):
    """External charging opportunities of the depot (``charging_infrastructure`` block of depot.yaml, the format
    of configs/infrastructure/*.yaml). None: no charging away from the depot."""
    block = settings.get("charging_infrastructure")
    if block is None:
        return None
    from tandem.plan.config_loader import ChargingInfrastructure

    infra = ChargingInfrastructure.from_dict(block)
    infra.check_runnable()
    return infra


def build_vehicle_log(
    trips_e: pd.DataFrame,
    *,
    settings: dict,
    tz: str,
    sim_start,
    sim_days: int,
    obs_start,
    obs_end,
    expected_vehicles: Optional[int] = None,
):
    """D29 year log from the trips with energy. Returns (YearProfile, check report). Raises if a hard check of
    the docstring of tandem.prepare.year_profile fails."""
    from tandem.prepare.year_profile import build_year_bev_log, year_profile_checks

    holidays = holidays_for(settings, obs_start.date(), obs_end.date() + timedelta(days=1))
    holidays.update(holidays_for(settings, sim_start.date(), sim_start.date() + timedelta(days=sim_days + 1)))
    vehicle_ids = vehicle_ids_sorted(trips_e["vehicle_id"].astype(str).unique())
    tracks = trips_e.assign(vehicle_id=trips_e["vehicle_id"].astype(str))
    profile = build_year_bev_log(
        tracks,
        sim_start=sim_start,
        sim_days=sim_days,
        holidays=holidays,
        obs_start=obs_start,
        obs_end=obs_end,
        freq=str(settings.get("log_step", "15min")),
        tz=tz,
        infrastructure=infrastructure_from(settings),
        vehicle_ids=vehicle_ids,
    )
    report = year_profile_checks(
        profile.observed_log,
        profile.year_log,
        profile.week_starts,
        sim_days=sim_days,
        expected_vehicles=expected_vehicles,
        raise_on_failure=True,
    )
    report["holidays"]["spec"] = settings.get("holidays")
    return profile, report


def write_log(profile, out_dir: Path, forwarder: str, stem: str = "bev_log") -> List[Path]:
    """Write the BEV log and the vehicle map CSV for one forwarder to out_dir and return both paths.

    The files are rewritten with LF line endings so they are byte-identical on every platform.
    """
    log_path = Path(out_dir) / f"{stem}.csv"
    paths = [
        write_bev_log(profile.year_log, log_path),
        write_vehicle_map(profile.year_log.attrs["vehicle_map"], log_path, forwarder),
    ]
    for p in paths:  # LF on every platform, so the files are byte-identical on Windows and Linux
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    return paths


def observation_from(settings: dict, prepare_report: Optional[dict], tz: str):
    """Observed window: depot.yaml ``observed_window`` {start, end (exclusive)} if given, else the window of the
    prepare report (local midnight of the first to midnight after the last sample day)."""
    from tandem.prepare.telematics import window_from_settings

    window = window_from_settings(settings, tz)
    if window is not None:
        return window
    if prepare_report and "observed_window" in prepare_report:
        w = prepare_report["observed_window"]
        return pd.Timestamp(w["start"]).tz_convert(tz), pd.Timestamp(w["end_exclusive"]).tz_convert(tz)
    raise ValueError("no observed window: set observed_window in depot.yaml or run `tandem prepare` first")
