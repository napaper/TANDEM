"""
D29 year profile: extend an observed bev_log window to a full simulation year by
cycling whole calendar weeks (the docstring of tandem.prepare.year_profile, decision D29).

Construction (section 2 of the method):

1. Whole calendar weeks, Monday 00:00 to Sunday 24:00 local time, are cut from the
   observed window. Incomplete edge weeks are dropped (whole_week_starts).
2. A public holiday inside the observed window (Monday to Saturday) is replaced by
   the Sunday of the same week before cycling, so it is not multiplied.
3. The weeks are laid one after the other in observed order until exactly sim_days
   days are filled, starting on a Monday 00:00 (sim_start). Monday stays Monday,
   overnight and weekend transitions inside a week are kept as observed.
4. Holidays of the simulation year (Monday to Saturday) then get the Sunday profile
   of their week, taken from the source week placed there.

Calendar mapping. Days and weeks are mapped by local wall-clock time, so a week with
a DST change (23 or 25 hour Sunday) maps onto a regular week and vice versa. Step
attributes that are states (atbase, atac, atdc, dsoc) are copied from the source
step with the same wall-clock time, and so are the D39 availability shares
(atbase_share, atac_share, atdc_share) when the observed log carries them. Energy and
distance are conserved per mapped block: a source step mapped to several target steps
(an hour that exists twice in the target) is split evenly over them, a source step
without a target step (an hour the target skips) is added to the neighbouring target
step, which is then marked as a driving step (atbase, atac, atdc False, and all three
shares 0). Every full target week thus carries exactly the energy and distance of its
source week.

Index. The simulation index is [sim_start, sim_start + sim_days x 24 h) in absolute
time at the step of the observed log, the same span REVOL-E-TION builds from
scenario starttime and sim_duration (pd.Timedelta(sim_duration, unit="day")).

The automatic checks of section 3 are year_profile_checks, the JSON report next to
the log is write_check_report. Reports carry only aggregates and bevN labels, never
source vehicle ids.

The number of days, the simulation start and the holidays are inputs. The year
length belongs to the scenario (scenario,sim_duration, docs/parameters_matrix.csv),
the Bundesland of the holidays is an open point of D29. Nothing here defaults them.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tandem.prepare.bev_log_builder import (
    ATTRIBUTES,
    SHARE_ATTRIBUTES,
    SHARE_OF,
    _to_timestamps,
    build_bev_log,
    make_index,
)

ENERGY_ATTRS = ("consumption", "dist")  # conserved per block
STATE_ATTRS = ("atbase", "dsoc", "atac", "atdc") + SHARE_ATTRIBUTES  # copied by wall-clock time
BOOL_ATTRS = ("atbase", "atac", "atdc")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class YearProfileCheckError(ValueError):
    """A check of the docstring of tandem.prepare.year_profile that must not fail did."""


@dataclass
class YearProfile:
    """Observed log, the year log built from it, the week starts used and the holidays of both periods."""

    observed_log: pd.DataFrame
    year_log: pd.DataFrame
    week_starts: List[pd.Timestamp]
    observed_holidays: Dict[date, str] = field(default_factory=dict)
    target_holidays: Dict[date, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- time helpers


def _local(value, tz) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


def _midnight(day: date, tz) -> pd.Timestamp:
    """Local midnight of a day (never ambiguous in the German time zone)."""
    return pd.Timestamp(day).tz_localize(tz)


def _naive_ns(ts: pd.Timestamp) -> int:
    return ts.tz_localize(None).as_unit("ns").value


def _step_of(index: pd.DatetimeIndex) -> pd.Timedelta:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or len(index) < 2:
        raise ValueError("log index must be a timezone-aware DatetimeIndex with at least two steps")
    ns = np.diff(index.as_unit("ns").asi8)
    if (ns != ns[0]).any():
        raise ValueError("log index must be regular")
    return pd.Timedelta(int(ns[0]), unit="ns")


def _positions(index: pd.DatetimeIndex, lo: pd.Timestamp, hi: pd.Timestamp) -> Tuple[int, int]:
    return int(index.searchsorted(lo, side="left")), int(index.searchsorted(hi, side="left"))


def whole_week_starts(obs_start, obs_end, tz) -> List[pd.Timestamp]:
    """
    Local Mondays 00:00 of every whole calendar week inside [obs_start, obs_end).
    A week counts only if Monday 00:00 >= obs_start and the following Monday 00:00
    <= obs_end, so incomplete edge weeks are dropped.
    """
    start, end = _local(obs_start, tz), _local(obs_end, tz)
    day = start.date()
    if _midnight(day, tz) < start:
        day += timedelta(days=1)
    day += timedelta(days=(7 - day.weekday()) % 7)
    weeks = []
    while _midnight(day + timedelta(days=7), tz) <= end:
        weeks.append(_midnight(day, tz))
        day += timedelta(days=7)
    if not weeks:
        raise ValueError(
            f"observed window {start} to {end} contains no whole calendar week (Monday 00:00 to Sunday 24:00)"
        )
    return weeks


def observed_window_from_tracks(tracks: pd.DataFrame, tz) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Default observed window when none is given: from local midnight of the day of
    the first track start to local midnight after the day of the last track stop.
    """
    starts = _to_timestamps(tracks["start_time"], tz)
    stops = _to_timestamps(tracks["stop_time"], tz)
    if starts.empty:
        raise ValueError("no tracks, the observed window cannot be derived")
    first = _midnight(starts.min().date(), tz)
    last_stop = stops.max()
    last = _midnight(last_stop.date(), tz)
    if last < last_stop:
        last = _midnight(last_stop.date() + timedelta(days=1), tz)
    return first, last


# --------------------------------------------------------------------------- arrays


def _labels(log: pd.DataFrame) -> List[str]:
    return list(dict.fromkeys(log.columns.get_level_values(0)))


def _log_attributes(log: pd.DataFrame) -> List[str]:
    """The attributes of ATTRIBUTES the log carries (the share columns are optional, a
    log built with with_shares=False has the six base attributes only)."""
    present = set(log.columns.get_level_values(1))
    attrs = [a for a in ATTRIBUTES if a in present]
    shares = [a for a in SHARE_ATTRIBUTES if a in present]
    if shares and len(shares) != len(SHARE_ATTRIBUTES):
        raise ValueError(f"log carries only some D39 share columns: {shares}")
    return attrs


def _to_arrays(log: pd.DataFrame, step_h: float) -> Dict[str, np.ndarray]:
    labels = _labels(log)
    out = {}
    for attr in _log_attributes(log):
        values = np.column_stack([log[(v, attr)].to_numpy() for v in labels])
        if attr in BOOL_ATTRS:
            values = values.astype(bool)
        else:
            values = values.astype(float)
        out[attr] = values
    out["consumption"] = out["consumption"] * step_h  # W -> Wh per step
    return out


def _from_arrays(
    arrays: Dict[str, np.ndarray], index: pd.DatetimeIndex, labels: Sequence[str], step_h: float
) -> pd.DataFrame:
    columns = {}
    attrs = [a for a in ATTRIBUTES if a in arrays]
    for i, v in enumerate(labels):
        for attr in attrs:
            col = arrays[attr][:, i]
            columns[(v, attr)] = col / step_h if attr == "consumption" else col
    log = pd.DataFrame(columns, index=index)
    log.columns = pd.MultiIndex.from_tuples(log.columns)
    return log


def _take(arrays: Dict[str, np.ndarray], sel) -> Dict[str, np.ndarray]:
    return {a: v[sel].copy() for a, v in arrays.items()}


# --------------------------------------------------------------------------- wall-clock mapping


def _wall(index: pd.DatetimeIndex, origin: pd.Timestamp, step_ns: int) -> Tuple[np.ndarray, np.ndarray]:
    """Wall-clock step offset from a local origin and the occurrence of that offset
    (0, or 1 for the second pass through a repeated DST hour)."""
    naive = index.tz_localize(None).as_unit("ns").asi8
    offsets = (naive - _naive_ns(origin)) // step_ns
    occurrence = pd.Series(offsets).groupby(offsets).cumcount().to_numpy()
    return offsets, occurrence


def _wall_clock_map(src_w, src_occ, tgt_w, tgt_occ) -> np.ndarray:
    """For every target step the source step with the same wall-clock time. A wall
    time the source lacks takes the last source step before it."""
    groups: Dict[int, List[int]] = {}
    for pos, (w, o) in enumerate(zip(src_w.tolist(), src_occ.tolist())):
        groups.setdefault(w, []).append(pos)
    keys = sorted(groups)
    out = np.empty(len(tgt_w), dtype=np.int64)
    for t, (w, o) in enumerate(zip(tgt_w.tolist(), tgt_occ.tolist())):
        hit = groups.get(w)
        if hit is not None:
            out[t] = hit[min(o, len(hit) - 1)]
        else:
            k = bisect.bisect_left(keys, w) - 1
            out[t] = groups[keys[k]][-1] if k >= 0 else groups[keys[0]][0]
    return out


def _transfer(src: Dict[str, np.ndarray], mapping: np.ndarray) -> Dict[str, np.ndarray]:
    """Map a source block onto a target block, states copied, energy conserved."""
    n_src = len(src["atbase"])
    n_tgt = len(mapping)
    mult = np.bincount(mapping, minlength=n_src)
    out = {a: src[a][mapping].copy() for a in STATE_ATTRS if a in src}
    for a in ENERGY_ATTRS:
        out[a] = src[a][mapping] / mult[mapping][:, None]
    orphans = np.flatnonzero(mult == 0)
    if orphans.size:
        mapped = np.flatnonzero(mult > 0)
        first_t = np.full(n_src, -1, dtype=np.int64)
        last_t = np.full(n_src, -1, dtype=np.int64)
        for t in range(n_tgt):
            s = mapping[t]
            if first_t[s] < 0:
                first_t[s] = t
            last_t[s] = t
        k = np.searchsorted(mapped, orphans) - 1
        receiver = np.where(k >= 0, last_t[mapped[np.clip(k, 0, None)]], first_t[mapped[0]])
        moved = np.zeros_like(out["consumption"], dtype=bool)
        for a in ENERGY_ATTRS:
            np.add.at(out[a], receiver, src[a][orphans])
            np.logical_or.at(moved, receiver, src[a][orphans] > 0)
        for a in BOOL_ATTRS:
            out[a] &= ~moved
        for a in SHARE_ATTRIBUTES:
            if a in out:
                out[a][moved] = 0.0  # a driving step, as the booleans (D39)
    return out


def _map_block(
    src: Dict[str, np.ndarray],
    src_index,
    src_origin,
    tgt_index,
    tgt_origin,
    step_ns: int,
    wall_end: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Transfer src (on src_index, local origin src_origin) to tgt_index. With
    wall_end, only source steps before that wall-clock offset take part (truncated
    final week)."""
    s_w, s_occ = _wall(src_index, src_origin, step_ns)
    if wall_end is not None:
        keep = s_w < wall_end
        src = _take(src, keep)
        s_w, s_occ = s_w[keep], s_occ[keep]
    t_w, t_occ = _wall(tgt_index, tgt_origin, step_ns)
    return _transfer(src, _wall_clock_map(s_w, s_occ, t_w, t_occ))


def _assign(arrays: Dict[str, np.ndarray], a: int, b: int, block: Dict[str, np.ndarray]) -> None:
    for attr in arrays:
        arrays[attr][a:b] = block[attr]


def _holiday_dict(holidays: Optional[Mapping]) -> Dict[date, str]:
    return {pd.Timestamp(k).date(): str(v) for k, v in (holidays or {}).items()}


def _check_sim_start(sim_start, tz) -> pd.Timestamp:
    ts = _local(sim_start, tz)
    if ts.weekday() != 0 or ts != _midnight(ts.date(), tz):
        raise ValueError(f"sim_start must be a Monday 00:00 local time (D29), got {ts}")
    return ts


# --------------------------------------------------------------------------- construction


def build_year_log(
    observed_log: pd.DataFrame,
    week_starts: Sequence[pd.Timestamp],
    sim_start,
    sim_days: int,
    holidays: Optional[Mapping],
) -> pd.DataFrame:
    """
    Cycle the whole weeks of an observed log onto [sim_start, sim_start + sim_days).

    observed_log : log from build_bev_log covering every week in week_starts.
    week_starts  : local Mondays 00:00 from whole_week_starts.
    sim_start    : local Monday 00:00 the simulation year starts on.
    sim_days     : number of days, the scenario's sim_duration.
    holidays     : {date: name} for both the observed window and the simulation year.

    Returns the year log in the build_bev_log format. attrs["vehicle_map"] is taken
    over, attrs["year_profile"] records weeks, replaced holidays and the cycling
    energy check.
    """
    if int(sim_days) != sim_days or sim_days <= 0:
        raise ValueError(f"sim_days must be a positive whole number of days, got {sim_days!r}")
    sim_days = int(sim_days)
    if not week_starts:
        raise ValueError("week_starts is empty")
    index = observed_log.index
    step = _step_of(index)
    step_ns, step_h = step.value, step / pd.Timedelta(hours=1)
    tz = index.tz
    if pd.Timedelta(days=1).value % step_ns:
        raise ValueError(f"step {step} does not divide a day")
    holidays = _holiday_dict(holidays)
    start = _check_sim_start(sim_start, tz)

    week_starts = [_local(m, tz) for m in week_starts]
    lo = week_starts[0]
    hi = _midnight(week_starts[-1].date() + timedelta(days=7), tz)
    if index[0] > lo or index[-1] + step < hi:
        raise ValueError(f"observed log {index[0]} to {index[-1] + step} does not cover the weeks {lo} to {hi}")

    labels = _labels(observed_log)
    obs = _to_arrays(observed_log, step_h)

    # 1. and 2.: cut whole weeks, replace observed holidays by the Sunday of the week.
    weeks = []
    observed_replaced: Dict[date, str] = {}
    for monday in week_starts:
        nxt = _midnight(monday.date() + timedelta(days=7), tz)
        a, b = _positions(index, monday, nxt)
        w_index = index[a:b]
        block = _take(obs, slice(a, b))
        sunday = _midnight(monday.date() + timedelta(days=6), tz)
        sa, sb = _positions(w_index, sunday, nxt)
        sunday_block = _take(block, slice(sa, sb))
        for d in range(6):
            day = monday.date() + timedelta(days=d)
            if day not in holidays:
                continue
            da, db = _positions(w_index, _midnight(day, tz), _midnight(day + timedelta(days=1), tz))
            _assign(
                block,
                da,
                db,
                _map_block(sunday_block, w_index[sa:sb], sunday, w_index[da:db], _midnight(day, tz), step_ns),
            )
            observed_replaced[day] = holidays[day]
        weeks.append((monday, w_index, block))

    # 3.: cycle the weeks onto the simulation index.
    end = start + pd.Timedelta(days=sim_days)
    target = pd.date_range(start, end, freq=step, inclusive="left")
    n_t, n_v = len(target), len(labels)
    year = {a: np.zeros((n_t, n_v), dtype=bool if a in BOOL_ATTRS else float) for a in obs}
    placements = []
    deviations = []
    k = 0
    while True:
        t_monday = _midnight(start.date() + timedelta(days=7 * k), tz)
        if t_monday >= end:
            break
        t_next = _midnight(t_monday.date() + timedelta(days=7), tz)
        a, b = _positions(target, t_monday, min(t_next, end))
        s_monday, s_index, s_block = weeks[k % len(weeks)]
        block_end = target[b - 1] + step
        wall_end = (_naive_ns(block_end) - _naive_ns(t_monday)) // step_ns
        full = t_next <= end
        placed = _map_block(
            s_block, s_index, s_monday, target[a:b], t_monday, step_ns, wall_end=None if full else wall_end
        )
        _assign(year, a, b, placed)
        if full:
            want = s_block["consumption"].sum(axis=0)
            got = placed["consumption"].sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(want > 0, np.abs(got - want) / want, np.abs(got - want))
            deviations.append(float(rel.max()) if rel.size else 0.0)
        placements.append((t_monday, k % len(weeks)))
        k += 1

    # 4.: holidays of the simulation year get the Sunday profile of their week.
    target_replaced: Dict[date, str] = {}
    for t_monday, w in placements:
        s_monday, s_index, s_block = weeks[w]
        s_sunday = _midnight(s_monday.date() + timedelta(days=6), tz)
        s_next = _midnight(s_monday.date() + timedelta(days=7), tz)
        sa, sb = _positions(s_index, s_sunday, s_next)
        for d in range(6):
            day = t_monday.date() + timedelta(days=d)
            day_start = _midnight(day, tz)
            day_end = _midnight(day + timedelta(days=1), tz)
            if day not in holidays or day_start >= end:
                continue
            if day_end > end:
                raise ValueError(f"holiday {day} is only partly inside the simulation index")
            da, db = _positions(target, day_start, day_end)
            _assign(
                year,
                da,
                db,
                _map_block(_take(s_block, slice(sa, sb)), s_index[sa:sb], s_sunday, target[da:db], day_start, step_ns),
            )
            target_replaced[day] = holidays[day]

    log = _from_arrays(year, target, labels, step_h)
    log.attrs["vehicle_map"] = dict(observed_log.attrs.get("vehicle_map", {}))
    log.attrs["year_profile"] = {
        "week_starts": [m.isoformat() for m in week_starts],
        "sim_start": start.isoformat(),
        "sim_days": sim_days,
        "observed_holidays_replaced": {d.isoformat(): n for d, n in sorted(observed_replaced.items())},
        "target_holidays_replaced": {d.isoformat(): n for d, n in sorted(target_replaced.items())},
        "cycling_full_weeks": len(deviations),
        "cycling_max_abs_rel_energy_deviation": max(deviations) if deviations else 0.0,
    }
    return log


def fleet_vehicle_ids(tracks: pd.DataFrame, obs_start, obs_end, tz) -> List:
    """The fleet of a year log and its order: every local vehicle_id with a track overlapping
    [obs_start, obs_end), sorted. Position i becomes model id bev<i>
    (bev_log_builder.model_vehicle_label). The one rule, used by build_year_bev_log and by
    scripts/write_vehicle_map.py to rebuild the map of an existing log (D31)."""
    obs_start, obs_end = _local(obs_start, tz), _local(obs_end, tz)
    starts = _to_timestamps(tracks["start_time"], tz)
    stops = _to_timestamps(tracks["stop_time"], tz)
    in_window = tracks[(stops > obs_start) & (starts < obs_end)]
    return sorted(in_window["vehicle_id"].unique().tolist())


def build_year_bev_log(
    tracks: pd.DataFrame,
    *,
    sim_start,
    sim_days: int,
    holidays: Optional[Mapping],
    obs_start=None,
    obs_end=None,
    freq: str = "15min",
    tz: str = "Europe/Berlin",
    depot_cids=(),
    infrastructure=None,
    vehicle_ids: Optional[Sequence] = None,
    assume_depot_before_first_track: bool = True,
    with_shares: bool = True,
) -> YearProfile:
    """
    Tracks to a D29 year log. The observed log is built with build_bev_log (D20
    depot definition) on the whole weeks of [obs_start, obs_end), from all tracks
    passed, so states at the first Monday reflect the tracks before it. The fleet is
    every vehicle with a track overlapping the observed window, also if it only
    drives in a dropped edge week (vehicle count, D27 point 6).
    """
    if obs_start is None or obs_end is None:
        derived_start, derived_end = observed_window_from_tracks(tracks, tz)
        obs_start = derived_start if obs_start is None else obs_start
        obs_end = derived_end if obs_end is None else obs_end
    obs_start, obs_end = _local(obs_start, tz), _local(obs_end, tz)
    weeks = whole_week_starts(obs_start, obs_end, tz)
    if vehicle_ids is None:
        vehicle_ids = fleet_vehicle_ids(tracks, obs_start, obs_end, tz)
    index = make_index(str(weeks[0].date()), str(weeks[-1].date() + timedelta(days=7)), freq, tz)
    observed = build_bev_log(
        tracks,
        index,
        depot_cids=depot_cids,
        infrastructure=infrastructure,
        vehicle_ids=vehicle_ids,
        assume_depot_before_first_track=assume_depot_before_first_track,
        with_shares=with_shares,
    )
    year = build_year_log(observed, weeks, sim_start, sim_days, holidays)
    meta = year.attrs["year_profile"]
    return YearProfile(
        observed_log=observed,
        year_log=year,
        week_starts=weeks,
        observed_holidays={date.fromisoformat(d): n for d, n in meta["observed_holidays_replaced"].items()},
        target_holidays={date.fromisoformat(d): n for d, n in meta["target_holidays_replaced"].items()},
    )


# --------------------------------------------------------------------------- checks


def _energy_kwh(log: pd.DataFrame, labels, step_h: float) -> np.ndarray:
    return np.array([log[(v, "consumption")].to_numpy(dtype=float).sum() * step_h / 1000.0 for v in labels])


def _weekday_share(log: pd.DataFrame, labels) -> Dict[str, float]:
    total = np.zeros(len(log))
    for v in labels:
        total += log[(v, "consumption")].to_numpy(dtype=float)
    by_day = np.bincount(np.asarray(log.index.day_of_week), weights=total, minlength=7)
    s = by_day.sum()
    return {WEEKDAYS[i]: (float(by_day[i] / s) if s > 0 else 0.0) for i in range(7)}


def _rel(syn: float, obs: float) -> Optional[float]:
    return None if obs == 0 else float((syn - obs) / obs)


def availability_share_checks(log: pd.DataFrame, labels) -> dict:
    """D39 consistency of the share columns, counts over all vehicles and steps: shares
    outside [0, 1], steps whose three shares add up to more than 1, steps with a True
    boolean and a share below 1. All three must be zero. A log without share columns
    reports present False and no counts."""
    present = set(log.columns.get_level_values(1))
    if not any(a in present for a in SHARE_ATTRIBUTES):
        return {"present": False}
    out_of_range = above_one = bool_not_full = 0
    hours = {flag: 0.0 for flag in SHARE_OF}
    step_h = _step_of(log.index) / pd.Timedelta(hours=1)
    for v in labels:
        total = np.zeros(len(log))
        for flag, share in SHARE_OF.items():
            values = log[(v, share)].to_numpy(dtype=float)
            flags = log[(v, flag)].to_numpy().astype(bool)
            out_of_range += int(((values < 0) | (values > 1)).sum())
            bool_not_full += int((values[flags] != 1.0).sum())
            total += values
            hours[flag] += float(values.sum() * step_h)
        above_one += int((total > 1.0 + 1e-9).sum())
    return {
        "present": True,
        "out_of_range_steps": out_of_range,
        "sum_above_one_steps": above_one,
        "flag_true_share_below_one_steps": bool_not_full,
        "fleet_hours": hours,
    }


def year_profile_checks(
    observed_log: pd.DataFrame,
    year_log: pd.DataFrame,
    week_starts: Sequence[pd.Timestamp],
    sim_days: int,
    expected_vehicles: Optional[int] = None,
    raise_on_failure: bool = True,
) -> dict:
    """
    Checks of the docstring of tandem.prepare.year_profile, as a report of aggregates.

    Hard failures (YearProfileCheckError unless raise_on_failure is False): length
    not exactly sim_days, index irregular or not starting on a Monday 00:00, vehicle
    set of the year log differing from the observed log, vehicle count differing
    from expected_vehicles when given, D39 share columns inconsistent
    (availability_share_checks). Weekly energy, weekday shares and depot time
    share are reported, they deviate by design through holidays and the partial
    last cycle.
    """
    failures: List[str] = []
    idx = year_log.index
    step = _step_of(idx)
    step_h = step / pd.Timedelta(hours=1)
    tz = idx.tz
    span = step * len(idx)
    days = span / pd.Timedelta(days=1)
    starts_monday = bool(idx[0].weekday() == 0 and idx[0] == _midnight(idx[0].date(), tz))
    if span != pd.Timedelta(days=sim_days):
        failures.append(f"length: {days:g} days, expected exactly {sim_days}")
    if not starts_monday:
        failures.append(f"length: starts {idx[0]}, not on a Monday 00:00")

    obs_labels, syn_labels = _labels(observed_log), _labels(year_log)
    vehicles = {"observed": len(obs_labels), "synthetic": len(syn_labels), "expected": expected_vehicles}
    if syn_labels != obs_labels:
        failures.append(f"vehicle count: synthetic {len(syn_labels)} vehicles, observed {len(obs_labels)}")
    if expected_vehicles is not None and len(syn_labels) != expected_vehicles:
        failures.append(f"vehicle count: {len(syn_labels)} vehicles, expected {expected_vehicles}")

    week_starts = [_local(m, tz) for m in week_starts]
    lo = week_starts[0]
    hi = _midnight(week_starts[-1].date() + timedelta(days=7), tz)
    obs = observed_log[(observed_log.index >= lo) & (observed_log.index < hi)]
    obs_step_h = _step_of(observed_log.index) / pd.Timedelta(hours=1)
    n_weeks = len(week_starts)
    common = [v for v in syn_labels if v in obs_labels]

    obs_week = _energy_kwh(obs, common, obs_step_h) / n_weeks
    syn_week = _energy_kwh(year_log, common, step_h) / (days / 7.0)
    per_vehicle = {
        v: {"observed": float(o), "synthetic": float(s), "rel_deviation": _rel(s, o)}
        for v, o, s in zip(common, obs_week, syn_week)
    }
    rels = [abs(x["rel_deviation"]) for x in per_vehicle.values() if x["rel_deviation"] is not None]

    share_obs, share_syn = _weekday_share(obs, common), _weekday_share(year_log, common)
    shares_obs = availability_share_checks(obs, common)
    shares_syn = availability_share_checks(year_log, syn_labels)
    if shares_obs["present"] != shares_syn["present"]:
        failures.append("availability shares: present in only one of observed and synthetic log")
    for name, block in (("observed", shares_obs), ("synthetic", shares_syn)):
        bad = {
            k: block[k]
            for k in ("out_of_range_steps", "sum_above_one_steps", "flag_true_share_below_one_steps")
            if block.get(k)
        }
        if bad:
            failures.append(f"availability shares ({name}): {bad}")
    depot_obs = {v: float(obs[(v, "atbase")].to_numpy().astype(bool).mean()) for v in common}
    depot_syn = {v: float(year_log[(v, "atbase")].to_numpy().astype(bool).mean()) for v in common}
    meta = year_log.attrs.get("year_profile", {})

    report = {
        "method": "the docstring of tandem.prepare.year_profile (D29)",
        "length": {
            "days": int(days) if float(days).is_integer() else float(days),
            "steps": int(len(idx)),
            "step_minutes": float(step / pd.Timedelta(minutes=1)),
            "hourly_steps": float(span / pd.Timedelta(hours=1)),
            "first": idx[0].isoformat(),
            "end_exclusive": (idx[-1] + step).isoformat(),
            "starts_on_monday": starts_monday,
        },
        "vehicles": vehicles,
        "weeks": {
            "observed_whole_weeks": n_weeks,
            "first_monday": lo.isoformat(),
            "end_exclusive": hi.isoformat(),
            "synthetic_weeks": float(days / 7.0),
            "cycling_full_weeks": meta.get("cycling_full_weeks"),
            "cycling_max_abs_rel_energy_deviation": meta.get("cycling_max_abs_rel_energy_deviation"),
        },
        "weekly_energy_kwh": {
            "fleet_observed": float(obs_week.sum()),
            "fleet_synthetic": float(syn_week.sum()),
            "fleet_rel_deviation": _rel(float(syn_week.sum()), float(obs_week.sum())),
            "max_abs_rel_deviation": max(rels) if rels else 0.0,
            "per_vehicle": per_vehicle,
        },
        "weekday_energy_share": {
            "observed": share_obs,
            "synthetic": share_syn,
            "max_abs_difference": max(abs(share_obs[d] - share_syn[d]) for d in WEEKDAYS),
        },
        "depot_time_share": {
            "observed": depot_obs,
            "synthetic": depot_syn,
            "max_abs_deviation": max((abs(depot_obs[v] - depot_syn[v]) for v in common), default=0.0),
        },
        "availability_shares": {
            "method": "D39, share of each step at the depot / at an external AC or DC opportunity",
            "observed": shares_obs,
            "synthetic": shares_syn,
        },
        "holidays": {
            "observed_replaced": sorted(meta.get("observed_holidays_replaced", {})),
            "target_replaced": sorted(meta.get("target_holidays_replaced", {})),
        },
        "failures": failures,
        "passed": not failures,
    }
    if failures and raise_on_failure:
        raise YearProfileCheckError("; ".join(failures))
    return report


def check_report_path(log_path: Path) -> Path:
    """Path of the check report JSON next to the given log file."""
    log_path = Path(log_path)
    return log_path.with_name(f"{log_path.stem}_checks.json")


def write_check_report(report: dict, log_path: Path) -> Path:
    """Write the report as <log stem>_checks.json next to the log."""
    path = check_report_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path
