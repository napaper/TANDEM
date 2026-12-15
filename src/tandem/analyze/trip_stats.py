"""Stage 2 statistics from the trip table of stage 1 (D193). No model result.

Stage 2 runs after stage 1 and before stage 3, so it reads the trip table (``outputs/<depot>/prepare/trips.csv``, else
the depot's ``trips.csv``, columns in DATA.md section 7), not the vehicle log of stage 3. The truck states follow the
rules of the vehicle log builder (``tandem.prepare.bev_log_builder.build_bev_log``), evaluated on exact times instead
of a step grid:

    at the depot        before the first trip of a truck, and from the end of a trip whose stop class is depot
                        (``home_base``) to the start of the next trip, or to the end of the observed window
    away                every other moment of the observed window (driving, and stops at other classes)
    DC stop away        a stop after a trip whose class has the channel ``dc`` in ``charging_infrastructure`` of
                        depot.yaml and that lasts at least its ``min_stop_h`` (the log's ``atdc``). Without that
                        block no stop counts, as in the log
    distance, energy    spread over the calendar days of a trip in proportion to its time on each day

The day statistics then follow the definitions of ``tandem.analyze.fleet`` (local calendar day, active with at least
``ACTIVE_KM`` km): first departure is the earliest moment away on the day, last arrival the latest moment away (24 when
the truck stays away past midnight), depot dwell the hours at the depot, a DC stop counts on the day it starts and its
hours count on the days they fall on. Per-year values scale the observed window to 365 days.

Differences to the same statistics from the vehicle log (``tandem.analyze.fleet.analyze``, the paper's duty cycle
table), checked on the example depot:

1. Period. The trip statistics cover the observed window (one week for the example, holidays as they were observed),
   the log covers the simulated period of the scenario template (the observed weeks cycled, holidays of the simulated
   period on the Sunday profile, D29). Active days per year and annual km therefore differ by the holidays and by the
   weeks the cycling repeats or drops.
2. Resolution. The log marks a step away as soon as any part of it is away, so its first departure is the trip start
   rounded down to the step (15 min) and its last arrival the arrival rounded up. The trip statistics use exact
   times. Depot dwell is exact in both (the log uses ``atbase_share``).
3. DC stops. The log counts a stop only if at least one whole step lies inside it and its hours in whole steps, the
   trip statistics count every qualifying stop with its exact duration. Two stops separated by a trip shorter than
   one step merge into one block in the log.

On the example depot (one observed week cycled onto 28 simulated days) the fleet values agree in daily km (mean
340.1 against 339.5), kWh/km (1.117 both), depot dwell (18.1 h both) and DC stops (0.33 per active day both). They
differ in active days per year (260.7 against 221.6, five working days of seven against 17 active days of the 28
simulated, point 1) and with it in annual km, in departure and arrival quartiles by up to 15 min (point 2, e.g.
last arrival p75 12:59 against 13:15) and in hours at DC stops (0.25 against 0.17 h per active day, point 3).

Energy (daily kWh, kWh/km) needs stage 3: ``run_depot`` in ``tandem.analyze.fleet`` takes it from
``outputs/<depot>/electrify/trips_with_energy.csv`` when that file belongs to the same trips, else from the trip
table's own energy column when every trip has a value (a table installed by ``tandem electrify --install``), else the
energy columns stay empty.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tandem.analyze.fleet import ACTIVE_KM

NS_PER_H = 3600e9


def _ns(ts: pd.Series) -> np.ndarray:
    return np.array([t.value for t in ts], dtype=np.int64)


def _wall_hours(ns: np.ndarray, tz) -> np.ndarray:
    """Hour of the local wall clock with fraction for UTC nanoseconds."""
    t = pd.DatetimeIndex(pd.to_datetime(ns, utc=True)).tz_convert(tz)
    return (t.hour + t.minute / 60.0 + t.second / 3600.0 + t.microsecond / 3.6e9).to_numpy()


def day_edges(window_start: pd.Timestamp, window_end: pd.Timestamp, tz) -> Tuple[List, np.ndarray]:
    """Local calendar days of [window_start, window_end) and the UTC nanoseconds of their midnights (n + 1 edges).
    Midnights from the dates, so a day with a daylight saving change has 23 or 25 hours."""
    first, last = window_start.date(), (window_end - pd.Timedelta(1, "ns")).date()
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    edges = [pd.Timestamp(d).tz_localize(tz) for d in days + [days[-1] + timedelta(days=1)]]
    edges[0] = max(edges[0], window_start)
    edges[-1] = min(edges[-1], window_end)
    return days, np.array([e.value for e in edges], dtype=np.int64)


def interval_measure(starts: np.ndarray, ends: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Length in ns of the union of disjoint, sorted intervals [starts, ends) inside each bin [edges[k], edges[k+1])."""
    if len(starts) == 0:
        return np.zeros(len(edges) - 1)
    lengths = (ends - starts).astype(float)
    before = np.concatenate([[0.0], np.cumsum(lengths)])

    def covered(t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(starts, t, side="right") - 1
        inside = np.where(i >= 0, np.clip(t - starts[np.maximum(i, 0)], 0, lengths[np.maximum(i, 0)]), 0.0)
        return np.where(i >= 0, before[np.maximum(i, 0)], 0.0) + inside

    c = covered(edges)
    return np.diff(c)


def _union(starts: np.ndarray, ends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Disjoint sorted union of intervals, empty intervals dropped."""
    keep = ends > starts
    starts, ends = starts[keep], ends[keep]
    if len(starts) == 0:
        return starts, ends
    order = np.argsort(starts, kind="mergesort")
    starts, ends = starts[order], ends[order]
    out_s, out_e = [int(starts[0])], [int(ends[0])]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= out_e[-1]:
            out_e[-1] = max(out_e[-1], int(e))
        else:
            out_s.append(int(s))
            out_e.append(int(e))
    return np.array(out_s, dtype=np.int64), np.array(out_e, dtype=np.int64)


def _complement(starts: np.ndarray, ends: np.ndarray, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
    """[lo, hi) minus the disjoint sorted intervals."""
    bounds_s = np.concatenate([[lo], ends])
    bounds_e = np.concatenate([starts, [hi]])
    return _union(np.clip(bounds_s, lo, hi), np.clip(bounds_e, lo, hi))


def _spread(s: np.ndarray, e: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Values of trips [s, e] spread over the bins in proportion to the time of each trip in the bin. A trip of zero
    duration counts in the bin of its start. Parts outside the bins are dropped."""
    lo, hi = edges[:-1][None, :], edges[1:][None, :]
    dur = (e - s).astype(float)[:, None]
    overlap = np.clip(np.minimum(e[:, None], hi) - np.maximum(s[:, None], lo), 0, None).astype(float)
    share = np.divide(overlap, dur, out=np.zeros_like(overlap), where=dur > 0)
    point = dur[:, 0] == 0
    if point.any():
        k = np.searchsorted(edges, s[point], side="right") - 1
        ok = (k >= 0) & (k < len(edges) - 1)
        rows = np.flatnonzero(point)[ok]
        share[rows, k[ok]] = 1.0
    return (values[:, None] * share).sum(axis=0)


def truck_states(
    g: pd.DataFrame, w0: int, w1: int, channel_by_class: Dict[str, str], min_stop_ns: Optional[int]
) -> Dict[str, np.ndarray]:
    """Depot, away and DC stop intervals (UTC ns, clipped to [w0, w1)) of one truck's trips (columns _start, _stop
    in ns, _loc the stop class), the rules of build_bev_log on exact times."""
    from tandem.prepare.bev_log_builder import DEPOT

    if g.empty:
        depot_s, depot_e = np.array([w0], dtype=np.int64), np.array([w1], dtype=np.int64)
        empty = np.array([], dtype=np.int64)
        return {"depot": (depot_s, depot_e), "away": (empty, empty), "dc": (empty, empty)}
    g = g.sort_values("_start", kind="mergesort")
    starts, stops, locs = g["_start"].to_numpy(), g["_stop"].to_numpy(), g["_loc"].to_numpy()
    stop_starts = np.maximum.accumulate(stops)
    nxt = np.append(starts[1:], w1)
    ds, de = [w0], [int(starts[0])]
    dcs, dce = [], []
    for j in range(len(g)):
        if locs[j] == DEPOT:
            ds.append(int(stop_starts[j]))
            de.append(int(nxt[j]))
        elif channel_by_class.get(locs[j]) == "dc" and min_stop_ns is not None and nxt[j] - stops[j] >= min_stop_ns:
            dcs.append(int(stop_starts[j]))
            dce.append(int(nxt[j]))
    depot = _union(np.clip(np.array(ds, dtype=np.int64), w0, w1), np.clip(np.array(de, dtype=np.int64), w0, w1))
    away = _complement(depot[0], depot[1], w0, w1)
    dc_s = np.clip(np.array(dcs, dtype=np.int64), w0, w1)
    dc_e = np.clip(np.array(dce, dtype=np.int64), w0, w1)
    keep = dc_e > dc_s
    return {"depot": depot, "away": away, "dc": (dc_s[keep], dc_e[keep])}


def truck_days_from_trips(
    g: pd.DataFrame,
    days: List,
    edges: np.ndarray,
    tz,
    channel_by_class: Dict[str, str],
    min_stop_ns: Optional[int],
    with_energy: bool,
) -> Tuple[pd.DataFrame, Dict]:
    """One row per calendar day of the window for one truck (index: date), the columns of
    ``tandem.analyze.fleet.truck_days``, plus the state intervals of ``truck_states``."""
    w0, w1 = int(edges[0]), int(edges[-1])
    st = truck_states(g, w0, w1, channel_by_class, min_stop_ns)
    n = len(days)
    if g.empty:
        km = np.zeros(n)
        kwh = np.zeros(n) if with_energy else np.full(n, np.nan)
    else:
        s, e = g["_start"].to_numpy(), g["_stop"].to_numpy()
        km = _spread(s, e, g["_km"].to_numpy(dtype=float), edges)
        kwh = _spread(s, e, g["_kwh"].to_numpy(dtype=float), edges) if with_energy else np.full(n, np.nan)
    dwell = interval_measure(*st["depot"], edges) / NS_PER_H

    first_dep = np.full(n, np.nan)
    last_arr = np.full(n, np.nan)
    a_s, a_e = st["away"]
    for s0, e0 in zip(a_s, a_e):
        k0 = int(np.searchsorted(edges, s0, side="right") - 1)
        k1 = int(np.searchsorted(edges, e0, side="left") - 1)
        for k in range(max(k0, 0), min(k1, n - 1) + 1):
            lo, hi = max(int(s0), int(edges[k])), min(int(e0), int(edges[k + 1]))
            if hi <= lo:
                continue
            h_lo = _wall_hours(np.array([lo]), tz)[0]
            h_hi = 24.0 if hi == int(edges[k + 1]) and k + 1 < len(edges) else _wall_hours(np.array([hi]), tz)[0]
            first_dep[k] = h_lo if np.isnan(first_dep[k]) else min(first_dep[k], h_lo)
            last_arr[k] = h_hi if np.isnan(last_arr[k]) else max(last_arr[k], h_hi)

    dc_s, dc_e = st["dc"]
    stops = np.zeros(n, dtype=int)
    if len(dc_s):
        k = np.searchsorted(edges, dc_s, side="right") - 1
        np.add.at(stops, k[(k >= 0) & (k < n)], 1)
    stop_h = interval_measure(*_union(dc_s, dc_e), edges) / NS_PER_H

    out = pd.DataFrame(
        {
            "km": km,
            "kwh": kwh,
            "depot_dwell_h": dwell,
            "first_departure_h": first_dep,
            "last_arrival_h": last_arr,
            "stops_away": stops,
            "hours_at_stops_away": stop_h,
        },
        index=pd.Index(days, name=None),
    )
    out["active"] = out["km"] >= ACTIVE_KM
    return out, st


def hourly_at_depot(
    states: Dict[str, Dict], per_day: pd.DataFrame, window_start: pd.Timestamp, window_end: pd.Timestamp, tz
) -> pd.DataFrame:
    """Mean share of the fleet at the depot per hour of the local day, over active truck-days and over all days
    (the ``hourly_at_depot`` frame of ``tandem.analyze.fleet.FleetAnalysis``)."""
    hours = pd.date_range(window_start, window_end, freq="h", inclusive="left").tz_convert(tz)
    edges = np.append(np.array([t.value for t in hours], dtype=np.int64), window_end.value)
    length = np.diff(edges).astype(float)
    hod = hours.hour
    dates = [t.date().isoformat() for t in hours]
    act_cols, all_cols = [], []
    for tid, st in states.items():
        share = interval_measure(*st["depot"], edges) / length
        active_dates = set(per_day.loc[(per_day["truck"] == tid) & per_day["active"], "date"])
        mask = np.array([d in active_dates for d in dates])
        all_cols.append(pd.Series(share, index=hod))
        act_cols.append(pd.Series(np.where(mask, share, np.nan), index=hod))
    hourly = pd.DataFrame(
        {
            "active_days": pd.concat(act_cols).groupby(level=0).mean(),
            "all_days": pd.concat(all_cols).groupby(level=0).mean(),
        }
    ).reindex(range(24))
    hourly.index.name = "hour"
    return hourly


def prepare_trips(trips: pd.DataFrame, tz, energy_kwh: Optional[pd.Series]) -> pd.DataFrame:
    """Trip table with times in UTC ns (_start, _stop), _km, _kwh (NaN without energy) and the stop class _loc."""
    from tandem.prepare.bev_log_builder import REQUIRED_COLUMNS, _to_timestamps, stop_location_classes

    missing = [c for c in REQUIRED_COLUMNS if c not in trips.columns]
    if missing:
        raise ValueError(f"trip table lacks column(s) {missing} (DATA.md section 7)")
    t = trips.copy()
    t["vehicle_id"] = t["vehicle_id"].astype(str)
    start, stop = _to_timestamps(t["start_time"], tz), _to_timestamps(t["stop_time"], tz)
    t["_start"], t["_stop"] = _ns(start), _ns(stop)
    if (t["_stop"] < t["_start"]).any():
        raise ValueError(f"{int((t['_stop'] < t['_start']).sum())} trip(s) stop before they start")
    t["_km"] = pd.to_numeric(t["distance_km"], errors="coerce").fillna(0.0)
    t["_kwh"] = np.nan if energy_kwh is None else pd.to_numeric(energy_kwh, errors="coerce").to_numpy()
    t["_loc"] = stop_location_classes(t)
    return t
