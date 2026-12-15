"""
Convert the telematics legs of Depot C (UK) into a tracks table in the schema of the German chain.

The German chain is ``tracks_with_energy.csv`` (one row per driving track with start,
stop, distance, energy and location flags) -> ``tandem.prepare.bev_log_builder`` /
``tandem.prepare.year_profile`` -> ``bev_log_365d.csv``. The telematics data has no tracks
table. It has legs (``data/uk/depot_c/legs_window.csv``, made by
``scripts/telematics_depot_c_analysis.py``) and, for a sample of legs, 10 s GPS points
(``tracks_10s.csv.gz``). This module turns those into the same tracks table, so the
UK log is built by exactly the same builder and year profile as Depot A and B.

Steps, each a pure function on DataFrames (no network, no file access):

1. ``prepare_legs``: leg duration, depot flags recomputed from the coordinates and the
   depot circle (D20: a leg that ends inside the circle ends at the depot), operating
   day (local time, starting at ``day_start_hour`` as in the telematics analysis), valid
   odometer distance, measured km (odometer, else GPS).
1b. ``merge_midnight_legs``: logger legs are calendar days (D94 addendum), a night shift
   the logger cut at its day boundary is joined back into one leg, with
   ``merged_id_map`` / ``merge_leg_rates`` for its GPS points and energy per km.
2. ``fleet_statistics`` / ``select_fleet``: nights at the depot per truck and the fleet
   definition of D91 Frage 1 (``home_base``, ``strict``, ``all``).
3. ``resolve_distances``: km per leg. ``measured_only`` refuses to fill gaps (the target
   once the full GPS pull exists), ``duration_model`` (D91 Frage 3 (b)) and
   ``typical_leg`` (D91 Frage 3 (c)) impute the missing legs and label them.
4. ``segment_leg`` / ``build_tracks_table``: legs with GPS points are split into driving
   segments at stationary periods of at least ``min_stop_h``, so stops inside a shift
   become stops in the log as in DE. Legs without points stay one driving block. Each
   segment becomes one row of the tracks table, energy = km x kWh/km (one fleet value, or a
   value per leg from the longitudinal model of D92 (c)).
5. ``depot_day_legs``: for D91 Frage 2 (b), legs of operating days that do not start and
   end at the depot keep their time (the truck is away) but get zero km and energy.
6. ``public_dc_infrastructure``: the external charging opportunity of D34/D37 for the
   builder (every away stop of at least ``min_stop_h`` is a DC opportunity).

Location classes: the telematics legs carry no map flags (rest area, industrial area), so
every away stop is class ``other``. A "DC only at the motorway" sensitivity as in DE
needs a POI match first.

Parameters are inputs, nothing is defaulted here. Organisation names never appear,
trucks are C01..Cnn as in the depot_c files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FLEET_MODES = ("home_base", "strict", "all")
DISTANCE_METHODS = ("measured_only", "duration_model", "typical_leg")
AWAY_CHARGING_MODES = ("public", "depot_days_only", "none")
KM_SOURCES = ("odometer", "gps", "imputed_duration", "imputed_typical", "zeroed_depot_days_only")
LEG_COLUMNS = (
    "leg_id",
    "truck",
    "start",
    "end",
    "start_lat",
    "start_lon",
    "end_lat",
    "end_lon",
    "start_odo_km",
    "end_odo_km",
    "source",
)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km, same formula as scripts/telematics_depot_c_analysis.py."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


@dataclass(frozen=True)
class Depot:
    """Circular depot site given by its center in degrees and its radius in km."""

    lat: float
    lon: float
    radius_km: float

    def contains(self, lat, lon):
        """Return a boolean array that is True where a position lies within the radius, False where it is missing."""
        lat = pd.to_numeric(pd.Series(lat), errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(pd.Series(lon), errors="coerce").to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            inside = haversine_km(lat, lon, self.lat, self.lon) <= self.radius_km
        return np.where(np.isnan(lat) | np.isnan(lon), False, inside)


# --------------------------------------------------------------------------- 1. legs


def prepare_legs(
    legs: pd.DataFrame,
    depot: Depot,
    *,
    tz: str,
    day_start_hour: float,
    odometer_max_leg_km: float,
    gps_km: Optional[Mapping] = None,
) -> pd.DataFrame:
    """
    Normalise the leg table. ``gps_km`` ({leg_id: km}) overrides or adds GPS distances,
    the drop-in point for the full GPS pull. Returns a copy sorted by truck and start.
    """
    missing = [c for c in LEG_COLUMNS if c not in legs.columns]
    if missing:
        raise ValueError(f"legs table lacks column(s) {missing}")
    out = legs.copy()
    out["start"] = pd.to_datetime(out["start"], utc=True, format="mixed")
    out["end"] = pd.to_datetime(out["end"], utc=True, format="mixed")
    if (out["end"] < out["start"]).any():
        raise ValueError(f"{int((out['end'] < out['start']).sum())} leg(s) end before they start")
    out["dur_h"] = (out["end"] - out["start"]).dt.total_seconds() / 3600.0
    out["at_depot_start"] = depot.contains(out["start_lat"], out["start_lon"])
    out["at_depot_end"] = depot.contains(out["end_lat"], out["end_lon"])
    local = out["start"].dt.tz_convert(tz)
    out["date"] = (local - pd.Timedelta(hours=float(day_start_hour))).dt.date

    odo = pd.to_numeric(out["end_odo_km"], errors="coerce") - pd.to_numeric(out["start_odo_km"], errors="coerce")
    out["odo_km"] = odo.where((odo >= 0) & (odo < float(odometer_max_leg_km)))
    gps = (
        pd.to_numeric(out["gps_km"], errors="coerce") if "gps_km" in out.columns else pd.Series(np.nan, index=out.index)
    )
    if gps_km:
        override = out["leg_id"].map(dict(gps_km))
        gps = override.where(override.notna(), gps)
    out["gps_km"] = gps
    out["km_measured"] = out["odo_km"].fillna(out["gps_km"])
    out["km_source"] = np.select([out["odo_km"].notna(), out["gps_km"].notna()], ["odometer", "gps"], "missing")
    return out.sort_values(["truck", "start"], kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------- 1b. night shifts over midnight

MERGED_IDS_COLUMN = "merged_leg_ids"
"""Column of merge_midnight_legs: the leg ids a row stands for, ';'-joined, in time order."""


def merge_midnight_legs(
    legs: pd.DataFrame, *, sources: Sequence[str], boundary_tz: str, max_gap_s: float
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Join legs that a logger split at its calendar-day cut back into one leg (D94 addendum).

    logger legs are calendar days, not shifts: a truck driving through the night gets one leg
    ending just before the logger's day cut and the next starting just after it. Two consecutive
    legs of the same truck are joined when both come from one of ``sources``, the second starts
    at most ``max_gap_s`` seconds after the first ends (never before), and a calendar day boundary
    in ``boundary_tz`` lies between the end of the first and the start of the second. Chains over
    several nights are joined transitively.

    Input is the output of prepare_legs. A joined row keeps the start side of its first leg (leg_id,
    start, start coordinates and odometer, at_depot_start, operating day) and takes the end side of
    its last leg (end, end coordinates and odometer, at_depot_end). dur_h is recomputed. odo_km,
    gps_km and km_measured are the sums over the parts when every part has the value, else
    missing (then resolve_distances treats the joined leg like any leg without a measurement).
    km_source is the common source of the parts, 'gps' when the measured parts mix odometer and
    GPS, 'missing' when a part is unmeasured. Every row gets MERGED_IDS_COLUMN.

    Returns (legs, parts, report). ``parts`` has one row per original leg: leg_id, kept_id (the
    leg_id of the row it went into), km_measured and dur_h of the part, for merged_id_map and
    merge_leg_rates. Parameters are inputs, nothing is defaulted here.
    """
    if max_gap_s is None or isinstance(max_gap_s, str) or not np.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError(f"max_gap_s must be a number >= 0, got {max_gap_s!r}; no value is invented")
    if not boundary_tz:
        raise ValueError("boundary_tz must be given (the time zone of the logger's day cut)")
    out = legs.sort_values(["truck", "start"], kind="mergesort").reset_index(drop=True)
    # Pairs are formed among the legs of `sources` only: a truck with a second logger has its
    # legs in between, they neither join nor break a logger chain.
    sub = out[out["source"].isin(list(sources))]
    same_truck = sub["truck"].eq(sub["truck"].shift())
    gap_s = (sub["start"] - sub["end"].shift()).dt.total_seconds()
    end_day = sub["end"].shift().dt.tz_convert(boundary_tz).dt.date
    start_day = sub["start"].dt.tz_convert(boundary_tz).dt.date
    joins = same_truck & gap_s.ge(0) & gap_s.le(float(max_gap_s)) & (start_day > end_day).fillna(False)
    chain_first = sub["leg_id"].groupby((~joins).cumsum()).transform("first")
    kept_id = out["leg_id"].copy()
    kept_id.loc[sub.index] = chain_first
    group = kept_id
    parts = pd.DataFrame(
        {
            "leg_id": out["leg_id"].to_numpy(),
            "kept_id": kept_id.to_numpy(),
            "km_measured": out["km_measured"].to_numpy(dtype=float),
            "dur_h": out["dur_h"].to_numpy(dtype=float),
        }
    )

    def all_or_nan(series):
        return series.sum() if series.notna().all() else np.nan

    def source_of(series):
        values = set(series)
        if len(values) == 1:
            return values.pop()
        return "missing" if "missing" in values else "gps"

    # Rows of a chain need not be adjacent in `out` (other sources in between), so every value is
    # looked up by the chain key. drop_duplicates keeps each part's own values (groupby first/last
    # would skip missing ones). `out` is sorted, so within a key the parts are in time order.
    keyed = out.assign(_key=group.to_numpy())
    merged = keyed.drop_duplicates("_key", keep="first").set_index("_key")
    last = keyed.drop_duplicates("_key", keep="last").set_index("_key")
    for col in ("end", "end_lat", "end_lon", "end_odo_km", "at_depot_end"):
        merged[col] = last.loc[merged.index, col]
    merged["dur_h"] = (merged["end"] - merged["start"]).dt.total_seconds() / 3600.0
    grouped = keyed.groupby("_key", sort=False)
    for col in ("odo_km", "gps_km", "km_measured"):
        merged[col] = grouped[col].agg(all_or_nan).reindex(merged.index)
    merged["km_source"] = grouped["km_source"].agg(source_of).reindex(merged.index)
    merged[MERGED_IDS_COLUMN] = grouped["leg_id"].agg(lambda s: ";".join(str(int(v)) for v in s)).reindex(merged.index)
    merged = merged.sort_values(["truck", "start"], kind="mergesort").reset_index(drop=True)

    sizes = grouped.size()
    report = {
        "legs_before": int(len(out)),
        "legs_after": int(len(merged)),
        "joins": int(joins.sum()),
        "merged_legs": int((sizes > 1).sum()),
        "longest_chain_legs": int(sizes.max()) if len(sizes) else 0,
        "rule": {"sources": list(sources), "boundary_tz": boundary_tz, "max_gap_s": float(max_gap_s)},
    }
    return merged, parts, report


def merged_id_map(parts: pd.DataFrame) -> Dict:
    """{original leg_id: leg_id of the row it went into} from the parts of merge_midnight_legs."""
    return dict(zip(parts["leg_id"], parts["kept_id"]))


def merge_leg_rates(leg_kwh_per_km: Mapping, parts: pd.DataFrame, fallback_kwh_per_km: float) -> Dict:
    """
    kWh per km of every joined leg so that its energy equals the sum over its parts as if they
    had stayed apart: weighted by the measured km of the parts (by their duration when a part has
    no measured km), a part without its own rate takes ``fallback_kwh_per_km`` exactly as
    build_tracks_table would. Legs that were not joined keep their rate (or stay without one).
    """
    out = dict(leg_kwh_per_km)
    for kept, g in parts.groupby("kept_id"):
        if len(g) < 2:
            continue
        weights = g["km_measured"] if g["km_measured"].notna().all() else g["dur_h"]
        weights = weights.to_numpy(dtype=float)
        rates = np.array([float(leg_kwh_per_km.get(i, fallback_kwh_per_km)) for i in g["leg_id"]])
        for i in g["leg_id"]:
            out.pop(i, None)
        if weights.sum() > 0:
            out[kept] = float((weights * rates).sum() / weights.sum())
        else:
            out[kept] = float(rates.mean())
    return out


# --------------------------------------------------------------------------- 2. fleet


def fleet_statistics(legs: pd.DataFrame) -> pd.DataFrame:
    """Per truck: operating days, nights at the depot (the last leg of the operating day
    ends at the depot), night share and weekend share (Friday and Saturday operating days
    that end at the depot), as in scripts/telematics_depot_c_analysis.py."""
    last = legs.sort_values("start").groupby(["truck", "date"]).tail(1)
    weekday = pd.to_datetime(pd.Series(last["date"].to_numpy())).dt.day_of_week.to_numpy()
    last = last.assign(_wkend=np.isin(weekday, [4, 5]))
    stats = last.groupby("truck").agg(days=("date", "nunique"), nights_at_depot=("at_depot_end", "sum"))
    stats["night_share"] = stats["nights_at_depot"] / stats["days"]
    wk = last[last["_wkend"]].groupby("truck")["at_depot_end"].mean()
    stats["weekend_share"] = wk.reindex(stats.index).fillna(0.0)
    return stats.reset_index()


def select_fleet(
    stats: pd.DataFrame,
    mode: str,
    *,
    home_base_min_night_share: Optional[float] = None,
    home_base_min_weekend_share: Optional[float] = None,
    strict_min_night_share: Optional[float] = None,
) -> List[str]:
    """Trucks of the fleet for D91 Frage 1, sorted. The thresholds are the option
    definitions of D91 and are passed in, never defaulted."""
    if mode not in FLEET_MODES:
        raise ValueError(f"fleet mode must be one of {FLEET_MODES}, got {mode!r}")
    if mode == "all":
        keep = stats
    elif mode == "home_base":
        if home_base_min_night_share is None or home_base_min_weekend_share is None:
            raise ValueError("fleet mode home_base needs both thresholds")
        keep = stats[
            (stats["night_share"] >= home_base_min_night_share)
            & (stats["weekend_share"] >= home_base_min_weekend_share)
        ]
    else:
        if strict_min_night_share is None:
            raise ValueError("fleet mode strict needs strict_min_night_share")
        keep = stats[stats["night_share"] >= strict_min_night_share]
    return sorted(keep["truck"].astype(str).tolist())


# --------------------------------------------------------------------------- 3. distances


def resolve_distances(
    legs: pd.DataFrame, method: str, *, min_calibration_legs: Optional[int] = None, min_calibration_h: float = 0.0
) -> Tuple[pd.DataFrame, dict]:
    """
    km per leg in column ``km`` with ``km_source``.

    measured_only : every leg must have a measured km, else ValueError (counts given).
    duration_model: D91 Frage 3 (b). km = leg duration x the truck's km per leg hour,
                    calibrated on its measured legs (sum km / sum h). A truck with fewer
                    than min_calibration_legs measured legs takes the ratio of all measured
                    legs of the same logger source (a logger leg is a whole shift with
                    its stops, an LOGGER leg a driving stretch, the ratios differ).
    typical_leg   : D91 Frage 3 (c). km = mean measured km per leg of the truck, same
                    fallback rule.

    Calibration uses measured legs of at least min_calibration_h hours (very short legs
    carry GPS noise). Returns (legs, calibration report).
    """
    if method not in DISTANCE_METHODS:
        raise ValueError(f"distance method must be one of {DISTANCE_METHODS}, got {method!r}")
    out = legs.copy()
    out["km"] = out["km_measured"]
    missing = out["km"].isna()
    report = {
        "method": method,
        "legs": int(len(out)),
        "legs_measured": int((~missing).sum()),
        "legs_imputed": 0,
        "trucks_on_fallback": [],
    }
    if not missing.any():
        return out, report
    if method == "measured_only":
        per_truck = out[missing].groupby("truck").size().to_dict()
        raise ValueError(
            f"{int(missing.sum())} leg(s) have no measured km (distance method measured_only), per truck {per_truck}"
        )
    if min_calibration_legs is None:
        raise ValueError(f"distance method {method} needs min_calibration_legs")

    calib = out[~missing & (out["dur_h"] >= float(min_calibration_h))]
    if method == "duration_model":

        def ratio(g):
            h = g["dur_h"].sum()
            return g["km_measured"].sum() / h if h > 0 else np.nan

        source_label = "imputed_duration"
    else:

        def ratio(g):
            return g["km_measured"].mean()

        source_label = "imputed_typical"

    by_truck = {t: (len(g), ratio(g)) for t, g in calib.groupby("truck")}
    by_source = {s: ratio(g) for s, g in calib.groupby("source")}
    values = np.full(len(out), np.nan)
    fallback = set()
    for pos in np.flatnonzero(missing.to_numpy()):
        row = out.iloc[pos]
        n, r = by_truck.get(row["truck"], (0, np.nan))
        if n < int(min_calibration_legs) or not np.isfinite(r):
            r = by_source.get(row["source"], np.nan)
            fallback.add(row["truck"])
        if not np.isfinite(r):
            raise ValueError(
                f"leg {row['leg_id']}: no calibration for truck {row['truck']} "
                f"or source {row['source']}, no value is invented"
            )
        values[pos] = r * row["dur_h"] if method == "duration_model" else r
    out.loc[missing, "km"] = values[missing.to_numpy()]
    out.loc[missing, "km_source"] = source_label
    report.update(
        {
            "legs_imputed": int(missing.sum()),
            "trucks_on_fallback": sorted(fallback),
            "calibration_legs": int(len(calib)),
            "min_calibration_legs": int(min_calibration_legs),
            "min_calibration_h": float(min_calibration_h),
            "ratio_unit": "km per leg hour" if method == "duration_model" else "km per leg",
            "ratio_by_source": {str(k): float(v) for k, v in by_source.items()},
        }
    )
    return out, report


# --------------------------------------------------------------------------- 4. segmentation


def segment_leg(
    points: pd.DataFrame,
    leg_start: pd.Timestamp,
    leg_end: pd.Timestamp,
    *,
    min_stop_s: float,
    stationary_speed_kmh: float,
    max_step_km: float,
    depot: Optional[Depot] = None,
) -> List[dict]:
    """
    Driving segments of one leg from its GPS points (columns t_ms, lat, lon).

    An interval between two consecutive points is stationary if its mean speed is below
    stationary_speed_kmh (a gap in the series with no displacement is stationary, the
    loggers mostly stop recording while parked). Consecutive stationary intervals form a
    stop, a stop of at least min_stop_s seconds splits the leg. Step km follow the telematics
    analysis: steps of max_step_km or more count 0 km (GPS jumps).

    Returns segments [{start, end, gps_km, ends_at_depot}] covering [leg_start, leg_end]
    without the stops. One segment (the whole leg) if there is no stop. ends_at_depot is
    True if the stop after the segment lies inside the depot circle, None for the last
    segment (decided by the leg end).
    """
    leg_start, leg_end = pd.Timestamp(leg_start), pd.Timestamp(leg_end)
    whole = [{"start": leg_start, "end": leg_end, "gps_km": np.nan, "ends_at_depot": None}]
    if points is None or len(points) < 2:
        return whole
    p = points.sort_values("t_ms")
    t = p["t_ms"].to_numpy(dtype=np.int64)
    lat, lon = p["lat"].to_numpy(dtype=float), p["lon"].to_numpy(dtype=float)
    step = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt_h = np.diff(t) / 3.6e6
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt_h > 0, step / dt_h, 0.0)
    stationary = speed < float(stationary_speed_kmh)
    km = np.where(step < float(max_step_km), step, 0.0)
    total_km = float(km.sum())

    stops = []  # (i0, i1): points i0..i1 stationary run
    i = 0
    n = len(stationary)
    while i < n:
        if stationary[i]:
            j = i
            while j + 1 < n and stationary[j + 1]:
                j += 1
            if (t[j + 1] - t[i]) / 1000.0 >= float(min_stop_s):
                stops.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    if not stops:
        whole[0]["gps_km"] = total_km
        return whole

    def to_ts(ms):
        return pd.Timestamp(int(ms), unit="ms", tz="UTC")

    segments = []
    seg_start_ts, seg_first_point = leg_start, 0
    for a, b in stops:
        stop_start, stop_end = max(to_ts(t[a]), leg_start), min(to_ts(t[b]), leg_end)
        if stop_end <= stop_start:
            continue
        at_depot = bool(depot.contains([lat[a]], [lon[a]])[0]) if depot is not None else False
        segments.append(
            {
                "start": seg_start_ts,
                "end": stop_start,
                "gps_km": float(km[seg_first_point:a].sum()),
                "ends_at_depot": at_depot,
                "stop_lat": float(lat[a]),
                "stop_lon": float(lon[a]),
            }
        )  # review 2 M6, read only with a classifier
        seg_start_ts, seg_first_point = stop_end, b
    segments.append(
        {"start": seg_start_ts, "end": leg_end, "gps_km": float(km[seg_first_point:].sum()), "ends_at_depot": None}
    )
    return [s for s in segments if s["end"] >= s["start"]]


def build_tracks_table(
    legs: pd.DataFrame,
    *,
    energy_kwh_per_km: float,
    points: Optional[pd.DataFrame] = None,
    min_stop_h: Optional[float] = None,
    stationary_speed_kmh: Optional[float] = None,
    max_step_km: Optional[float] = None,
    depot: Optional[Depot] = None,
    zero_legs: Iterable = (),
    leg_kwh_per_km: Optional[Mapping] = None,
    stop_classifier=None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Tracks table in the schema bev_log_builder reads: vehicle_id, start_time, stop_time,
    distance_km, energy_consumption_kwh_cleaned, home_base (plus leg_id, km_source).

    legs must carry ``km`` (resolve_distances). With points (t_ms, lat, lon, leg_id) and
    min_stop_h, legs with points are split by segment_leg and their km are spread over the
    segments by GPS km (by duration if the GPS km are zero). zero_legs (leg ids) keep
    their time but get 0 km and 0 kWh (D91 Frage 2 (b)).

    leg_kwh_per_km ({leg_id: kWh/km}, optional) gives a leg its own energy per km, e.g. from
    the longitudinal model of D92 (c) (tandem.electrify.uk_depot_c). Legs
    not in it take energy_kwh_per_km.
    """
    if (
        energy_kwh_per_km is None
        or isinstance(energy_kwh_per_km, str)
        or not np.isfinite(energy_kwh_per_km)
        or energy_kwh_per_km <= 0
    ):
        raise ValueError(
            f"energy_kwh_per_km must be a number > 0, got {energy_kwh_per_km!r}; no value is invented (TODO(param))"
        )
    per_leg = dict(leg_kwh_per_km or {})
    bad = {k: v for k, v in per_leg.items() if not np.isfinite(v) or v <= 0}
    if bad:
        raise ValueError(f"leg_kwh_per_km must be > 0 for every leg, got {len(bad)} invalid value(s)")
    if legs["km"].isna().any():
        raise ValueError("legs without km, run resolve_distances first")
    split = points is not None and min_stop_h is not None
    if split and (stationary_speed_kmh is None or max_step_km is None):
        raise ValueError("segmentation needs stationary_speed_kmh and max_step_km")
    by_leg = {k: g for k, g in points.groupby("leg_id")} if split else {}
    zero_legs = set(zero_legs)

    rows = []
    n_split_legs = n_stops = 0
    for leg in legs.itertuples(index=False):
        segs = None
        if split and leg.leg_id in by_leg:
            segs = segment_leg(
                by_leg[leg.leg_id],
                leg.start,
                leg.end,
                min_stop_s=float(min_stop_h) * 3600.0,
                stationary_speed_kmh=stationary_speed_kmh,
                max_step_km=max_step_km,
                depot=depot,
            )
            if len(segs) > 1:
                n_split_legs += 1
                n_stops += len(segs) - 1
        if segs is None or len(segs) <= 1:
            segs = [{"start": leg.start, "end": leg.end, "gps_km": np.nan, "ends_at_depot": None}]
        gps = np.array([s["gps_km"] for s in segs], dtype=float)
        dur = np.array([(s["end"] - s["start"]).total_seconds() for s in segs], dtype=float)
        if len(segs) > 1 and np.nansum(gps) > 0:
            weights = np.nan_to_num(gps) / np.nansum(gps)
        elif dur.sum() > 0:
            weights = dur / dur.sum()
        else:
            weights = np.full(len(segs), 1.0 / len(segs))
        zero = leg.leg_id in zero_legs
        leg_km = 0.0 if zero else float(leg.km)
        leg_rate = float(per_leg.get(leg.leg_id, energy_kwh_per_km))
        for s, w in zip(segs, weights):
            km = leg_km * w
            ends_at_depot = bool(leg.at_depot_end) if s["ends_at_depot"] is None else s["ends_at_depot"]
            row = {
                "vehicle_id": leg.truck,
                "start_time": s["start"],
                "stop_time": s["end"],
                "distance_km": km,
                "energy_consumption_kwh_cleaned": km * leg_rate,
                "home_base": ends_at_depot,
                "leg_id": leg.leg_id,
                "km_source": "zeroed_depot_days_only" if zero else leg.km_source,
            }
            if stop_classifier is not None:
                # review 2 M6: location flags of the stop after this track, inner stops from the GPS point where the
                # stop begins, the last stop of a leg from the leg's end position
                lat = s.get("stop_lat", getattr(leg, "end_lat", None))
                lon = s.get("stop_lon", getattr(leg, "end_lon", None))
                row.update(stop_classifier(lat, lon))
            rows.append(row)
    columns = [
        "vehicle_id",
        "start_time",
        "stop_time",
        "distance_km",
        "energy_consumption_kwh_cleaned",
        "home_base",
        "leg_id",
        "km_source",
    ]
    if stop_classifier is not None:
        columns += ["rest_area", "service_area_fuel"]
    tracks = pd.DataFrame(rows, columns=columns)
    report = {
        "rows": int(len(tracks)),
        "legs": int(len(legs)),
        "legs_split_at_gps_stops": n_split_legs,
        "gps_stops_inside_legs": n_stops,
        "legs_zeroed": int(len(zero_legs & set(legs["leg_id"]))),
    }
    return tracks, report


# --------------------------------------------------------------------------- 5. D91 Frage 2 (b)


def depot_day_legs(legs: pd.DataFrame) -> Tuple[set, set]:
    """(legs of depot days, legs of tramping days). A depot day is an operating day whose
    first leg starts and whose last leg ends at the depot."""
    depot, tramp = set(), set()
    for _, g in legs.sort_values("start").groupby(["truck", "date"]):
        ok = bool(g["at_depot_start"].iloc[0]) and bool(g["at_depot_end"].iloc[-1])
        (depot if ok else tramp).update(g["leg_id"].tolist())
    return depot, tramp


# --------------------------------------------------------------------------- 6. infrastructure


@dataclass(frozen=True)
class _Location:
    channel: str
    is_external: bool = True


@dataclass(frozen=True)
class PublicCharging:
    """Duck type of tandem.plan.config_loader.ChargingInfrastructure with the three
    attributes bev_log_builder reads (name, locations, min_stop_h). Prices and depot power
    are not needed to build a log and are therefore not carried."""

    name: str
    min_stop_h: float
    locations: Dict[str, _Location] = field(default_factory=dict)


def public_dc_infrastructure(min_stop_h, name: str = "uk_public_dc", motorway_only: bool = False) -> PublicCharging:
    """Every away stop of at least min_stop_h is a DC opportunity (D34, D37). All away
    stops are class 'other' (no map flags in telematics), the motorway and site entries only keep
    the mapping complete. motorway_only (review 2 M6, as configs/infrastructure/public_dc_motorway_<depot>.yaml in DE):
    DC only at stops of class 'motorway', which needs the OSM flags of tandem.prepare.uk_depot_c.stop_locations, and
    no charging at 'site' and 'other' (channel none, not external, so bev_log_builder skips them)."""
    if min_stop_h is None or isinstance(min_stop_h, str):
        raise ValueError(f"min_stop_h is {min_stop_h!r}; no value is invented")
    loc = _Location("dc")
    if motorway_only:
        none = _Location("none", is_external=False)
        return PublicCharging(
            name=name, min_stop_h=float(min_stop_h), locations={"motorway": loc, "site": none, "other": none}
        )
    return PublicCharging(
        name=name, min_stop_h=float(min_stop_h), locations={"motorway": loc, "site": loc, "other": loc}
    )


# --------------------------------------------------------------------------- statistics


def day_coverage(legs: pd.DataFrame) -> dict:
    """Share of truck operating days whose legs all have a measured km."""
    measured = legs["km_source"].isin(["odometer", "gps"])
    days = legs.assign(_m=measured).groupby(["truck", "date"])["_m"].all()
    return {
        "truck_days": int(len(days)),
        "truck_days_fully_measured": int(days.sum()),
        "share_fully_measured": float(days.mean()) if len(days) else 0.0,
        "legs_by_source": {k: int(v) for k, v in legs["km_source"].value_counts().items()},
    }


def public_charging_lower_bound(log: pd.DataFrame, usable_wh: float) -> dict:
    """
    Days on which depot charging cannot be enough, a lower bound that needs no depot power:
    the state of charge is set to the full usable window at every step with depot share > 0
    (unlimited depot power), drawn down by consumption, and a day counts when it would fall
    below zero (then reset to full, as if charged publicly). Over driving days (local
    calendar days with consumption), per vehicle and pooled.
    """
    step_h = (log.index[1] - log.index[0]) / pd.Timedelta(hours=1)
    labels = list(dict.fromkeys(log.columns.get_level_values(0)))
    days = log.index.tz_localize(None).normalize() if log.index.tz is not None else log.index.normalize()
    failed_total = driving_total = 0
    per_vehicle = {}
    for v in labels:
        e = log[(v, "consumption")].to_numpy(dtype=float) * step_h
        share = (
            log[(v, "atbase_share")].to_numpy(dtype=float)
            if (v, "atbase_share") in log.columns
            else log[(v, "atbase")].to_numpy().astype(float)
        )
        soc = usable_wh
        failed = set()
        for k in range(len(e)):
            if share[k] > 0:
                soc = usable_wh
            soc -= e[k]
            if soc < 0:
                failed.add(days[k])
                soc = usable_wh
        driving = set(days[e > 0])
        per_vehicle[v] = {"driving_days": len(driving), "days_beyond_depot": len(failed)}
        failed_total += len(failed)
        driving_total += len(driving)
    return {
        "usable_wh": float(usable_wh),
        "driving_days": driving_total,
        "days_beyond_depot": failed_total,
        "share": failed_total / driving_total if driving_total else 0.0,
        "per_vehicle": per_vehicle,
    }
