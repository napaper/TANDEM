"""
Stage 1 of the generic chain (D186): raw telematics of any depot to the trip table ``trips.csv``.

Raw format (one CSV, gzip allowed, see DATA.md), one row per sample:

    vehicle_id    truck id, any text or number
    timestamp     ISO 8601 with UTC offset, e.g. 2025-03-03T05:30:00+01:00
    latitude      degrees WGS84
    longitude     degrees WGS84
    speed_kmh     speed of the vehicle bus or the logger, km/h (needed for stage 3, else derived from positions)
    altitude_m    altitude in m (needed for stage 3)
    odometer_km   optional, total distance of the truck in km

Sites (``raw/sites.csv``), one row per known place:

    site_id, latitude, longitude, radius_m, location_class   (location_class depot, motorway or site)

Steps, each a pure function on DataFrames:

1. ``read_raw`` and ``read_sites`` check the columns and parse the timestamps.
2. ``stationary_intervals``: an interval between two samples of a truck is standstill if the speed channel is
   below ``stationary_speed_kmh`` at both ends, and, for an interval longer than the largest gap of the model
   (``track_filter.max_gap_s``, a logging gap), the truck also did not move between the two positions. Without
   a speed channel the mean GPS speed over the interval decides (the segmentation rule of the UK depot chain).
3. ``segment_vehicle``: a run of standstill intervals of at least ``min_stop_h`` is a stop. The driving spans
   between stops are the trips. A trip starts at the last sample of a stop and ends at the first sample of
   the next stop, as the UK depot chain cuts its legs.
4. Distance per trip from the odometer when every sample of the trip carries one and it never decreases, else
   the sum of the GPS steps (haversine, steps faster than ``max_step_speed_m_s`` count 0 m, the jump rule of
   the Depot C chain).
5. ``classify_stops``: the position where the stop after a trip begins is matched against the sites. Inside the
   radius of a depot site the trip ends at the depot (home_base, D20), else the nearest site whose radius
   contains it gives the class (motorway: rest_area, site: industrial_area, D21), else the class is other.

The trip table has exactly the columns of ``TRIP_COLUMNS``, the schema ``bev_log_builder.build_bev_log`` reads
(examples/README.md "Trip table"). The energy column stays empty, stage 3 (``tandem.electrify.trips``) fills
it. Row i of the table is trip i, the key of the energy table of stage 3.

Parameters come from ``configs/preprocessing/telematics.yaml``, nothing is defaulted here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from tandem.prepare.bev_log_builder import DEPOT, ENERGY_COLUMN, MOTORWAY, OTHER, SITE

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "preprocessing" / "telematics.yaml"

RAW_REQUIRED = ("vehicle_id", "timestamp", "latitude", "longitude")
RAW_FOR_ENERGY = ("speed_kmh", "altitude_m")
RAW_OPTIONAL = ("odometer_km",)
RAW_COLUMNS = RAW_REQUIRED + RAW_FOR_ENERGY + RAW_OPTIONAL
SITE_COLUMNS = ("site_id", "latitude", "longitude", "radius_m", "location_class")
SITE_CLASSES = (DEPOT, MOTORWAY, SITE)
TRIP_COLUMNS = [
    "vehicle_id",
    "start_time",
    "stop_time",
    "distance_km",
    ENERGY_COLUMN,
    "home_base",
    "rest_area",
    "service_area_fuel",
    "industrial_area",
]
FLAGS_OF_CLASS = {
    DEPOT: {"home_base": True, "rest_area": False, "service_area_fuel": False, "industrial_area": False},
    MOTORWAY: {"home_base": False, "rest_area": True, "service_area_fuel": False, "industrial_area": False},
    SITE: {"home_base": False, "rest_area": False, "service_area_fuel": False, "industrial_area": True},
    OTHER: {"home_base": False, "rest_area": False, "service_area_fuel": False, "industrial_area": False},
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km, the formula of the UK depot chain (mean Earth radius 6371 km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class Segmentation:
    """Settings of the trip segmentation: minimum stop length in h, stationary speed in km/h, maximum
    step speed in m/s and the logging gap in s.
    """

    min_stop_h: float
    stationary_speed_kmh: float
    max_step_speed_m_s: float
    max_gap_s: float  # track_filter.max_gap_s of the model config, the logging gap


def _number(block: dict, key: str, where: str) -> float:
    value = block.get(key)
    if value is None or isinstance(value, bool) or (isinstance(value, str) and value.strip().startswith("TODO")):
        raise ValueError(f"{where}.{key} is {value!r}; no value is invented")
    return float(value)


def load_config(path: Optional[Path] = None) -> dict:
    """Read the preprocessing config YAML (default DEFAULT_CONFIG) as a dict, empty if the file is empty."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def model_config_path(cfg: dict) -> Path:
    """Path of the energy model config named in `cfg`, resolved against the repository root if relative."""
    p = Path(cfg["energy"]["model_config"])
    return p if p.is_absolute() else ROOT / p


def segmentation_from_config(cfg: dict) -> Segmentation:
    """Build the Segmentation from the segmentation block of `cfg` and the gap of the energy model config.

    Raises ValueError when a value is missing or still marked TODO.
    """
    from tandem.electrify.longitudinal import load_model_config

    block = cfg.get("segmentation") or {}
    model = load_model_config(model_config_path(cfg))
    return Segmentation(
        min_stop_h=_number(block, "min_stop_h", "segmentation"),
        stationary_speed_kmh=_number(block, "stationary_speed_kmh", "segmentation"),
        max_step_speed_m_s=_number(block, "max_step_speed_m_s", "segmentation"),
        max_gap_s=float(model.track_filter.max_gap_s),
    )


# --------------------------------------------------------------------------- reading


def read_raw(path, *, sort: bool = True) -> pd.DataFrame:
    """Raw samples with ``t`` (UTC timestamp) and ``t_s`` (seconds since epoch). Missing optional columns are
    added as NaN, a missing required column raises. ``sort`` orders by truck and time (stable)."""
    df = pd.read_csv(path, dtype={"vehicle_id": str})
    missing = [c for c in RAW_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"raw telematics {path}: missing column(s) {missing}, required are {list(RAW_REQUIRED)}")
    for c in RAW_FOR_ENERGY + RAW_OPTIONAL:
        if c not in df.columns:
            df[c] = np.nan
    naive = ~df["timestamp"].astype(str).str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True)
    if naive.any():
        raise ValueError(
            f"raw telematics {path}: {int(naive.sum())} timestamp(s) without UTC offset, e.g. "
            f"{df['timestamp'][naive].iloc[0]!r}. Local time is ambiguous, give ISO 8601 with offset"
        )
    df["t"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df["t_s"] = (df["t"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    for c in ("latitude", "longitude") + RAW_FOR_ENERGY + RAW_OPTIONAL:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if sort:
        df = df.sort_values(["vehicle_id", "t_s"], kind="mergesort").reset_index(drop=True)
    return df


def read_sites(path) -> pd.DataFrame:
    """Read and check the sites CSV: required columns, known location classes and positive radius_m."""
    sites = pd.read_csv(path, dtype={"site_id": str})
    missing = [c for c in SITE_COLUMNS if c not in sites.columns]
    if missing:
        raise ValueError(f"sites {path}: missing column(s) {missing}, required are {list(SITE_COLUMNS)}")
    sites["location_class"] = sites["location_class"].astype(str).str.strip().str.lower()
    bad = sorted(set(sites["location_class"]) - set(SITE_CLASSES))
    if bad:
        raise ValueError(f"sites {path}: unknown location_class {bad}, allowed {list(SITE_CLASSES)}")
    for c in ("latitude", "longitude", "radius_m"):
        sites[c] = pd.to_numeric(sites[c], errors="raise").astype(float)
    if (sites["radius_m"] <= 0).any():
        raise ValueError(f"sites {path}: radius_m must be > 0")
    return sites


def vehicle_ids_sorted(ids) -> list:
    """Truck ids as text, in numeric order when all are whole numbers, else in text order. Position i becomes
    the model id bev<i> (bev_log_builder.model_vehicle_label)."""
    ids = [str(x) for x in dict.fromkeys(ids)]
    if all(x.strip().isdigit() for x in ids):
        return sorted(ids, key=int)
    return sorted(ids)


# --------------------------------------------------------------------------- distance


def step_m(lat: np.ndarray, lon: np.ndarray, t_s: np.ndarray, max_step_speed_m_s: float) -> np.ndarray:
    """GPS distance of every step in m (length n - 1), steps faster than max_step_speed_m_s count 0 m."""
    if len(lat) < 2:
        return np.zeros(0)
    d = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:]) * 1000.0
    d = np.nan_to_num(d, nan=0.0)
    dt = np.diff(t_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        fast = np.where(dt > 0, d / dt, np.inf) > max_step_speed_m_s
    return np.where(fast & (d > 0), 0.0, d)


def odometer_usable(odo: np.ndarray) -> bool:
    """An odometer series counts if every value is present and it never decreases."""
    return len(odo) >= 2 and bool(np.isfinite(odo).all()) and bool((np.diff(odo) >= 0).all())


def cumulative_km(samples: pd.DataFrame, max_step_speed_m_s: float) -> Tuple[np.ndarray, str]:
    """Distance from the first sample in km per sample and its source ("odometer" or "gps")."""
    odo = samples["odometer_km"].to_numpy(dtype=float)
    if odometer_usable(odo):
        return odo - odo[0], "odometer"
    steps = step_m(
        samples["latitude"].to_numpy(dtype=float),
        samples["longitude"].to_numpy(dtype=float),
        samples["t_s"].to_numpy(dtype=float),
        max_step_speed_m_s,
    )
    return np.concatenate([[0.0], np.cumsum(steps)]) / 1000.0, "gps"


# --------------------------------------------------------------------------- segmentation


def stationary_intervals(samples: pd.DataFrame, seg: Segmentation) -> np.ndarray:
    """Standstill flag per interval between consecutive samples of one truck (module doc, step 2)."""
    t = samples["t_s"].to_numpy(dtype=float)
    if len(t) < 2:
        return np.zeros(0, dtype=bool)
    dt = np.diff(t)
    steps = step_m(
        samples["latitude"].to_numpy(dtype=float), samples["longitude"].to_numpy(dtype=float), t, seg.max_step_speed_m_s
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        gps_kmh = np.where(dt > 0, steps / dt * 3.6, 0.0)
    gps_still = gps_kmh < seg.stationary_speed_kmh
    v = samples["speed_kmh"].to_numpy(dtype=float)
    has_speed = np.isfinite(v[:-1]) & np.isfinite(v[1:])
    speed_still = np.fmax(v[:-1], v[1:]) < seg.stationary_speed_kmh
    long_gap = dt > seg.max_gap_s
    by_speed = speed_still & np.where(long_gap, gps_still, True)
    return np.where(has_speed, by_speed, gps_still)


def segment_vehicle(samples: pd.DataFrame, seg: Segmentation) -> List[Tuple[int, int]]:
    """Trips of one truck as (first sample, last sample) index pairs into ``samples`` (module doc, step 3)."""
    n = len(samples)
    if n < 2:
        return []
    t = samples["t_s"].to_numpy(dtype=float)
    still = stationary_intervals(samples, seg)
    min_stop_s = seg.min_stop_h * 3600.0
    stops = []  # (first sample, last sample) of every stop
    i = 0
    while i < n - 1:
        if still[i]:
            j = i
            while j + 1 < n - 1 and still[j + 1]:
                j += 1
            if t[j + 1] - t[i] >= min_stop_s:
                stops.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    trips = []
    first = 0
    for a, b in stops:
        if a > first:
            trips.append((first, a))
        first = b
    if first < n - 1:
        trips.append((first, n - 1))
    return trips


# --------------------------------------------------------------------------- stop classes


def classify_position(lat: float, lon: float, sites: Optional[pd.DataFrame]) -> Tuple[str, Optional[str]]:
    """Location class and site id of a position (module doc, step 5)."""
    if sites is None or sites.empty or not (np.isfinite(lat) and np.isfinite(lon)):
        return OTHER, None
    d = (
        haversine_km(
            np.full(len(sites), lat),
            np.full(len(sites), lon),
            sites["latitude"].to_numpy(),
            sites["longitude"].to_numpy(),
        )
        * 1000.0
    )
    inside = d <= sites["radius_m"].to_numpy()
    if not inside.any():
        return OTHER, None
    cls = sites["location_class"].to_numpy()
    depot = inside & (cls == DEPOT)
    pick = depot if depot.any() else inside
    k = int(np.flatnonzero(pick)[np.argmin(d[pick])])
    return str(cls[k]), str(sites["site_id"].iloc[k])


# --------------------------------------------------------------------------- trip table


def build_trips(
    raw: pd.DataFrame, sites: Optional[pd.DataFrame], seg: Segmentation, tz: str
) -> Tuple[pd.DataFrame, dict]:
    """Trip table (``TRIP_COLUMNS``) and per-truck counts from sorted raw samples (``read_raw``)."""
    rows = []
    per_truck: Dict[str, dict] = {}
    for vid in vehicle_ids_sorted(raw["vehicle_id"].unique()):
        g = raw[raw["vehicle_id"] == vid].reset_index(drop=True)
        cum_all, _ = cumulative_km(g.assign(odometer_km=np.nan), seg.max_step_speed_m_s)
        stats = {
            "trips": 0,
            "km": 0.0,
            "km_source": {"odometer": 0, "gps": 0},
            "dropped_zero_km": 0,
            "stops_by_class": {c: 0 for c in (DEPOT, MOTORWAY, SITE, OTHER)},
        }
        for a, b in segment_vehicle(g, seg):
            part = g.iloc[a : b + 1]
            odo = part["odometer_km"].to_numpy(dtype=float)
            if odometer_usable(odo):
                km, source = float(odo[-1] - odo[0]), "odometer"
            else:
                km, source = float(cum_all[b] - cum_all[a]), "gps"
            if km <= 0:
                stats["dropped_zero_km"] += 1
                continue
            cls, _site = classify_position(float(g["latitude"].iat[b]), float(g["longitude"].iat[b]), sites)
            stats["trips"] += 1
            stats["km"] += km
            stats["km_source"][source] += 1
            stats["stops_by_class"][cls] += 1
            rows.append(
                {
                    "vehicle_id": vid,
                    "start_time": g["t"].iat[a].tz_convert(tz).isoformat(),
                    "stop_time": g["t"].iat[b].tz_convert(tz).isoformat(),
                    "distance_km": round(km, 3),
                    ENERGY_COLUMN: np.nan,
                    **FLAGS_OF_CLASS[cls],
                }
            )
        stats["km"] = round(stats["km"], 3)
        per_truck[str(vid)] = stats
    trips = pd.DataFrame(rows, columns=TRIP_COLUMNS)
    return trips, per_truck


# --------------------------------------------------------------------------- report


def observed_window(raw: pd.DataFrame, tz: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Local midnight of the first sample day to local midnight after the last sample day."""
    first = raw["t"].min().tz_convert(tz)
    last = raw["t"].max().tz_convert(tz)
    start = pd.Timestamp(first.date()).tz_localize(tz)
    end = pd.Timestamp(last.date() + pd.Timedelta(days=1)).tz_localize(tz)
    return start, end


def window_from_settings(settings: dict, tz: str) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """``observed_window: {start, end}`` of depot.yaml (local dates, end exclusive), None if not set."""
    ow = (settings or {}).get("observed_window")
    if not ow:
        return None
    start = pd.Timestamp(str(ow["start"])).tz_localize(tz)
    end = pd.Timestamp(str(ow["end"])).tz_localize(tz)
    if end <= start:
        raise ValueError(f"observed_window: end {end.date()} must lie after start {start.date()}")
    return start, end


def whole_weeks(start, end, tz: str) -> int:
    """Number of whole weeks between `start` and `end` in timezone `tz`, 0 if none fit."""
    from tandem.prepare.year_profile import whole_week_starts

    try:
        return len(whole_week_starts(start, end, tz))
    except ValueError:
        return 0


def calendar_weeks(local_times: pd.Series) -> int:
    """Number of distinct calendar weeks (Monday to Sunday, local time) with at least one sample."""
    if local_times.empty:
        return 0
    days = pd.to_datetime(local_times.dt.date.unique())
    return int(pd.Series(days - pd.to_timedelta(days.day_of_week, unit="D")).nunique())


def sampling_stats(raw: pd.DataFrame, max_gap_s: float) -> dict:
    """Distribution of the sample interval over all trucks (intervals inside a truck's series)."""
    dts = []
    for _, g in raw.groupby("vehicle_id", sort=False):
        dts.append(np.diff(g["t_s"].to_numpy(dtype=float)))
    dt = np.concatenate(dts) if dts else np.zeros(0)
    if dt.size == 0:
        return {"intervals": 0}
    q = np.percentile(dt, [5, 50, 95])
    return {
        "intervals": int(dt.size),
        "p5_s": float(q[0]),
        "median_s": float(q[1]),
        "p95_s": float(q[2]),
        "share_above_max_gap": float(np.mean(dt > max_gap_s)),
        "max_gap_s": max_gap_s,
    }


def gap_share_in_trips(raw: pd.DataFrame, trips: pd.DataFrame, max_gap_s: float) -> dict:
    """Share of driving time (inside trips) that lies in sample intervals longer than max_gap_s, and the share
    of trips with at least one such interval."""
    total = gap = 0.0
    n_with = 0
    by_vid = {str(v): g for v, g in raw.groupby("vehicle_id", sort=False)}
    for row in trips.itertuples(index=False):
        g = by_vid[str(row.vehicle_id)]
        t = g["t_s"].to_numpy(dtype=float)
        a = pd.Timestamp(row.start_time).timestamp()
        b = pd.Timestamp(row.stop_time).timestamp()
        lo, hi = np.searchsorted(t, a, "left"), np.searchsorted(t, b, "right")
        dt = np.diff(t[lo:hi])
        total += float(dt.sum())
        big = dt[dt > max_gap_s]
        gap += float(big.sum())
        n_with += int(big.size > 0)
    return {
        "time_share_in_gaps": (gap / total) if total > 0 else 0.0,
        "trips_with_gap": n_with,
        "trips": int(len(trips)),
        "max_gap_s": max_gap_s,
    }


def prepare_report(
    raw: pd.DataFrame, trips: pd.DataFrame, per_truck: dict, seg: Segmentation, tz: str, obs: Optional[Tuple] = None
) -> dict:
    """Summary of a segmentation run as a dict: settings, observed window, totals, sampling and gap
    statistics, and per-truck sample statistics.
    """
    source = "depot.yaml observed_window" if obs is not None else "first to last sample day"
    start, end = obs if obs is not None else observed_window(raw, tz)
    trucks = {}
    for vid, stats in per_truck.items():
        g = raw[raw["vehicle_id"] == vid]
        local = g["t"].dt.tz_convert(tz)
        trucks[vid] = {
            "samples": int(len(g)),
            "days_with_samples": int(local.dt.date.nunique()),
            "calendar_weeks_with_samples": calendar_weeks(local),
            "first_sample": g["t"].min().tz_convert(tz).isoformat(),
            "last_sample": g["t"].max().tz_convert(tz).isoformat(),
            **stats,
        }
    return {
        "method": "src/tandem/prepare/telematics.py (D186), configs/preprocessing/telematics.yaml",
        "settings": {
            "min_stop_h": seg.min_stop_h,
            "stationary_speed_kmh": seg.stationary_speed_kmh,
            "max_step_speed_m_s": seg.max_step_speed_m_s,
            "max_gap_s": seg.max_gap_s,
            "timezone": tz,
        },
        "observed_window": {
            "start": start.isoformat(),
            "end_exclusive": end.isoformat(),
            "whole_weeks": whole_weeks(start, end, tz),
            "source": source,
        },
        "trucks": len(per_truck),
        "trips": int(len(trips)),
        "km": round(float(trips["distance_km"].sum()), 3) if len(trips) else 0.0,
        "sampling": sampling_stats(raw, seg.max_gap_s),
        "gaps_in_trips": gap_share_in_trips(raw, trips, seg.max_gap_s),
        "per_truck": trucks,
    }


def write_trips(trips: pd.DataFrame, path: Path) -> Path:
    """Write the trip table as CSV with LF line endings, creating the parent folder. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trips.to_csv(path, index=False, lineterminator="\n")
    return path


def write_json(data: dict, path: Path) -> Path:
    """Write `data` as indented ASCII JSON with LF line endings, creating the parent folder. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    return path


def run(
    raw_path: Path,
    sites_path: Optional[Path],
    tz: str,
    out_dir: Path,
    config: Optional[Path] = None,
    obs: Optional[Tuple] = None,
) -> dict:
    """Read, segment and write ``trips.csv`` and ``prepare_report.json`` into out_dir. Returns the report."""
    cfg = load_config(config)
    seg = segmentation_from_config(cfg)
    raw = read_raw(raw_path)
    sites = read_sites(sites_path) if sites_path is not None and Path(sites_path).exists() else None
    trips, per_truck = build_trips(raw, sites, seg, tz)
    report = prepare_report(raw, trips, per_truck, seg, tz, obs)
    report["inputs"] = {"raw": Path(raw_path).name, "sites": Path(sites_path).name if sites is not None else None}
    write_trips(trips, Path(out_dir) / "trips.csv")
    write_json(report, Path(out_dir) / "prepare_report.json")
    return report
