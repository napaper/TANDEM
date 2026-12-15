"""
Energy per leg of Depot C (UK) from the cached GPS tracks with the longitudinal model of the eTransportation feasibility
study (D92 (c)).

    python -m tandem.electrify.uk_depot_c \
        --config configs/preprocessing/uk_depot_c.yaml

Reads only files already in the local telematics cache (``data/uk/cache/raw``, one gzip body per
``/legs/<id>/data?include=2`` request, the key of ``scripts.telematics_depot_c_analysis.CachedTelematics``).
No network, no telematics request, ``scripts.telematics_readonly`` is not imported. Writes one row per leg
to ``energy.longitudinal.leg_energy`` (under ``data/processed``, not in git). Counts only on
stdout, never coordinates.

Resolution. The method of the feasibility study works on 1 Hz series (M31_CreateTracks.py:34, the step of
1 s is hard coded in :60 and :76, the altitude filter window of 291 samples is 291 s). The
cache holds the raw 1 Hz telematics series, so the raw series is used, not the 10 s thinning of
``tracks_10s.csv.gz``.

Preparation before the profile step of the feasibility study (``tandem.electrify.longitudinal``):

1. Points of type 2 inside the UK box of ``parse_track`` (scripts/telematics_depot_c_analysis.py).
2. Step distance by haversine. A step faster than ``max_step_speed_m_s`` counts 0 m (GPS
   jump, the speed analogue of the 5 km step rule of ``parse_track``). Method choice.
3. Split into pieces at gaps longer than ``track_filter.max_gap_s`` (30 s, the gap rule of
   the feasibility study, energy_sim_functions.py:99). The loggers stop recording while parked, the gaps
   carry well under 1 percent of the distance.
4. Each piece on a 1 s grid: cumulative distance and altitude linearly interpolated. Speed
   = distance over a centred baseline of ``speed_baseline_s`` seconds. The feasibility study had a speed
   channel from the database, telematics has positions only, and the 1 s position differences jitter
   (timestamp jitter, 1 s speeds far above the 90 km/h limiter while 60 s means stop at it).
   Method choice, sensitivity in docs/parameters_matrix.csv.
5. Optional running median of the altitude (``altitude_median_s``, 1 = off, the feasibility
   study has none). Then exactly the steps of the feasibility study: altitude Savitzky-Golay filter, slope, standstill
   rule, 1 m grid, speed filter, energy.

Pieces of at most ``track_filter.min_track_km`` are not simulated (the feasibility study simulates
tracks longer than 5 km, energy_sim_functions.py:222), as are pieces its rules
skip (mostly standstill, shorter than a filter window). The leg value is the sum of the
energy of the simulated pieces over their distance. The feasibility study fills tracks without a value
with the mean kWh per km of the simulated tracks (energy_sim_functions.py:310), the chain
does the same with the mean over simulated pieces (``fleet_fallback_kwh_per_km``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import yaml

from tandem.electrify import longitudinal as lon

ROOT = Path(__file__).resolve().parents[3]
LEG_ENERGY_COLUMNS = [
    "leg_id",
    "truck",
    "source",
    "status",
    "n_points",
    "pieces",
    "pieces_ok",
    "pieces_short",
    "pieces_standstill",
    "pieces_filter",
    "km_track",
    "km_ok",
    "energy_kwh_ok",
    "kwh_per_km",
    "sum_piece_kwh_per_km",
]


@dataclass(frozen=True)
class GpsPreparation:
    """Settings of the GPS preparation before the longitudinal model (box, jump speed, smoothing windows)."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    max_step_speed_m_s: float
    retime_min_gap_s: float
    speed_baseline_s: float
    altitude_median_s: int


def gps_preparation_from_dict(raw: dict) -> GpsPreparation:
    """Build GpsPreparation from the config mapping, every key required.

    Raises ValueError for a missing or TODO value, an even or non-positive altitude window, or a speed
    baseline below 1 s.
    """
    out = {}
    for key in GpsPreparation.__dataclass_fields__:
        if key not in raw or raw[key] is None or (isinstance(raw[key], str) and raw[key].startswith("TODO")):
            raise ValueError(f"gps_preparation.{key} is missing or TODO, no value is invented")
        out[key] = int(raw[key]) if key == "altitude_median_s" else float(raw[key])
    if out["altitude_median_s"] < 1 or out["altitude_median_s"] % 2 == 0:
        raise ValueError("gps_preparation.altitude_median_s must be an odd integer >= 1 (1 = off)")
    if out["speed_baseline_s"] < 1:
        raise ValueError("gps_preparation.speed_baseline_s must be >= 1 s")
    return GpsPreparation(**out)


# --------------------------------------------------------------------------- cache access


def cache_file(cache_dir: Path, leg_id: int) -> Path:
    """File of the cached ``/legs/<id>/data?include=2`` body, same key as CachedTelematics._file."""
    key = json.dumps([f"/legs/{int(leg_id)}/data", {"include": "2"}], sort_keys=True)
    return Path(cache_dir) / (hashlib.sha1(key.encode()).hexdigest() + ".gz")


def parse_raw_points(body: str) -> pd.DataFrame:
    """Type 2 rows of an telematics data body (t_ms, type, lon, lat, alt, ...) at full resolution."""
    rows = []
    for line in body.splitlines():
        parts = line.split(",")
        if len(parts) >= 5 and parts[1] == "2":
            try:
                rows.append((int(parts[0]), float(parts[3]), float(parts[2]), float(parts[4]) if parts[4] else np.nan))
            except ValueError:
                continue
    df = pd.DataFrame(rows, columns=["t_ms", "lat", "lon", "alt_m"])
    return df.sort_values("t_ms", kind="mergesort").drop_duplicates("t_ms").reset_index(drop=True)


def read_cached_points(cache_dir: Path, leg_id: int) -> Optional[pd.DataFrame]:
    """Read the cached raw points of one leg, or None when the leg has no cache file."""
    f = cache_file(cache_dir, leg_id)
    if not f.exists():
        return None
    return parse_raw_points(gzip.decompress(f.read_bytes()).decode("utf-8"))


# --------------------------------------------------------------------------- preparation


def _haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(a))


def retime_between_gaps(t_s: np.ndarray, min_gap_s: float) -> np.ndarray:
    """Spread the time of every block between two timestamp gaps evenly over its samples.

    The telematics series stamp the points at 1 s and insert a longer step at a regular interval
    (for the logger loggers 19 steps of 1 s and one of 5 to 8 s per 20 points) while that
    longer step carries the displacement of a single sample. The positions are sampled
    evenly, the stamps are not. Anchors are the first sample, every sample after a step longer
    than ``min_gap_s`` and the last sample, the times in between are linear in the sample
    index. Block sums of time are unchanged, so the mean speed over a block is unchanged."""
    t = np.asarray(t_s, dtype=float)
    if len(t) < 3:
        return t.copy()
    anchors = np.unique(np.concatenate([[0], np.flatnonzero(np.diff(t) > min_gap_s) + 1, [len(t) - 1]]))
    return np.interp(np.arange(len(t)), anchors, t[anchors])


def _running_median(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) < window:
        return x
    return pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()


def prepare_pieces(points: pd.DataFrame, prep: GpsPreparation, max_gap_s: float) -> List[dict]:
    """1 Hz pieces {speed_m_s, altitude_m, km} of one leg (steps 1 to 5 of the module doc)."""
    p = points[
        points["lat"].between(prep.lat_min, prep.lat_max)
        & points["lon"].between(prep.lon_min, prep.lon_max)
        & points["alt_m"].notna()
    ]
    if len(p) < 2:
        return []
    t = p["t_ms"].to_numpy(dtype=np.int64) / 1000.0
    lat, lon_, alt = (p[c].to_numpy(dtype=float) for c in ("lat", "lon", "alt_m"))
    step_all = _haversine_m(lat[:-1], lon_[:-1], lat[1:], lon_[1:])
    cut = np.flatnonzero(np.diff(t) > max_gap_s)
    bounds = np.concatenate([[0], cut + 1, [len(t)]])
    pieces = []
    half = prep.speed_baseline_s / 2.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        tp = retime_between_gaps(t[a:b], prep.retime_min_gap_s)
        dt = np.diff(tp)
        step = step_all[a : b - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            fast = np.where(dt > 0, step / dt, np.inf) > prep.max_step_speed_m_s
        cum = np.concatenate([[0.0], np.cumsum(np.where(fast, 0.0, step))])
        grid = tp[0] + np.arange(0.0, np.floor(tp[-1] - tp[0]) + 1.0)
        speed = (np.interp(grid + half, tp, cum) - np.interp(grid - half, tp, cum)) / prep.speed_baseline_s
        altitude = _running_median(np.interp(grid, tp, alt[a:b]), prep.altitude_median_s)
        pieces.append({"speed_m_s": speed, "altitude_m": altitude, "km": float(cum[-1]) / 1000.0})
    return pieces


def leg_energy(points: Optional[pd.DataFrame], model: lon.ModelParams, prep: GpsPreparation) -> dict:
    """Energy of one leg from its points, row of LEG_ENERGY_COLUMNS without the identifiers."""
    row = {
        "status": "no_track",
        "n_points": 0,
        "pieces": 0,
        "pieces_ok": 0,
        "pieces_short": 0,
        "pieces_standstill": 0,
        "pieces_filter": 0,
        "km_track": 0.0,
        "km_ok": 0.0,
        "energy_kwh_ok": 0.0,
        "kwh_per_km": np.nan,
        "sum_piece_kwh_per_km": 0.0,
    }
    if points is None:
        return row
    row["n_points"] = int(len(points))
    pieces = prepare_pieces(points, prep, model.track_filter.max_gap_s)
    row["pieces"] = len(pieces)
    for piece in pieces:
        row["km_track"] += piece["km"]
        if piece["km"] <= model.track_filter.min_track_km:
            row["pieces_short"] += 1
            continue
        res = lon.track_energy(piece["speed_m_s"], piece["altitude_m"], model)
        if res.status == "mostly_standstill":
            row["pieces_standstill"] += 1
        elif res.status != "ok":
            row["pieces_filter"] += 1
        else:
            row["pieces_ok"] += 1
            row["km_ok"] += piece["km"]
            row["energy_kwh_ok"] += res.energy_kwh
            row["sum_piece_kwh_per_km"] += res.energy_kwh / piece["km"]
    if row["pieces_ok"]:
        row["status"] = "ok"
        row["kwh_per_km"] = row["energy_kwh_ok"] / row["km_ok"]
    else:
        row["status"] = "no_model_piece"
    return row


# --------------------------------------------------------------------------- use in the chain


def fleet_fallback_kwh_per_km(leg_table: pd.DataFrame) -> float:
    """Mean kWh per km over all simulated pieces, the fill value of chapter 3
    (energy_sim_functions.py:310 averages the per-track values without distance weights)."""
    n = leg_table["pieces_ok"].sum()
    if n <= 0:
        raise ValueError("no simulated piece in the leg energy table, no fallback value")
    return float(leg_table["sum_piece_kwh_per_km"].sum() / n)


def leg_kwh_per_km_map(leg_table: pd.DataFrame) -> dict:
    """Map leg_id to kWh per km for the legs whose status is ok."""
    ok = leg_table[leg_table["status"] == "ok"]
    return dict(zip(ok["leg_id"], ok["kwh_per_km"].astype(float)))


# --------------------------------------------------------------------------- CLI


def _path(value) -> Optional[Path]:
    if value in (None, ""):
        return None
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_settings(cfg: dict):
    """Return the longitudinal config block, the vehicle model and the GPS preparation of the config."""
    lcfg = cfg["energy"]["longitudinal"]
    model = lon.load_model_config(_path(lcfg["model_config"]))
    prep = gps_preparation_from_dict(lcfg["gps_preparation"])
    return lcfg, model, prep


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point: compute the energy of every cached leg and write the leg table as CSV.

    Refuses to write outside data/processed. Prints counts only. Returns 0.
    """
    ap = argparse.ArgumentParser(description="Depot C energy per leg from cached telematics GPS tracks (no network).")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "preprocessing" / "uk_depot_c.yaml")
    ap.add_argument("--out", type=Path, default=None, help="override energy.longitudinal.leg_energy")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lcfg, model, prep = load_settings(cfg)
    cache_dir = _path(lcfg["cache_dir"])
    out = args.out or _path(lcfg["leg_energy"])
    parts = [x.lower() for x in out.resolve().parts]
    if not any(parts[i] == "data" and parts[i + 1] == "processed" for i in range(len(parts) - 1)):
        raise SystemExit(f"refusing to write outside data/processed (not in git): {out}")

    legs = pd.read_csv(_path(cfg["inputs"]["legs"]), usecols=["leg_id", "truck", "source"])
    rows, unreadable = [], 0
    for leg in legs.itertuples(index=False):
        if not cache_file(cache_dir, leg.leg_id).exists():
            continue
        try:
            points = read_cached_points(cache_dir, leg.leg_id)
        except (OSError, EOFError, UnicodeDecodeError):
            unreadable += 1  # a file the running GPS pull is still writing, picked up on the next run
            continue
        row = leg_energy(points, model, prep)
        rows.append({"leg_id": leg.leg_id, "truck": leg.truck, "source": leg.source, **row})
    table = pd.DataFrame(rows, columns=LEG_ENERGY_COLUMNS)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    ok = table[table["status"] == "ok"]
    print(
        f"legs in window {len(legs)}, with cached track {len(table)}, modelled {len(ok)}, "
        f"no model piece {int((table['status'] == 'no_model_piece').sum())}, unreadable (being written) "
        f"{unreadable}"
    )
    if len(ok):
        print(
            f"km modelled {ok['km_ok'].sum():.0f} of {table['km_track'].sum():.0f} track km, "
            f"fleet kWh/km {ok['energy_kwh_ok'].sum() / ok['km_ok'].sum():.4f}, "
            f"piece mean (fallback) {fleet_fallback_kwh_per_km(table):.4f}"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
