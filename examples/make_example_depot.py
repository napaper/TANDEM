#!/usr/bin/env python3
"""make_example_depot.py: build the synthetic example depot of the quickstart (D159, D186).

The example depot is invented. No telematics, no operator and no real site went into it. It exists
so that an external user can run TANDEM end to end with one command, without the confidential depot
data and without a Gurobi licence. Its results illustrate the method, they are not results.

Since D186 the example starts from synthetic RAW telematics, so stage 1 (prepare) and stage 3
(electrify, the longitudinal model of chapter 3) run on it exactly as on a real depot:

    raw/telematics.csv.xz     synthetic 1 Hz samples of six trucks over one observed week    (written here)
    raw/sites.csv             depot geofence, customer sites, motorway rest areas            (written here)
        |  tandem.prepare.telematics      stage 1: trips at standstills of at least 15 min, stop classes
        v
    trips.csv                 trip table with the energy of stage 3 filled in                (written here)
        |  tandem.electrify.trips         stage 3: energy per trip, D29 year profile, vehicle log
        v
    timeseries/bev_log.csv, timeseries/bev_log_vehicle_map.csv                                (written here)
    toll_shares.csv           synthetic tolled share of the distance per truck              (written here)

Hand-maintained, read here: scenarios/base.csv (period, fleet size) and depot.yaml (time zone,
holidays, observed window, charging away from the depot, vehicle map label).

How the raw data is made (all invented, illustrative, deterministic from SEED):
- Routes are synthetic polylines that start at the depot (the geographic centre of Germany, no
  depot there) and wind around it. They need not follow real roads. A truck drives a route out to a
  site and back along the same polyline. Each route is a sequence of urban, rural and motorway
  sections with a target speed each.
- The speed profile on a 5 m distance grid respects the target speed, an acceleration and a
  deceleration limit, stops at traffic lights and junctions (10 to 50 s), short delivery stops
  (5 to 10 min, logger on) and occasional motorway congestion. Time follows from the profile,
  samples are taken every second.
- The altitude is a smooth synthetic terrain of a few tens of metres plus 1 m measurement noise.
- Trucks 1, 3, 5 report an odometer, trucks 2, 4, 6 do not (distance from GPS), so both distance
  paths of stage 1 run. A few logging dropouts of 40 to 90 s while driving show the gap rule of the
  model and its fallback.
- The logger is off while a truck is parked for 15 min or more (overnight, weekend, breaks).

Fleet: six tractor-trailers in three duty classes, two trucks each, Monday to Friday.
    regional   two tours of about 45 km out and back, two deliveries on the way out, a 30 min stop at
               the customer, one hour at the depot around noon (depot charging)
    medium     about 160 km out to a customer, 45 min there (no charging), and back
    long       about 260 km out to a motorway rest area, 45 min break there (public DC charging), back
Each day a truck draws one of three sites of its duty class (different distances).

Usage:
    python examples/make_example_depot.py               # rewrite examples/example_depot/
    python examples/make_example_depot.py --out DIR     # write somewhere else (tests use this)
    python examples/make_example_depot.py --check       # regenerate in memory, compare, exit 1 on drift
"""

from __future__ import annotations

import argparse
import csv
import io
import lzma
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tandem.electrify import longitudinal as lon  # noqa: E402
from tandem.electrify import trips as et  # noqa: E402
from tandem.prepare import telematics as tm  # noqa: E402

EXAMPLE_DIR = ROOT / "examples" / "example_depot"
TEMPLATE = EXAMPLE_DIR / "scenarios" / "base.csv"
SETTINGS = EXAMPLE_DIR / "depot.yaml"
LOG_STEM = "bev_log"
SEED = 159  # decision D159, any fixed number would do

# Site of the depot: the geographic centre of Germany, a generic German site, no depot there.
DEPOT_LAT, DEPOT_LON = 51.163, 10.448
KM_PER_DEG_LAT = 111.32

# ---------------------------------------------------------------------------- synthetic driving
# Invented, illustrative values of the synthetic data (not model parameters, the model reads its
# parameters from configs/). Target speeds in km/h per road class.
TARGET_KMH = {"urban": 48.0, "rural": 62.0, "motorway": 85.0}
ACCEL_M_S2 = 0.4  # acceleration limit of a loaded tractor-trailer (illustrative)
DECEL_M_S2 = 0.8  # deceleration limit (illustrative)
GRID_M = 5.0  # distance grid of the profile
LIGHT_EVERY_M = {"urban": 700.0, "rural": 6000.0, "motorway": None}
LIGHT_PROB = {"urban": 0.5, "rural": 0.4}
LIGHT_DWELL_S = (10.0, 50.0)
DELIVERY_DWELL_S = (300.0, 600.0)  # short delivery stops inside a regional leg, logger on
JAM_PER_100KM = 1.5  # motorway slowdowns per 100 km (illustrative)
JAM_KMH = (15.0, 35.0)
JAM_LENGTH_M = (800.0, 2500.0)
SPEED_NOISE_KMH = 0.3
ALTITUDE_NOISE_M = 1.0
DROPOUT_PROB_PER_TRUCK_DAY = 0.15
DROPOUT_S = (40, 90)
ODOMETER_TRUCKS = (1, 3, 5)
PARKING_OFFSET_M = 60.0  # parking spot of each truck around the depot centre

# Sites and routes. Every route starts at the depot, its length in km and its road sections in
# order from the depot (the motorway or the last section absorbs the rest of the length).
SITE_RADIUS_M = {"depot": 300, "site": 200, "motorway": 300}


@dataclass(frozen=True)
class Route:
    """One out-and-back route from the depot to a site, described by length, heading and road class sections."""

    site_id: str
    location_class: str  # class of the site at the end of the route (raw/sites.csv)
    km: float
    heading_deg: float
    sections: Tuple[Tuple[str, float], ...]  # (road class, km), the None length takes the rest


def _regional(rural_out: float, rural_in: float) -> Tuple[Tuple[str, float], ...]:
    return ("urban", 4.0), ("rural", rural_out), ("motorway", None), ("rural", rural_in), ("urban", 3.0)


_MEDIUM = (("urban", 3.0), ("rural", 12.0), ("motorway", None), ("rural", 6.0), ("urban", 4.0))
_LONG = (("urban", 3.0), ("rural", 7.0), ("motorway", None))
ROUTES = (
    Route("C1", "site", 40.0, 10.0, _regional(16.0, 4.0)),
    Route("C2", "site", 45.0, 130.0, _regional(18.0, 5.0)),
    Route("C3", "site", 50.0, 250.0, _regional(20.0, 5.0)),
    Route("M1", "site", 145.0, 60.0, _MEDIUM),
    Route("M2", "site", 160.0, 180.0, _MEDIUM),
    Route("M3", "site", 175.0, 300.0, _MEDIUM),
    Route("R1", "motorway", 245.0, 30.0, _LONG),
    Route("R2", "motorway", 260.0, 150.0, _LONG),
    Route("R3", "motorway", 275.0, 270.0, _LONG),
)
ROUTE = {r.site_id: r for r in ROUTES}


@dataclass(frozen=True)
class Leg:
    """One leg: the route, outbound (to the site) or back, short deliveries on the way, stop after it in hours."""

    back: bool
    deliveries: int
    stop_h: float


@dataclass(frozen=True)
class Duty:
    """Daily duty of one synthetic truck: departure hour, candidate sites, number of tours and legs per tour."""

    name: str
    depart_h: float
    sites: Tuple[str, ...]  # the day draws one site per tour from these
    tours: int  # out-and-back tours per day
    legs: Tuple[Leg, ...]  # legs of one tour


DUTIES = (
    Duty("regional", 7.0, ("C1", "C2", "C3"), 2, (Leg(False, 2, 0.5), Leg(True, 0, 1.0))),
    Duty("medium", 5.5, ("M1", "M2", "M3"), 1, (Leg(False, 0, 0.75), Leg(True, 0, 0.0))),
    Duty("long", 4.5, ("R1", "R2", "R3"), 1, (Leg(False, 0, 0.75), Leg(True, 0, 0.0))),
)
FLEET = ((1, "regional"), (2, "regional"), (3, "medium"), (4, "medium"), (5, "long"), (6, "long"))
DEPARTURE_JITTER_STEPS = (-2, -1, 0, 1, 2)  # in 15-min steps around the duty's departure

# Synthetic tolled share of each truck's distance, for the reported toll term (tandem.plan.toll, D25,
# D31). Invented to match the duty: regional trips mostly on federal roads, long trips on the motorway.
TOLLED_SHARE = {"regional": 0.35, "medium": 0.60, "long": 0.85}


# ---------------------------------------------------------------------------- geometry


def to_latlon(x_km: np.ndarray, y_km: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert planar offsets from the depot in km (x east, y north) into latitude and longitude in degrees."""
    lat = DEPOT_LAT + y_km / KM_PER_DEG_LAT
    lon = DEPOT_LON + x_km / (KM_PER_DEG_LAT * np.cos(np.radians(DEPOT_LAT)))
    return lat, lon


def route_geometry(route: Route) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance grid in m and the x, y positions in km of a winding polyline from the depot."""
    s = np.arange(0.0, route.km * 1000.0 + GRID_M / 2, GRID_M)
    radius_m = route.km * 1000.0 / (1.5 * np.pi)
    wiggle = 0.9 * np.sin(2 * np.pi * s / 9000.0 + route.heading_deg / 57.3)
    theta = np.radians(route.heading_deg) + s / radius_m + wiggle
    dx = np.cos(theta[:-1]) * np.diff(s) / 1000.0
    dy = np.sin(theta[:-1]) * np.diff(s) / 1000.0
    return s, np.concatenate([[0.0], np.cumsum(dx)]), np.concatenate([[0.0], np.cumsum(dy)])


def altitude_m(x_km: np.ndarray, y_km: np.ndarray) -> np.ndarray:
    """Smooth synthetic terrain around 300 m."""
    return 300.0 + 45.0 * np.sin(x_km / 6.0) + 30.0 * np.cos(y_km / 4.5) + 12.0 * np.sin((x_km + y_km) / 2.2)


def road_classes(route: Route, s: np.ndarray) -> np.ndarray:
    """Return the road class at each position `s` (m from the depot) along `route`.

    A section with length None takes the remainder of the route length.
    """
    fixed = sum(km for _, km in route.sections if km is not None)
    edges, names, pos = [], [], 0.0
    for name, km in route.sections:
        pos += (route.km - fixed if km is None else km) * 1000.0
        edges.append(pos)
        names.append(name)
    idx = np.minimum(np.searchsorted(np.array(edges), s, side="right"), len(names) - 1)
    return np.array(names, dtype=object)[idx]


# ---------------------------------------------------------------------------- speed profile


def speed_limit_profile(
    classes: np.ndarray, s: np.ndarray, rng, deliveries: int
) -> Tuple[np.ndarray, Dict[int, float]]:
    """Target speed in m/s per grid point and the stops {grid index: dwell s} of one leg."""
    v = np.array([TARGET_KMH[c] for c in classes]) / 3.6
    stops: Dict[int, float] = {}
    n = len(s)
    for cls in ("urban", "rural"):
        every = LIGHT_EVERY_M[cls]
        for pos in np.arange(every, s[-1] - every / 2, every):
            i = int(pos / GRID_M)
            if 0 < i < n - 1 and classes[i] == cls and rng.random() < LIGHT_PROB[cls]:
                stops[i] = float(rng.uniform(*LIGHT_DWELL_S))
    motorway = np.flatnonzero(classes == "motorway")
    if motorway.size:
        n_jams = rng.poisson(JAM_PER_100KM * motorway.size * GRID_M / 1e5)
        for _ in range(int(n_jams)):
            a = int(rng.choice(motorway))
            b = min(a + int(rng.uniform(*JAM_LENGTH_M) / GRID_M), n - 1)
            v[a:b] = np.minimum(v[a:b], rng.uniform(*JAM_KMH) / 3.6)
    for k in range(deliveries):
        i = int(n * (k + 1) / (deliveries + 1))
        stops[i] = float(rng.uniform(*DELIVERY_DWELL_S))
    return v, stops


def kinematic_profile(v_target: np.ndarray, stops: Dict[int, float]) -> np.ndarray:
    """Speed in m/s on the distance grid under the acceleration and deceleration limits, 0 at both ends and at
    every stop. Forward and backward pass in closed form: v^2 <= cummin(v_lim^2 - 2 a s) + 2 a s."""
    lim2 = v_target**2
    lim2[0] = lim2[-1] = 0.0
    for i in stops:
        lim2[i] = 0.0
    x = np.arange(len(lim2)) * GRID_M
    fwd = np.minimum.accumulate(lim2 - 2 * ACCEL_M_S2 * x) + 2 * ACCEL_M_S2 * x
    bwd = np.minimum.accumulate((lim2 + 2 * DECEL_M_S2 * x)[::-1])[::-1] - 2 * DECEL_M_S2 * x
    return np.sqrt(np.clip(np.minimum(fwd, bwd), 0.0, None))


def time_samples(s: np.ndarray, v: np.ndarray, stops: Dict[int, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1 Hz samples of distance in m and speed in m/s of one leg, and the leg duration grid."""
    mean_v = np.maximum((v[:-1] + v[1:]) / 2.0, 0.05)
    dt = np.diff(s) / mean_v
    t_nodes = np.concatenate([[0.0], np.cumsum(dt)])
    # dwell: hold the position at each stop node
    order = sorted(stops)
    shift = np.zeros(len(s))
    for i in order:
        shift[i + 1 :] += stops[i]
    t_arr = t_nodes + shift
    # knots (t, s, v) with the dwell as a flat piece
    t_k = [t_arr]
    s_k = [s]
    v_k = [v]
    for i in order:
        t_k.append(np.array([t_arr[i] + stops[i]]))
        s_k.append(np.array([s[i]]))
        v_k.append(np.array([0.0]))
    t_k = np.concatenate(t_k)
    s_k = np.concatenate(s_k)
    v_k = np.concatenate(v_k)
    o = np.lexsort((s_k, t_k))
    t_k, s_k, v_k = t_k[o], s_k[o], v_k[o]
    grid = np.arange(0.0, np.ceil(t_k[-1]) + 1.0)
    return grid, np.interp(grid, t_k, s_k), np.interp(grid, t_k, v_k)


# ---------------------------------------------------------------------------- raw telematics


def read_template(path: Path = TEMPLATE) -> dict:
    """{(block, key): value} of the template's first scenario column."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return {(r[0].strip(), r[1].strip()): r[2].strip() for r in rows[1:] if len(r) >= 3 and r[0]}


def read_settings(path: Path = SETTINGS) -> dict:
    """Read the YAML settings file of the example depot and return it as a dict."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def period_from_template(template: dict, tz: str = "Europe/Berlin") -> Tuple[pd.Timestamp, int]:
    """Simulation start (local midnight) and length in days, as REVOL-E-TION reads them."""
    start = pd.Timestamp(datetime.strptime(template[("scenario", "starttime")], "%d.%m.%Y")).tz_localize(tz)
    days = int(float(template[("scenario", "sim_duration")]))
    if start.weekday() != 0:
        raise ValueError(f"scenario,starttime {start.date()} is no Monday, the method starts a period on a Monday")
    return start, days


def build_raw(obs_start: pd.Timestamp, obs_end: pd.Timestamp, tz: str, seed: int = SEED) -> pd.DataFrame:
    """Synthetic raw samples of the fleet over [obs_start, obs_end), working days only."""
    rng = np.random.default_rng(seed)
    duties = {d.name: d for d in DUTIES}
    geometry = {r.site_id: route_geometry(r) for r in ROUTES}
    angle = np.linspace(0, 2 * np.pi, len(FLEET), endpoint=False)
    parts: List[pd.DataFrame] = []
    odometer = {v: 100000.0 * v for v, _ in FLEET}
    days = int((obs_end - obs_start) / pd.Timedelta(days=1))
    for day in range(days):
        date = (obs_start + pd.Timedelta(days=day)).normalize()
        if date.weekday() >= 5:
            continue
        for k, (vid, duty_name) in enumerate(FLEET):
            duty = duties[duty_name]
            off_x = PARKING_OFFSET_M / 1000.0 * np.cos(angle[k])
            off_y = PARKING_OFFSET_M / 1000.0 * np.sin(angle[k])
            jitter = int(rng.choice(DEPARTURE_JITTER_STEPS))
            t = date + pd.Timedelta(hours=duty.depart_h) + pd.Timedelta(minutes=15 * jitter)
            day_frames = []
            for _tour in range(duty.tours):
                route = ROUTE[str(rng.choice(duty.sites))]
                s_grid, x, y = geometry[route.site_id]
                classes = road_classes(route, s_grid)
                for leg in duty.legs:
                    v_target, stops = speed_limit_profile(classes, s_grid, rng, leg.deliveries)
                    if leg.back:  # same road back: mirror the profile and the stops onto the reversed polyline
                        v_target = v_target[::-1].copy()
                        stops = {len(s_grid) - 1 - i: d for i, d in stops.items()}
                    v = kinematic_profile(v_target, stops)
                    tt, ss, vv = time_samples(s_grid, v, stops)
                    pos = s_grid[-1] - ss if leg.back else ss
                    xs = np.interp(pos, s_grid, x) + off_x
                    ys = np.interp(pos, s_grid, y) + off_y
                    lat, lon_ = to_latlon(xs, ys)
                    alt = altitude_m(xs, ys) + rng.normal(0.0, ALTITUDE_NOISE_M, len(tt))
                    kmh = vv * 3.6
                    kmh = np.where(kmh > 0.5, np.clip(kmh + rng.normal(0.0, SPEED_NOISE_KMH, len(tt)), 0, None), 0.0)
                    odo = odometer[vid] + ss / 1000.0
                    odometer[vid] = float(odo[-1])
                    ts = t + pd.to_timedelta(tt, unit="s")
                    day_frames.append(
                        pd.DataFrame(
                            {
                                "vehicle_id": vid,
                                "t": ts,
                                "latitude": lat,
                                "longitude": lon_,
                                "speed_kmh": kmh,
                                "altitude_m": alt,
                                "odometer_km": odo,
                            }
                        )
                    )
                    t = ts[-1] + pd.Timedelta(hours=leg.stop_h) + pd.Timedelta(seconds=1)
            frame = pd.concat(day_frames, ignore_index=True)
            if rng.random() < DROPOUT_PROB_PER_TRUCK_DAY:
                moving = np.flatnonzero(frame["speed_kmh"].to_numpy() > 30.0)
                a = int(rng.choice(moving))
                frame = frame.drop(index=range(a, min(a + int(rng.integers(*DROPOUT_S)), len(frame))))
            if vid not in ODOMETER_TRUCKS:
                frame["odometer_km"] = np.nan
            parts.append(frame)
    raw = pd.concat(parts, ignore_index=True).sort_values(["vehicle_id", "t"], kind="mergesort")
    return raw.reset_index(drop=True)


def raw_csv_bytes(raw: pd.DataFrame, tz: str) -> bytes:
    """The raw table in the format of DATA.md, local time with its UTC offset. Speed and altitude in whole units,
    odometer in 0.1 km, positions in 1e-5 degrees, the resolution of common telematics exports."""
    utc = raw["t"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[s]")
    local = raw["t"].dt.tz_convert(tz).dt.tz_localize(None).to_numpy().astype("datetime64[s]")
    offset_min = (local - utc).astype(np.int64) // 60
    sign = np.where(offset_min >= 0, "+", "-")
    hh = np.char.zfill((np.abs(offset_min) // 60).astype(str), 2)
    mm = np.char.zfill((np.abs(offset_min) % 60).astype(str), 2)
    offset = np.char.add(np.char.add(sign, hh), np.char.add(":", mm))
    stamp = np.char.add(np.datetime_as_string(local, unit="s"), offset)
    out = pd.DataFrame(
        {
            "vehicle_id": raw["vehicle_id"].astype(int).to_numpy(),
            "timestamp": stamp,
            "latitude": raw["latitude"].round(5).to_numpy(),
            "longitude": raw["longitude"].round(5).to_numpy(),
            "speed_kmh": raw["speed_kmh"].round(0).astype(int).to_numpy(),
            "altitude_m": raw["altitude_m"].round(0).astype(int).to_numpy(),
            "odometer_km": raw["odometer_km"].round(1).to_numpy(),
        }
    )
    buf = io.StringIO()
    out.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def write_xz(data: bytes, path: Path) -> Path:
    """xz (LZMA) compressed, no time stamp in the container, so the file is byte-identical on every run. xz keeps
    the 1 Hz week at about a third of its gzip size, which keeps the example folder below 5 MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lzma.compress(data, preset=6))
    return path


def sites_table() -> pd.DataFrame:
    """Return the site table: the depot geofence plus one row for the end point of every route."""
    rows = [
        {
            "site_id": "DEPOT",
            "latitude": DEPOT_LAT,
            "longitude": DEPOT_LON,
            "radius_m": SITE_RADIUS_M["depot"],
            "location_class": "depot",
        }
    ]
    for r in ROUTES:
        s, x, y = route_geometry(r)
        lat, lon_ = to_latlon(x[-1:], y[-1:])
        rows.append(
            {
                "site_id": r.site_id,
                "latitude": round(float(lat[0]), 5),
                "longitude": round(float(lon_[0]), 5),
                "radius_m": SITE_RADIUS_M[r.location_class],
                "location_class": r.location_class,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- the chain


def write_example(
    out_dir: Path, template_path: Path = TEMPLATE, settings_path: Path = SETTINGS, seed: int = SEED
) -> List[Path]:
    """Write the generated files of the example depot into out_dir, return their paths."""
    out_dir = Path(out_dir)
    template = read_template(template_path)
    settings = read_settings(settings_path)
    tz = settings["timezone"]
    sim_start, sim_days = period_from_template(template, tz)
    n_template = int(float(template[("bev", "num")]))
    if n_template != len(FLEET):
        raise ValueError(f"bev,num {n_template} of {template_path} differs from the {len(FLEET)} generated trucks")
    obs_start = pd.Timestamp(str(settings["observed_window"]["start"])).tz_localize(tz)
    obs_end = pd.Timestamp(str(settings["observed_window"]["end"])).tz_localize(tz)

    raw_bytes = raw_csv_bytes(build_raw(obs_start, obs_end, tz, seed), tz)
    raw_path = write_xz(raw_bytes, out_dir / "raw" / "telematics.csv.xz")
    sites_path = out_dir / "raw" / "sites.csv"
    sites_table().to_csv(sites_path, index=False, lineterminator="\n")

    # stage 1 and stage 3, the same functions `tandem prepare` and `tandem electrify` call
    cfg = tm.load_config()
    seg = tm.segmentation_from_config(cfg)
    raw = tm.read_raw(raw_path)
    trips, _ = tm.build_trips(raw, tm.read_sites(sites_path), seg, tz)
    model = lon.load_model_config(tm.model_config_path(cfg))
    table, _ = et.energy_table(trips, raw, model, et.energy_settings(cfg), seg)
    trips_e = et.trips_with_energy(trips, table)
    profile, _ = et.build_vehicle_log(
        trips_e,
        settings=settings,
        tz=tz,
        sim_start=sim_start,
        sim_days=sim_days,
        obs_start=obs_start,
        obs_end=obs_end,
        expected_vehicles=len(FLEET),
    )
    trips_path = tm.write_trips(trips_e, out_dir / "trips.csv")
    log_path, map_path = et.write_log(profile, out_dir / "timeseries", settings["forwarder"], LOG_STEM)
    toll_path = out_dir / "toll_shares.csv"
    pd.DataFrame({"vehicle_id": [v for v, _ in FLEET], "tolled_share": [TOLLED_SHARE[d] for _, d in FLEET]}).to_csv(
        toll_path, index=False, lineterminator="\n"
    )
    return [raw_path, sites_path, trips_path, log_path, map_path, toll_path]


def generated_names() -> Sequence[str]:
    """Paths of the generated files relative to the example folder."""
    return (
        "raw/telematics.csv.xz",
        "raw/sites.csv",
        "trips.csv",
        f"timeseries/{LOG_STEM}.csv",
        f"timeseries/{LOG_STEM}_vehicle_map.csv",
        "toll_shares.csv",
    )


def main(argv=None) -> int:
    """Command line entry point: write the example depot, or with --check compare a fresh build against it.

    Returns 0 on success and 1 if the checked-in files differ from the generator output.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=EXAMPLE_DIR, help="target folder (default examples/example_depot)")
    ap.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary folder and compare with examples/example_depot",
    )
    args = ap.parse_args(argv)
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            write_example(Path(tmp))
            drift = [
                n
                for n in generated_names()
                if not (EXAMPLE_DIR / n).exists() or (Path(tmp) / n).read_bytes() != (EXAMPLE_DIR / n).read_bytes()
            ]
        if drift:
            print(f"example depot differs from its generator: {drift}")
            return 1
        print("example depot matches its generator")
        return 0
    for p in write_example(args.out):
        print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p} ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
