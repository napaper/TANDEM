"""Small synthetic raw telematics for the tests of the D186 chain (prepare, electrify, check-data). Fast, no solver.

One truck drives east from the depot at constant speed with a ramp up and down, stops at a site with the logger
off, and drives back. Positions on a straight line at the latitude of the depot, altitude flat unless given.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

DEPOT_LAT, DEPOT_LON = 51.163, 10.448
M_PER_DEG_LON = 111320.0 * np.cos(np.radians(DEPOT_LAT))


def drive(
    t0: pd.Timestamp,
    x0_m: float,
    km: float,
    kmh: float,
    direction: int = 1,
    ramp_s: int = 30,
    altitude: Optional[float] = 300.0,
    vehicle_id: str = "1",
    odometer0: Optional[float] = 1000.0,
    short_stop_at_s: Optional[int] = None,
    short_stop_s: int = 0,
) -> pd.DataFrame:
    """1 Hz samples of one drive: ramp to kmh, cruise, ramp down to 0, optionally a short standstill (logger on)."""
    v_top = kmh / 3.6
    speeds: List[float] = list(np.linspace(0, v_top, ramp_s))
    cruise_m = km * 1000.0 - v_top * ramp_s  # both ramps together cover about v_top x ramp_s
    speeds += [v_top] * max(int(cruise_m / v_top), 1)
    speeds += list(np.linspace(v_top, 0, ramp_s))
    if short_stop_at_s is not None:
        speeds = (
            speeds[:short_stop_at_s]
            + list(np.linspace(speeds[short_stop_at_s], 0, 10))
            + [0.0] * short_stop_s
            + list(np.linspace(0, speeds[short_stop_at_s], 10))
            + speeds[short_stop_at_s:]
        )
    v = np.array(speeds)
    x = x0_m + direction * np.concatenate([[0.0], np.cumsum((v[:-1] + v[1:]) / 2)])
    n = len(v)
    t = t0 + pd.to_timedelta(np.arange(n), unit="s")
    df = pd.DataFrame(
        {
            "vehicle_id": vehicle_id,
            "timestamp": [ts.isoformat() for ts in t],
            "latitude": DEPOT_LAT,
            "longitude": DEPOT_LON + x / M_PER_DEG_LON,
            "speed_kmh": v * 3.6,
            "altitude_m": altitude if altitude is not None else np.nan,
            "odometer_km": (odometer0 + np.abs(x - x0_m) / 1000.0) if odometer0 is not None else np.nan,
        }
    )
    return df


def out_and_back(t0: pd.Timestamp, km: float = 12.0, kmh: float = 80.0, stop_min: float = 30.0, **kw) -> pd.DataFrame:
    """Depot -> site (stop with the logger off) -> depot."""
    a = drive(t0, 0.0, km, kmh, +1, **kw)
    end_x = (a["longitude"].iloc[-1] - DEPOT_LON) * M_PER_DEG_LON
    t1 = pd.Timestamp(a["timestamp"].iloc[-1]) + pd.Timedelta(minutes=stop_min)
    odo = a["odometer_km"].iloc[-1]
    kw2 = {**kw, "odometer0": None if pd.isna(odo) else float(odo), "short_stop_at_s": None}
    b = drive(t1, end_x, km, kmh, -1, **kw2)
    return pd.concat([a, b], ignore_index=True)


def site_lon(km: float, kmh: float = 80.0) -> float:
    """Longitude where out_and_back reaches the site."""
    a = drive(pd.Timestamp("2025-03-03T08:00:00+01:00"), 0.0, km, kmh, +1)
    return float(a["longitude"].iloc[-1])


def sites(km: float = 12.0, cls: str = "site") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "site_id": ["DEPOT", "S1"],
            "latitude": [DEPOT_LAT, DEPOT_LAT],
            "longitude": [DEPOT_LON, site_lon(km)],
            "radius_m": [300, 300],
            "location_class": ["depot", cls],
        }
    )


def week(start: str = "2025-03-03", km: float = 12.0, trucks=("1",), **kw) -> pd.DataFrame:
    """Monday to Friday, one out-and-back tour per truck and day at 08:00 local."""
    days = pd.date_range(start, periods=5, freq="D")
    parts = []
    for d in days:
        for v in trucks:
            parts.append(
                out_and_back(pd.Timestamp(d.strftime("%Y-%m-%d") + "T08:00:00+01:00"), km=km, vehicle_id=v, **kw)
            )
    return pd.concat(parts, ignore_index=True)
