"""``tandem check-data``: grade a depot's raw telematics and sites against what stages 1 and 3 need (D186).

One line per criterion, ``OK``, ``WARN`` or ``FAIL``, the measured value and the threshold. A FAIL means a stage
cannot run or would run on wrong data, a WARN means it runs with a documented fallback or a reduced share of
modelled trips. Exit code 1 if any criterion fails. DATA.md explains every criterion and where its threshold
comes from. The thresholds are the model and segmentation values of ``configs/preprocessing/telematics.yaml``
and of the model config it names, plus the grades of its ``check_data`` block (documented choices).

    tandem check-data --depot example
    tandem check-data --raw my_fleet.csv.gz --sites my_sites.csv --tz Europe/Berlin
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

OK, WARN, FAIL = "OK", "WARN", "FAIL"
OFFSET = r"(?:[+-]\d{2}:?\d{2}|Z)$"


@dataclass
class Result:
    """Grade of one criterion: status (OK, WARN or FAIL), criterion name, measured value and threshold text."""

    status: str
    criterion: str
    value: str
    threshold: str = ""

    def line(self) -> str:
        """Format the result as one aligned report line, with the threshold in brackets if one is set."""
        tail = f"   [{self.threshold}]" if self.threshold else ""
        return f"{self.status:<4}  {self.criterion:<32} {self.value}{tail}"


def _pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def check_columns(df: pd.DataFrame) -> List[Result]:
    """Check the raw telematics columns: required columns, speed, altitude and the optional columns.

    A missing required column or a missing altitude column is a FAIL, a missing speed column a WARN.
    """
    from tandem.prepare.telematics import RAW_OPTIONAL, RAW_REQUIRED

    out = []
    missing = [c for c in RAW_REQUIRED if c not in df.columns]
    out.append(
        Result(
            FAIL if missing else OK,
            "required columns",
            f"missing {missing}" if missing else "all present",
            ", ".join(RAW_REQUIRED),
        )
    )
    if "speed_kmh" not in df.columns or df["speed_kmh"].isna().all():
        out.append(Result(WARN, "speed_kmh", "absent, stage 3 derives speed from positions", "energy.speed_baseline_s"))
    else:
        share = float(df["speed_kmh"].isna().mean())
        out.append(Result(OK if share == 0 else WARN, "speed_kmh present", f"{_pct(1 - share)} of samples"))
    if "altitude_m" not in df.columns or df["altitude_m"].isna().all():
        out.append(Result(FAIL, "altitude_m", "absent, the longitudinal model needs the altitude"))
    else:
        share = float(df["altitude_m"].isna().mean())
        out.append(
            Result(
                OK if share == 0 else WARN,
                "altitude_m present",
                f"{_pct(1 - share)} of samples (samples without altitude are skipped in stage 3)",
            )
        )
    for c in RAW_OPTIONAL:
        has = c in df.columns and df[c].notna().any()
        out.append(Result(OK, c, "present" if has else "absent, distance from GPS positions"))
    return out


def check_timestamps(df: pd.DataFrame) -> List[Result]:
    """Check that every timestamp carries a UTC offset and count backward steps and duplicates per truck.

    Timestamps without offset are a FAIL and stop the check, backward steps or duplicates are a WARN.
    """
    text = df["timestamp"].astype(str)
    naive = int((~text.str.contains(OFFSET, regex=True)).sum())
    out = [
        Result(
            FAIL if naive else OK,
            "timestamps with UTC offset",
            f"{naive} without offset",
            "ISO 8601 with offset, e.g. 2025-03-03T05:30:00+01:00",
        )
    ]
    if naive:
        return out
    t_s = (pd.to_datetime(text, format="ISO8601", utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    back = dup = 0
    for _, idx in df.groupby("vehicle_id", sort=False).groups.items():
        d = np.diff(t_s.loc[idx].to_numpy())
        back += int((d < 0).sum())
        dup += int((d == 0).sum())
    out.append(
        Result(
            OK if back == 0 and dup == 0 else WARN,
            "monotonic per truck",
            f"{back} steps backwards, {dup} duplicates (the reader sorts by time)",
            "0 and 0",
        )
    )
    return out


def check_sampling(raw: pd.DataFrame, max_gap_s: float, ok_max_s: float, tol_s: float) -> Result:
    """Grade the median sampling interval of the raw samples in seconds.

    OK up to ok_max_s plus tol_s, WARN up to max_gap_s, FAIL above that or with fewer than two samples per truck.
    """
    from tandem.prepare.telematics import sampling_stats

    s = sampling_stats(raw, max_gap_s)
    if not s.get("intervals"):
        return Result(FAIL, "sampling interval", "fewer than two samples per truck")
    med = s["median_s"]
    status = OK if med <= ok_max_s + tol_s else (WARN if med <= max_gap_s else FAIL)
    return Result(
        status,
        "sampling interval",
        f"median {med:.2f} s, p5 {s['p5_s']:.2f} s, p95 {s['p95_s']:.2f} s",
        f"OK <= {ok_max_s + tol_s:g} s (1 Hz model), WARN <= {max_gap_s:g} s, else FAIL",
    )


def check_plausibility(
    raw: pd.DataFrame, max_step_speed_m_s: float, max_alt_rate: float, max_jump_share: float
) -> List[Result]:
    """Check positions, speed range, GPS position jumps and altitude jumps of the raw samples.

    max_step_speed_m_s and max_alt_rate are in m/s, max_jump_share is the tolerated share of altitude jumps (0 to 1).
    """
    from tandem.prepare.telematics import step_m

    out = []
    bad_pos = int((~raw["latitude"].between(-90, 90) | ~raw["longitude"].between(-180, 180)).sum())
    out.append(Result(FAIL if bad_pos else OK, "positions in range", f"{bad_pos} outside", "WGS84 degrees"))
    v = raw["speed_kmh"]
    neg = int((v < 0).sum())
    vmax_kmh = max_step_speed_m_s * 3.6
    fast = float((v > vmax_kmh).mean()) if v.notna().any() else 0.0
    out.append(
        Result(
            FAIL if neg else (WARN if fast > 0 else OK),
            "speed range",
            f"max {v.max():.1f} km/h, {neg} negative, {_pct(fast)} above {vmax_kmh:g} km/h",
            f"0 to {vmax_kmh:g} km/h (segmentation.max_step_speed_m_s)",
        )
    )
    jumps = alt_jumps = steps = 0
    for _, g in raw.groupby("vehicle_id", sort=False):
        t = g["t_s"].to_numpy(dtype=float)
        if len(t) < 2:
            continue
        dt = np.diff(t)
        raw_steps = step_m(g["latitude"].to_numpy(float), g["longitude"].to_numpy(float), t, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            jumps += int(((raw_steps / dt) > max_step_speed_m_s).sum())
            h = g["altitude_m"].to_numpy(float)
            rate = np.abs(np.diff(h)) / dt
        alt_jumps += int((rate > max_alt_rate).sum())
        steps += len(dt)
    share = jumps / steps if steps else 0.0
    out.append(
        Result(
            OK if share == 0 else WARN,
            "GPS position jumps",
            f"{_pct(share)} of steps ({jumps})",
            f"steps faster than {max_step_speed_m_s:g} m/s count 0 m",
        )
    )
    share = alt_jumps / steps if steps else 0.0
    out.append(
        Result(
            OK if share <= max_jump_share else WARN,
            "altitude jumps",
            f"{_pct(share)} of steps faster than {max_alt_rate:g} m/s",
            f"OK <= {_pct(max_jump_share)}",
        )
    )
    return out


def check_sites(sites: Optional[pd.DataFrame], trips: pd.DataFrame) -> List[Result]:
    """Check that the sites contain a depot and that every truck has at least one trip ending at the depot."""
    if sites is None:
        return [Result(WARN, "sites", "no raw/sites.csv, no trip ends at the depot", "DATA.md")]
    n_depot = int((sites["location_class"] == "depot").sum())
    out = [Result(OK if n_depot else FAIL, "depot site", f"{n_depot} depot site(s), {len(sites)} sites", ">= 1")]
    hits = trips.groupby(trips["vehicle_id"].astype(str))["home_base"].sum()
    never = sorted(hits[hits == 0].index.tolist())
    out.append(
        Result(
            FAIL if never else OK,
            "depot geofence hits",
            f"trips ending at the depot per truck min {int(hits.min()) if len(hits) else 0}, "
            f"max {int(hits.max()) if len(hits) else 0}" + (f", none for trucks {never}" if never else ""),
            ">= 1 per truck",
        )
    )
    return out


def run_checks(
    raw_path: Path,
    sites_path: Optional[Path],
    tz: str,
    settings: Optional[dict] = None,
    config: Optional[Path] = None,
    model_share: bool = True,
) -> List[Result]:
    """Run all data checks on a raw telematics file and its sites file and return the list of results.

    The checks stop early after a FAIL in the columns or timestamps, or when no trips are found. With
    model_share the longitudinal model is run once to report the share of trips it accepts.
    """
    from tandem.electrify import longitudinal as lon
    from tandem.electrify import trips as et
    from tandem.prepare import telematics as tm

    cfg = tm.load_config(config)
    seg = tm.segmentation_from_config(cfg)
    grades = cfg.get("check_data") or {}
    model = lon.load_model_config(tm.model_config_path(cfg))
    df = pd.read_csv(raw_path, dtype={"vehicle_id": str})
    results = check_columns(df)
    if any(r.status == FAIL and r.criterion == "required columns" for r in results):
        return results
    results += check_timestamps(df)
    if results[-1].status == FAIL:
        return results
    raw = tm.read_raw(raw_path)
    results.append(
        check_sampling(
            raw, model.track_filter.max_gap_s, float(grades["sampling_ok_max_s"]), float(grades["sampling_tolerance_s"])
        )
    )
    results += check_plausibility(
        raw, seg.max_step_speed_m_s, float(grades["max_altitude_rate_m_s"]), float(grades["max_altitude_jump_share"])
    )
    sites = tm.read_sites(sites_path) if sites_path is not None and Path(sites_path).exists() else None
    trips, _ = tm.build_trips(raw, sites, seg, tz)
    results.append(
        Result(
            OK if len(trips) else FAIL,
            "trips found",
            f"{len(trips)} trips, {trips['distance_km'].sum():.0f} km",
            f"stops >= {seg.min_stop_h:g} h end a trip",
        )
    )
    if not len(trips):
        return results
    energy = et.energy_settings(cfg)
    gaps = tm.gap_share_in_trips(raw, trips, seg.max_gap_s)
    ratio = energy["max_gap_ratio"]
    results.append(
        Result(
            OK if gaps["time_share_in_gaps"] <= ratio else WARN,
            "driving time in gaps",
            f"{_pct(gaps['time_share_in_gaps'])} in gaps > {seg.max_gap_s:g} s, "
            f"{gaps['trips_with_gap']} of {gaps['trips']} trips with such a gap",
            f"OK <= {_pct(ratio)} (energy.max_gap_ratio)",
        )
    )
    window = tm.window_from_settings(settings or {}, tz) or tm.observed_window(raw, tz)
    weeks = tm.whole_weeks(*window, tz)
    per_truck = [tm.calendar_weeks(g["t"].dt.tz_convert(tz)) for _, g in raw.groupby("vehicle_id", sort=False)]
    results.append(
        Result(
            OK if weeks >= 1 else FAIL,
            "observed weeks",
            f"{weeks} whole week(s) in {window[0].date()} to {window[1].date()}, calendar weeks "
            f"with samples per truck min {min(per_truck)}, max {max(per_truck)}",
            ">= 1 whole week (D29), set observed_window in depot.yaml if the logger is off at weekends",
        )
    )
    if model_share:
        try:
            table, _ = et.energy_table(trips, raw, model, energy, seg, negative_energy="zero")
            share = float((table["method"] == "model").mean())
            reasons = table.loc[table["method"] != "model", "reason"].value_counts().to_dict()
            min_share = float(grades["min_model_share"])
            results.append(
                Result(
                    OK if share >= min_share else WARN,
                    "trips the model accepts",
                    f"{_pct(share)} ({energy['gap_handling']}), fallback reasons {reasons}",
                    f"OK >= {_pct(min_share)}",
                )
            )
        except ValueError as exc:
            results.append(Result(FAIL, "trips the model accepts", f"0 ({exc})"))
    results += check_sites(sites, trips)
    return results


def run(args) -> int:
    """Command entry of ``tandem check-data``: resolve the input files, print one line per criterion.

    Returns exit code 1 if any criterion fails, else 0.
    """
    from tandem.depots import depot_from_args

    settings = {}
    if args.raw:
        raw_path = Path(args.raw)
        sites_path = Path(args.sites) if args.sites else None
    else:
        depot = depot_from_args(args, "check-data")
        settings = depot.settings()
        raw_path = depot.raw_telematics
        sites_path = Path(args.sites) if args.sites else depot.sites
    tz = args.tz or settings.get("timezone")
    if not tz:
        raise SystemExit("no time zone: pass --tz or set 'timezone' in depot.yaml")
    if not raw_path.exists():
        raise SystemExit(f"raw telematics not found: {raw_path}")
    results = run_checks(raw_path, sites_path, tz, settings, args.config, model_share=not args.skip_model)
    print(f"tandem check-data {raw_path.name}")
    for r in results:
        print(r.line())
    n_fail = sum(r.status == FAIL for r in results)
    n_warn = sum(r.status == WARN for r in results)
    print(f"{len(results)} criteria, {n_fail} FAIL, {n_warn} WARN. Requirements: DATA.md")
    return 1 if n_fail else 0


def register(sub) -> None:
    """Register the ``check-data`` subcommand and its options on the given subparsers object."""
    p = sub.add_parser(
        "check-data", help="grade raw telematics and sites against the requirements (DATA.md)", description=__doc__
    )
    from tandem.depots import add_depot_args

    add_depot_args(p)
    p.add_argument("--raw", default=None, help="raw telematics file, instead of a depot folder")
    p.add_argument("--sites", default=None, help="sites file (default <depot>/raw/sites.csv)")
    p.add_argument("--tz", default=None, help="time zone, overrides 'timezone' of depot.yaml")
    p.add_argument("--config", default=None, help="settings file (default configs/preprocessing/telematics.yaml)")
    p.add_argument("--skip-model", action="store_true", help="skip the longitudinal model pass (faster)")
    p.set_defaults(func=run)
