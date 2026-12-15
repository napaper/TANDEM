"""
Build a REVOL-E-TION bev_log from a table of vehicle tracks (decision D20, D21).

Pure pandas/numpy, no REVOL-E-TION import. The output has exactly the format of
data/processed/inputs/*/timeseries/bev_log_180d.csv: a two-row header (vehicle id,
attribute), a first column ("time", "time"), and per vehicle the six attributes
atbase, dsoc, consumption, atac, atdc, dist. Since D39 three share attributes follow,
atbase_share, atac_share, atdc_share (see "Availability shares" below), unless
with_shares is False (CLI --no-shares), which writes exactly the pre-D39 format.

One depot definition for every depot (D20):
- atbase is True from the stop of a track that ends at a depot until the start of
  the next track, and False while driving and while parked away from a depot.
  A track ends at a depot if its home_base flag is set or its cid is in the depot
  list passed in. Before a vehicle's first track it is assumed at a depot
  (switchable), after its last track the stop runs to the end of the log.
- A step counts as a stop step only if it lies completely inside the stop. Any step
  that overlaps a track is a driving step: atbase, atac and atdc are False there.

Stop location class (D21), from the flags of the track that ends at the stop:
depot (as above), rest_area or service_area_fuel -> motorway, industrial_area ->
site, anything else -> other.

External charging (D21): atac / atdc are True only on the stop steps of a stop away
from the depot whose location class has channel 'ac' / 'dc' in the charging
infrastructure, and only if the whole stop lasts at least min_stop_h. Without an
infrastructure atac and atdc are False everywhere. This is deliberately NOT the
legacy convention of the existing logs (atdc = not atbase on every step, driving
included), see the side finding in D21.

Availability shares (D39, the internal decision log): atbase_share, atac_share and atdc_share are
the fraction of each step, in [0, 1], during which the vehicle is at a depot, resp. at an
external AC / DC opportunity, computed from the stop times at their full (seconds)
precision. They use the same stops and rules as the booleans (D20 depot definition, D21
location classes, D34 min_stop_h measured on the whole stop), only without rounding to
whole steps: a stop from 10:05 to 10:25 gives 10/15 in the 10:00 and in the 10:15 step,
where the booleans give nothing. A stop starts at the latest end of all tracks so far, so
it never overlaps a track that ends after a later-starting one. Consequences, checked
on every build: a step with a True boolean has share 1, the three shares of a step add
up to at most 1. A zero-duration track takes no time, so the steps around it keep
their full share although the boolean marks the step as driving. The booleans
themselves are computed exactly as before and stay the input of every pre-D39 consumer.

Units, as REVOL-E-TION reads them:
- consumption: W per step, a power-like rate (energy of the step / step length).
  A track's energy is spread over the steps it overlaps, proportional to the
  overlap, so the energy of a track inside the window is conserved exactly.
- dist: km per step, spread the same way (REVOL-E-TION's opex_spec_dist is per km).
- dsoc: 0.0 throughout (no departure SOC target is derived from tracks).

Track energy: energy_consumption_kwh_cleaned, fallback distance_km x the mean of
avg_energy_consumption_kwh/km_cleaned over the tracks passed in (pass one forwarder
at a time, as the reference diagnostics do). A track with neither raises.

Reference logic: the internal archive (depot
definition) and charging_potential.py (location classes, minimum stop).

The CLI refuses to write into data/processed/ unless explicitly forced, because
regenerating the processed logs is decision D20, which is still open.

Year mode (--year-mode, D29, the docstring of tandem.prepare.year_profile): instead of one log over
--start/--end, the whole calendar weeks of the observed window (--obs-start/--obs-end,
default: the days covered by the tracks) are cycled onto --sim-days days from the
Monday --sim-start, with the public holidays of --bundesland set to the Sunday profile
of their week, see tandem.prepare.year_profile. The checks of section 3 of the method
are written as <out stem>_checks.json next to the log, aggregates only, and with --forwarder
the map model id -> local vehicle_id as <out stem>_vehicle_map.csv (D31). If a hard
check fails, the report is written, the log is not, and the CLI exits with an error.
Without --year-mode the CLI behaves exactly as before.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

BASE_ATTRIBUTES = ("atbase", "dsoc", "consumption", "atac", "atdc", "dist")
SHARE_OF = {"atbase": "atbase_share", "atac": "atac_share", "atdc": "atdc_share"}
"""Boolean availability flag -> its D39 share column. Same names in REVOL-E-TION
(revoletion.events.SHARE_COLUMNS) and in tandem.plan.fleet_state."""
SHARE_ATTRIBUTES = tuple(SHARE_OF.values())
ATTRIBUTES = BASE_ATTRIBUTES + SHARE_ATTRIBUTES
DEPOT = "depot"
MOTORWAY = "motorway"
SITE = "site"
OTHER = "other"

ENERGY_COLUMN = "energy_consumption_kwh_cleaned"
SPEC_CONSUMPTION_COLUMN = "avg_energy_consumption_kwh/km_cleaned"
REQUIRED_COLUMNS = ("vehicle_id", "start_time", "stop_time", "distance_km")
FLAG_COLUMNS = ("home_base", "rest_area", "service_area_fuel", "industrial_area")


def _flag(series: pd.Series) -> pd.Series:
    """Booleans as they appear in the track exports: bool, 0/1, or 'True'/'False'."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def _optional_flag(tracks: pd.DataFrame, column: str) -> pd.Series:
    if column not in tracks.columns:
        return pd.Series(False, index=tracks.index)
    return _flag(tracks[column])


def stop_location_classes(tracks: pd.DataFrame, depot_cids: Iterable = ()) -> pd.Series:
    """
    Location class of the stop that follows each track: 'depot', 'motorway', 'site'
    or 'other', from the flags of the track that ends there. Depot wins over every
    other flag.
    """
    depot_cids = set(depot_cids)
    is_depot = _optional_flag(tracks, "home_base")
    if depot_cids and "cid" in tracks.columns:
        is_depot = is_depot | tracks["cid"].isin(depot_cids)
    motorway = _optional_flag(tracks, "rest_area") | _optional_flag(tracks, "service_area_fuel")
    site = _optional_flag(tracks, "industrial_area")
    classes = np.select([is_depot.to_numpy(), motorway.to_numpy(), site.to_numpy()], [DEPOT, MOTORWAY, SITE], OTHER)
    return pd.Series(classes, index=tracks.index, name="stop_location")


def track_energy_kwh(tracks: pd.DataFrame) -> pd.Series:
    """Energy per track in kWh, cleaned value with the distance fallback (module doc)."""
    energy = (
        pd.to_numeric(tracks[ENERGY_COLUMN], errors="coerce")
        if ENERGY_COLUMN in tracks.columns
        else pd.Series(np.nan, index=tracks.index)
    )
    missing = energy.isna()
    if missing.any():
        if SPEC_CONSUMPTION_COLUMN not in tracks.columns:
            raise ValueError(
                f"{int(missing.sum())} track(s) have no {ENERGY_COLUMN} and the table has no "
                f"{SPEC_CONSUMPTION_COLUMN} column for the distance fallback"
            )
        spec = pd.to_numeric(tracks[SPEC_CONSUMPTION_COLUMN], errors="coerce").mean()
        distance = pd.to_numeric(tracks["distance_km"], errors="coerce")
        energy = energy.where(~missing, distance * spec)
    still_missing = energy.isna()
    if still_missing.any():
        raise ValueError(
            f"{int(still_missing.sum())} track(s) have neither an energy value nor a usable "
            "distance fallback; no value is invented for them"
        )
    if (energy < 0).any():
        raise ValueError(f"{int((energy < 0).sum())} track(s) have negative energy")
    return energy.astype(float)


def make_index(start: str, end: str, freq: str = "15min", tz: str = "Europe/Berlin") -> pd.DatetimeIndex:
    """Regular, timezone-aware log index [start, end)."""
    return pd.date_range(pd.Timestamp(start, tz=tz), pd.Timestamp(end, tz=tz), freq=freq, inclusive="left")


def _to_timestamps(values: pd.Series, tz) -> pd.Series:
    ts = pd.to_datetime(values, format="mixed", utc=True)
    return ts.dt.tz_convert(tz) if tz is not None else ts


def _external_channel_by_class(infrastructure) -> Dict[str, str]:
    """Location class -> 'ac'/'dc' for classes with external charging."""
    if infrastructure is None:
        return {}
    return {cls: loc.channel for cls, loc in infrastructure.locations.items() if loc.is_external}


def build_bev_log(
    tracks: pd.DataFrame,
    index: pd.DatetimeIndex,
    depot_cids: Iterable = (),
    infrastructure=None,
    vehicle_ids: Optional[Sequence] = None,
    assume_depot_before_first_track: bool = True,
    with_shares: bool = True,
) -> pd.DataFrame:
    """
    Build the bev_log for the given tracks on the given regular index.

    Parameters
    ----------
    tracks : DataFrame
        One row per track, columns as in the telematics_source tracks_with_energy export
        (vehicle_id, start_time, stop_time, distance_km, energy and flag columns).
    index : DatetimeIndex
        Regular, timezone-aware log index (see make_index). Step length from its freq.
    depot_cids : iterable
        cid values that count as a depot in addition to the home_base flag (D20).
    infrastructure : tandem.plan.config_loader.ChargingInfrastructure, optional
        None: no external charging anywhere. Otherwise its locations decide atac/atdc,
        and its min_stop_h must be a number if any location charges externally.
    vehicle_ids : sequence, optional
        Vehicles to include, in output order (bev0, bev1, ...). Default: all vehicles
        in the table, sorted. A listed vehicle without tracks is parked at a depot
        throughout if assume_depot_before_first_track, else away.
    assume_depot_before_first_track : bool
        Whether a vehicle is at a depot before its first track (as raw_tracks_3.py).
    with_shares : bool
        Also write the D39 share columns (default). False gives the pre-D39 format.

    Returns
    -------
    DataFrame with MultiIndex columns (bevN, attribute) and the log index. The mapping
    bevN -> source vehicle_id is in result.attrs["vehicle_map"].
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in tracks.columns]
    if missing_cols:
        raise ValueError(f"tracks table lacks required column(s) {missing_cols}")
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        raise ValueError("index must be a DatetimeIndex with at least two steps")
    step = pd.Timedelta(index.freq) if index.freq is not None else index[1] - index[0]
    # pandas 3 may store the index at us/ms resolution; all arithmetic below is in ns.
    index_ns = index.as_unit("ns").asi8
    steps_ns = np.diff(index_ns)
    if (steps_ns != step.value).any():
        raise ValueError("index must be regular")
    step_ns = step.value
    step_h = step / pd.Timedelta(hours=1)

    channel_by_class = _external_channel_by_class(infrastructure)
    min_stop_ns = None
    if channel_by_class:
        min_stop_h = infrastructure.min_stop_h
        if min_stop_h is None or isinstance(min_stop_h, str):
            raise ValueError(
                f"charging_infrastructure '{infrastructure.name}' charges externally but "
                f"min_stop_h is {min_stop_h!r}; no value is invented for it"
            )
        min_stop_ns = int(round(float(min_stop_h) * 3600e9))

    tracks = tracks.copy()
    tracks["_start"] = _to_timestamps(tracks["start_time"], index.tz)
    tracks["_stop"] = _to_timestamps(tracks["stop_time"], index.tz)
    if (tracks["_stop"] < tracks["_start"]).any():
        raise ValueError(f"{int((tracks['_stop'] < tracks['_start']).sum())} track(s) stop before they start")
    tracks["_kwh"] = track_energy_kwh(tracks)
    tracks["_km"] = pd.to_numeric(tracks["distance_km"], errors="coerce").fillna(0.0)
    tracks["_loc"] = stop_location_classes(tracks, depot_cids)

    if vehicle_ids is None:
        vehicle_ids = sorted(tracks["vehicle_id"].unique().tolist())
    vehicle_ids = list(vehicle_ids)

    n = len(index)
    t0 = int(index_ns[0])
    t_end = t0 + n * step_ns

    def first_step_at_or_after(t_ns: int) -> int:
        # smallest k with step_start(k) >= t
        return int(-((t0 - t_ns) // step_ns))

    def first_step_after_end(t_ns: int) -> int:
        # number of steps whose end is <= t, i.e. smallest k with step_end(k) > t
        return int((t_ns - t0) // step_ns)

    def add_overlap(ns_per_step: np.ndarray, lo: int, hi: int) -> None:
        # Add the overlap of [lo, hi) with every step, in integer nanoseconds (exact).
        lo, hi = max(lo, t0), min(hi, t_end)
        if hi <= lo:
            return
        k0 = (lo - t0) // step_ns
        k1 = -((t0 - hi) // step_ns)  # ceil
        ks = np.arange(k0, k1, dtype=np.int64)
        a = np.maximum(t0 + ks * step_ns, lo)
        b = np.minimum(t0 + (ks + 1) * step_ns, hi)
        ns_per_step[ks] += b - a

    columns: Dict[tuple, np.ndarray] = {}
    vehicle_map: Dict[str, object] = {}
    grouped = {vid: g for vid, g in tracks.groupby("vehicle_id", sort=False)}
    for out_i, vid in enumerate(vehicle_ids):
        label = model_vehicle_label(out_i)
        vehicle_map[label] = vid
        atbase = np.zeros(n, dtype=bool)
        atac = np.zeros(n, dtype=bool)
        atdc = np.zeros(n, dtype=bool)
        driving = np.zeros(n, dtype=bool)
        consumption_wh = np.zeros(n)
        dist_km = np.zeros(n)
        # D39 shares, in nanoseconds per step until the division at the end
        share_ns = {flag: np.zeros(n, dtype=np.int64) for flag in SHARE_OF}

        g = grouped.get(vid)
        if g is None or g.empty:
            atbase[:] = assume_depot_before_first_track
            if assume_depot_before_first_track:
                share_ns["atbase"][:] = step_ns
        else:
            g = g.sort_values("_start", kind="mergesort")
            # Timestamp.value is UTC nanoseconds, the same scale as index.asi8.
            starts = np.array([t.value for t in g["_start"]], dtype=np.int64)
            stops = np.array([t.value for t in g["_stop"]], dtype=np.int64)
            kwh = g["_kwh"].to_numpy(dtype=float)
            km = g["_km"].to_numpy(dtype=float)
            locs = g["_loc"].to_numpy()

            # D39: a stop starts at the latest end of all tracks so far (module doc).
            stop_starts = np.maximum.accumulate(stops)

            if assume_depot_before_first_track:
                atbase[: max(0, min(first_step_after_end(starts[0]), n))] = True
                add_overlap(share_ns["atbase"], t0, int(starts[0]))

            for j in range(len(g)):
                s, e = int(starts[j]), int(stops[j])
                # Stop after this track: [e, next start), or to the end of the log.
                next_start = int(starts[j + 1]) if j + 1 < len(g) else t_end
                a = max(0, first_step_at_or_after(e))
                b = min(n, first_step_after_end(next_start))
                if locs[j] == DEPOT:
                    stop_flag = "atbase"
                else:
                    channel = channel_by_class.get(locs[j])
                    stop_flag = None
                    if channel is not None and (next_start - e) >= min_stop_ns:
                        stop_flag = "atac" if channel == "ac" else "atdc"
                if stop_flag is not None:
                    if a < b:
                        {"atbase": atbase, "atac": atac, "atdc": atdc}[stop_flag][a:b] = True
                    add_overlap(share_ns[stop_flag], int(stop_starts[j]), next_start)

                # Driving: every step that overlaps [s, e]; energy by overlap share.
                if e == s:
                    k = (s - t0) // step_ns
                    if 0 <= k < n:
                        driving[k] = True
                        consumption_wh[k] += kwh[j] * 1000.0
                        dist_km[k] += km[j]
                    continue
                k0 = max(0, (s - t0) // step_ns)
                k1 = min(n, -((t0 - e) // step_ns))  # ceil
                if k0 >= k1:
                    continue
                ks = np.arange(k0, k1)
                lo = np.maximum(t0 + ks * step_ns, s)
                hi = np.minimum(t0 + (ks + 1) * step_ns, e)
                share = np.clip(hi - lo, 0, None) / float(e - s)
                driving[ks] |= share > 0
                consumption_wh[ks] += kwh[j] * 1000.0 * share
                dist_km[ks] += km[j] * share

        atbase &= ~driving
        atac &= ~driving
        atdc &= ~driving
        columns[(label, "atbase")] = atbase
        columns[(label, "dsoc")] = np.zeros(n)
        columns[(label, "consumption")] = consumption_wh / step_h
        columns[(label, "atac")] = atac
        columns[(label, "atdc")] = atdc
        columns[(label, "dist")] = dist_km
        if with_shares:
            booleans = {"atbase": atbase, "atac": atac, "atdc": atdc}
            total_ns = sum(share_ns.values())
            if (total_ns > step_ns).any():
                raise RuntimeError(f"{label}: availability shares of one step add up to more than 1 (D39)")
            for flag, ns in share_ns.items():
                if (ns[booleans[flag]] != step_ns).any():
                    raise RuntimeError(f"{label}: a step with {flag} True has {SHARE_OF[flag]} < 1 (D39)")
                columns[(label, SHARE_OF[flag])] = ns / float(step_ns)

    log = pd.DataFrame(columns, index=index)
    log.columns = pd.MultiIndex.from_tuples(log.columns)
    log.attrs["vehicle_map"] = vehicle_map
    return log


def model_vehicle_label(position: int) -> str:
    """Model id of the vehicle at `position` of the vehicle list passed to build_bev_log
    (bev0, bev1, ...). The one place that turns a local vehicle_id into a model id: position
    i of the sorted local ids becomes bev<i> (D25 toll, decision D31)."""
    if int(position) != position or position < 0:
        raise ValueError(f"vehicle position must be a whole number >= 0, got {position!r}")
    return f"bev{int(position)}"


VEHICLE_MAP_SUFFIX = "_vehicle_map.csv"
VEHICLE_MAP_COLUMNS = ("model_id", "vehicle_id", "freight_forwarder")
"""Sidecar of a log: one row per model id with the local anonymised vehicle_id of the tracks
table (tracks_with_energy.csv) and its freight_forwarder. Read by tandem.plan.toll to join
per-truck data keyed by the local id (the tolled-km share, D31) onto the model ids."""


def vehicle_map_path(log_path: Path) -> Path:
    """<log stem>_vehicle_map.csv next to the log, the map of exactly that log."""
    log_path = Path(log_path)
    return log_path.with_name(log_path.stem + VEHICLE_MAP_SUFFIX)


def write_vehicle_map(vehicle_map: Dict[str, object], log_path: Path, forwarder) -> Path:
    """Write the sidecar of `log_path` from a log's attrs["vehicle_map"] (model id -> local
    vehicle_id). Ids only, no telematics. `forwarder` is the freight_forwarder the log was
    built from, required: a map without it cannot be checked against a depot config."""
    if forwarder is None or str(forwarder).strip() == "":
        raise ValueError("write_vehicle_map needs the freight_forwarder of the log")
    labels = list(vehicle_map)
    expected = [model_vehicle_label(i) for i in range(len(labels))]
    if labels != expected:
        raise ValueError(f"vehicle map labels must be {expected[:3]}... in order, got {labels[:3]}...")
    out = pd.DataFrame(
        {"model_id": labels, "vehicle_id": [vehicle_map[k] for k in labels], "freight_forwarder": str(forwarder)}
    )
    path = vehicle_map_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def write_bev_log(log: pd.DataFrame, path: Path) -> Path:
    """
    Write a log from build_bev_log in the two-row-header format REVOL-E-TION and
    fleet_state read: "time,bev0,..." / "time,atbase,...", then one row per step.
    """
    out = pd.DataFrame({("time", "time"): [t.isoformat(sep=" ") for t in log.index]})
    for col in log.columns:
        out[col] = log[col].to_numpy()
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def _guard_output(path: Path, force: bool) -> None:
    resolved = Path(path).resolve()
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] == "processed" and not force:
            raise SystemExit(
                f"refusing to write into data/processed ({resolved}): regenerating the "
                "processed bev_logs is decision D20, still open. Write elsewhere, or pass "
                "--force-processed once D20 is decided."
            )


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point: build a REVOL-E-TION bev_log from a tracks table and write it, return 0.

    Either over the fixed window --start to --end or, with --year-mode, as a simulation year of cycled
    observed weeks. Prints counts only.
    """
    parser = argparse.ArgumentParser(
        description="Build a REVOL-E-TION bev_log from a tracks table (D20/D21). "
        "Prints only counts, never vehicle-level rows."
    )
    parser.add_argument("--tracks", required=True, type=Path, help="tracks CSV")
    parser.add_argument("--out", required=True, type=Path, help="bev_log CSV to write")
    parser.add_argument("--start", default=None, help="log start, e.g. 2025-01-01 (required without --year-mode)")
    parser.add_argument("--end", default=None, help="log end, exclusive (required without --year-mode)")
    parser.add_argument("--freq", default="15min")
    parser.add_argument("--tz", default="Europe/Berlin")
    parser.add_argument("--depot-cids", default="", help="comma-separated cid values counted as depot")
    parser.add_argument("--forwarder", default=None, help="keep only rows with this freight_forwarder value")
    parser.add_argument(
        "--infrastructure",
        type=Path,
        default=None,
        help="YAML with a charging_infrastructure block; omit for no external charging",
    )
    parser.add_argument("--no-depot-before-first-track", action="store_true")
    parser.add_argument(
        "--no-shares", action="store_true", help="omit the D39 share columns, i.e. write the pre-D39 format"
    )
    parser.add_argument(
        "--force-processed", action="store_true", help="allow writing into data/processed (only after D20 is decided)"
    )
    year = parser.add_argument_group("year mode (D29, the docstring of tandem.prepare.year_profile)")
    year.add_argument(
        "--year-mode",
        action="store_true",
        help="cycle whole observed weeks onto a simulation year instead of --start/--end",
    )
    year.add_argument(
        "--obs-start", default=None, help="observed window start; default: midnight of the first track day"
    )
    year.add_argument(
        "--obs-end", default=None, help="observed window end, exclusive; default: midnight after the last track day"
    )
    year.add_argument(
        "--sim-start", default=None, help="first day of the simulation year, a Monday (scenario starttime)"
    )
    year.add_argument(
        "--sim-days", type=int, default=None, help="length of the simulation year in days (scenario sim_duration)"
    )
    year.add_argument(
        "--bundesland",
        default=None,
        help="Land for the public holidays, e.g. BY; required, no default (D29 open point)",
    )
    year.add_argument(
        "--optional-holidays", default="", help="comma-separated locally valid holidays, see tandem.prepare.holidays_de"
    )
    parser.add_argument(
        "--negative-energy",
        choices=("error", "zero"),
        default="error",
        help="tracks with negative energy (net recuperation): stop with an error "
        "(default) or set them to zero and report the count",
    )
    year.add_argument(
        "--expected-vehicles",
        type=int,
        default=None,
        help="vehicle count from the raw data (D27 point 6); the check fails if it differs",
    )
    args = parser.parse_args(argv)

    if args.year_mode:
        if args.start is not None or args.end is not None:
            raise SystemExit(
                "--start/--end set the plain log window and are not used with --year-mode, "
                "give the observed window as --obs-start/--obs-end"
            )
        missing = [
            name
            for name, value in (
                ("--sim-start", args.sim_start),
                ("--sim-days", args.sim_days),
                ("--bundesland", args.bundesland),
            )
            if value is None
        ]
        if missing:
            raise SystemExit(
                f"--year-mode needs {', '.join(missing)} explicitly. There is no default: "
                "the Bundesland of the depots is an open point of D29, the length is the "
                "scenario sim_duration."
            )
    elif args.start is None or args.end is None:
        parser.error("--start and --end are required unless --year-mode is given")

    _guard_output(args.out, args.force_processed)

    infrastructure = None
    if args.infrastructure is not None:
        import yaml
        from tandem.plan.config_loader import ChargingInfrastructure

        data = yaml.safe_load(args.infrastructure.read_text(encoding="utf-8")) or {}
        block = data.get("charging_infrastructure")
        if block is None:
            raise SystemExit(f"{args.infrastructure} has no charging_infrastructure block")
        infrastructure = ChargingInfrastructure.from_dict(block)

    tracks = pd.read_csv(args.tracks)
    if args.forwarder is not None:
        if "freight_forwarder" not in tracks.columns:
            raise SystemExit("--forwarder given but the table has no freight_forwarder column")
        tracks = tracks[tracks["freight_forwarder"].astype(str) == str(args.forwarder)]
    if args.negative_energy == "zero" and ENERGY_COLUMN in tracks.columns:
        # Net recuperation on short downhill tracks. Measured 2026-10-02: Depot A 2 of 6,888 tracks
        # (-1.2 kWh of 411,784 kWh), Depot B 3 of 13,881 (-1.4 kWh). Set to zero, counted, reported.
        energy = pd.to_numeric(tracks[ENERGY_COLUMN], errors="coerce")
        n_neg = int((energy < 0).sum())
        tracks = tracks.assign(**{ENERGY_COLUMN: energy.clip(lower=0)})
        print(f"negative track energy set to zero: {n_neg} track(s), {float(energy[energy < 0].sum()):.2f} kWh")

    def _parse_cid(value: str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value

    depot_cids = [_parse_cid(c) for c in args.depot_cids.split(",") if c.strip()]
    if args.year_mode:
        return _main_year(args, tracks, depot_cids, infrastructure)
    index = make_index(args.start, args.end, args.freq, args.tz)
    window = tracks[
        (_to_timestamps(tracks["stop_time"], index.tz) > index[0])
        & (_to_timestamps(tracks["start_time"], index.tz) < index[-1] + pd.Timedelta(args.freq))
    ]
    log = build_bev_log(
        tracks,
        index,
        depot_cids=depot_cids,
        infrastructure=infrastructure,
        vehicle_ids=sorted(window["vehicle_id"].unique().tolist()),
        assume_depot_before_first_track=not args.no_depot_before_first_track,
        with_shares=not args.no_shares,
    )
    write_bev_log(log, args.out)
    n_veh = len(log.attrs["vehicle_map"])
    print(f"wrote {args.out}: {len(index)} steps, {n_veh} vehicles")
    return 0


def _main_year(args, tracks: pd.DataFrame, depot_cids, infrastructure) -> int:
    """--year-mode branch of main (D29). Prints only counts."""
    from datetime import timedelta

    from tandem.prepare.holidays_de import holidays_between
    from tandem.prepare.year_profile import (
        build_year_bev_log,
        observed_window_from_tracks,
        write_check_report,
        year_profile_checks,
    )

    tz = args.tz
    if args.obs_start is None or args.obs_end is None:
        derived_start, derived_end = observed_window_from_tracks(tracks, tz)
    obs_start = pd.Timestamp(args.obs_start, tz=tz) if args.obs_start is not None else derived_start
    obs_end = pd.Timestamp(args.obs_end, tz=tz) if args.obs_end is not None else derived_end
    sim_start = pd.Timestamp(args.sim_start, tz=tz)
    optional = [o.strip() for o in args.optional_holidays.split(",") if o.strip()]
    try:
        holidays = holidays_between(obs_start.date(), obs_end.date() + timedelta(days=1), args.bundesland, optional)
        holidays.update(
            holidays_between(
                sim_start.date(), sim_start.date() + timedelta(days=args.sim_days + 1), args.bundesland, optional
            )
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    profile = build_year_bev_log(
        tracks,
        sim_start=sim_start,
        sim_days=args.sim_days,
        holidays=holidays,
        obs_start=obs_start,
        obs_end=obs_end,
        freq=args.freq,
        tz=tz,
        depot_cids=depot_cids,
        infrastructure=infrastructure,
        assume_depot_before_first_track=not args.no_depot_before_first_track,
        with_shares=not args.no_shares,
    )
    report = year_profile_checks(
        profile.observed_log,
        profile.year_log,
        profile.week_starts,
        sim_days=args.sim_days,
        expected_vehicles=args.expected_vehicles,
        raise_on_failure=False,
    )
    report["holidays"]["bundesland"] = args.bundesland
    report["holidays"]["optional"] = optional
    report["inputs"] = {
        "obs_start": obs_start.isoformat(),
        "obs_end": obs_end.isoformat(),
        "sim_start": sim_start.isoformat(),
        "sim_days": args.sim_days,
        "freq": args.freq,
        "depot_cids": [str(c) for c in depot_cids],
        "forwarder": args.forwarder,
        "dist_unit": "km",
        "shares": not args.no_shares,
        "infrastructure": args.infrastructure.as_posix() if args.infrastructure is not None else None,
        "negative_energy": args.negative_energy,
        "expected_vehicles": args.expected_vehicles,
    }
    report_path = write_check_report(report, args.out)
    if not report["passed"]:
        raise SystemExit(
            f"year profile checks failed, log NOT written, report {report_path}: " + "; ".join(report["failures"])
        )
    write_bev_log(profile.year_log, args.out)
    if args.forwarder is not None:
        # D31: model id -> local vehicle_id, so per-truck data of the tracks table (toll share)
        # can be joined onto the model ids without the raw tracks.
        map_path = write_vehicle_map(profile.year_log.attrs["vehicle_map"], args.out, args.forwarder)
        print(f"wrote {map_path}")
    print(
        f"wrote {args.out}: {len(profile.year_log)} steps, {report['vehicles']['synthetic']} vehicles, "
        f"{report['weeks']['observed_whole_weeks']} observed whole weeks cycled onto "
        f"{report['length']['days']} days"
    )
    print(f"wrote {report_path}: checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
