"""Stage 2 Analyze: descriptive statistics of how a fleet operates (D160, D185, D193). No model result.

Two inputs, one set of definitions and output formats:

* The trip table of stage 1 (``run_depot``, ``analyze_trips``, the ``tandem analyze`` command, D193). Stage 2 runs
  after stage 1 and before stage 3, so the stage command reads ``outputs/<depot>/prepare/trips.csv`` (else the depot's
  ``trips.csv``) and adds the energy columns only when stage 3 has run. The states, the observed window as period and
  the differences to the vehicle log are described in ``tandem.analyze.trip_stats``.
* The vehicle log of stage 3 (``run_depot_from_log``, ``analyze``), the input of the paper's duty cycle table
  (``analysis/duty_cycle_stats.py``). The rest of this docstring describes this path, the column formats hold for
  both. In the trip path ``summary.json`` meta names ``trips`` and ``energy`` instead of ``bev_log`` and has no step.

What the log path reads. The vehicle log of the depot (format in examples/README.md, section "Vehicle log"): two header
rows, per truck ``atbase``, ``consumption`` (W), ``dist`` (km, or m per ``demand.bev_log_dist_unit``), ``atdc``
and the D39 share columns, on a regular grid (15 min). The log is looked up as
``outputs/<depot>/electrify/bev_log.csv`` (written by stage 3) if it exists, else ``<depot>/timeseries/bev_log.csv``
(``find_bev_log``). ``toll_shares.csv`` of the depot adds the tolled share per truck if present, joined through the
vehicle map next to the log (``bev_log_vehicle_map.csv``).

Definitions. They are those of ``analysis/duty_cycle_stats.py`` (the paper's duty cycle table), which imports the
functions below, so the public tool and the paper statistics cannot drift apart. Days are calendar days in local
time (the timezone of the scenario template site), a truck-day is active with at least ``ACTIVE_KM`` km.

    daily km                distance per active truck-day
    daily kWh               traction energy per active truck-day, consumption x step length
    first departure         start of the first step of an active day that is not at the depot (atbase False)
    last arrival            end of the last step of an active day that is not at the depot
    depot dwell             hours at the depot per active day, sum of atbase_share x step length
    stops away (>= 15 min)  steps at a recorded public DC stop (atdc), counted as contiguous blocks; a block that
                            crosses midnight counts on its start day
    active days per year    active truck-days per truck, scaled to 365 days with the length of the log

Outputs in ``outputs/<depot>/analyze/`` (``write_outputs``):

``per_day.csv``, one row per truck and calendar day of the log:
    truck (model id bev<i>), vehicle_id (local id from the vehicle map, empty without map), date (YYYY-MM-DD,
    local), active (bool), km (km), kwh (kWh at the vehicle), depot_dwell_h (h), first_departure_h and
    last_arrival_h (h after local midnight, empty on a day without a step away from the depot, last arrival up to
    24), stops_away (count of atdc blocks), hours_at_stops_away (h).

``per_truck.csv``, one row per truck:
    truck, vehicle_id, active_days (count in the log), active_days_per_year (1/a), annual_km (km/a, log scaled to
    365 days), daily_km_mean, daily_km_median, daily_km_p90, daily_km_max (km, active days), daily_kwh_mean
    (kWh), kwh_per_km (kWh/km), first_departure_median_h, last_arrival_median_h (h after midnight),
    depot_dwell_h_mean (h per active day), stops_away_per_active_day_mean (1), hours_at_stops_away_mean (h per
    active day), tolled_share (1, empty without toll_shares.csv).

``summary.json``: ``meta`` (depot, log file relative to the repo, period, step length, days, trucks, definitions),
``fleet`` (the aggregates of ``fleet_aggregates``, the same keys and rounding as a row of the paper table, times as
HH:MM), ``percentiles`` (p10, p25, p50, p75, p90 of daily km, daily kWh, first departure h, last arrival h, depot
dwell h over all active truck-days, and of annual km over trucks).

Figures (SVG and PNG): ``daily_distance`` (histogram of km per active truck-day), ``depot_dwell_by_hour`` (mean share
of the fleet parked at the depot per hour of day, active days and all days), ``departure_arrival`` (histograms of
first departure and last arrival). No maps and no positions (D160: positions stay local).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ACTIVE_KM = 1.0
"""A truck-day is active with at least this distance, km (definition of analysis/duty_cycle_stats.py)."""
PERCENTILES = (10, 25, 50, 75, 90)
PER_DAY_COLUMNS = (
    "truck",
    "vehicle_id",
    "date",
    "active",
    "km",
    "kwh",
    "depot_dwell_h",
    "first_departure_h",
    "last_arrival_h",
    "stops_away",
    "hours_at_stops_away",
)
PER_TRUCK_COLUMNS = (
    "truck",
    "vehicle_id",
    "active_days",
    "active_days_per_year",
    "annual_km",
    "daily_km_mean",
    "daily_km_median",
    "daily_km_p90",
    "daily_km_max",
    "daily_kwh_mean",
    "kwh_per_km",
    "first_departure_median_h",
    "last_arrival_median_h",
    "depot_dwell_h_mean",
    "stops_away_per_active_day_mean",
    "hours_at_stops_away_mean",
    "tolled_share",
)
FIGURES = ("daily_distance", "depot_dwell_by_hour", "departure_arrival")


# --------------------------------------------------------------------------------------------- shared definitions
# The functions in this block are imported by analysis/duty_cycle_stats.py. Changing them changes the paper's
# duty cycle table, check it with that script before and after.


def hours(ts: pd.Series) -> np.ndarray:
    """Hour of day with fraction, e.g. 7.5 for 07:30."""
    return (ts.dt.hour + ts.dt.minute / 60.0).to_numpy()


def hhmm(x: float) -> str:
    """'HH:MM' of an hour of day, '' for NaN."""
    if not np.isfinite(x):
        return ""
    h = int(x) % 24
    return f"{h:02d}:{int(round((x - int(x)) * 60)) % 60:02d}"


def _flag(col: pd.Series) -> pd.Series:
    return col.astype(str).str.lower().eq("true")


def truck_days(df: pd.DataFrame, tid: str, step_h: float, dist_divisor: float = 1.0) -> pd.DataFrame:
    """One row per calendar day of the log for truck `tid` (index: date), local time index expected.

    Columns km, kwh, depot_dwell_h, first_departure_h, last_arrival_h, stops_away, hours_at_stops_away, active.
    `dist_divisor` converts the dist column to km (1000 for a log in m)."""
    sub = df[tid]
    dist = sub["dist"].astype(float) / dist_divisor
    away = ~_flag(sub["atbase"])
    atdc = _flag(sub["atdc"])
    day = pd.Series(df.index.date, index=df.index)
    km_day = dist.groupby(day).sum()
    kwh_day = sub["consumption"].astype(float).mul(step_h / 1e3).groupby(day).sum()
    dwell_day = sub["atbase_share"].astype(float).mul(step_h).groupby(day).sum()
    hod = pd.Series(df.index.hour + df.index.minute / 60.0, index=df.index)
    first_dep = hod[away].groupby(day[away]).min()
    last_arr = (hod[away] + step_h).groupby(day[away]).max()
    # a stop block starts here (blocks crossing midnight count on the start day)
    start = atdc & ~atdc.shift(1, fill_value=False)
    stops_day = start.astype(int).groupby(day).sum()
    stop_h_day = atdc.astype(int).mul(step_h).groupby(day).sum()
    out = pd.DataFrame({"km": km_day, "kwh": kwh_day, "depot_dwell_h": dwell_day})
    out["first_departure_h"] = first_dep.reindex(out.index)
    out["last_arrival_h"] = last_arr.reindex(out.index)
    out["stops_away"] = stops_day.reindex(out.index, fill_value=0)
    out["hours_at_stops_away"] = stop_h_day.reindex(out.index, fill_value=0)
    out["active"] = out["km"] >= ACTIVE_KM
    return out


def per_truck(df: pd.DataFrame, tid: str, step_h: float = 0.25, dist_divisor: float = 1.0) -> dict:
    """Arrays over the active days of one truck plus its active days and summed km (the record
    analysis/duty_cycle_stats.py aggregates). ``annual_km`` is the km of the whole log, not scaled."""
    days = truck_days(df, tid, step_h, dist_divisor)
    act = days[days["active"]]
    return {
        "km": act["km"].to_numpy(),
        "kwh": act["kwh"].to_numpy(),
        "dwell": act["depot_dwell_h"].to_numpy(),
        "dep": act["first_departure_h"].dropna().to_numpy(),
        "arr": act["last_arrival_h"].dropna().to_numpy(),
        "stops": act["stops_away"].to_numpy(),
        "stop_h": act["hours_at_stops_away"].to_numpy(),
        "active_days": len(act),
        "annual_km": float(df[tid]["dist"].astype(float).sum() / dist_divisor),
    }


def fleet_aggregates(rows: List[dict]) -> dict:
    """Aggregates over the records of `per_truck` (one per truck), keys and rounding as one row of the paper's
    duty cycle table (analysis/duty_cycle_stats.py summarise, without depot, group and toll)."""
    cat = lambda k: np.concatenate([r[k] for r in rows]) if rows else np.array([])  # noqa: E731
    km, kwh, dwell, dep, arr = cat("km"), cat("kwh"), cat("dwell"), cat("dep"), cat("arr")
    stops, stop_h = cat("stops"), cat("stop_h")
    ann = np.array([r["annual_km"] for r in rows])
    q = lambda a, p: float(np.percentile(a, p)) if a.size else float("nan")  # noqa: E731
    return {
        "trucks": len(rows),
        "active_days_per_year_mean": round(float(np.mean([r["active_days"] for r in rows])), 1) if rows else None,
        "daily_km_mean": round(float(km.mean()), 1) if km.size else None,
        "daily_km_median": round(q(km, 50), 1),
        "daily_km_p90": round(q(km, 90), 1),
        "daily_km_max": round(float(km.max()), 1) if km.size else None,
        "annual_km_mean": round(float(ann.mean()), 0) if ann.size else None,
        "annual_km_min": round(float(ann.min()), 0) if ann.size else None,
        "annual_km_max": round(float(ann.max()), 0) if ann.size else None,
        "daily_kwh_mean": round(float(kwh.mean()), 1) if kwh.size else None,
        "daily_kwh_p90": round(q(kwh, 90), 1),
        "kwh_per_km": round(float(kwh.sum() / km.sum()), 3) if km.size and km.sum() > 0 else None,
        "first_departure_median": hhmm(q(dep, 50)),
        "first_departure_p25": hhmm(q(dep, 25)),
        "first_departure_p75": hhmm(q(dep, 75)),
        "last_arrival_median": hhmm(q(arr, 50)),
        "last_arrival_p25": hhmm(q(arr, 25)),
        "last_arrival_p75": hhmm(q(arr, 75)),
        "depot_dwell_h_per_active_day_mean": round(float(dwell.mean()), 1) if dwell.size else None,
        "stops_away_15min_per_active_day_mean": round(float(stops.mean()), 2) if stops.size else None,
        "hours_at_stops_away_per_active_day_mean": round(float(stop_h.mean()), 2) if stop_h.size else None,
    }


# ------------------------------------------------------------------------------------------------- reading inputs


def find_bev_log(depot, outputs_root: Path) -> Path:
    """The vehicle log of a depot: stage 3 output if present, else the depot's own timeseries/bev_log.csv."""
    staged = Path(outputs_root) / depot.name / "electrify" / "bev_log.csv"
    if staged.is_file():
        return staged
    if depot.bev_log.is_file():
        return depot.bev_log
    raise FileNotFoundError(
        f"no vehicle log for depot '{depot.name}': neither {staged} nor {depot.bev_log}. Run `tandem electrify` first."
    )


def vehicle_map_for(log_path: Path, depot) -> Optional[pd.DataFrame]:
    """model_id -> vehicle_id map next to the log, else next to the depot's own log, else None.
    The freight_forwarder column is dropped (no forwarder names in outputs)."""
    for log in (Path(log_path), depot.bev_log):
        path = log.with_name(log.stem + "_vehicle_map.csv")
        if path.is_file():
            df = pd.read_csv(path, dtype={"model_id": str})
            return df[["model_id", "vehicle_id"]]
    return None


def scenario_timezone(scenario_csv: Path):
    """Timezone of the site in the scenario template (scenario,latitude/longitude), as REVOL-E-TION resolves it."""
    from tandem.plan.fleet_state import _scenario_timezone

    t = pd.read_csv(scenario_csv, dtype=str)
    col = [c for c in t.columns if c not in ("block", "key")][0]

    def val(key):
        return float(t.loc[(t["block"] == "scenario") & (t["key"] == key), col].values[0])

    return _scenario_timezone(val("latitude"), val("longitude"))


def read_log(path: Path, tz) -> pd.DataFrame:
    """Vehicle log with a local-time index (two header rows, first column the step start)."""
    df = pd.read_csv(path, header=[0, 1], index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(tz)
    return df


def step_hours(index: pd.DatetimeIndex) -> float:
    """Step length of the log in hours, from the regular grid. Raises on an irregular grid."""
    diffs = pd.Series(index[1:] - index[:-1]).unique()
    if len(diffs) != 1:
        raise ValueError(f"vehicle log is not on a regular grid, steps {sorted(set(diffs))[:3]} ...")
    return pd.Timedelta(diffs[0]).total_seconds() / 3600.0


def truck_ids(df: pd.DataFrame) -> List[str]:
    """Truck ids of a vehicle log, from the first column level, sorted by the number after the third character."""
    return sorted({c[0] for c in df.columns}, key=lambda s: int(s[3:]) if s[3:].isdigit() else s)


def dist_divisor_for(unit: str) -> float:
    """Divisor that converts the log distance unit to km: 1000 for 'm', 1 for 'km'. Raises on any other unit."""
    if unit not in ("km", "m"):
        raise ValueError(f"dist unit must be 'km' or 'm', got {unit!r}")
    return 1000.0 if unit == "m" else 1.0


# ------------------------------------------------------------------------------------------------------- analysis


@dataclass
class FleetAnalysis:
    """Result of the log-based fleet analysis.

    Holds the per-day and per-truck tables, a summary dict and the hourly share of the fleet at the depot.
    """

    per_day: pd.DataFrame
    per_truck: pd.DataFrame
    summary: Dict
    hourly_at_depot: pd.DataFrame  # index hour 0..23, columns active_days, all_days (share of fleet at the depot)


def analyze(
    df: pd.DataFrame,
    *,
    dist_unit: str = "km",
    vehicle_map: Optional[pd.DataFrame] = None,
    tolled_share: Optional[Dict[object, float]] = None,
    meta: Optional[Dict] = None,
) -> FleetAnalysis:
    """All statistics of one depot from a vehicle log with local-time index (``read_log``).

    `tolled_share` maps the local vehicle_id to its tolled share (needs `vehicle_map`)."""
    step_h = step_hours(df.index)
    div = dist_divisor_for(dist_unit)
    log_days = len(df.index) * step_h / 24.0
    local = dict(zip(vehicle_map["model_id"], vehicle_map["vehicle_id"])) if vehicle_map is not None else {}
    days_by_truck = {tid: truck_days(df, tid, step_h, div) for tid in truck_ids(df)}
    records = {tid: per_truck(df, tid, step_h, div) for tid in days_by_truck}
    per_day = _per_day_frame(days_by_truck, local)

    # Share of the fleet at the depot per hour of day (atbase_share), over active truck-days and over all days.
    hod = df.index.hour
    dates = pd.Index(df.index.date)
    act_cols, all_cols = [], []
    for tid in truck_ids(df):
        share = df[tid]["atbase_share"].astype(float).to_numpy()
        active_dates = set(per_day.loc[(per_day["truck"] == tid) & per_day["active"], "date"])
        mask = np.array([str(d) in active_dates for d in dates])
        all_cols.append(pd.Series(share, index=hod))
        act_cols.append(pd.Series(np.where(mask, share, np.nan), index=hod))
    hourly = pd.DataFrame(
        {
            "active_days": pd.concat(act_cols).groupby(level=0).mean(),
            "all_days": pd.concat(all_cols).groupby(level=0).mean(),
        }
    ).reindex(range(24))
    hourly.index.name = "hour"

    meta = dict(
        meta or {},
        step_h=step_h,
        log_days=log_days,
        trucks=len(days_by_truck),
        period_start=str(df.index[0]),
        period_end=str(df.index[-1] + pd.Timedelta(hours=step_h)),
        active_km_threshold=ACTIVE_KM,
        note="Descriptive statistics of the vehicle log, no model result. Per-year values are the "
        "log scaled to 365 days.",
    )
    return _assemble(per_day, records, 365.0 / log_days, local, tolled_share, hourly, meta, energy=True)


def _per_day_frame(days_by_truck: Dict[str, pd.DataFrame], local: Dict) -> pd.DataFrame:
    """per_day.csv rows from the day frames of each truck (index: date)."""
    day_frames = []
    for tid, days in days_by_truck.items():
        d = days.reset_index(names="date")
        d.insert(0, "vehicle_id", local.get(tid))
        d.insert(0, "truck", tid)
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        day_frames.append(d[list(PER_DAY_COLUMNS)])
    return pd.concat(day_frames, ignore_index=True)


def _assemble(
    per_day: pd.DataFrame,
    records: Dict[str, dict],
    scale: float,
    local: Dict,
    tolled_share: Optional[Dict[object, float]],
    hourly: pd.DataFrame,
    meta: Dict,
    energy: bool,
) -> FleetAnalysis:
    """per_truck table and summary from the day rows and the per-truck records (``per_truck`` format), shared by
    the vehicle-log path (``analyze``) and the trip-table path (``analyze_trips``). `scale` maps the period to 365
    days. Without `energy` the energy aggregates are None."""
    truck_rows = []
    for tid, rec in records.items():
        km = rec["km"]
        med = lambda a: float(np.median(a)) if a.size else float("nan")  # noqa: E731
        share = None
        if tolled_share is not None and tid in local:
            share = tolled_share.get(local[tid])
        truck_rows.append(
            {
                "truck": tid,
                "vehicle_id": local.get(tid),
                "active_days": rec["active_days"],
                "active_days_per_year": rec["active_days"] * scale,
                "annual_km": rec["annual_km"] * scale,
                "daily_km_mean": float(km.mean()) if km.size else float("nan"),
                "daily_km_median": med(km),
                "daily_km_p90": float(np.percentile(km, 90)) if km.size else float("nan"),
                "daily_km_max": float(km.max()) if km.size else float("nan"),
                "daily_kwh_mean": float(rec["kwh"].mean()) if km.size and energy else float("nan"),
                "kwh_per_km": float(rec["kwh"].sum() / km.sum())
                if km.size and km.sum() > 0 and energy
                else float("nan"),
                "first_departure_median_h": med(rec["dep"]),
                "last_arrival_median_h": med(rec["arr"]),
                "depot_dwell_h_mean": float(rec["dwell"].mean()) if km.size else float("nan"),
                "stops_away_per_active_day_mean": float(rec["stops"].mean()) if km.size else float("nan"),
                "hours_at_stops_away_mean": float(rec["stop_h"].mean()) if km.size else float("nan"),
                "tolled_share": share,
            }
        )
    per_truck_df = pd.DataFrame(truck_rows, columns=list(PER_TRUCK_COLUMNS))

    act = per_day[per_day["active"]]

    def pct(s):
        return {f"p{p}": (float(np.percentile(s.dropna(), p)) if s.dropna().size else None) for p in PERCENTILES}

    fleet = fleet_aggregates(list(records.values()))
    if not energy:
        for key in ("daily_kwh_mean", "daily_kwh_p90", "kwh_per_km"):
            fleet[key] = None
    fleet["active_days_per_year_mean"] = (
        round(float(per_truck_df["active_days_per_year"].mean()), 1) if len(per_truck_df) else None
    )
    for key in ("annual_km_mean", "annual_km_min", "annual_km_max"):
        if fleet[key] is not None:
            fleet[key] = round(float(getattr(per_truck_df["annual_km"], key.rsplit("_", 1)[1])()), 0)
    if per_truck_df["tolled_share"].notna().any():
        fleet["tolled_share_mean"] = round(float(per_truck_df["tolled_share"].astype(float).mean()), 3)
    summary = {
        "meta": meta,
        "fleet": fleet,
        "percentiles": {
            "daily_km": pct(act["km"]),
            "daily_kwh": pct(act["kwh"]),
            "first_departure_h": pct(act["first_departure_h"]),
            "last_arrival_h": pct(act["last_arrival_h"]),
            "depot_dwell_h": pct(act["depot_dwell_h"]),
            "annual_km": pct(per_truck_df["annual_km"]),
        },
    }
    return FleetAnalysis(per_day=per_day, per_truck=per_truck_df, summary=summary, hourly_at_depot=hourly)


# -------------------------------------------------------------------------------------------------------- figures


def _figures(result: FleetAnalysis, out_dir: Path) -> List[Path]:
    from tandem import figstyle as fs

    plt = fs.pyplot()
    written: List[Path] = []
    act = result.per_day[result.per_day["active"]]

    fig, ax = fs.figure()
    km = act["km"].to_numpy()
    if km.size:
        ax.hist(km, bins=min(30, max(5, int(np.sqrt(km.size)))), color=fs.BLUE, edgecolor=fs.INK, linewidth=fs.LW_AXIS)
    ax.set_xlabel("Distance per active truck-day (km)")
    ax.set_ylabel("Truck-days")
    written += fs.save(fig, out_dir / "daily_distance")
    plt.close(fig)

    fig, ax = fs.figure()
    h = result.hourly_at_depot
    ax.step(
        np.arange(25),
        np.append(h["all_days"].to_numpy(), h["all_days"].to_numpy()[-1]),
        where="post",
        color=fs.INK,
        linewidth=fs.LW_DATA,
        linestyle="--",
        label="All days",
    )
    ax.step(
        np.arange(25),
        np.append(h["active_days"].to_numpy(), h["active_days"].to_numpy()[-1]),
        where="post",
        color=fs.BLUE,
        linewidth=fs.LW_DATA,
        label="Active days",
    )
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Share of trucks at the depot")
    ax.legend(frameon=False, loc="lower left")
    written += fs.save(fig, out_dir / "depot_dwell_by_hour")
    plt.close(fig)

    fig, ax = fs.figure()
    bins = np.arange(0, 24.5, 0.5)
    dep = act["first_departure_h"].dropna().to_numpy()
    arr = act["last_arrival_h"].dropna().to_numpy()
    ax.hist(dep, bins=bins, color=fs.BLUE, edgecolor=fs.INK, linewidth=fs.LW_AXIS, label="First departure")
    ax.hist(arr, bins=bins, color=fs.ORANGE, edgecolor=fs.INK, linewidth=fs.LW_AXIS, alpha=0.8, label="Last arrival")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Truck-days")
    ax.legend(frameon=False)
    written += fs.save(fig, out_dir / "departure_arrival")
    plt.close(fig)
    return written


def write_outputs(result: FleetAnalysis, out_dir: Path, figures: bool = True) -> List[Path]:
    """per_day.csv, per_truck.csv, summary.json and the figures into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in (("per_day.csv", result.per_day), ("per_truck.csv", result.per_truck)):
        frame.to_csv(out_dir / name, index=False, float_format="%.4f", lineterminator="\n")
        written.append(out_dir / name)
    from tandem.figstyle import json_clean

    (out_dir / "summary.json").write_text(
        json.dumps(json_clean(result.summary), indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    written.append(out_dir / "summary.json")
    if figures:
        written += _figures(result, out_dir)
    return written


def _rel_to(path: Path, repo_root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _tolled_shares(depot, warn) -> Optional[Dict[str, float]]:
    """tolled_share per local vehicle_id (as text) from the depot's toll_shares.csv. Optional: without the file a
    warning and None (the tolled_share column stays empty)."""
    if not depot.toll_shares.is_file():
        warn(f"warning: no {depot.toll_shares}, the tolled share column stays empty (format: DATA.md section 8)")
        return None
    t = pd.read_csv(depot.toll_shares, dtype={"vehicle_id": str})
    return dict(zip(t["vehicle_id"].str.strip(), t["tolled_share"].astype(float)))


def run_depot_from_log(
    depot, outputs_root: Path, out_dir: Path, *, dist_unit: str, repo_root: Path, figures: bool = True, warn=print
) -> FleetAnalysis:
    """The statistics from the vehicle log of stage 3 (the definitions of the paper's duty cycle table): find the
    log, analyze, write. Returns the analysis. The stage command reads the trip table instead (``run_depot``)."""
    log = find_bev_log(depot, outputs_root)
    tz = scenario_timezone(depot.scenario)
    df = read_log(log, tz)
    vmap = vehicle_map_for(log, depot)
    shares = None
    if vmap is not None:
        shares = _tolled_shares(depot, warn)
        if shares is not None:
            vmap = vmap.assign(vehicle_id=vmap["vehicle_id"].astype(str).str.strip())
    result = analyze(
        df,
        dist_unit=dist_unit,
        vehicle_map=vmap,
        tolled_share=shares,
        meta={"depot": depot.name, "bev_log": _rel_to(log, repo_root), "timezone": str(tz), "dist_unit": dist_unit},
    )
    write_outputs(result, out_dir, figures=figures)
    return result


# ------------------------------------------------------------------------------------- trip table (stage 2, D193)


def find_trip_table(depot, outputs_root: Path) -> Path:
    """The trip table of a depot: stage 1 output if present, else the depot's own trips.csv."""
    staged = Path(outputs_root) / depot.name / "prepare" / "trips.csv"
    if staged.is_file():
        return staged
    if depot.trips.is_file():
        return depot.trips
    raise FileNotFoundError(
        f"no trip table for depot '{depot.name}': neither {staged} nor {depot.trips}. Run `tandem prepare` first."
    )


def depot_timezone(depot):
    """Time zone of the depot: ``timezone`` of depot.yaml, else the site of the scenario template."""
    tz = depot.settings().get("timezone")
    if tz:
        return tz
    if depot.scenario.is_file():
        return scenario_timezone(depot.scenario)
    raise FileNotFoundError(
        f"no time zone for depot '{depot.name}': set 'timezone' in {depot.settings_file} "
        f"or provide the scenario template {depot.scenario} "
        "(template: examples/example_depot/scenarios/base.csv)"
    )


def _same_trips(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    keys = ["vehicle_id", "start_time", "stop_time"]
    if len(a) != len(b) or any(k not in b.columns for k in keys):
        return False
    return all((a[k].astype(str).str.strip().to_numpy() == b[k].astype(str).str.strip().to_numpy()).all() for k in keys)


def trip_energy(trips: pd.DataFrame, depot, outputs_root: Path, warn=print):
    """(kWh per trip aligned with `trips`, source path) from stage 3, or (None, None) without a stage 3 output.

    Stage 3 output: ``outputs/<depot>/electrify/trips_with_energy.csv`` if it holds the same trips (vehicle,
    start, stop), else the energy column of `trips` itself when every trip has a value (a table installed by
    ``tandem electrify --install``)."""
    from tandem.prepare.bev_log_builder import ENERGY_COLUMN

    staged = Path(outputs_root) / depot.name / "electrify" / "trips_with_energy.csv"
    if staged.is_file():
        te = pd.read_csv(staged, dtype={"vehicle_id": str})
        if _same_trips(trips, te) and ENERGY_COLUMN in te.columns:
            energy = pd.to_numeric(te[ENERGY_COLUMN], errors="coerce")
            if energy.notna().all():
                return energy.reset_index(drop=True), staged
        warn(
            f"warning: {staged} does not belong to the current trip table (rerun `tandem electrify`), "
            "energy columns left empty"
        )
        return None, None
    if ENERGY_COLUMN in trips.columns:
        energy = pd.to_numeric(trips[ENERGY_COLUMN], errors="coerce")
        if len(energy) and energy.notna().all():
            return energy.reset_index(drop=True), None
    return None, None


def analyze_trips(
    trips: pd.DataFrame,
    *,
    tz,
    window: tuple,
    infrastructure=None,
    energy_kwh: Optional[pd.Series] = None,
    tolled_share: Optional[Dict[str, float]] = None,
    meta: Optional[Dict] = None,
) -> FleetAnalysis:
    """All statistics of one depot from its trip table (``tandem.analyze.trip_stats``), the outputs and formats of
    ``analyze``. `window` is the observed window (start, end exclusive, local midnights), `infrastructure` the
    ``charging_infrastructure`` of depot.yaml (DC stops away), `energy_kwh` the energy per trip aligned with
    `trips` (None: energy columns empty), `tolled_share` keyed by the local vehicle_id as text."""
    from tandem.analyze import trip_stats as ts
    from tandem.prepare.bev_log_builder import _external_channel_by_class, model_vehicle_label
    from tandem.prepare.telematics import vehicle_ids_sorted

    w0, w1 = window
    with_energy = energy_kwh is not None
    t = ts.prepare_trips(trips, tz, energy_kwh)
    channel_by_class = _external_channel_by_class(infrastructure)
    min_stop_ns = None
    if channel_by_class:
        if infrastructure.min_stop_h is None or isinstance(infrastructure.min_stop_h, str):
            raise ValueError(
                f"charging_infrastructure '{infrastructure.name}' charges externally but min_stop_h is "
                f"{infrastructure.min_stop_h!r}; no value is invented for it"
            )
        min_stop_ns = int(round(float(infrastructure.min_stop_h) * 3600e9))
    days, edges = ts.day_edges(w0, w1, tz)
    local, days_by_truck, records, states = {}, {}, {}, {}
    grouped = {vid: g for vid, g in t.groupby("vehicle_id", sort=False)}
    for i, vid in enumerate(vehicle_ids_sorted(t["vehicle_id"].unique())):
        tid = model_vehicle_label(i)
        local[tid] = vid
        d, st = ts.truck_days_from_trips(grouped[vid], days, edges, tz, channel_by_class, min_stop_ns, with_energy)
        days_by_truck[tid], states[tid] = d, st
        act = d[d["active"]]
        records[tid] = {
            "km": act["km"].to_numpy(),
            "kwh": act["kwh"].to_numpy(),
            "dwell": act["depot_dwell_h"].to_numpy(),
            "dep": act["first_departure_h"].dropna().to_numpy(),
            "arr": act["last_arrival_h"].dropna().to_numpy(),
            "stops": act["stops_away"].to_numpy(),
            "stop_h": act["hours_at_stops_away"].to_numpy(),
            "active_days": len(act),
            "annual_km": float(d["km"].sum()),
        }
    per_day = _per_day_frame(days_by_truck, local)
    hourly = ts.hourly_at_depot(states, per_day, w0, w1, tz)
    window_days = (int(edges[-1]) - int(edges[0])) / 86400e9
    meta = dict(
        meta or {},
        trucks=len(records),
        period_start=str(w0),
        period_end=str(w1),
        days=len(days),
        log_days=window_days,
        step_h=None,
        active_km_threshold=ACTIVE_KM,
        stops_away_definition="stops after a trip at a location class with DC charging in "
        "charging_infrastructure of depot.yaml, at least its min_stop_h",
        note="Descriptive statistics of the trip table, no model result. Per-year values are the observed "
        "window scaled to 365 days." + ("" if with_energy else " Energy columns need stage 3 (tandem electrify)."),
    )
    return _assemble(per_day, records, 365.0 / window_days, local, tolled_share, hourly, meta, energy=with_energy)


def run_depot(
    depot, outputs_root: Path, out_dir: Path, *, repo_root: Path, figures: bool = True, warn=print
) -> FleetAnalysis:
    """Stage 2 for one depot from its trip table (D193): find the trips, analyze, write. Returns the analysis."""
    from tandem.electrify.trips import infrastructure_from, observation_from
    from tandem.prepare.year_profile import observed_window_from_tracks

    trips_path = find_trip_table(depot, outputs_root)
    trips = pd.read_csv(trips_path, dtype={"vehicle_id": str})
    tz = depot_timezone(depot)
    settings = depot.settings()
    report_path = trips_path.parent / "prepare_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    try:
        window = observation_from(settings, report, tz)
    except ValueError:
        window = observed_window_from_tracks(trips, tz)
    energy, energy_path = trip_energy(trips, depot, outputs_root, warn)
    result = analyze_trips(
        trips,
        tz=tz,
        window=window,
        infrastructure=infrastructure_from(settings),
        energy_kwh=energy,
        tolled_share=_tolled_shares(depot, warn),
        meta={
            "depot": depot.name,
            "trips": _rel_to(trips_path, repo_root),
            "timezone": str(tz),
            "energy": (
                _rel_to(energy_path, repo_root)
                if energy_path is not None
                else "trip table"
                if energy is not None
                else None
            ),
        },
    )
    write_outputs(result, out_dir, figures=figures)
    return result
