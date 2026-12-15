"""
Build the D29 year bev_log of Depot C (UK) from the local telematics extraction.

    python -m tandem.prepare.uk_depot_c.create_uk_depot_c_log \
        --config configs/preprocessing/uk_depot_c.yaml \
        --energy-transfer-log data/processed/inputs/depot_a/timeseries/bev_log_365d.csv

No network, no telematics request: reads only the files under ``inputs`` of the config.
Chain: transform_uk_telematics (legs, night shifts over the logger's day cut joined, D94 addendum ->
tracks table) -> year_profile.build_year_bev_log ->
year_profile_checks, then the same three files as the DE logs:
``<stem>.csv``, ``<stem>_checks.json``, ``<stem>_vehicle_map.csv``.

The stem is ``bev_log_<sim_days>d``, plus ``_<fleet mode>`` and ``_<away mode>`` when they
differ from the D91 recommendation, plus ``_provisional`` whenever a leg distance is imputed
or the energy per km is not a sourced parameter. A provisional log can never be written
under the plain name. Prints counts only, never leg-level rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import yaml

from tandem.prepare.bev_log_builder import write_bev_log, write_vehicle_map
from tandem.prepare.holidays_uk import holidays_between
from tandem.prepare.transforms import transform_uk_telematics as uk
from tandem.electrify import uk_depot_c as lng
from tandem.prepare.year_profile import build_year_bev_log, write_check_report, year_profile_checks

ROOT = Path(__file__).resolve().parents[4]
RECOMMENDED = {"fleet": "home_base", "away_charging": "public", "distance": "measured_only"}
# Status of the three D91 options as recorded in the internal decision log (D91, D92, D94), written into
# the check report. Only the fleet definition is still open.
OPTION_STATUS = {
    "fleet": "D91 Frage 1 bound to D94 (a): trucks assigned to the main site. The truck list is not "
    "named yet, home_base (D91 (a) definition) stands in, OPEN",
    "away_charging": "D91 Frage 2 (c), decided 2026-11-02: depot plus public charging as DE (D37)",
    "distance": "D91 Frage 3 (a) via D92, decided 2026-11-02: full GPS pull, legs without GPS km filled "
    "by the configured method and labelled",
}
ENERGY_METHODS = ("per_km", "longitudinal_model")


def _path(value) -> Optional[Path]:
    if value in (None, ""):
        return None
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def is_todo(value) -> bool:
    """Return True if `value` is a string starting with 'TODO' (an open parameter placeholder)."""
    return isinstance(value, str) and value.strip().startswith("TODO")


def energy_from_log(path: Path) -> float:
    """Fleet mean kWh per km of an existing bev_log (sum energy / sum dist, dist in km)."""
    log = pd.read_csv(path, header=[0, 1], index_col=0)
    times = pd.to_datetime(log.index[:2], utc=True)
    step_h = (times[1] - times[0]) / pd.Timedelta(hours=1)
    cons = log.xs("consumption", axis=1, level=1).to_numpy(dtype=float).sum() * step_h / 1000.0
    dist = log.xs("dist", axis=1, level=1).to_numpy(dtype=float).sum()
    if dist <= 0:
        raise SystemExit(f"{path}: no distance, cannot derive kWh/km")
    return float(cons / dist)


def usable_wh_from_template(path: Path) -> float:
    """Usable battery window of the reference truck from a scenario template CSV."""
    rows = pd.read_csv(path, header=None, names=["block", "key", "value"], dtype=str)

    def get(k):
        return float(rows.loc[(rows["block"] == "bev") & (rows["key"] == k), "value"].iloc[0])

    return get("size_storage_preexisting") * (get("soc_max") - get("soc_min"))


def log_stem(sim_days: int, fleet: str, away: str, provisional: bool) -> str:
    """Return the file stem of the log: bev_log_<sim_days>d plus non-default fleet and away modes and '_provisional'."""
    stem = f"bev_log_{sim_days}d"
    if fleet != RECOMMENDED["fleet"]:
        stem += f"_{fleet}"
    if away != RECOMMENDED["away_charging"]:
        stem += f"_{away}"
    return stem + ("_provisional" if provisional else "")


def _guard_output(out_dir: Path) -> None:
    parts = [p.lower() for p in out_dir.resolve().parts]
    if not any(parts[i] == "data" and parts[i + 1] == "processed" for i in range(len(parts) - 1)):
        raise SystemExit(f"refusing to write outside data/processed (not in git): {out_dir}")


def daily_energy_stats(observed_log: pd.DataFrame) -> dict:
    """Return mean, median, 95th percentile and maximum of the energy in kWh per truck and driving day.

    Energy is the 'consumption' column (W) times the step length, summed per local calendar day. Days
    without consumption are left out.
    """
    step_h = (observed_log.index[1] - observed_log.index[0]) / pd.Timedelta(hours=1)
    labels = list(dict.fromkeys(observed_log.columns.get_level_values(0)))
    days = observed_log.index.tz_localize(None).normalize()
    per_day = []
    for v in labels:
        e = pd.Series(observed_log[(v, "consumption")].to_numpy(dtype=float) * step_h / 1000.0, index=days)
        d = e.groupby(level=0).sum()
        per_day.append(d[d > 0])
    allv = pd.concat(per_day) if per_day else pd.Series(dtype=float)
    q = allv.quantile([0.5, 0.95]) if len(allv) else pd.Series([np.nan, np.nan], index=[0.5, 0.95])
    return {
        "unit": "kWh per truck and driving day (local calendar day)",
        "driving_truck_days": int(len(allv)),
        "mean": float(allv.mean()),
        "median": float(q[0.5]),
        "p95": float(q[0.95]),
        "max": float(allv.max()),
    }


def longitudinal_energy_report(
    legs: pd.DataFrame, leg_table: pd.DataFrame, tracks: pd.DataFrame, base: dict, status: Optional[dict] = None
) -> tuple:
    """Coverage of the energy per leg (D92 (c)) over the fleet's legs with km > 0, and the
    resulting kWh per km of the observed tracks per truck. Returns (report, legs without a
    cached track). Counts and ratios only, no leg rows. ``status`` ({leg_id: status}) replaces
    the one of leg_table, for legs joined over midnight."""
    if status is None:
        status = dict(zip(leg_table["leg_id"], leg_table["status"]))
    driving = legs[legs["km"] > 0]
    cls = driving["leg_id"].map(
        lambda i: "modelled" if status.get(i) == "ok" else ("fallback_chapter4_rule" if i in status else "no_track")
    )
    km = driving.groupby(cls)["km"].sum()
    total_km = float(driving["km"].sum())
    by_truck = tracks.groupby("vehicle_id")[["energy_consumption_kwh_cleaned", "distance_km"]].sum()
    by_truck = by_truck[by_truck["distance_km"] > 0]
    ok = leg_table[leg_table["status"] == "ok"]
    report = dict(base)
    report.update(
        {
            "kwh_per_km_fallback": base["kwh_per_km"],
            "legs_modelled": int((cls == "modelled").sum()),
            "legs_fallback_chapter4_rule": int((cls == "fallback_chapter4_rule").sum()),
            "legs_no_track": int((cls == "no_track").sum()),
            "km_share": {k: float(v / total_km) if total_km else 0.0 for k, v in km.items()},
            "kwh_per_km_modelled_legs": float(ok["energy_kwh_ok"].sum() / ok["km_ok"].sum()) if len(ok) else None,
            "kwh_per_km_by_truck_observed": {
                str(t): float(r["energy_consumption_kwh_cleaned"] / r["distance_km"]) for t, r in by_truck.iterrows()
            },
        }
    )
    return report, report["legs_no_track"]


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point: build, check and write the year bev_log of Depot C with its report and vehicle map.

    Returns 0. With --dry-run only the report is printed. Failed year profile checks stop with SystemExit
    and no log is written.
    """
    ap = argparse.ArgumentParser(description="Depot C bev_log from local telematics files (no network).")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "preprocessing" / "uk_depot_c.yaml")
    ap.add_argument("--fleet", choices=uk.FLEET_MODES, default=None, help="D91 question 1, overrides the config")
    ap.add_argument("--away-charging", choices=uk.AWAY_CHARGING_MODES, default=None, help="D91 question 2")
    ap.add_argument("--distance", choices=uk.DISTANCE_METHODS, default=None, help="D91 question 3")
    ap.add_argument("--gps-km", type=Path, default=None, help="CSV leg_id,gps_km (full GPS pull drop-in)")
    ap.add_argument("--no-segmentation", action="store_true")
    energy = ap.add_mutually_exclusive_group()
    energy.add_argument(
        "--energy-kwh-per-km",
        type=float,
        default=None,
        help="explicit value, needs --energy-source; marks the log provisional",
    )
    energy.add_argument(
        "--energy-transfer-log",
        type=Path,
        default=None,
        help="derive kWh/km from an existing DE bev_log (provisional transfer)",
    )
    ap.add_argument("--energy-source", default=None, help="source text for --energy-kwh-per-km")
    ap.add_argument(
        "--energy-method",
        choices=ENERGY_METHODS,
        default=None,
        help="per_km (one value) or longitudinal_model (energy per leg, D92 (c)), overrides the config",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--public-dc-motorway-only",
        action="store_true",
        help="review 2 M6: public DC only at stops at OSM motorway service or rest areas, log stem '_dc_motorway'",
    )
    ap.add_argument(
        "--stop-locations",
        type=Path,
        default=ROOT / "data" / "uk" / "osm" / "gb_services_rest_areas_geom.json",
        help="OSM export of highway=services and highway=rest_area (tandem.prepare.uk_depot_c.stop_locations)",
    )
    ap.add_argument(
        "--stop-tolerance-m",
        type=float,
        default=None,
        help="distance of a stop to a service or rest area that still counts, default stop_locations.TOLERANCE_M",
    )
    ap.add_argument("--dry-run", action="store_true", help="checks and stats only, no log written")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fleet_mode = args.fleet or cfg["fleet"]["mode"]
    away_mode = args.away_charging or cfg["away_charging"]["mode"]
    dist_method = args.distance or cfg["distance"]["method"]
    win, year, seg = cfg["window"], cfg["year"], cfg["segmentation"]
    tz = win["tz"]

    # energy per km: sourced config value, else an explicit provisional value, or per leg from
    # the longitudinal model (D92 (c))
    cfg_energy = cfg["energy"]["kwh_per_km"]
    energy_method = args.energy_method or cfg["energy"].get("method", "per_km")
    if energy_method not in ENERGY_METHODS:
        raise SystemExit(f"energy.method must be one of {ENERGY_METHODS}, got {energy_method!r}")
    leg_table, leg_rates = None, None
    if energy_method == "longitudinal_model":
        if args.energy_kwh_per_km is not None or args.energy_transfer_log is not None:
            raise SystemExit(
                "--energy-method longitudinal_model takes the energy per leg from the leg energy "
                "table, it cannot be combined with --energy-kwh-per-km or --energy-transfer-log"
            )
        lcfg = cfg["energy"]["longitudinal"]
        leg_file = _path(lcfg["leg_energy"])
        if leg_file is None or not leg_file.exists():
            raise SystemExit(f"leg energy table {leg_file} missing, run python -m tandem.electrify.uk_depot_c first")
        leg_table = pd.read_csv(leg_file)
        leg_rates = lng.leg_kwh_per_km_map(leg_table)
        kwh_per_km = lng.fleet_fallback_kwh_per_km(leg_table)
        leg_status = dict(zip(leg_table["leg_id"], leg_table["status"]))
        shown = (
            leg_file.resolve().relative_to(ROOT).as_posix()
            if leg_file.resolve().is_relative_to(ROOT)
            else leg_file.as_posix()
        )
        energy_source = (
            f"longitudinal_model: {shown} per leg, legs without a value take the mean "
            "over simulated pieces (fill rule of the feasibility study)"
        )
        energy_provisional = bool(lcfg["provisional"])
    elif args.energy_kwh_per_km is not None:
        if not args.energy_source:
            raise SystemExit("--energy-kwh-per-km needs --energy-source")
        kwh_per_km, energy_source, energy_provisional = args.energy_kwh_per_km, args.energy_source, True
    elif args.energy_transfer_log is not None:
        kwh_per_km = energy_from_log(args.energy_transfer_log)
        energy_source = f"transfer: fleet mean of {args.energy_transfer_log.as_posix()} (DE, not UK)"
        energy_provisional = True
    elif not is_todo(cfg_energy):
        kwh_per_km, energy_source, energy_provisional = float(cfg_energy), "config energy.kwh_per_km", False
    else:
        raise SystemExit(
            "energy.kwh_per_km is TODO(param) (D92). Pass --energy-transfer-log or "
            "--energy-kwh-per-km with --energy-source for a provisional log."
        )

    inputs = cfg["inputs"]
    meta = json.loads(_path(inputs["depot_meta"]).read_text(encoding="utf-8"))
    depot = uk.Depot(float(meta["depot"][0]), float(meta["depot"][1]), float(meta["radius_km"]))
    gps_km_file = args.gps_km or _path(inputs.get("gps_km"))
    gps_km = None
    if gps_km_file is not None:
        g = pd.read_csv(gps_km_file)
        gps_km = dict(zip(g["leg_id"], g["gps_km"]))

    legs = uk.prepare_legs(
        pd.read_csv(_path(inputs["legs"])),
        depot,
        tz=tz,
        day_start_hour=win["day_start_hour"],
        odometer_max_leg_km=cfg["distance"]["odometer_max_leg_km"],
        gps_km=gps_km,
    )
    # D94 addendum: night shifts the logger cut at its day boundary become one leg again
    mcfg = cfg["midnight_merge"]
    merge_parts, merge_report = None, {"enabled": False}
    if mcfg["enabled"]:
        legs, merge_parts, merge_report = uk.merge_midnight_legs(
            legs, sources=mcfg["sources"], boundary_tz=mcfg["boundary_tz"], max_gap_s=float(mcfg["max_gap_s"])
        )
        merge_report["enabled"] = True
    obs_start, obs_end = pd.Timestamp(win["obs_start"], tz=tz), pd.Timestamp(win["obs_end"], tz=tz)
    legs = legs[(legs["start"] >= obs_start) & (legs["start"] < obs_end)]
    stats = uk.fleet_statistics(legs)
    f = cfg["fleet"]
    fleet = uk.select_fleet(
        stats,
        fleet_mode,
        home_base_min_night_share=f["home_base_min_night_share"],
        home_base_min_weekend_share=f["home_base_min_weekend_share"],
        strict_min_night_share=f["strict_min_night_share"],
    )
    if not fleet:
        raise SystemExit(f"fleet mode {fleet_mode}: no truck selected")
    legs = legs[legs["truck"].isin(fleet)].reset_index(drop=True)
    coverage = uk.day_coverage(legs)
    if merge_parts is not None and leg_rates is not None:
        # a joined leg carries the km-weighted rate of its parts, so its energy is the sum of the
        # parts. Its status: modelled only if every part is, no track if any part has none.
        leg_rates = uk.merge_leg_rates(leg_rates, merge_parts, kwh_per_km)
        for kept, g in merge_parts[merge_parts.duplicated("kept_id", keep=False)].groupby("kept_id"):
            states = [leg_status.get(i) for i in g["leg_id"]]
            leg_status[kept] = (
                "no_track"
                if any(st is None for st in states)
                else "ok"
                if all(st == "ok" for st in states)
                else "no_model_piece"
            )

    d = cfg["distance"]
    try:
        legs, dist_report = uk.resolve_distances(
            legs, dist_method, min_calibration_legs=d["min_calibration_legs"], min_calibration_h=d["min_calibration_h"]
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    infrastructure, zero_legs = None, set()
    if away_mode == "public":
        infrastructure = uk.public_dc_infrastructure(
            cfg["away_charging"]["min_stop_h"], motorway_only=args.public_dc_motorway_only
        )
    elif args.public_dc_motorway_only:
        raise SystemExit("--public-dc-motorway-only needs away charging 'public'")
    classifier = None
    if args.public_dc_motorway_only:
        from tandem.prepare.uk_depot_c.stop_locations import TOLERANCE_M, StopClassifier

        classifier = StopClassifier(
            args.stop_locations, tolerance_m=TOLERANCE_M if args.stop_tolerance_m is None else args.stop_tolerance_m
        )
    elif away_mode == "depot_days_only":
        _, zero_legs = uk.depot_day_legs(legs)

    points = None
    gps_points = _path(inputs.get("gps_points"))
    if seg["enabled"] and not args.no_segmentation and gps_points is not None and gps_points.exists():
        points = pd.read_csv(gps_points, usecols=["t_ms", "lat", "lon", "leg_id"])
        if merge_parts is not None:
            points["leg_id"] = points["leg_id"].map(uk.merged_id_map(merge_parts)).fillna(points["leg_id"])
            points["leg_id"] = points["leg_id"].astype(legs["leg_id"].dtype)
        points = points[points["leg_id"].isin(set(legs["leg_id"]))]
    tracks, tracks_report = uk.build_tracks_table(
        legs,
        energy_kwh_per_km=kwh_per_km,
        points=points,
        min_stop_h=cfg["away_charging"]["min_stop_h"] if points is not None else None,
        stationary_speed_kmh=seg["stationary_speed_kmh"],
        max_step_km=seg["max_step_km"],
        depot=depot,
        zero_legs=zero_legs,
        leg_kwh_per_km=leg_rates,
        stop_classifier=classifier,
    )

    energy_report = {
        "method": energy_method,
        "kwh_per_km": kwh_per_km,
        "source": energy_source,
        "provisional": energy_provisional,
        "open": "D92" if energy_method == "per_km" else "D95",
    }
    if leg_table is not None:
        energy_report, no_track = longitudinal_energy_report(legs, leg_table, tracks, energy_report, status=leg_status)
        energy_provisional = energy_provisional or no_track > 0
        energy_report["provisional"] = energy_provisional

    sim_start = pd.Timestamp(year["sim_start"], tz=tz)
    sim_days = int(year["sim_days"])
    holidays = holidays_between(obs_start.date(), obs_end.date() + timedelta(days=1), year["holiday_region"])
    holidays.update(
        holidays_between(sim_start.date(), sim_start.date() + timedelta(days=sim_days + 1), year["holiday_region"])
    )
    profile = build_year_bev_log(
        tracks,
        sim_start=sim_start,
        sim_days=sim_days,
        holidays=holidays,
        obs_start=obs_start,
        obs_end=obs_end,
        freq=year["freq"],
        tz=tz,
        infrastructure=infrastructure,
        vehicle_ids=fleet,
    )
    report = year_profile_checks(
        profile.observed_log,
        profile.year_log,
        profile.week_starts,
        sim_days=sim_days,
        expected_vehicles=len(fleet),
        raise_on_failure=False,
    )

    provisional = dist_report["legs_imputed"] > 0 or energy_provisional
    usable_wh = usable_wh_from_template(_path(cfg["vehicle"]["scenario_template"]))
    obs = profile.observed_log
    last_legs = legs.sort_values("start").groupby(["truck", "date"]).tail(1)
    report["holidays"]["region"] = year["holiday_region"]
    report["inputs"] = {
        "obs_start": obs_start.isoformat(),
        "obs_end": obs_end.isoformat(),
        "sim_start": sim_start.isoformat(),
        "sim_days": sim_days,
        "freq": year["freq"],
        "tz": tz,
        "forwarder": cfg["forwarder_label"],
        "dist_unit": "km",
        "shares": True,
        "config": args.config.resolve().relative_to(ROOT).as_posix()
        if args.config.resolve().is_relative_to(ROOT)
        else str(args.config),
        "infrastructure": None
        if infrastructure is None
        else {
            "name": infrastructure.name,
            "min_stop_h": infrastructure.min_stop_h,
            "away_stop_class": "other, all DC"
            if classifier is None
            else (
                f"motorway only: OSM highway=services or rest_area within "
                f"{classifier.tolerance_m:g} m, features {classifier.n_features}, "
                f"track rows flagged rest_area {int(tracks['rest_area'].sum())}, "
                f"service_area_fuel {int(tracks['service_area_fuel'].sum())}"
            ),
        },
        "expected_vehicles": len(fleet),
    }
    report["uk_depot_c"] = {
        "provisional": provisional,
        "options": {
            "fleet": {"value": fleet_mode, "status": OPTION_STATUS["fleet"], "recommendation": RECOMMENDED["fleet"]},
            "away_charging": {
                "value": away_mode,
                "status": OPTION_STATUS["away_charging"],
                "recommendation": "public (D91 Frage 2 (c), computed as (a))",
            },
            "distance": {
                "value": dist_method,
                "status": OPTION_STATUS["distance"],
                "recommendation": "measured_only after the full GPS pull (D91 Frage 3 (a))",
            },
        },
        "midnight_merge": merge_report,
        "fleet": {
            "trucks": fleet,
            "count": len(fleet),
            "night_share_by_truck": {t: float(s) for t, s in zip(stats["truck"], stats["night_share"]) if t in fleet},
        },
        "energy": energy_report,
        "distance": dist_report,
        "coverage_measured_km": coverage,
        "tracks": tracks_report,
        "km_by_source": {k: float(v) for k, v in legs.groupby("km_source")["km"].sum().items()},
        "observed": {
            "truck_days": int(len(last_legs)),
            "share_days_ending_at_depot": float(last_legs["at_depot_end"].mean()),
            "daily_energy": daily_energy_stats(obs),
            "public_charging_lower_bound": {
                k: v for k, v in uk.public_charging_lower_bound(obs, usable_wh).items() if k != "per_vehicle"
            },
        },
    }

    out_dir = args.out_dir or _path(cfg["output_dir"])
    _guard_output(out_dir)
    stem = log_stem(sim_days, fleet_mode, away_mode, provisional)
    if args.public_dc_motorway_only:
        stem = stem.replace(f"bev_log_{sim_days}d", f"bev_log_{sim_days}d_dc_motorway", 1)
    out = out_dir / (stem + ".csv")
    if args.dry_run:
        print(json.dumps(report["uk_depot_c"], indent=1, default=str))
        print(f"checks passed: {report['passed']} {report['failures']}")
        return 0
    report_path = write_check_report(report, out)
    if not report["passed"]:
        raise SystemExit(
            f"year profile checks failed, log NOT written, report {report_path}: " + "; ".join(report["failures"])
        )
    write_bev_log(profile.year_log, out)
    map_path = write_vehicle_map(profile.year_log.attrs["vehicle_map"], out, cfg["forwarder_label"])
    print(f"wrote {out}: {len(profile.year_log)} steps, {len(fleet)} vehicles, provisional={provisional}")
    print(f"wrote {report_path}")
    print(f"wrote {map_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
