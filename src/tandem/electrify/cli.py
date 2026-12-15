"""``tandem electrify``: stage 3, traction energy of every trip and the vehicle log of the depot.

Reads the trip table of stage 1 (``outputs/<depot>/prepare/trips.csv``) and the raw telematics, computes the
energy of every trip with the longitudinal model of the eTransportation feasibility study (fleet mean kWh/km as the
documented fallback), builds
the D29 vehicle log over the simulated period of ``<depot>/scenarios/base.csv`` and writes into
``outputs/<depot>/electrify/``: ``trip_energy.csv``, ``trips_with_energy.csv``, ``bev_log.csv``,
``bev_log_vehicle_map.csv``, ``bev_log_checks.json`` and ``electrify_report.json``. ``--install`` copies the
trips with energy, the log and its vehicle map into the depot folder, where ``tandem plan`` reads them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from tandem.depots import add_depot_args, depot_from_args


def log_stem_of(template: Path) -> str:
    """File stem of the vehicle log the template names (``vehicles,filename``, relative to the depot folder)."""
    import csv

    with Path(template).open(newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) >= 3 and r[0].strip() == "vehicles" and r[1].strip() == "filename":
                return r[2].strip()
    raise ValueError(f"{template} has no row vehicles,filename")


def run(args) -> int:
    """Run stage 3 (electrify) for one depot: trip energies, vehicle log and report, optionally installed.

    Reads the trip table of stage 1 and the raw telematics, writes the outputs to the electrify folder and
    returns 0. Stops with SystemExit when the time zone, the trip table or the scenario template is missing.
    """
    from tandem.cli import stage_dir
    from tandem.electrify import longitudinal as lon
    from tandem.electrify import trips as et
    from tandem.prepare import telematics as tm
    from tandem.prepare.year_profile import write_check_report

    depot = depot_from_args(args, "electrify")
    settings = depot.settings()
    tz = args.tz or settings.get("timezone")
    if not tz:
        raise SystemExit("no time zone: set 'timezone' in depot.yaml or pass --tz")
    prep_dir = Path(args.trips).parent if args.trips else stage_dir(depot.name, "prepare")
    trips_path = Path(args.trips) if args.trips else prep_dir / "trips.csv"
    if not trips_path.exists():
        raise SystemExit(f"trip table not found: {trips_path}. Run `tandem prepare --depot {depot.name}` first")
    if not depot.scenario.is_file():
        raise SystemExit(
            f"tandem electrify: scenario template {depot.scenario} not found, it sets the simulated "
            "period (scenario,starttime and sim_duration). Template: "
            "examples/example_depot/scenarios/base.csv"
        )
    report_path = prep_dir / "prepare_report.json"
    prep_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None

    cfg = tm.load_config(args.config)
    seg = tm.segmentation_from_config(cfg)
    settings_e = et.energy_settings(cfg)
    if args.gap_handling:
        settings_e["gap_handling"] = args.gap_handling
    model = lon.load_model_config(tm.model_config_path(cfg))
    raw = tm.read_raw(Path(args.raw) if args.raw else depot.raw_telematics)
    trips = pd.read_csv(trips_path, dtype={"vehicle_id": str})

    table, fallback = et.energy_table(trips, raw, model, settings_e, seg, negative_energy=args.negative_energy)
    trips_e = et.trips_with_energy(trips, table)
    summary = et.energy_summary(table, fallback, settings_e)

    sim_start, sim_days = et.scenario_period(depot.scenario, tz)
    obs_start, obs_end = et.observation_from(settings, prep_report, tz)
    profile, checks = et.build_vehicle_log(
        trips_e,
        settings=settings,
        tz=tz,
        sim_start=sim_start,
        sim_days=sim_days,
        obs_start=obs_start,
        obs_end=obs_end,
        expected_vehicles=trips["vehicle_id"].nunique(),
    )
    out = Path(args.out) if args.out else stage_dir(depot.name, "electrify")
    out.mkdir(parents=True, exist_ok=True)
    table.drop(columns=["sum_piece_kwh_per_km"]).to_csv(out / "trip_energy.csv", index=False, lineterminator="\n")
    tm.write_trips(trips_e, out / "trips_with_energy.csv")
    forwarder = settings.get("forwarder") or depot.name
    log_paths = et.write_log(profile, out, forwarder)
    write_check_report(checks, out / "bev_log.csv")
    tm.write_json(
        {
            "method": "src/tandem/electrify/trips.py (D186)",
            "energy": summary,
            "period": {
                "sim_start": sim_start.isoformat(),
                "sim_days": sim_days,
                "observed_start": obs_start.isoformat(),
                "observed_end": obs_end.isoformat(),
            },
        },
        out / "electrify_report.json",
    )
    print(
        f"{summary['trips']} trips, {summary['trips_model']} modelled, {summary['trips_fallback']} fallback "
        f"({summary['fallback_reasons']}), fleet {summary['fleet_kwh_per_km']:.3f} kWh/km, fallback "
        f"{fallback:.3f} kWh/km"
    )
    print(
        f"log: {checks['weeks']['observed_whole_weeks']} observed whole weeks cycled onto {sim_days} days, "
        f"checks passed"
    )
    print(f"wrote {out}")
    if args.install:
        stem = log_stem_of(depot.scenario)
        target = depot.folder / f"{stem}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log_paths[0], target)
        shutil.copyfile(log_paths[1], target.with_name(target.stem + "_vehicle_map.csv"))
        shutil.copyfile(out / "trips_with_energy.csv", depot.trips)
        print(f"installed {target}, its vehicle map and {depot.trips}")
    return 0


def register(sub) -> None:
    """Register the 'electrify' subcommand and its options on the argparse subparsers `sub`."""
    p = sub.add_parser(
        "electrify",
        help="3 Electrify: energy of every trip with the longitudinal model and the "
        "vehicle log, outputs/<depot>/electrify/",
        description=__doc__,
    )
    add_depot_args(p)
    p.add_argument("--trips", default=None, help="trip table instead of outputs/<depot>/prepare/trips.csv")
    p.add_argument("--raw", default=None, help="raw telematics file instead of <depot>/raw/telematics.csv[.gz|.xz]")
    p.add_argument("--tz", default=None, help="time zone of the depot, overrides 'timezone' of depot.yaml")
    p.add_argument("--config", default=None, help="settings file (default configs/preprocessing/telematics.yaml)")
    p.add_argument(
        "--gap-handling",
        choices=("reject_trip", "split_pieces"),
        default=None,
        help="override energy.gap_handling of the settings file",
    )
    p.add_argument(
        "--negative-energy",
        choices=("error", "zero"),
        default="error",
        help="trips with net recuperation: stop with an error (default) or set them to zero",
    )
    p.add_argument("--out", default=None, help="output folder instead of outputs/<depot>/electrify/")
    p.add_argument(
        "--install",
        action="store_true",
        help="copy trips with energy, vehicle log and vehicle map into the depot folder for `tandem plan`",
    )
    p.set_defaults(func=run)
