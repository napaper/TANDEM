"""``tandem prepare``: stage 1, raw telematics of a depot to its trip table.

Reads ``<depot>/raw/telematics.csv[.gz|.xz]`` and ``<depot>/raw/sites.csv`` (format in DATA.md), cuts every truck's
series into trips at standstills of at least ``min_stop_h``, classifies the stop after each trip by the sites and
writes ``outputs/<depot>/prepare/trips.csv`` (energy column empty, stage 3 fills it) and ``prepare_report.json``.
"""

from __future__ import annotations

from pathlib import Path

from tandem.depots import add_depot_args, depot_from_args


def run(args) -> int:
    """Run the prepare stage for the selected depot, print a summary and return the exit code."""
    from tandem.cli import stage_dir
    from tandem.prepare import telematics as tm

    depot = depot_from_args(args, "prepare")
    settings = depot.settings()
    tz = args.tz or settings.get("timezone")
    if not tz:
        raise SystemExit("no time zone: set 'timezone' in depot.yaml or pass --tz (e.g. Europe/Berlin)")
    raw = Path(args.raw) if args.raw else depot.raw_telematics
    if not raw.exists():
        raise SystemExit(f"raw telematics not found: {raw} (format: DATA.md)")
    sites = Path(args.sites) if args.sites else depot.sites
    if not sites.exists():
        print(f"warning: no sites file {sites}, every stop gets the class 'other' and no trip ends at the depot")
        sites = None
    out = Path(args.out) if args.out else stage_dir(depot.name, "prepare")
    report = tm.run(raw, sites, tz, out, config=args.config, obs=tm.window_from_settings(settings, tz))
    print(
        f"{report['trucks']} trucks, {report['trips']} trips, {report['km']:.0f} km, "
        f"{report['observed_window']['whole_weeks']} whole observed weeks ({report['observed_window']['source']}), "
        f"median sample step {report['sampling'].get('median_s', float('nan')):.1f} s"
    )
    if report["observed_window"]["whole_weeks"] == 0:
        print(
            "warning: the observed window holds no whole calendar week (Monday 00:00 to Sunday 24:00), stage 3 "
            "cannot build the year profile (D29). If the logger is off at weekends, set observed_window in "
            "depot.yaml (DATA.md)"
        )
    print(f"wrote {out / 'trips.csv'}")
    print(f"wrote {out / 'prepare_report.json'}")
    return 0


def register(sub) -> None:
    """Add the prepare subcommand and its arguments to the subparsers sub."""
    p = sub.add_parser(
        "prepare", help="1 Prepare: raw telematics to the trip table, outputs/<depot>/prepare/", description=__doc__
    )
    add_depot_args(p)
    p.add_argument("--raw", default=None, help="raw telematics file instead of <depot>/raw/telematics.csv[.gz|.xz]")
    p.add_argument("--sites", default=None, help="sites file instead of <depot>/raw/sites.csv")
    p.add_argument("--tz", default=None, help="time zone of the depot, overrides 'timezone' of depot.yaml")
    p.add_argument("--config", default=None, help="settings file (default configs/preprocessing/telematics.yaml)")
    p.add_argument("--out", default=None, help="output folder instead of outputs/<depot>/prepare/")
    p.set_defaults(func=run)
