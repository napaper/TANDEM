"""``tandem analyze``: stage 2, descriptive statistics of how the fleet operates (no model result).

Reads the trip table of stage 1 (``outputs/<depot>/prepare/trips.csv`` if present, else the depot's ``trips.csv``,
D193) and writes ``per_day.csv``, ``per_truck.csv``, ``summary.json`` and three figures to
``outputs/<depot>/analyze/``. Daily energy and kWh/km need stage 3 and stay empty until ``tandem electrify`` has
run. Formats: ``tandem.analyze.fleet``, definitions on the trip table: ``tandem.analyze.trip_stats``.
"""

from __future__ import annotations

import sys


def run(args) -> int:
    """Run the analyze stage for the selected depot, print a summary and return the exit code."""
    from tandem.analyze.fleet import run_depot
    from tandem.cli import OUTPUTS, ROOT, stage_dir
    from tandem.depots import depot_from_args

    depot = depot_from_args(args, "analyze")
    out = stage_dir(depot.name, "analyze")
    try:
        result = run_depot(
            depot, OUTPUTS, out, repo_root=ROOT, figures=not args.no_figures, warn=lambda m: print(m, file=sys.stderr)
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"tandem analyze: {exc}") from None
    f = result.summary["fleet"]
    meta = result.summary["meta"]
    print(
        f"analyze {depot.name}: {f['trucks']} trucks, trips {meta['trips']}, "
        f"{meta['days']} days from {meta['period_start'][:10]}"
    )
    print(
        f"  daily km mean {f['daily_km_mean']}, median {f['daily_km_median']}, p90 {f['daily_km_p90']}; "
        f"annual km mean {f['annual_km_mean']}"
    )
    print(
        f"  first departure median {f['first_departure_median']}, last arrival median {f['last_arrival_median']}, "
        f"depot dwell {f['depot_dwell_h_per_active_day_mean']} h per active day"
    )
    if meta.get("energy"):
        print(f"  energy from {meta['energy']}: {f['daily_kwh_mean']} kWh per active day, {f['kwh_per_km']} kWh/km")
    else:
        print("  energy columns empty, they need stage 3 (tandem electrify)")
    print(f"  written to {out}")
    return 0


def register(sub) -> None:
    """Add the analyze subcommand and its arguments to the subparsers sub."""
    from tandem.depots import add_depot_args

    p = sub.add_parser(
        "analyze",
        help="2 Analyze: how the fleet operates (daily distance, dwell windows, stops "
        "away) from the trip table, descriptive, into outputs/<depot>/analyze/",
        description=__doc__,
    )
    add_depot_args(p)
    p.add_argument("--no-figures", action="store_true", help="write the tables only")
    p.set_defaults(func=run)
