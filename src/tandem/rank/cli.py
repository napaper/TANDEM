"""``tandem rank``: stage 4, which truck can switch to battery-electric and which pays off first.

SCREENING ONLY. The rank orders trucks by the D37 electrification classes and by closed-form vehicle costs of one
stage. The plan stage (``tandem plan``: stage LPs of the depot energy system plus the switching-year program)
decides which truck switches when. Depot energy costs need the LP and are approximated here (grid energy price of
the stage, no PV, storage or demand charge), see ``tandem.rank.screen``. Output in ``outputs/<depot>/rank/``.
"""

from __future__ import annotations

import sys


def run(args) -> int:
    """Run the rank stage for one depot, write outputs/<depot>/rank/ and print a short summary."""
    from tandem.analyze.fleet import find_bev_log
    from tandem.cli import OUTPUTS, ROOT, stage_dir
    from tandem.depots import depot_from_args
    from tandem.rank.screen import run_depot
    from tandem.variants import resolve_chain

    depot = depot_from_args(args, "rank")
    try:
        chain = resolve_chain(depot, args.variant, args.config)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"tandem rank: depot '{depot.name}': {exc}") from None
    if not chain.scenario.is_file():
        raise SystemExit(
            f"tandem rank: scenario template {chain.scenario} not found "
            "(template: examples/example_depot/scenarios/base.csv)"
        )
    try:
        log = find_bev_log(depot, OUTPUTS)
    except FileNotFoundError as exc:
        raise SystemExit(f"tandem rank: {exc}") from None
    out = stage_dir(depot.name, "rank")
    s = run_depot(
        depot, chain, log, args.year, out, ROOT, figures=not args.no_figures, warn=lambda m: print(m, file=sys.stderr)
    )
    line = s["fleet_mean_line"]
    print(
        f"rank {depot.name} ({s['meta']['variant']}), stage {s['meta']['stage']}: {s['trucks']} trucks, "
        f"classes {s['class_counts']}, in scope {s['in_scope']}"
    )
    print(f"  BET cheaper (closed-form, approximations A1 to A3): {s['trucks_bet_cheaper'] or 'none'}")
    be = line["break_even_km"]
    print(
        f"  fleet mean: {line['annual_km']:,.0f} km/a, cost difference "
        f"{line['intercept_eur_per_year'] + line['slope_eur_per_km'] * line['annual_km']:,.0f} EUR/a, "
        f"break-even {'none' if be is None or be != be else f'{be:,.0f} km/a'}"
    )
    print(f"  rank order {s['rank_order']}, plan order {s['plan_order']}")
    print("  Screening only, the plan stage decides (tandem plan).")
    print(f"  written to {out}")
    return 0


def register(sub) -> None:
    """Add the subcommand `tandem rank` with its options to the command line parser."""
    from tandem.depots import add_depot_args
    from tandem.variants import add_chain_args

    p = sub.add_parser(
        "rank",
        help="4 Rank: screening of which truck can switch and which pays off first, "
        "into outputs/<depot>/rank/. Orders only, the plan stage decides",
        description=__doc__,
    )
    add_depot_args(p)
    add_chain_args(p)
    p.add_argument(
        "--year",
        type=int,
        default=None,
        help="start year of the stage whose prices are used, a stage year of the chain (default: first)",
    )
    p.add_argument("--no-figures", action="store_true", help="write the tables only")
    p.set_defaults(func=run)
