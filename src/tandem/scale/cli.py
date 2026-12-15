"""``tandem scale``: stage 6, depot results scaled to the national tractor-trailer fleets of Germany and the UK.

Reads the aggregated depot inputs in results/scaling_inputs/ (public repository) or the run folders of the paper
series (internal), see tandem.scale.national for the method and the uncertainty bands.
"""

from __future__ import annotations


def run(args) -> int:
    """Run the national scaling with the parsed arguments and return exit code 0."""
    from tandem.scale.national import main

    main(args=args)
    return 0


def register(sub) -> None:
    """Add the ``scale`` subcommand and its arguments to the subparsers `sub`."""
    from tandem.scale.national import build_parser

    p = sub.add_parser(
        "scale", help="6 Scale: depot results per km and per truck scaled to national fleets", description=__doc__
    )
    build_parser(p)
    p.set_defaults(func=run)
