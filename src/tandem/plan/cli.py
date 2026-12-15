"""``tandem plan``: stage 5, the multi-stage depot and fleet optimisation of one variant.

Thin wrapper around ``scripts/run_variant.py`` (the run launcher with provenance checks), so both entry points
behave identically. A variant is a named stack of configs, ``tandem plan --list`` shows them.
"""

from __future__ import annotations

import runpy
import sys

from tandem.cli import ROOT


def run(args) -> int:
    """Run scripts/run_variant.py in-process with the arguments of ``tandem plan`` and return its exit code."""
    argv = ["run_variant.py"]
    if args.list:
        argv.append("--list")
    else:
        argv += ["--variant", args.variant]
        if args.no_open:
            argv.append("--no-open")
        if args.allow_untagged:
            argv.append("--allow-untagged")
    old = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(str(ROOT / "scripts" / "run_variant.py"), run_name="__main__")
    except SystemExit as exc:
        return exit_code(exc)
    finally:
        sys.argv = old
    return 0


def exit_code(exc: SystemExit) -> int:
    """Exit status of a SystemExit raised by run_variant.py. A message (``SystemExit("...")``, e.g. when
    runs/<variant> exists) goes to stderr and counts as failure, as the interpreter would treat it."""
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def register(sub) -> None:
    """Add the ``plan`` subcommand and its arguments to the subparsers `sub`."""
    p = sub.add_parser(
        "plan",
        help="5 Plan: linked stage LPs of the depot energy system along the rule-based "
        "replacement of the fleet, one variant into runs/<variant>/ (switching-year "
        "program: python -m tandem.plan.timing.hybrid_run)",
        description=__doc__,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--variant", help="variant name, e.g. example_base")
    g.add_argument("--list", action="store_true", help="list all variants")
    p.add_argument("--no-open", action="store_true", help="do not open the dashboard in a browser")
    p.add_argument(
        "--allow-untagged",
        action="store_true",
        help="allow a run from a commit without a version tag (illustrative runs only)",
    )
    p.set_defaults(func=run)
