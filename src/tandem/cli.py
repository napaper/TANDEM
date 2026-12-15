"""Command line entry point ``tandem <stage>`` (D160, D185).

Every stage of the method is one subcommand. A stage package contributes its subcommand through a module
``tandem.<stage>.cli`` with a function ``register(subparsers)`` that adds a parser and sets ``func`` to the
callable that runs it. Stages write their results to ``outputs/<depot>/<stage>/`` (plan writes run folders to
``runs/<variant>/`` as before).

    tandem --help
    tandem prepare   --depot example
    tandem analyze   --depot example
    tandem electrify --depot example
    tandem rank      --depot example
    tandem plan      --variant example_base
    tandem scale
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from tandem import STAGES, __version__
from tandem.console import utf8_console

# Repository root: the commands run inside a clone (configs/, examples/, scripts/ live next to src/).
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

EXTRA = ("check_data",)  # tools that are no stage of their own


def stage_dir(depot: str, stage: str) -> Path:
    """Output folder of one stage for one depot, created on demand."""
    path = OUTPUTS / depot / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Build the ``tandem`` argument parser with one subcommand per stage plus the extra tools.

    A stage module that is not installed is skipped, an import error inside an existing module is raised.
    """
    ap = argparse.ArgumentParser(
        prog="tandem",
        description="TANDEM: multi-stage electrification of truck fleets and their depot energy systems. "
        "One subcommand per stage of the method: " + ", ".join(STAGES) + ".",
    )
    ap.add_argument("--version", action="version", version=f"tandem {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="<stage>")
    for name in STAGES + EXTRA:
        module = f"tandem.{name}.cli" if name in STAGES else f"tandem.{name}"
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                raise
            continue
        mod.register(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand, print the help if none is given.

    Returns the exit code of the subcommand, 0 if it returns None.
    """
    utf8_console()
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
