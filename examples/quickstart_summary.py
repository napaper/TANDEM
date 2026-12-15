#!/usr/bin/env python3
"""quickstart_summary.py: print where the quickstart put its results and the TCO it found (D159).

Reads runs/example_base/ and runs/example_diesel_only/ (written by run_quickstart.sh / .bat through
scripts/run_variant.py) and prints, per run, the folder, the dashboard and the discounted total cost
of ownership over the planning horizon, then the difference between the electrification path and
the diesel fleet. Synthetic depot: the numbers illustrate the method, they are no results.

    python examples/quickstart_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tandem.console import utf8_console  # noqa: E402

RUNS = ROOT / "runs"
CASES = (
    ("example_base", "electrification path (rule-based replacement ramp to a fully battery electric fleet)"),
    ("example_diesel_only", "diesel fleet kept (counterfactual)"),
)
TCO_KEY = "npv_total_discounted_tco_eur"  # negative = cost, manifest kpis (tandem.plan.manifest)


def read_run(name: str):
    """Read the run folder runs/<name>/ and return (folder, manifest dict or None, first dashboard HTML or None)."""
    folder = RUNS / name
    manifest = folder / "manifest.yaml"
    if not manifest.is_file():
        return folder, None, None
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    dashboards = sorted(folder.glob("*.html"))
    return folder, data, dashboards[0] if dashboards else None


def main() -> int:
    """Print folder, run ID, dashboard and discounted TCO of both quickstart runs and their difference.

    The TCO is printed in million EUR as a positive cost (the manifest stores it negative). Returns the exit code.
    """
    utf8_console()
    tco = {}
    print()
    print("TANDEM quickstart, synthetic example depot (illustration only, not citable)")
    print("=" * 76)
    for name, label in CASES:
        folder, data, dashboard = read_run(name)
        print(f"{name}: {label}")
        print(f"  folder     {folder}")
        if data is None:
            print("  no manifest.yaml, the run did not finish, see the console output above")
            continue
        print(
            f"  run ID     {data.get('run_id')}, status {data.get('status')}, solver {data.get('solver')}, "
            f"runtime {data.get('runtime_s', float('nan')):.0f} s"
        )
        print(f"  dashboard  {dashboard if dashboard else '(not built)'}")
        value = (data.get("kpis") or {}).get(TCO_KEY)
        if value is not None:
            tco[name] = -float(value)
            print(
                f"  TCO        {tco[name] / 1e6:,.3f} million EUR "
                "(discounted to 2025, six five-year stages 2025 to 2054)"
            )
    if len(tco) == 2:
        base, diesel = tco["example_base"], tco["example_diesel_only"]
        diff = base - diesel  # sign as in the article: path minus diesel fleet, negative values mean savings
        print("-" * 76)
        print(
            f"Electrification path against diesel fleet: {diff / 1e6:+,.3f} million EUR "
            f"({diff / diesel * 100:+.1f} % of the diesel TCO), negative = the path is cheaper"
        )
        print("Cost split per stage: the dashboards above, or stages/stage_<year>.json in each folder")
    print()
    return 0 if len(tco) == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
