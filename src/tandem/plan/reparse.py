#!/usr/bin/env python3
"""
Reparse REVOL-E-TION results for all existing runs.

Re-reads summary CSVs and regenerates multi_stage_results.json and
investment_timeline.csv without re-running REVOL-E-TION.

Usage:
    python -m tandem.plan.reparse                    # all runs
    python -m tandem.plan.reparse depot_b_base        # specific run
    python -m tandem.plan.reparse --dry-run          # preview only
"""

import argparse
import json
import sys
from pathlib import Path


from .config_loader import MultiStageConfig
from .results_parser import ResultsParser


def reparse_run(run_dir: Path, dry_run: bool = False) -> bool:
    """Reparse a single run directory. Returns True on success."""
    run_dir = run_dir.resolve()

    # Load config from stored YAMLs
    config_files = sorted(run_dir.glob("config_*.yaml"))
    if not config_files:
        print(f"  SKIP {run_dir.name}: no config_*.yaml found")
        return False

    try:
        config = MultiStageConfig.from_yaml_chain([str(p) for p in config_files])
    except Exception as e:
        print(f"  SKIP {run_dir.name}: config load failed: {e}")
        return False

    # Point config's stage_scenarios_dir to this run's stages/
    config.stage_scenarios_dir = run_dir / "stages"

    parser = ResultsParser(config)

    # Find revoletion result directories (one per stage)
    revoletion_dir = run_dir / "revoletion"
    if not revoletion_dir.exists():
        print(f"  SKIP {run_dir.name}: no revoletion/ directory")
        return False

    # Map stage years to result dirs (by name pattern: *_scenario_stage_YYYY)
    stage_result_dirs = {}
    for d in sorted(revoletion_dir.iterdir()):
        if not d.is_dir():
            continue
        for year in config.stages:
            if f"stage_{year}" in d.name:
                stage_result_dirs[year] = d
                break

    if not stage_result_dirs:
        print(f"  SKIP {run_dir.name}: no stage result directories found")
        return False

    # Reparse each stage
    stage_results = {}
    for year in config.stages:
        if year not in stage_result_dirs:
            print(f"  WARN {run_dir.name}: missing stage {year}")
            continue
        result = parser.parse_stage_results(stage_result_dirs[year], year)

        # Restore fleet_size (from config, same as sequential_optimizer does)
        result["fleet_size"] = config.calculate_fleet_size(year)

        # Handle auto-baseline: stage 1 CO2 becomes baseline for stages 2+
        if config.emissions_auto_baseline and year == config.stages[0]:
            co2_actual = result.get("co2_sim_kg") or 0
            if co2_actual > 0:
                config.emissions_base_limit_kg = co2_actual

        stage_results[year] = result

    if dry_run:
        # Show what would change
        for year, r in sorted(stage_results.items()):
            print(
                f"  {year}: sim_duration={r['sim_duration_days']}, "
                f"co2_factor={r['co2_extrapolation_factor']:.2f}, "
                f"co2_prj_kg={r['co2_prj_kg']:,.0f}"
            )
        return True

    # Aggregate and save
    aggregated = parser.aggregate_multi_stage_results(stage_results)

    json_path = run_dir / "multi_stage_results.json"
    with open(json_path, "w") as f:
        json.dump(stage_results, f, indent=2, default=str)

    csv_path = run_dir / "investment_timeline.csv"
    aggregated["investment_timeline"].to_csv(csv_path, index=False)

    # Print summary for first stage as sanity check
    first = stage_results[config.stages[0]]
    print(
        f"  OK {run_dir.name}: "
        f"sim_dur={first['sim_duration_days']}, "
        f"co2_factor={first['co2_extrapolation_factor']:.2f}, "
        f"stages={len(stage_results)}"
    )
    return True


def main():
    """Command line entry point: reparse the named runs, or all runs under ./runs, and print a summary."""
    parser = argparse.ArgumentParser(description="Reparse TANDEM run results")
    parser.add_argument("runs", nargs="*", help="Run names (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    args = parser.parse_args()

    # Path.cwd() rather than Path(__file__).parent.parent: __file__ resolves to
    # wherever this module was installed from (e.g. an editable-install build copy),
    # not necessarily the repo tree this is actually invoked from.
    runs_dir = Path.cwd() / "runs"
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}")
        sys.exit(1)

    if args.runs:
        run_dirs = [runs_dir / name for name in args.runs]
    else:
        run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith("."))

    print(f"{'DRY RUN: ' if args.dry_run else ''}Reparsing {len(run_dirs)} runs...\n")

    ok = 0
    for run_dir in run_dirs:
        if reparse_run(run_dir, dry_run=args.dry_run):
            ok += 1

    print(f"\nDone: {ok}/{len(run_dirs)} runs {'previewed' if args.dry_run else 'reparsed'}")


if __name__ == "__main__":
    main()
