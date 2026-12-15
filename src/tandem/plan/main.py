#!/usr/bin/env python3
"""Command-line entry of TANDEM stage 5: the multi-stage optimization of fleet and depot energy system.

Solves the linked stage chain (one REVOL-E-TION scenario per stage, installed capacity carried
from stage to stage) and writes results, manifest, figures and dashboard into one run folder.

Usage:
    python -m tandem.plan.main -c CONFIG [CONFIG ...] -s SCENARIO [--name NAME]

Example:
    python -m tandem.plan.main \
        -c configs/base.yaml configs/depots/depot_b_180d.yaml \
        -s inputs/depot_b/scenarios/base_180d.csv \
        --name depot_b_base
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path


def main():
    """Command-line entry: parse the arguments, solve the linked stage chain and write the run folder.

    Exits with a nonzero status on invalid inputs or a failed run.
    """
    from tandem.console import utf8_console

    utf8_console()
    parser = argparse.ArgumentParser(
        description="TANDEM: Multi-stage depot electrification optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Depot B base run (180d, Jan-Jun)
  python -m tandem.plan.main \\
      -c configs/base.yaml configs/depots/depot_b_180d.yaml \\
      -s inputs/depot_b/scenarios/base_180d.csv \\
      --name depot_b_base

  # Depot B with optimistic scenario
  python -m tandem.plan.main \\
      -c configs/base.yaml configs/depots/depot_b_180d.yaml configs/scenarios/optimistic.yaml \\
      -s inputs/depot_b/scenarios/base_180d.csv \\
      --name depot_b_optimistic

  # Depot B with WACC sensitivity
  python -m tandem.plan.main \\
      -c configs/base.yaml configs/depots/depot_b_180d.yaml configs/sensitivity/wacc_high.yaml \\
      -s inputs/depot_b/scenarios/base_180d.csv \\
      --name depot_b_wacc_high
        """,
    )

    parser.add_argument(
        "--config",
        "-c",
        required=True,
        nargs="+",
        help="Path(s) to YAML config file(s). Multiple files are merged in order (base first, overrides last)",
    )

    parser.add_argument("--scenario", "-s", required=True, help="Path to base scenario CSV template")

    parser.add_argument(
        "--name", "-n", default=None, help="Run name (default: auto-generated from date, type, depot, scenario)"
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help=(
            "Run ID for the manifest (docs/manifest.schema.json). scripts/run_variant.py "
            "passes the ID it writes into RUN.md, so both name the run identically. "
            "Default: <date>_<name>_<git sha>."
        ),
    )

    parser.add_argument(
        "--type",
        "-t",
        choices=["base", "sensitivity", "debug", "test"],
        default="base",
        help="Run type for organization (default: base)",
    )

    parser.add_argument(
        "--output", "-o", default=None, help="Output directory (default: runs/<name>/). Deprecated: prefer --name"
    )

    parser.add_argument(
        "--into-prepared",
        action="store_true",
        help=(
            "Write into the existing --output folder that a launcher prepared "
            "(scripts/run_variant.py writes RUN.md and config_snapshot/ there first). "
            "Refused when that folder already holds a run (multi_stage_results.json "
            "or manifest.yaml)."
        ),
    )

    parser.add_argument(
        "--scenario-column", default=None, help="Scenario column name to use from template (default: first column)"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an existing run with the same --name instead of starting a new "
            "one: reuses runs/<name>/ in place, and any stage whose REVOL-E-TION "
            "result already shows status 'successful' is parsed instead of re-solved. "
            "A stage is still generated fresh (cheap, no solver) so the fleet state "
            "and stage-linking stay correct. Without this flag, an existing run "
            "directory is left untouched and a new, timestamp-suffixed one is used."
        ),
    )

    parser.add_argument(
        "--stage1-set",
        default=None,
        help=(
            "Exact stage-1 electrification set as comma-separated vehicle ids "
            "(e.g. bev6,bev7,bev14), from the exact coupled search. Overrides the "
            "greedy priority pick for stage 1 only; omit for greedy production."
        ),
    )

    args = parser.parse_args()

    # Validate paths
    config_paths = [Path(c).resolve() for c in args.config]
    scenario_path = Path(args.scenario).resolve()

    for config_path in config_paths:
        if not config_path.exists():
            print(f"❌ Config file not found: {config_path}")
            sys.exit(1)

    if not scenario_path.exists():
        print(f"❌ Scenario file not found: {scenario_path}")
        sys.exit(1)

    # Import here to avoid slow startup for --help
    from .config_loader import MultiStageConfig
    from .sequential_optimizer import SequentialStageOptimizer
    from .manifest import ManifestGenerator, generate_run_name

    # Load config (chain multiple files)
    print(f"Loading configs: {[p.name for p in config_paths]}")
    config = MultiStageConfig.from_yaml_chain([str(p) for p in config_paths])
    # project rule 3: a run that would read a TODO(param) value does not start, before any
    # folder is written. One guard for every wired key (MultiStageConfig.unsourced_parameters:
    # D74 maintenance, D75 tailpipe CO2, D73 d feed-in and roof, D71 a charging park, D21).
    missing = config.unsourced_parameters()
    if missing:
        print("❌ Config chain still has unsourced parameters (TODO(param)), run not started:")
        for key in missing:
            print(f"   - {key}")
        print("   Source them in docs/parameters_matrix.csv and the configs, see docs/parameters_matrix.csv.")
        sys.exit(2)

    # Determine run name
    if args.name:
        run_name = args.name
    else:
        run_name = generate_run_name(config_paths[-1], scenario_path, args.type)
        # Charging infrastructure scenario (D21) is part of the run identity. Legacy
        # configs carry none, so their run names are unchanged.
        if config.charging_infrastructure is not None:
            run_name = f"{run_name}_ci-{config.charging_infrastructure.name}"

    # Determine output directory. Path.cwd() rather than Path(__file__).parent.parent:
    # __file__ resolves to wherever this module was installed from (e.g. an
    # editable-install build copy), not necessarily the repo tree it is invoked from.
    repo_root = Path.cwd()

    def shown(path: Path) -> str:
        """Path as printed and recorded: relative to the repository when inside it."""
        try:
            return Path(path).resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return str(path)

    if args.into_prepared and not args.output:
        print("❌ --into-prepared needs --output, the folder the launcher prepared")
        sys.exit(2)
    if args.output:
        # Legacy: explicit output path
        output_dir = Path(args.output).resolve()
    else:
        # New: runs/<name>/
        output_dir = repo_root / "runs" / run_name

    # Check if run already exists. --resume reuses it in place (checkpoint support);
    # otherwise a fresh, timestamp-suffixed directory is used so a plain run never
    # silently overwrites or half-resumes a previous one.
    # A folder prepared by the launcher is used in place, unless it already holds a run.
    if args.into_prepared:
        occupied = [n for n in ("multi_stage_results.json", "manifest.yaml") if (output_dir / n).exists()]
        if occupied:
            print(
                f"❌ {shown(output_dir)} already holds a run ({', '.join(occupied)}), "
                "move it away first. Nothing was changed."
            )
            sys.exit(2)
        print(f"Run folder: {shown(output_dir)}")
    elif output_dir.exists() and not args.resume:
        timestamp = datetime.now().strftime("%H%M%S")
        taken = output_dir
        run_name = f"{run_name}_{timestamp}"
        output_dir = repo_root / "runs" / run_name
        print(f"⚠️  Run folder {shown(taken)} already exists, writing to {shown(output_dir)} instead")
    elif output_dir.exists() and args.resume:
        print(f"↻ Resuming the existing run folder: {shown(output_dir)}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reconstruct command for manifest
    # Paths relative to the repository, so the manifest carries no local directory names.
    config_args = " ".join([f"-c {shown(c)}" for c in config_paths])
    command = f"python -m tandem.plan.main {config_args} -s {shown(scenario_path)}"
    if args.name:
        command += f" --name {args.name}"
    if args.type != "base":
        command += f" --type {args.type}"
    if args.stage1_set:
        command += f" --stage1-set {args.stage1_set}"
    if args.run_id:
        command += f" --run-id {args.run_id}"
    if args.output:
        command += f" --output {shown(output_dir)}"
    if args.into_prepared:
        command += " --into-prepared"

    # Copy input files to run directory for traceability
    print("\nCopying input files to the run folder...")
    for i, cp in enumerate(config_paths):
        shutil.copy(cp, output_dir / f"config_{i}_{cp.name}")
    shutil.copy(scenario_path, output_dir / "scenario_template.csv")

    # Copy timeseries directory for full reproducibility
    timeseries_src = scenario_path.parent / "timeseries"
    if not timeseries_src.exists():
        # Try parent's timeseries (for scenarios in subdirectory)
        timeseries_src = scenario_path.parent.parent / "timeseries"

    if timeseries_src.exists() and timeseries_src.is_dir():
        timeseries_dst = output_dir / "timeseries"
        # dirs_exist_ok: --resume reuses an existing run directory, whose
        # timeseries/ is already there from the first attempt.
        shutil.copytree(timeseries_src, timeseries_dst, dirs_exist_ok=True)
        ts_count = len(list(timeseries_dst.glob("*.csv")))
        print(f"  ✓ Copied {len(config_paths)} config files, scenario_template.csv")
        print(f"  ✓ Copied timeseries/ ({ts_count} files)")
    else:
        print(f"  ✓ Copied {len(config_paths)} config files, scenario_template.csv")
        print(f"  ⚠ No timeseries folder found at {shown(timeseries_src)}")

    # Generate initial manifest
    manifest_gen = ManifestGenerator(
        run_name=run_name,
        run_type=args.type,
        config_path=config_paths,
        scenario_path=scenario_path,
        output_dir=output_dir,
        command=command,
        run_id=args.run_id,
    )
    manifest = manifest_gen.generate(config)
    manifest_path = manifest_gen.save(manifest)
    print("  ✓ Created manifest.yaml")

    # Print run summary
    print(f"\n{'=' * 60}")
    print("TANDEM Multi-Stage Optimization")
    print(f"{'=' * 60}")
    print(f"Run Name: {run_name}")
    print(f"Run Type: {args.type}")
    print(f"Configs:  {[p.name for p in config_paths]}")
    print(f"Scenario: {scenario_path.name}")
    print(f"Output:   {shown(output_dir)}")
    print(f"Stages:   {config.stages}")
    print(f"Fleet:    {config.demand_base_num_vehicles} vehicles (base)")
    print(f"Growth:   {config.demand_annual_growth_rate * 100:.1f}%/yr")
    print(f"WACC:     {config.wacc * 100:.1f}%")
    if manifest["git"]["commit"]:
        dirty = " (dirty)" if manifest["git"]["dirty"] else ""
        print(f"Git:      {manifest['git']['commit']}{dirty}")
    print(f"{'=' * 60}\n")

    # Run optimization
    stage1_set = [v.strip() for v in args.stage1_set.split(",") if v.strip()] if args.stage1_set else None
    optimizer = SequentialStageOptimizer(
        config=config,
        template_scenario_path=scenario_path,
        output_dir=output_dir,
        scenario_column=args.scenario_column,
        run_name=run_name,
        resume=args.resume,
        stage1_electrified_override=stage1_set,
    )

    results = optimizer.optimize()

    # Update manifest with results
    if results.get("error"):
        results_summary = {
            "status": "failed",
            "error": results.get("error"),
            "stages_completed": len(results.get("completed_stages", {})),
            "infeasible_year": results.get("infeasible_year"),
        }
    else:
        results_summary = {
            "status": "completed",
            "stages_completed": len(config.stages),
            "total_npv": results.get("total_npv"),
            "total_capex": results.get("total_capex"),
        }

    # Legacy `results` block plus the schema layer (status, runtime, solver, kpis,
    # normalised), see manifest.ManifestGenerator.finalize.
    manifest_gen.finalize(manifest_path, results, results_summary)

    # Post-run figures (vector SVG + PDF) into <run>/figures/. Wrapped so a
    # plotting problem never changes the run's exit code, same rule as the dashboard.
    try:
        from tandem.plan.visualize import generate_all_plots

        figures_dir = output_dir / "figures"
        generate_all_plots(output_dir, plot_dir=figures_dir, png=False, pdf=True, svg=True, latex=False)
        print(f"Figures: {shown(figures_dir)}")
    except Exception as exc:  # noqa: BLE001 - reporting must not mask the run's own result
        print(f"  ⚠️  Figures not generated: {exc}")

    # Post-run dashboard. Written for failed runs too, because a failed run is
    # exactly when the plausibility panel is worth reading. Never allowed to
    # change the run's exit code: a reporting problem is not a run problem.
    try:
        from tandem.reporting.dashboard import write_dashboard

        dashboard_path = write_dashboard(output_dir)
        print(f"Dashboard: {shown(dashboard_path)}")
    except Exception as exc:  # noqa: BLE001 - reporting must not mask the run's own result
        print(f"  ⚠️  Dashboard not generated: {exc}")

    # Return appropriate exit code
    if results.get("error"):
        print(f"\n❌ Optimization failed: {results.get('error')}")
        if results.get("error_detail"):
            print(f"   {results['error_detail']}")
        sys.exit(1)
    else:
        print("\n✅ Optimization complete!")
        print(f"Run name: {run_name}")
        print(f"Results:  {shown(output_dir)}")
        print(f"Manifest: {shown(manifest_path)}")
        sys.exit(0)


if __name__ == "__main__":
    main()
