"""
Prototype of the coupled multi-period design: compare two vehicle schedules by exact evaluation (docs/decisions.md D8).

NOT production code. Does not import from or modify sequential_optimizer.py or
fleet_state.py, and is not wired into tandem.plan.main's CLI. The interim
priority-margin driver remains the actual pipeline. This module exists only to
demonstrate D8's "outer decomposition" architecture on a small, two-stage reduced
case (Depot A, C2-depotladefaehige subset only) and to check whether an alternative
vehicle-selection schedule can match or beat the schedule the greedy driver
would produce, using REVOL-E-TION unmodified as the per-stage cost evaluator (D8
"Weg 1: exakt durch Auswertung", not the surrogate-linearized MILP planned for the
full-scale build).

Explicitly out of scope here (see docs/decisions.md D8):
- the full six-stage rollout
- re-freezing tests/golden/depot_a_base_baseline.json
- age-forced replacement (the reduced case is short enough that no vehicle
  reaches icet_max_age_stages within it)
- residual value at the horizon (Invariant 3 - still missing everywhere, not
  specific to this prototype)
"""
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from .config_loader import MultiStageConfig
from .fleet_state import build_fleet_state
from .results_parser import ResultsParser
from .scenario_builder import ScenarioBuilder


@dataclass
class CandidateSchedule:
    """One candidate vehicle-replacement schedule for the reduced two-stage case.

    stage_vehicle_ids maps stage index (0, 1, ...) to the real vehicle ids (e.g.
    "bev7") electrified by that stage - the x[v,w]=1 set from docs/decisions.md D8,
    restricted to a hand-picked candidate rather than a solved MILP (D8 "Weg 1").
    """

    name: str
    stage_vehicle_ids: Dict[int, List[str]] = field(default_factory=dict)


def validate_schedule(candidate: CandidateSchedule, feasible_ids: Set[str]) -> None:
    """Check the D8 constraints a hand-built candidate must respect: C2 (only
    depot-chargeable vehicles) and monotonicity (once electrified, stays electrified).
    Raises ValueError on violation - a schedule that fails this must not be run.
    """
    previous: Set[str] = set()
    for stage_idx in sorted(candidate.stage_vehicle_ids):
        current = set(candidate.stage_vehicle_ids[stage_idx])
        outside_mask = current - feasible_ids
        if outside_mask:
            raise ValueError(
                f"{candidate.name} stage {stage_idx}: vehicle(s) outside the C2-feasible "
                f"set: {sorted(outside_mask)}"
            )
        lost = previous - current
        if lost:
            raise ValueError(
                f"{candidate.name} stage {stage_idx}: not monotonic, lost vehicle(s) "
                f"{sorted(lost)} that were already electrified"
            )
        previous = current


def _run_revoletion(scenario_path: Path, revoletion_output_dir: Path, input_dir: Path) -> Path:
    """Minimal standalone re-implementation of SequentialStageOptimizer._run_revoletion's
    subprocess call. Deliberately duplicated, not imported, because this prototype must
    not depend on production code it might one day replace (docs/decisions.md D8).

    No PYTHONPATH correction is needed: since the vendoring was flattened
    (docs/decisions.md D12 (a)), src/revoletion/ is the package and the namespace
    shadow of D-H3 that used to affect this call cannot form."""
    cmd = [
        sys.executable,
        '-m', 'revoletion',
        '--scenario', str(scenario_path.absolute()),
        '--output', str(revoletion_output_dir.absolute()),
        '--input', str(input_dir.absolute()),
        '--largescalemode', 'True',
    ]
    result = subprocess.run(cmd, cwd=str(Path.cwd()), capture_output=True, text=True, timeout=7200)
    if result.returncode != 0:
        raise RuntimeError(
            f"REVOL-E-TION failed for {scenario_path}:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    result_dirs = sorted(
        (p for p in revoletion_output_dir.glob("*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not result_dirs:
        raise FileNotFoundError(f"No REVOL-E-TION result directory found under {revoletion_output_dir}")
    return result_dirs[0]


def run_candidate(
    candidate: CandidateSchedule,
    config: MultiStageConfig,
    template_scenario_path: Path,
    stages: List[int],
    output_root: Path,
    scenario_column: Optional[str] = None,
) -> Dict[int, dict]:
    """Solve REVOL-E-TION for each stage of `candidate`, stage-linked, reusing
    ScenarioBuilder/ResultsParser exactly as SequentialStageOptimizer does. Mutates
    `config` (stage_scenarios_dir, summary_output_dir, emissions_base_limit_kg) -
    pass a fresh config per candidate, do not share one across candidates.

    Returns stage_year -> parsed result dict, the same shape
    SequentialStageOptimizer.stage_results uses, so
    ResultsParser.aggregate_multi_stage_results() can be reused directly.
    """
    output_dir = output_root / candidate.name
    stages_dir = output_dir / "stages"
    revoletion_dir = output_dir / "revoletion"
    timeseries_dir = output_dir / "timeseries"
    stages_dir.mkdir(parents=True, exist_ok=True)
    revoletion_dir.mkdir(parents=True, exist_ok=True)
    if not timeseries_dir.exists():
        import shutil
        shutil.copytree(template_scenario_path.parent.parent / "timeseries", timeseries_dir)

    config.stage_scenarios_dir = stages_dir
    config.summary_output_dir = output_dir

    builder = ScenarioBuilder(template_scenario_path, config)
    parser = ResultsParser(config)
    resolved_column = scenario_column or builder.extract_scenario_column_names()[0]

    stage_results: Dict[int, dict] = {}
    for stage_idx, year in enumerate(stages):
        previous_results = stage_results.get(stages[stage_idx - 1]) if stage_idx > 0 else None
        electrified_vehicle_ids = candidate.stage_vehicle_ids[stage_idx]

        scenario_path = stages_dir / f"scenario_stage_{year}.csv"
        builder.create_stage_scenario(
            stage_year=year,
            output_path=scenario_path,
            previous_stage_results=previous_results,
            scenario_column=resolved_column,
            electrified_vehicle_ids=electrified_vehicle_ids,
        )

        result_dir = _run_revoletion(scenario_path, revoletion_dir, output_dir)
        result = parser.parse_stage_results(result_dir=result_dir, stage_year=year)
        stage_results[year] = result

        # Mirrors SequentialStageOptimizer.optimize()'s auto-baseline step exactly, so
        # each candidate's stage-2 CO2 limit is calibrated from ITS OWN stage-1 result,
        # not a stale config default - otherwise the comparison would not be fair.
        if config.emissions_auto_baseline and stage_idx == 0:
            co2_actual = result.get('co2_sim_kg') or 0
            if co2_actual > 0:
                config.emissions_base_limit_kg = co2_actual

    return stage_results


def total_discounted_npv(stage_results: Dict[int, dict]) -> Optional[float]:
    """Sum of discounted stage NPVs - the TCO comparison metric from docs/decisions.md
    D8 (less negative = lower total cost, since there is no revenue in this project)."""
    values = [r['npv_discounted'] for r in stage_results.values() if r.get('npv_discounted') is not None]
    return sum(values) if values else None


def build_baseline_candidate(feasible_priority_order: List[str], stage_targets: List[int]) -> CandidateSchedule:
    """Reproduce exactly what the greedy priority-margin driver
    (fleet_state.FleetState._priority_order) would choose, for a fair "not worse
    than the interim heuristic" comparison - see docs/decisions.md D8."""
    return CandidateSchedule(
        name="baseline_greedy",
        stage_vehicle_ids={
            stage_idx: feasible_priority_order[:target] for stage_idx, target in enumerate(stage_targets)
        },
    )


def main() -> None:
    """
    Reduced two-stage prototype run (docs/decisions.md D8): Depot A, stages 2025/2030,
    C2-depotladefaehige subset (9 vehicles) only. Compares the exact schedule the
    greedy priority-margin driver would produce against one alternative that reaches the
    same final six-vehicle set by 2030 but brings a DIFFERENT three vehicles online
    first - isolating the "does electrification order/timing matter for TCO" question
    the coupled design of D8 is meant to answer endogenously.

    Takes several minutes (four REVOL-E-TION solves). Not part of any CLI - run
    directly: `python -m tandem.plan.coupled_prototype`.
    """
    import json

    repo_root = Path.cwd()
    template_scenario_path = repo_root / "data/processed/inputs/depot_a/scenarios/base_180d.csv"
    output_root = repo_root / "runs" / "_prototype_coupled_milp"
    stages = [2025, 2030]
    stage_targets = [3, 6]

    import pandas as pd

    def fresh_config() -> MultiStageConfig:
        return MultiStageConfig.from_yaml_chain(
            [str(repo_root / "configs/base.yaml"), str(repo_root / "configs/depots/depot_a.yaml")]
        )

    config = fresh_config()
    template = pd.read_csv(template_scenario_path, dtype=object)
    data_columns = [c for c in template.columns if c not in ["block", "key"]]
    scenario_column = data_columns[0]

    fleet_state = build_fleet_state(
        template=template,
        template_path=template_scenario_path,
        column=scenario_column,
        replacement_config=config.fleet_replacement,
        stage_duration_years=config.stage_duration_years,
        charging_infrastructure=config.charging_infrastructure,
        availability=config.demand_bev_log_availability,
        vehicle_start_age=config.vehicle_start_age,  # D25, D44 B6
    )
    priority_order = fleet_state._priority_order
    feasible_ids = set(priority_order)
    print(f"C2-feasible vehicles ({len(priority_order)}): {priority_order}")

    baseline = build_baseline_candidate(priority_order, stage_targets)

    # Alternative: same eventual 6-vehicle set by stage 2, but the LAST three in
    # priority order among that six arrive first instead of the first three -
    # tests whether the greedy margin-first order is actually TCO-optimal, or just
    # a reasonable-looking heuristic.
    eventual_six = priority_order[: stage_targets[1]]
    alt_first_three = eventual_six[-3:]
    alternative = CandidateSchedule(
        name="alt_reversed_first_tranche",
        stage_vehicle_ids={0: alt_first_three, 1: eventual_six},
    )

    candidates = [baseline, alternative]
    for candidate in candidates:
        validate_schedule(candidate, feasible_ids)
        print(f"{candidate.name}: {candidate.stage_vehicle_ids}")

    results = {}
    for candidate in candidates:
        print(f"\n=== Running candidate: {candidate.name} ===")
        stage_results = run_candidate(
            candidate=candidate,
            config=fresh_config(),
            template_scenario_path=template_scenario_path,
            stages=stages,
            output_root=output_root,
            scenario_column=scenario_column,
        )
        tco = total_discounted_npv(stage_results)
        results[candidate.name] = {
            "stage_vehicle_ids": candidate.stage_vehicle_ids,
            "total_npv_discounted": tco,
            "stages": {
                year: {
                    "npv_discounted": r.get("npv_discounted"),
                    "capex_prj": r.get("capex_prj"),
                    "co2_sim_kg": r.get("co2_sim_kg"),
                }
                for year, r in stage_results.items()
            },
        }
        print(f"{candidate.name}: total NPV discounted = {tco:,.2f} EUR" if tco is not None else "no NPV")

    print("\n=== Comparison ===")
    for name, r in results.items():
        print(f"{name}: total NPV discounted = {r['total_npv_discounted']:,.2f} EUR")

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "comparison.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
