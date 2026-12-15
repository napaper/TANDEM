"""
Search the whole plan space of the coupled multi-period plan exhaustively (D8 path 1 "exact by
evaluation", step 2).

What this answers. The D8 prototype (coupled_prototype.py) compared the greedy priority-margin
schedule against exactly one hand-built alternative and found the alternative
0.27% more expensive. That says the electrification order matters, but it does not
say whether greedy is the best order, because 1 of 1680 plans was tested. This
module evaluates the whole plan space of the reduced case, so the gap between
greedy and the true optimum is a measured number rather than an open question.

The plan space, and why 1680 plans cost 168 solves rather than 3360. The reduced
case is Depot A, two stages (2025, 2030), the nine C2-depot-chargeable vehicles,
with three electrified by stage 1 and six by stage 2. A plan is a pair
(S1, S2) with |S1| = 3, |S2| = 6 and S1 subset of S2, giving
C(9,3) * C(6,3) = 84 * 20 = 1680 plans. Evaluating each plan end to end would
need 3360 stage solves. But a plan's total cost is

    total(S1, S2) = cost1(S1) + df * cost2(S2 | inherited capacity and CO2 limit from S1)

and the first term depends only on S1 (84 distinct values) while the second
depends on S2 (84 distinct values) plus whatever stage 1 hands forward. If that
hand-forward has no material effect on stage 2's cost, the two terms separate and
the exact optimum over all 1680 plans follows from 84 + 84 = 168 solves.

That separability is measured, not assumed. Stage 1 hands two things to stage 2:
the installed capacities (Invariant 1 stage-linking) and, because
`emissions_auto_baseline` is on, the CO2 limit, which is calibrated from stage 1's
own realized emissions. Both vary with S1. `phase probe` re-evaluates a sample of
S2 sets under the most extreme stage-1 hand-forwards observed in phase 1 and
reports the resulting cost spread. If that spread is small against the spread
across candidates, the enumeration is exact for practical purposes and the report
says so with numbers; if it is not, the result is reported as a bound instead of a
proof. Either way the claim carries its evidence.

Phases are separate CLI commands because a full phase is roughly an hour of solver
time and must be startable, restartable and inspectable without holding a session
open (project rule 5). Every phase writes one JSON file and is resumable: an
evaluation whose JSON already exists is not recomputed.

Run as:
    python -m tandem.plan.coupled_search --phase stage1 --run-id <id> [--workers 3]
    python -m tandem.plan.coupled_search --phase stage2 --run-id <id> [--workers 3]
    python -m tandem.plan.coupled_search --phase probe  --run-id <id>
    python -m tandem.plan.coupled_search --phase combine --run-id <id>
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .config_loader import MultiStageConfig
from .diesel_opex import annual_km_from_bev_log, compute_diesel_opex
from .fleet_state import BET, ICET, build_fleet_state, forced_electrification_target
from .residual import (
    build_depot_assets,
    build_vehicle_assets,
    compute_embedded_residual,
)
from .results_parser import ResultsParser
from .revoletion_env import subprocess_env
from .scenario_builder import ScenarioBuilder
from .solver_stats import SolverStats, parse_solver_log, worst_resolution_floor_pct

STAGES = [2025, 2030]
STAGE_TARGETS = [3, 6]
STAGES_FULL = [2025, 2030, 2035, 2040, 2045, 2050]
DEPOT_CONFIGS = ["configs/base.yaml", "configs/depots/depot_a.yaml"]
TEMPLATE_SCENARIO = "data/processed/inputs/depot_a/scenarios/base_180d.csv"
BEV_LOG = "data/processed/inputs/depot_a/timeseries/bev_log_180d.csv"
FULL_FLEET_SIZE = 18  # Depot A's real depot size; priority_order covers only the 9 C2-feasible

# Depot component technical lifespans, read from the scenario template rather than
# restated here; this maps the block name to the template row that carries it.
LIFESPAN_BLOCKS = ("pv", "ess", "grid")


def _set_key(vehicle_ids: Sequence[str]) -> str:
    """Stable, filesystem-safe identifier for a vehicle set, order-independent.

    Order-independent on purpose: a stage's cost depends on which vehicles are
    electrified, not on the order they happen to be listed in, so two orderings of
    the same set must hit the same cache entry rather than being solved twice.
    """
    return "-".join(sorted(vehicle_ids, key=lambda v: int(v[len("bev") :])))


@dataclass
class StageEvaluation:
    """One solved stage, with the tolerance it was solved to."""

    stage_year: int
    vehicle_ids: List[str]
    set_key: str
    results: Dict
    solver_stats: Dict
    wall_seconds: float
    inherited_from: Optional[str] = None
    co2_limit_kg: Optional[float] = None

    def to_dict(self) -> Dict:
        """Return the evaluation as a plain dict for the JSON record."""
        return {
            "stage_year": self.stage_year,
            "vehicle_ids": self.vehicle_ids,
            "set_key": self.set_key,
            "results": self.results,
            "solver_stats": self.solver_stats,
            "wall_seconds": self.wall_seconds,
            "inherited_from": self.inherited_from,
            "co2_limit_kg": self.co2_limit_kg,
        }


@dataclass
class SearchPaths:
    """Folders of one search run below the repository root: workspace, evaluations and REVOL-E-TION output."""

    repo_root: Path
    run_dir: Path

    @property
    def workspace(self) -> Path:
        """Shared input folder of all evaluations."""
        return self.run_dir / "workspace"

    @property
    def evaluations(self) -> Path:
        """Folder of the per-evaluation records."""
        return self.run_dir / "evaluations"

    @property
    def revoletion(self) -> Path:
        """Folder of the REVOL-E-TION outputs."""
        return self.run_dir / "revoletion"

    def ensure(self) -> None:
        """Create the workspace, evaluations and REVOL-E-TION folders if they are missing."""
        for path in (self.workspace, self.evaluations, self.revoletion):
            path.mkdir(parents=True, exist_ok=True)


def prepare_workspace(paths: SearchPaths) -> None:
    """One shared input directory for every evaluation.

    ScenarioBuilder writes the stage's bev_log path relative to
    `stage_scenarios_dir.parent`, and REVOL-E-TION resolves it against `--input`,
    so `--input` must be the parent of every evaluation's stages directory. The
    depot's timeseries are copied here once (11 MB) instead of once per
    evaluation, which would be 1.8 GB for a full enumeration.

    The copy is kept in sync on every call: a file missing in the workspace or
    differing in size or modification time from the source is copied again. Before
    2026-10-02 the directory was copied only when it did not exist, so a workspace
    from an earlier run silently kept stale timeseries (the internal project notes).
    """
    paths.ensure()
    source = paths.repo_root / "data/processed/inputs/depot_a/timeseries"
    target = paths.workspace / "timeseries"
    target.mkdir(parents=True, exist_ok=True)
    for src_file in source.rglob("*"):
        if not src_file.is_file():
            continue
        dst_file = target / src_file.relative_to(source)
        s_stat = src_file.stat()
        if dst_file.exists():
            d_stat = dst_file.stat()
            if d_stat.st_size == s_stat.st_size and int(d_stat.st_mtime) == int(s_stat.st_mtime):
                continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)


def fresh_config(paths: SearchPaths) -> MultiStageConfig:
    """Load a new MultiStageConfig from the depot config chain below the repository root."""
    return MultiStageConfig.from_yaml_chain([str(paths.repo_root / p) for p in DEPOT_CONFIGS])


def run_revoletion(scenario_path: Path, output_dir: Path, input_dir: Path) -> Tuple[Path, SolverStats, float]:
    """Solve one stage and capture what the solver converged to.

    `--debugmode True` is what makes the solver write its log to stdout, which is
    the only way to record the achieved tolerance per inner run (D8 step
    0). It sets the solver's `tee` and the log level; it does not change the model
    or the solution.
    """
    cmd = [
        sys.executable,
        "-m",
        "revoletion",
        "--scenario",
        str(scenario_path.absolute()),
        "--output",
        str(output_dir.absolute()),
        "--input",
        str(input_dir.absolute()),
        "--largescalemode",
        "True",
        "--debugmode",
        "True",
    ]
    started = time.time()
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=subprocess_env())
    wall_seconds = time.time() - started

    if completed.returncode != 0:
        raise RuntimeError(
            f"REVOL-E-TION failed for {scenario_path}:\n"
            f"STDOUT tail:\n{completed.stdout[-4000:]}\nSTDERR tail:\n{completed.stderr[-4000:]}"
        )

    stats = parse_solver_log(completed.stdout + "\n" + completed.stderr)
    result_dirs = sorted(
        (p for p in output_dir.glob("*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not result_dirs:
        raise FileNotFoundError(f"No REVOL-E-TION result directory under {output_dir}")
    return result_dirs[0], stats, wall_seconds


def evaluate_stage(
    paths: SearchPaths,
    stage_index: int,
    vehicle_ids: Sequence[str],
    scenario_column: str,
    previous_stage_results: Optional[Dict] = None,
    co2_base_limit_kg: Optional[float] = None,
    eval_tag: str = "",
    stages: Optional[Sequence[int]] = None,
) -> StageEvaluation:
    """Build, solve and parse one stage for one vehicle set.

    Results are cached on disk by `eval_tag`, so an interrupted phase resumes
    instead of re-solving what it already has. `stages` defaults to the reduced
    two-stage case's own STAGES; the six-stage generalization (D8-R2 follow-up,
    the internal decision log) passes its own six-year list instead.
    """
    stage_year = (stages or STAGES)[stage_index]
    set_key = _set_key(vehicle_ids)
    tag = eval_tag or f"s{stage_index + 1}_{set_key}"
    cache_path = paths.evaluations / f"{tag}.json"

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return StageEvaluation(
            stage_year=cached["stage_year"],
            vehicle_ids=cached["vehicle_ids"],
            set_key=cached["set_key"],
            results=cached["results"],
            solver_stats=cached["solver_stats"],
            wall_seconds=cached["wall_seconds"],
            inherited_from=cached.get("inherited_from"),
            co2_limit_kg=cached.get("co2_limit_kg"),
        )

    config = fresh_config(paths)
    config.stage_scenarios_dir = paths.workspace / f"stages_{tag}"
    config.summary_output_dir = paths.run_dir
    config.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    if co2_base_limit_kg is not None:
        config.emissions_base_limit_kg = co2_base_limit_kg

    template_path = paths.repo_root / TEMPLATE_SCENARIO
    builder = ScenarioBuilder(template_path, config)
    parser = ResultsParser(config)

    scenario_path = config.stage_scenarios_dir / f"scenario_stage_{stage_year}.csv"
    builder.create_stage_scenario(
        stage_year=stage_year,
        output_path=scenario_path,
        previous_stage_results=previous_stage_results,
        scenario_column=scenario_column,
        electrified_vehicle_ids=list(vehicle_ids),
    )

    output_dir = paths.revoletion / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir, stats, wall_seconds = run_revoletion(scenario_path, output_dir, paths.workspace)
    results = parser.parse_stage_results(result_dir=result_dir, stage_year=stage_year)

    evaluation = StageEvaluation(
        stage_year=stage_year,
        vehicle_ids=list(vehicle_ids),
        set_key=set_key,
        results=results,
        solver_stats=stats.to_dict(),
        wall_seconds=wall_seconds,
        co2_limit_kg=co2_base_limit_kg,
    )
    cache_path.write_text(json.dumps(evaluation.to_dict(), indent=2, default=str), encoding="utf-8")
    return evaluation


def run_six_stage_chain(
    paths: SearchPaths,
    stage1_vehicle_ids: Sequence[str],
    all_electrifiable_ids: Sequence[str],
    scenario_column: str,
    chain_tag: str,
) -> List[StageEvaluation]:
    """One full six-stage (2025-2050) evaluation of a single electrification plan
    (D8-R2 follow-up, the internal decision log), reusing evaluate_stage's caching so a
    chain already computed for a given `chain_tag` is not re-solved.

    The plan itself is NOT a free choice per stage here. Depot A's own age-forced
    replacement (fleet_state.FleetState.advance_stage: icet_max_age_stages =
    ceil(icet_max_age_years / stage_duration_years) = ceil(7.7 / 5) = 2, from
    configs/base.yaml's icet_max_age_years, sourced to KBA FZ 16 since 2026-09-14)
    converts every remaining C2-feasible ICET vehicle to BET as soon as it turns
    two stages old - which every vehicle not chosen in stage 1 already is by
    stage 2. Measured against the real depot_a_base run
    (runs/depot_a_base/multi_stage_results.json): fleet_electrified per stage is
    exactly [3, 9, 9, 9, 9, 9] of the 9 C2-feasible vehicles, not a smooth C3 ramp.
    So the only real decision in this six-stage schedule is which 3 of the 9 go
    in stage 1; stage 2 onward always run all 9, and this function reflects that
    rather than pretending stage 2-6 offer a further choice they do not have
    under today's icet_max_age_years. The shape holds for any value in 6.3 to 10 a,
    which covers the whole KBA FZ 16 series; from 12 a upward the ramp becomes
    [3, 6, 9, 9, 9, 9] and this schedule would need re-deriving, not just its
    numbers. See docs/parameters_matrix.csv.
    """
    stage1_set = set(stage1_vehicle_ids)
    all_set = set(all_electrifiable_ids)
    if not stage1_set.issubset(all_set):
        raise ValueError("stage1_vehicle_ids must be a subset of all_electrifiable_ids")

    evaluations: List[StageEvaluation] = []
    previous_results: Optional[Dict] = None
    co2_base_limit_kg: Optional[float] = None

    for stage_index, stage_year in enumerate(STAGES_FULL):
        vehicle_ids = stage1_vehicle_ids if stage_index == 0 else sorted(all_set, key=lambda v: int(v[len("bev") :]))
        # Stage 1 reuses the reduced two-stage case's own cache (s1_<set>) when the
        # requested 3-vehicle set was already solved there - it is the identical
        # scenario (same year, same vehicles, same fresh config), no need to pay
        # for it twice. Stages 2-6 are genuinely new (an all-9-electrified 2030
        # scenario was never part of the STAGE_TARGETS=[3,6] enumeration).
        eval_tag = (
            f"s1_{_set_key(vehicle_ids)}" if stage_index == 0 else f"chain6_{chain_tag}_s{stage_index + 1}_{stage_year}"
        )
        evaluation = evaluate_stage(
            paths,
            stage_index=stage_index,
            vehicle_ids=vehicle_ids,
            scenario_column=scenario_column,
            previous_stage_results=previous_results,
            co2_base_limit_kg=co2_base_limit_kg,
            eval_tag=eval_tag,
            stages=STAGES_FULL,
        )
        evaluations.append(evaluation)
        previous_results = evaluation.results
        if stage_index == 0:
            # emissions_auto_baseline (config_loader.py): every later stage's CO2
            # limit is calibrated from stage 1's own realized emissions, not its
            # own - the same convention phase_stage2 already uses for the
            # reduced two-stage case, extended here to stages 3-6.
            co2_base_limit_kg = evaluation.results.get("co2_sim_kg") or None

    return evaluations


def load_context(paths: SearchPaths) -> Tuple[List[str], str, Dict[str, float], Dict[int, Dict[str, float]], float]:
    """Vehicle priority order, scenario column, lifespans, per-stage prices, BET unit cost.

    Everything comes from the scenario template and the depot config, never from a
    value restated in this module, so a change to the depot data cannot silently
    disagree with what the search assumes.
    """
    config = fresh_config(paths)
    template_path = paths.repo_root / TEMPLATE_SCENARIO
    template = pd.read_csv(template_path, dtype=object)
    data_columns = [c for c in template.columns if c not in ["block", "key"]]
    scenario_column = data_columns[0]

    fleet_state = build_fleet_state(
        template=template,
        template_path=template_path,
        column=scenario_column,
        replacement_config=config.fleet_replacement,
        stage_duration_years=config.stage_duration_years,
        charging_infrastructure=config.charging_infrastructure,
        availability=config.demand_bev_log_availability,
        vehicle_start_age=config.vehicle_start_age,  # D25, D44 B6
    )

    def template_value(block: str, key: str) -> Optional[str]:
        mask = (template["block"] == block) & (template["key"] == key)
        return template.loc[mask, scenario_column].values[0] if mask.any() else None

    lifespans = {block: float(template_value(block, "ls")) for block in LIFESPAN_BLOCKS}
    lifespans["bev"] = float(template_value("bev", "ls"))

    return fleet_state._priority_order, scenario_column, lifespans, {}, 0.0


def read_stage_prices(paths: SearchPaths, tag: str, stage_year: int) -> Dict[str, float]:
    """Read the capex_spec each block was actually given for one solved stage.

    Taken from the generated stage scenario rather than recomputed from the
    learning-curve parameters, so the residual is priced at exactly what the
    solver was charged.
    """
    scenario_path = paths.workspace / f"stages_{tag}" / f"scenario_stage_{stage_year}.csv"
    if not scenario_path.exists():
        return {}
    df = pd.read_csv(scenario_path)
    value_column = df.columns[-1]
    prices: Dict[str, float] = {}
    for block in LIFESPAN_BLOCKS:
        mask = (df["block"] == block) & (df["key"] == "capex_spec")
        if mask.any():
            prices[block] = float(df.loc[mask, value_column].values[0])
    # Per-vehicle BET cost: glider + charger + battery at this stage's battery price.
    fixed = 0.0
    for key in ("capex_fix_glider", "capex_fix_charger"):
        mask = (df["block"] == "bev") & (df["key"] == key)
        if mask.any():
            fixed += float(df.loc[mask, value_column].values[0])
    battery_spec_mask = (df["block"] == "bev") & (df["key"] == "capex_spec")
    battery_size_mask = (df["block"] == "bev") & (df["key"] == "size_storage_preexisting")
    if battery_spec_mask.any() and battery_size_mask.any():
        spec = float(df.loc[battery_spec_mask, value_column].values[0])
        size = float(df.loc[battery_size_mask, value_column].values[0])
        prices["bev_unit_cost"] = fixed + spec * size
    return prices


def phase_stage1(paths: SearchPaths, workers: int) -> None:
    """Every distinct first-stage vehicle set: C(9,3) = 84 solves."""
    priority_order, scenario_column, _, _, _ = load_context(paths)
    sets = list(combinations(priority_order, STAGE_TARGETS[0]))
    print(f"stage 1: {len(sets)} distinct vehicle sets from {len(priority_order)} feasible vehicles")

    _run_pool(
        paths,
        [(0, s, scenario_column, None, None, f"s1_{_set_key(s)}") for s in sets],
        workers,
        label="stage1",
    )


def phase_stage2(paths: SearchPaths, workers: int) -> None:
    """Every distinct second-stage vehicle set, under a single reference
    hand-forward from stage 1: C(9,6) = 84 solves.

    The reference is the greedy schedule's own first stage, so the enumeration is
    anchored on the plan the interim driver would actually have produced. The
    error this introduces for other stage-1 sets is what `phase probe` measures.
    """
    priority_order, scenario_column, _, _, _ = load_context(paths)
    reference_key = _set_key(priority_order[: STAGE_TARGETS[0]])
    reference = _load_evaluation(paths, f"s1_{reference_key}")
    if reference is None:
        raise SystemExit("run --phase stage1 first: the greedy reference stage-1 evaluation is missing")

    co2_limit = reference.results.get("co2_sim_kg") or None
    sets = list(combinations(priority_order, STAGE_TARGETS[1]))
    print(f"stage 2: {len(sets)} distinct vehicle sets, reference hand-forward from {reference_key}")

    _run_pool(
        paths,
        [(1, s, scenario_column, reference.results, co2_limit, f"s2_{_set_key(s)}") for s in sets],
        workers,
        label="stage2",
    )


def phase_probe(paths: SearchPaths, workers: int, sample_size: int = 4) -> None:
    """Measure how much stage 2 actually depends on what stage 1 hands forward.

    Picks the stage-1 evaluations with the lowest and highest realized CO2 (which
    is what sets stage 2's emission limit) and re-solves a sample of stage-2 sets
    under each. The resulting cost spread is the error bar on treating the two
    stages as separable.
    """
    priority_order, scenario_column, _, _, _ = load_context(paths)
    stage1 = _load_all(paths, "s1_")
    if len(stage1) < 2:
        raise SystemExit("run --phase stage1 first")

    with_co2 = [e for e in stage1 if e.results.get("co2_sim_kg")]
    with_co2.sort(key=lambda e: e.results["co2_sim_kg"])
    extremes = [with_co2[0], with_co2[-1]]

    # Sample where separability is most likely to fail, not uniformly. The CO2
    # limit handed forward from stage 1 only changes a stage-2 cost when it
    # actually binds, so the sets whose emissions sit closest to their limit are
    # the sensitive ones. A few slack sets are included as a control: if those
    # move too, the cause is inherited capacity rather than the emission limit.
    stage2 = _load_all(paths, "s2_")
    if not stage2:
        raise SystemExit("run --phase stage2 first")

    def slack(evaluation: StageEvaluation) -> float:
        limit = evaluation.results.get("co2_limit_kg")
        actual = evaluation.results.get("co2_sim_kg")
        if not limit or not actual:
            return float("inf")
        return (limit - actual) / limit

    ranked = sorted(stage2, key=slack)
    n_tight = max(1, sample_size - 2)
    sampled = [e.vehicle_ids for e in ranked[:n_tight]] + [e.vehicle_ids for e in ranked[-2:]]

    jobs = []
    for extreme in extremes:
        for s in sampled:
            jobs.append(
                (
                    1,
                    s,
                    scenario_column,
                    extreme.results,
                    extreme.results.get("co2_sim_kg") or None,
                    f"probe_{extreme.set_key}__{_set_key(s)}",
                )
            )
    print(
        f"probe: {len(jobs)} solves, {len(sampled)} stage-2 sets under "
        f"{len(extremes)} extreme stage-1 hand-forwards "
        f"(CO2 {extremes[0].results['co2_sim_kg']:.0f} vs {extremes[1].results['co2_sim_kg']:.0f} kg)"
    )
    _run_pool(paths, jobs, workers, label="probe")


def _run_pool(paths: SearchPaths, jobs: List[Tuple], workers: int, label: str) -> None:
    todo = [j for j in jobs if not (paths.evaluations / f"{j[5]}.json").exists()]
    print(f"{label}: {len(jobs)} total, {len(jobs) - len(todo)} cached, {len(todo)} to solve")
    if not todo:
        return

    started = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                evaluate_stage,
                paths,
                stage_index,
                vehicle_ids,
                scenario_column,
                previous,
                co2_limit,
                tag,
            ): tag
            for stage_index, vehicle_ids, scenario_column, previous, co2_limit, tag in todo
        }
        for future in as_completed(futures):
            tag = futures[future]
            try:
                evaluation = future.result()
            except Exception as exc:  # one failed solve must not lose the other 167
                print(f"  FAILED {tag}: {exc}", flush=True)
                continue
            done += 1
            elapsed = time.time() - started
            rate = elapsed / done
            npv = evaluation.results.get("npv_discounted")
            print(
                f"  [{done}/{len(todo)}] {tag} npv_disc={npv:,.0f} "
                f"({evaluation.wall_seconds:.0f}s, eta {rate * (len(todo) - done) / 60:.0f} min)",
                flush=True,
            )


def _load_evaluation(paths: SearchPaths, tag: str) -> Optional[StageEvaluation]:
    path = paths.evaluations / f"{tag}.json"
    if not path.exists():
        return None
    cached = json.loads(path.read_text(encoding="utf-8"))
    return StageEvaluation(
        stage_year=cached["stage_year"],
        vehicle_ids=cached["vehicle_ids"],
        set_key=cached["set_key"],
        results=cached["results"],
        solver_stats=cached["solver_stats"],
        wall_seconds=cached["wall_seconds"],
        inherited_from=cached.get("inherited_from"),
        co2_limit_kg=cached.get("co2_limit_kg"),
    )


def _load_all(paths: SearchPaths, prefix: str) -> List[StageEvaluation]:
    out = []
    for path in sorted(paths.evaluations.glob(f"{prefix}*.json")):
        evaluation = _load_evaluation(paths, path.stem)
        if evaluation is not None:
            out.append(evaluation)
    return out


def analyze_separability(paths: SearchPaths) -> Dict:
    """Turn the probe solves into the error bar on treating the stages as separable.

    Each probe re-solved a stage-2 set under a different stage-1 hand-forward than
    the reference the main enumeration used. The difference in that stage-2 set's
    cost is the error the separable treatment makes for that set. Reported against
    the spread across candidate plans, because an error only matters relative to
    the differences it could hide.
    """
    probes = _load_all(paths, "probe_")
    reference = {e.set_key: e for e in _load_all(paths, "s2_")}
    if not probes or not reference:
        return {"status": "not run", "note": "no probe evaluations found"}

    deviations = []
    for probe in probes:
        baseline = reference.get(probe.set_key)
        if baseline is None:
            continue
        probe_npv = probe.results.get("npv_discounted")
        base_npv = baseline.results.get("npv_discounted")
        if probe_npv is None or base_npv is None:
            continue
        deviations.append(
            {
                "stage2_set": probe.set_key,
                "stage1_handforward_co2_kg": probe.co2_limit_kg,
                "cost_under_probe_eur": -probe_npv,
                "cost_under_reference_eur": -base_npv,
                "deviation_eur": abs(probe_npv - base_npv),
                "deviation_pct": 100.0 * abs(probe_npv - base_npv) / abs(base_npv),
            }
        )

    if not deviations:
        return {"status": "not run", "note": "probe evaluations did not match any reference set"}

    worst = max(deviations, key=lambda d: d["deviation_eur"])
    return {
        "status": "measured",
        "definition": (
            "Change in a stage-2 set's own cost when the stage-1 hand-forward (inherited "
            "capacity and the CO2 limit calibrated from stage 1) is swapped for an extreme "
            "one. This is the error the separable enumeration makes."
        ),
        "n_probe_solves": len(deviations),
        "max_deviation_eur": worst["deviation_eur"],
        "max_deviation_pct": worst["deviation_pct"],
        "mean_deviation_eur": sum(d["deviation_eur"] for d in deviations) / len(deviations),
        "detail": deviations,
    }


def configured_sim_duration_days(results: Dict, template_path: Path) -> float:
    """Simulation period in days: the stage result's own sim_duration_days, else
    scenario,sim_duration of the template. Never an assumed constant (D29: the
    period moved from 180 to 365 days, a silent 180 would scale annual km wrong)."""
    value = (results or {}).get("sim_duration_days")
    if value:
        return float(value)
    template_path = Path(template_path)
    if template_path.is_file():
        df = pd.read_csv(template_path)
        mask = (df.iloc[:, 0] == "scenario") & (df.iloc[:, 1] == "sim_duration")
        if mask.any():
            return float(df.loc[mask].iloc[0, 2])
    raise ValueError(f"sim_duration not in the stage results and no scenario,sim_duration row in {template_path}")


def _annual_km_for_search(paths: SearchPaths, sim_duration_days: float) -> Dict[str, float]:
    """annual_km_from_bev_log against whichever copy of the base bev_log is
    available: the search workspace's copy if prepare_workspace() has run
    (phase stage1/stage2/combine via main()), else the repo's own copy (a
    combine-only invocation, e.g. from a test, against pre-existing evaluations)."""
    # The log and its distance unit come from the template and the depot config. Until
    # 2026-10-06 this read the 180-day log in metres (BEV_LOG, dist_unit "m") also after the
    # switch to the 365-day log in km, which halved the annual km (180 days of data scaled
    # with 365 / 365).
    config = fresh_config(paths)
    template_path = paths.repo_root / TEMPLATE_SCENARIO
    template = pd.read_csv(template_path, dtype=object)
    column = [c for c in template.columns if c not in ["block", "key"]][0]
    mask = (template["block"] == "vehicles") & (template["key"] == "filename")
    filename = config.demand_bev_log_file or template.loc[mask, column].values[0]
    workspace_copy = paths.workspace / f"{filename}.csv"
    bev_log_path = workspace_copy if workspace_copy.exists() else template_path.parent.parent / f"{filename}.csv"
    return annual_km_from_bev_log(
        bev_log_path,
        num_vehicles=FULL_FLEET_SIZE,
        sim_duration_days=sim_duration_days,
        dist_unit=config.demand_bev_log_dist_unit,
    )


def diesel_priority_order(
    priority_order: Sequence[str],
    annual_km: Dict[str, float],
    diesel_rate: float,
    stage_duration_years: float,
    base_year: int,
    wacc: float,
    rate_by_year: Optional[Dict[int, float]] = None,
) -> List[str]:
    """D8-R2 (the internal decision log): order the C2-feasible vehicles by their own
    discounted diesel-opex barwert if they were never electrified within this
    two-stage horizon - highest avoided cost first - instead of by C2
    feasibility margin (fleet_state.VehicleScore.priority_margin).

    C2 feasibility is an unchanged, harder precondition: this only reorders the
    already-feasible `priority_order` set, exactly like the margin-based order
    it is compared against. No new parameter - diesel_rate/rate_by_year and
    annual_km are the same already-sourced inputs compute_diesel_opex uses.
    `rate_by_year` (D15 rising arm) is threaded through so the diesel-aware order
    is ranked on the same trajectory the objective uses; None keeps the flat rate.
    """

    def barwert(vehicle_id: str) -> float:
        plan = {stage_index: {vehicle_id: ICET} for stage_index in range(len(STAGES))}
        report = compute_diesel_opex(
            plan=plan,
            stage_years=STAGES,
            annual_km_by_vehicle=annual_km,
            diesel_opex_eur_per_km=diesel_rate,
            stage_duration_years=stage_duration_years,
            base_year=base_year,
            wacc=wacc,
            rate_by_year=rate_by_year,
        )
        return report.total_discounted_eur

    return sorted(priority_order, key=barwert, reverse=True)


def phase_combine(paths: SearchPaths, diesel_opex_in_objective: Optional[bool] = None) -> None:
    """Combine the two enumerations into every feasible plan, add the horizon
    residual, and rank against the greedy schedule.

    D10 step 1 (the internal decision log), flag-gated, VORLAEUFIG without D15's cost
    trajectories: `diesel_opex_in_objective` decides whether each plan's
    diesel-opex-of-the-not-yet-electrified-vehicles term (tandem.plan.diesel_opex)
    is added to `npc_discounted_eur` before ranking. None (the default) reads the
    flag from config (fleet_replacement.diesel_opex_in_objective); passing True/False
    overrides it for one combine run without editing configs/base.yaml, which is how
    the two comparison runs (with/without) are produced without touching the shared
    config or re-solving anything - stage1/stage2's cached evaluations do not depend
    on this flag at all, only this cheap combine step does.

    When the flag is off, `npc_discounted_eur` is EXACTLY `-(npv1 + npv2)`, unchanged
    from before this term existed - the diesel report is still computed and attached
    to every plan (diesel_opex_discounted_eur, diesel_opex_by_stage_eur) so the
    reference run's own numbers are available for comparison, but it never enters the
    ranking unless the flag is on.

    Scope, stated once rather than per plan: only the 9 C2-feasible vehicles
    (priority_order) are costed for diesel here. Depot A's other 9 vehicles are
    permanently non-electrifiable (C2 hard exclusion) and run diesel in every
    candidate plan alike - a constant offset that cannot move the ranking, and
    outside what this reduced two-stage case tracks per vehicle at all. Left out of
    npc_discounted_eur rather than estimated; see the run's own summary for the
    once-computed size of that offset, reported separately, never added in.
    """
    config = fresh_config(paths)
    priority_order, _, lifespans, _, _ = load_context(paths)
    effective_diesel_flag = (
        config.fleet_replacement.diesel_opex_in_objective
        if diesel_opex_in_objective is None
        else diesel_opex_in_objective
    )
    diesel_rate = config.fleet_replacement.diesel_opex_eur_per_km
    # D15 rising arm (decision D15): the per-stage diesel trajectory is
    # applied ONLY when the diesel-opex term is actually in the objective. With the
    # flag off, rate_by_year stays None and every diesel figure is byte-identical to
    # the flat-rate behaviour, so the reference/greedy numbers and any cached
    # evaluation are unchanged.
    diesel_rate_by_year = config.fleet_replacement.diesel_opex_trajectory if effective_diesel_flag else None

    stage1 = {e.set_key: e for e in _load_all(paths, "s1_")}
    stage2 = {e.set_key: e for e in _load_all(paths, "s2_")}
    if not stage1 or not stage2:
        raise SystemExit("run --phase stage1 and --phase stage2 first")

    base_year = min(STAGES)
    horizon_year = STAGES[-1] + int(config.stage_duration_years)
    wacc = config.wacc

    sim_duration_days = configured_sim_duration_days(
        next(iter(stage1.values())).results, paths.repo_root / TEMPLATE_SCENARIO
    )
    annual_km = _annual_km_for_search(paths, sim_duration_days)

    # Informational only, never added to npc_discounted_eur: what the 9 permanently
    # non-electrifiable vehicles (C2-excluded, outside priority_order) cost in diesel
    # opex per year, undiscounted. Constant across every candidate plan, so it cannot
    # move the ranking - reported so the absolute NPC numbers are not read as the
    # depot's whole diesel bill.
    always_diesel_ids = [f"bev{i}" for i in range(FULL_FLEET_SIZE) if f"bev{i}" not in priority_order]
    always_diesel_annual_eur = sum(annual_km.get(vid, 0.0) * diesel_rate for vid in always_diesel_ids)

    greedy_s1 = _set_key(priority_order[: STAGE_TARGETS[0]])
    greedy_s2 = _set_key(priority_order[: STAGE_TARGETS[1]])

    # D8-R2: the diesel-opex-barwert-ordered alternative to the C2-margin greedy,
    # compared alongside it below - always computed, both orders are prefixes of
    # their own sorted list so greedy_diesel_s1 is guaranteed a subset of _s2.
    diesel_order = diesel_priority_order(
        priority_order,
        annual_km,
        diesel_rate,
        float(config.stage_duration_years),
        base_year,
        wacc,
        rate_by_year=diesel_rate_by_year,
    )
    greedy_diesel_s1 = _set_key(diesel_order[: STAGE_TARGETS[0]])
    greedy_diesel_s2 = _set_key(diesel_order[: STAGE_TARGETS[1]])

    prices_by_stage = {
        STAGES[0]: read_stage_prices(paths, f"s1_{greedy_s1}", STAGES[0]),
        STAGES[1]: read_stage_prices(paths, f"s2_{greedy_s2}", STAGES[1]),
    }
    bet_unit_cost = {
        year: prices_by_stage[year].get("bev_unit_cost")
        for year in STAGES
        if prices_by_stage[year].get("bev_unit_cost") is not None
    }

    plans = []
    for s1_key, s1_eval in stage1.items():
        s1_set = set(s1_eval.vehicle_ids)
        for s2_key, s2_eval in stage2.items():
            s2_set = set(s2_eval.vehicle_ids)
            if not s1_set.issubset(s2_set):
                continue

            npv1 = s1_eval.results.get("npv_discounted")
            npv2 = s2_eval.results.get("npv_discounted")
            if npv1 is None or npv2 is None:
                continue

            stage_results = {STAGES[0]: s1_eval.results, STAGES[1]: s2_eval.results}
            assets = build_depot_assets(stage_results, prices_by_stage, lifespans)
            assets += build_vehicle_assets(
                {0: sorted(s1_set), 1: sorted(s2_set)},
                STAGES,
                bet_unit_cost,
                lifespans["bev"],
            )
            residual = compute_embedded_residual(assets, base_year, wacc, float(config.stage_duration_years))

            # npv is negative for a no-revenue project, so NPC is its negation. This
            # figure ALREADY contains the residual credit that each stage applied, so
            # the credit is reported beside it rather than subtracted from it again.
            npc_energy_system = -(npv1 + npv2)

            diesel_plan = {
                0: {vid: (BET if vid in s1_set else ICET) for vid in priority_order},
                1: {vid: (BET if vid in s2_set else ICET) for vid in priority_order},
            }
            diesel = compute_diesel_opex(
                plan=diesel_plan,
                stage_years=STAGES,
                annual_km_by_vehicle=annual_km,
                diesel_opex_eur_per_km=diesel_rate,
                stage_duration_years=float(config.stage_duration_years),
                base_year=base_year,
                wacc=wacc,
                rate_by_year=diesel_rate_by_year,
                # D74: lump sum or per km by vehicle_maintenance.mode, raises at TODO(param).
                maintenance_eur_per_year=config.vehicle_maintenance.diesel_eur_per_year(config.fleet_replacement),
                maintenance_eur_per_km=config.vehicle_maintenance.diesel_rate_eur_per_km(),
            )
            npc = npc_energy_system + diesel.total_discounted_eur if effective_diesel_flag else npc_energy_system

            plans.append(
                {
                    "stage1_set": s1_key,
                    "stage2_set": s2_key,
                    "npc_discounted_eur": npc,
                    "npc_energy_system_eur": npc_energy_system,
                    "diesel_opex_discounted_eur": diesel.total_discounted_eur,
                    "diesel_opex_by_stage_eur": diesel.by_stage_discounted_eur,
                    "embedded_residual_credit_eur": residual.total_discounted_eur,
                    "npc_discounted_without_residual_eur": npc + residual.total_discounted_eur,
                    "residual_by_component_eur": residual.by_component,
                    "is_greedy": s1_key == greedy_s1 and s2_key == greedy_s2,
                    "is_greedy_diesel_aware": s1_key == greedy_diesel_s1 and s2_key == greedy_diesel_s2,
                }
            )

    if not plans:
        raise SystemExit("no feasible plans combined - are both enumerations complete?")

    all_stats = [
        SolverStats(**{k: v for k, v in e.solver_stats.items()}) for e in list(stage1.values()) + list(stage2.values())
    ]
    floor_pct = worst_resolution_floor_pct(all_stats)
    separability = analyze_separability(paths)

    for key in ("npc_discounted_eur", "npc_discounted_without_residual_eur"):
        plans.sort(key=lambda p: p[key])
        best = plans[0]
        for label, flag_key in (("greedy", "is_greedy"), ("greedy_diesel_aware", "is_greedy_diesel_aware")):
            candidate = next(p for p in plans if p[flag_key])
            candidate_rank = next(i for i, p in enumerate(plans) if p[flag_key]) + 1
            delta_eur = candidate[key] - best[key]
            delta_pct = 100.0 * delta_eur / candidate[key] if candidate[key] else 0.0
            print(
                f"\n=== ranked by {key}, {label} ===\n"
                f"  best    : {best['stage1_set']} -> {best['stage2_set']}  {best[key]:,.2f} EUR\n"
                f"  {label:8s}: {candidate['stage1_set']} -> {candidate['stage2_set']}  {candidate[key]:,.2f} EUR "
                f"(rank {candidate_rank} of {len(plans)})\n"
                f"  gap: {delta_eur:,.2f} EUR ({delta_pct:.4f} %)"
            )

    plans.sort(key=lambda p: p["npc_discounted_eur"])
    best = plans[0]
    greedy = next(p for p in plans if p["is_greedy"])
    greedy_diesel_aware = next(p for p in plans if p["is_greedy_diesel_aware"])
    greedy_diesel_aware_rank = next(i for i, p in enumerate(plans) if p["is_greedy_diesel_aware"]) + 1

    summary = {
        "definitions": {
            "npc_discounted_eur": (
                "Sum over stages of the stage NPC, discounted to the base year at the real "
                "WACC. Positive number, a cost. Equals -(sum of stage npv_discounted), an "
                "identity that holds because the project has no revenue. This figure ALREADY "
                "contains the residual value credit each stage applies (Invariant 3)."
            ),
            "embedded_residual_credit_eur": (
                "The residual credit already inside npc_discounted_eur: for each asset on the "
                "books in a stage, the share of its replacement price that the stage does not "
                "charge because that life is not consumed in the stage. Positive number, "
                "discounted to the base year. Reported for transparency, NOT subtracted."
            ),
            "npc_discounted_without_residual_eur": (
                "npc_discounted_eur plus embedded_residual_credit_eur, that is what the plan "
                "would cost if every stage were charged the full replacement price of every "
                "asset it operates. The 'without residual value' comparison."
            ),
            "diesel_opex_discounted_eur": (
                "VORLAEUFIG (D10 step 1, without D15's cost trajectories - see "
                "the internal decision log). Discounted diesel operating cost of the "
                "priority_order vehicles this plan has not yet electrified in a given "
                "stage, at a constant diesel_opex_eur_per_km with no trajectory. "
                "Included in npc_discounted_eur only when diesel_opex_in_objective is "
                "True; always computed and reported either way."
            ),
        },
        "case": {
            "depot": "depot_a",
            "stages": STAGES,
            "stage_targets": STAGE_TARGETS,
            "horizon_year": horizon_year,
            "base_year": base_year,
            "wacc": wacc,
            "feasible_vehicles": priority_order,
        },
        "diesel_opex": {
            "status": (
                "D15 rising arm active (diesel opex path per stage)"
                if diesel_rate_by_year
                else "PROVISIONAL, without D15 (static rate, no path)"
            ),
            "diesel_opex_in_objective": effective_diesel_flag,
            "diesel_opex_eur_per_km": diesel_rate,
            "diesel_maintenance_eur_per_year": config.vehicle_maintenance.diesel_eur_per_year(config.fleet_replacement),
            "diesel_maintenance_eur_per_km": config.vehicle_maintenance.diesel_rate_eur_per_km(),
            "vehicle_maintenance_mode": config.vehicle_maintenance.mode,
            "diesel_opex_trajectory_eur_per_km": diesel_rate_by_year,
            "costed_vehicles": priority_order,
            "always_diesel_vehicles_excluded_from_npc": always_diesel_ids,
            "always_diesel_vehicles_annual_cost_eur_undiscounted": always_diesel_annual_eur,
            "margin_priority_order": list(priority_order),
            "diesel_priority_order": diesel_order,
            "note": (
                "Only the 9 C2-feasible vehicles are costed in npc_discounted_eur; the "
                "9 permanently non-electrifiable vehicles run diesel in every candidate "
                "plan alike (constant offset, cannot affect ranking) and are excluded "
                "from the absolute number, not estimated as zero."
            ),
        },
        "search": {
            "strategy": "exhaustive enumeration of the separable plan space",
            "plan_space_size": len(plans),
            "stage1_sets_evaluated": len(stage1),
            "stage2_sets_evaluated": len(stage2),
            "solves_used": len(stage1) + len(stage2),
            "stopping_criterion": "none - the space is enumerated in full, not searched",
        },
        "separability": separability,
        "solver": {
            "worst_resolution_floor_pct": floor_pct,
            "problem_class": all_stats[0].problem_class if all_stats else None,
            "note": (
                "The stage problem is a pure LP, so there is no MIP gap; the floor is the LP "
                "optimality tolerance. See src/tandem/plan/solver_stats.py."
            ),
        },
        "result": {
            "best": best,
            "greedy": greedy,
            "greedy_rank": next(i for i, p in enumerate(plans) if p["is_greedy"]) + 1,
            "greedy_gap_eur": greedy["npc_discounted_eur"] - best["npc_discounted_eur"],
            "greedy_gap_pct": 100.0
            * (greedy["npc_discounted_eur"] - best["npc_discounted_eur"])
            / greedy["npc_discounted_eur"],
            "greedy_diesel_aware": greedy_diesel_aware,
            "greedy_diesel_aware_rank": greedy_diesel_aware_rank,
            "greedy_diesel_aware_gap_eur": greedy_diesel_aware["npc_discounted_eur"] - best["npc_discounted_eur"],
            "greedy_diesel_aware_gap_pct": 100.0
            * (greedy_diesel_aware["npc_discounted_eur"] - best["npc_discounted_eur"])
            / greedy_diesel_aware["npc_discounted_eur"],
            "greedy_diesel_aware_note": (
                "D8-R2 (the internal decision log): C2-margin greedy replaced by diesel-opex-barwert "
                "order for this comparison only, not wired into fleet_state.py's production "
                "priority_order/sequential_optimizer.py."
            ),
        },
        "ranking_top10": plans[:10],
    }

    out_path = paths.run_dir / "search_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nSummary written to {out_path}")


def _chain_npv_sum(evals: List["StageEvaluation"]) -> float:
    return sum((e.results.get("npv_discounted") or 0.0) for e in evals)


def phase_chain_all(
    paths: SearchPaths, workers: int, limit: Optional[int] = None, diesel_opex_in_objective: Optional[bool] = None
) -> None:
    """building block B1 (exact coupled search, decision D8): no separability assumption.

    Runs the FULL six-stage chain for every stage-1 set of the production stage-1 size
    and picks the true global minimum by total discounted NPC over all six stages -
    not the 84+84 separable enumeration of phase_combine. The ranking objective is the
    same one combine uses: energy-system NPC = -sum(stage npv_discounted), plus the
    diesel-opex barwert when fleet_replacement.diesel_opex_in_objective is on. Writes
    exact_stage1.json with the winning stage-1 set for sequential_optimizer's
    --stage1-set (building block A).
    """
    config = fresh_config(paths)
    priority_order, scenario_column, _, _, _ = load_context(paths)
    effective_diesel_flag = (
        config.fleet_replacement.diesel_opex_in_objective
        if diesel_opex_in_objective is None
        else diesel_opex_in_objective
    )
    diesel_rate = config.fleet_replacement.diesel_opex_eur_per_km
    diesel_rate_by_year = config.fleet_replacement.diesel_opex_trajectory if effective_diesel_flag else None
    base_year = min(STAGES_FULL)
    wacc = config.wacc

    # Stage-1 size from the production ramp (D17: against the C2-feasible subset),
    # not the historical D8 reduced case STAGE_TARGETS, so the winning set is one
    # that sequential_optimizer --stage1-set accepts.
    stage1_size = forced_electrification_target(0, len(STAGES_FULL), len(priority_order))
    stage1_sets = list(combinations(priority_order, stage1_size))
    if limit:
        stage1_sets = stage1_sets[:limit]
    all_ids = list(priority_order)
    print(
        f"chain-all (B1): {len(stage1_sets)} full six-stage chains "
        f"({len(priority_order)} feasible vehicles), {workers} workers, "
        f"diesel_opex_in_objective={effective_diesel_flag}"
    )

    chains: Dict[str, Tuple[Sequence[str], List["StageEvaluation"]]] = {}
    started = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_six_stage_chain, paths, s1, all_ids, scenario_column, _set_key(s1)): s1
            for s1 in stage1_sets
        }
        for future in as_completed(futures):
            s1 = futures[future]
            try:
                evals = future.result()
            except Exception as exc:  # one failed chain must not lose the others
                print(f"  FAILED {_set_key(s1)}: {exc}", flush=True)
                continue
            chains[_set_key(s1)] = (s1, evals)
            done += 1
            elapsed = time.time() - started
            rate = elapsed / done
            print(
                f"  [{done}/{len(stage1_sets)}] {_set_key(s1)} "
                f"npc_energy={-_chain_npv_sum(evals):,.0f} "
                f"(eta {rate * (len(stage1_sets) - done) / 60:.0f} min)",
                flush=True,
            )

    if not chains:
        raise SystemExit("no chains completed - check the solver environment")

    sim_duration_days = configured_sim_duration_days(
        next(iter(chains.values()))[1][0].results, paths.repo_root / TEMPLATE_SCENARIO
    )
    annual_km = _annual_km_for_search(paths, sim_duration_days)

    def _sorted_ids(ids: Sequence[str]) -> List[str]:
        return sorted(ids, key=lambda v: int(v[len("bev") :]))

    plans = []
    for key, (s1, evals) in chains.items():
        s1_set = set(s1)
        npc_energy = -_chain_npv_sum(evals)
        # Six-stage powertrain plan: stage 0 electrifies exactly s1; stages 1-5 run all
        # feasible vehicles (age-forced, decision D10 / run_six_stage_chain).
        plan = {
            i: {vid: (BET if (i == 0 and vid in s1_set) or i > 0 else ICET) for vid in priority_order}
            for i in range(len(STAGES_FULL))
        }
        diesel = compute_diesel_opex(
            plan=plan,
            stage_years=STAGES_FULL,
            annual_km_by_vehicle=annual_km,
            diesel_opex_eur_per_km=diesel_rate,
            stage_duration_years=float(config.stage_duration_years),
            base_year=base_year,
            wacc=wacc,
            rate_by_year=diesel_rate_by_year,
            maintenance_eur_per_year=config.vehicle_maintenance.diesel_eur_per_year(config.fleet_replacement),
            maintenance_eur_per_km=config.vehicle_maintenance.diesel_rate_eur_per_km(),
        )
        npc = npc_energy + diesel.total_discounted_eur if effective_diesel_flag else npc_energy
        plans.append(
            {
                "stage1_set": _sorted_ids(s1),
                "npc_discounted_eur": npc,
                "npc_energy_system_eur": npc_energy,
                "diesel_opex_discounted_eur": diesel.total_discounted_eur,
                "is_greedy": set(s1) == set(priority_order[:stage1_size]),
            }
        )

    plans.sort(key=lambda p: p["npc_discounted_eur"])
    best = plans[0]
    greedy = next(p for p in plans if p["is_greedy"])
    greedy_rank = plans.index(greedy) + 1
    summary = {
        "method": "B1 exact - full six-stage chains, no separability assumption",
        "diesel_opex_in_objective": effective_diesel_flag,
        "diesel_opex_trajectory_eur_per_km": diesel_rate_by_year,
        "chains_run": len(chains),
        "plan_space_size": math.comb(len(priority_order), stage1_size),
        "best": best,
        "greedy": greedy,
        "greedy_rank": greedy_rank,
        "greedy_gap_eur": greedy["npc_discounted_eur"] - best["npc_discounted_eur"],
        "greedy_gap_pct": (
            100.0 * (greedy["npc_discounted_eur"] - best["npc_discounted_eur"]) / greedy["npc_discounted_eur"]
            if greedy["npc_discounted_eur"]
            else None
        ),
        "ranking": plans,
    }
    out_path = paths.run_dir / "exact_stage1.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(
        f"\nOptimal stage-1 set: {best['stage1_set']}  "
        f"(greedy rank {greedy_rank}/{len(plans)}, gap {summary['greedy_gap_eur']:,.2f} EUR)"
    )
    print(f"Written {out_path}")
    print(
        "Production run: python -m tandem.plan.main "
        f"-c {' -c '.join(DEPOT_CONFIGS)} -s {TEMPLATE_SCENARIO} "
        f"--name <id> --stage1-set {','.join(best['stage1_set'])}"
    )


def main() -> None:
    """Command line entry point: run one search phase (stage1, stage2, probe, combine or chain-all) for a run ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["stage1", "stage2", "probe", "combine", "chain-all"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=4)
    parser.add_argument(
        "--limit", type=int, default=None, help="chain-all only: cap the number of stage-1 chains (smoke test)."
    )
    diesel_group = parser.add_mutually_exclusive_group()
    diesel_group.add_argument(
        "--diesel-opex-in-objective",
        dest="diesel_opex_in_objective",
        action="store_true",
        default=None,
        help="combine only: cost the not-yet-electrified vehicles' diesel opex into npc_discounted_eur "
        "(D10 step 1, VORLAEUFIG without D15). Overrides configs/base.yaml for this run only.",
    )
    diesel_group.add_argument(
        "--no-diesel-opex-in-objective",
        dest="diesel_opex_in_objective",
        action="store_false",
        help="combine only: force the reference behavior (no diesel term), overriding configs/base.yaml.",
    )
    args = parser.parse_args()

    repo_root = Path.cwd()
    paths = SearchPaths(repo_root=repo_root, run_dir=repo_root / "runs" / args.run_id)
    prepare_workspace(paths)

    if args.phase == "stage1":
        phase_stage1(paths, args.workers)
    elif args.phase == "stage2":
        phase_stage2(paths, args.workers)
    elif args.phase == "probe":
        phase_probe(paths, args.workers, args.sample_size)
    elif args.phase == "chain-all":
        phase_chain_all(paths, args.workers, args.limit, args.diesel_opex_in_objective)
    else:
        phase_combine(paths, diesel_opex_in_objective=args.diesel_opex_in_objective)


if __name__ == "__main__":
    main()
