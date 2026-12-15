"""Local search around a selected ADP policy (D162, review M5): CLI and pure building blocks.

    python -m tandem.plan.timing.local_search --policy-run runs/<hybrid run> --workers 4 \
        [--pairs-budget 0] [--seed 0] [--out runs/<name>] [--vm <host>] [--resume] [--dry-run]
    python -m tandem.plan.timing.local_search --policy-run runs/<hybrid run> --errors-only

Why. The hybrid ADP of D97 (b) picks its policy on interpolated depot costs D_k whose stage LPs inherit the
reference chain's capacity (design point 4). At Depot B the grid is not exact. The review asks whether a
neighbouring policy is cheaper in the same exact evaluation that reports the selected policy's cost.

What. A cohort is the set of trucks of one group (D37 class x km band) that the policy switches in one stage.
A single move shifts one cohort, or part of it (--step-sizes, default 1, 2 and 5 trucks plus the whole cohort), by
one stage earlier or later. A partial move takes the oldest trucks of the cohort when it moves earlier and the
youngest when it moves later, so the trucks keep their oldest-first order within the group. A pairwise move applies two
single moves on different cohorts. Every
neighbour is checked against the decision space of the run (space A or B, C3 floor where it binds, the terminal
condition of B) and dropped when it leaves it. All single moves are evaluated, pairwise moves only up to
--pairs-budget, a seeded sample when there are more.

Evaluation. The selected policy and every neighbour go through tandem.plan.timing.stage_eval.run_chain on a
PathFleetState, the exact six-stage chain that gives the reported policy cost (hybrid_run step 5). The selected
policy is evaluated again in this run, so all costs come from one code version. Each chain is cached in its own
folder (chain_summary.json), --resume continues.

Output local_search.json: cost of the selected policy (this run and the one the policy run reported), every
neighbour with its move and cost, the best neighbour and its improvement, the number evaluated, and the
distribution of the interpolation error of the policy run (every off-grid validation point against its exact
LP, interpolation_error_distribution), not only its maximum. --errors-only writes only that distribution from
the policy run's result, no solver, no gate.

Cost convention: cost_eur = -tco_eur (tco_eur is the sum of npv_discounted_tco over the stages, negative).
Solves are for run-orchestrator (project rule 4).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import shlex
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

RESULT_FILE = "local_search.json"


# --- neighbours --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Move:
    """One local search move: trucks of one group shift their switching stage from from_stage to to_stage."""

    group: Tuple[int, int]
    """Key of the group (class, band)."""
    from_stage: int
    to_stage: int
    trucks: Tuple[str, ...]
    partial: bool = False
    """Only part of the cohort moves (len(trucks) trucks), the label then carries the count."""

    def label(self) -> str:
        """Short label of the move, with the truck count for a partial move."""
        part = f"_k{len(self.trucks)}" if self.partial else ""
        return f"g{self.group[0]}_{self.group[1]}_s{self.from_stage}to{self.to_stage}{part}"

    def to_dict(self) -> Dict:
        """Return the move as a JSON-ready mapping."""
        return {
            "group": list(self.group),
            "from_stage": self.from_stage,
            "to_stage": self.to_stage,
            "trucks": list(self.trucks),
        }


def cohorts(groups, stages_of: Mapping[str, int]) -> List[Tuple[Tuple[int, int], int, Tuple[str, ...]]]:
    """(group key, stage, trucks) of every cohort of the policy, in group order, then stage."""
    out = []
    for g in groups.groups:
        by_stage: Dict[int, List[str]] = {}
        for v in g.members:
            if v in stages_of:
                by_stage.setdefault(int(stages_of[v]), []).append(v)
        for s in sorted(by_stage):
            out.append((g.key, s, tuple(by_stage[s])))
    return out


def count_path(groups, stages_of: Mapping[str, int], num_stages: int) -> List[Tuple[int, ...]]:
    """Return, for each stage k, the group counts of the trucks whose stage is at most k."""
    return [groups.counts_for_vehicles([v for v, s in stages_of.items() if s <= k]) for k in range(num_stages)]


def apply_moves(stages_of: Mapping[str, int], moves: Sequence[Move]) -> Dict[str, int]:
    """Return a copy of stages_of with the stage of every moved truck set to its move's to_stage."""
    out = dict(stages_of)
    for m in moves:
        for v in m.trucks:
            out[v] = m.to_stage
    return out


def admissible(space, groups, stages_of: Mapping[str, int]) -> bool:
    """Inside the decision space and oldest first in every group (the DP's own trucks per count)."""
    if any(not 0 <= s < space.num_stages for s in stages_of.values()):
        return False
    path = count_path(groups, stages_of, space.num_stages)
    if not space.contains_path(path):
        return False
    return all(groups.is_oldest_first([v for v, s in stages_of.items() if s <= k]) for k in range(space.num_stages))


DEFAULT_STEP_SIZES = (1, 2, 5)
"""Partial moves of the review's code check (2026-11-18): whole cohorts of up to 31 trucks are too coarse to call the
policy locally optimal, so 1, 2 and 5 trucks of a cohort move as well."""


def single_moves(
    groups, stages_of: Mapping[str, int], num_stages: int, step_sizes: Optional[Sequence[int]] = None
) -> List[Move]:
    """Whole-cohort moves, and with step_sizes also moves of k trucks of a cohort for every k smaller than the
    cohort: the k oldest move earlier, the k youngest later (cohort order is the group's oldest-first order)."""
    sizes = sorted({int(k) for k in (step_sizes or ())})
    if any(k < 1 for k in sizes):
        raise ValueError(f"step sizes must be >= 1, got {sizes}")
    out = []
    for key, s, trucks in cohorts(groups, stages_of):
        for t in (s - 1, s + 1):
            if not 0 <= t < num_stages:
                continue
            for k in sizes:
                if k < len(trucks):
                    part = trucks[:k] if t < s else trucks[-k:]
                    out.append(Move(key, s, t, tuple(part), partial=True))
            out.append(Move(key, s, t, trucks))
    return out


def neighbours(
    space,
    groups,
    stages_of: Mapping[str, int],
    pairs_budget: int,
    seed: int,
    step_sizes: Optional[Sequence[int]] = None,
) -> Tuple[List[Tuple[Tuple[Move, ...], Dict[str, int]]], Dict]:
    """Admissible neighbours of the policy: every single move, then pairwise moves on two different cohorts, all
    of them when there are at most `pairs_budget`, else a seeded sample of that size. Duplicates (two move sets
    that give the same assignment) and the policy itself are dropped. Returns the neighbours and the counts."""
    base = {v: int(s) for v, s in stages_of.items()}
    if not admissible(space, groups, base):
        raise ValueError("the selected policy itself is not in the decision space")
    seen = {tuple(sorted(base.items()))}
    out: List[Tuple[Tuple[Move, ...], Dict[str, int]]] = []
    singles = single_moves(groups, base, space.num_stages, step_sizes)
    n_single = 0
    for m in singles:
        cand = apply_moves(base, [m])
        key = tuple(sorted(cand.items()))
        if key in seen or not admissible(space, groups, cand):
            continue
        seen.add(key)
        out.append(((m,), cand))
        n_single += 1
    pairs = [
        (a, b) for a, b in itertools.combinations(singles, 2) if (a.group, a.from_stage) != (b.group, b.from_stage)
    ]
    valid_pairs = []
    for a, b in pairs:
        cand = apply_moves(base, [a, b])
        key = tuple(sorted(cand.items()))
        if key in seen or not admissible(space, groups, cand):
            continue
        seen.add(key)
        valid_pairs.append(((a, b), cand))
    if pairs_budget < 0:
        raise ValueError("pairs_budget must be >= 0")
    chosen = (
        valid_pairs
        if len(valid_pairs) <= pairs_budget
        else [valid_pairs[i] for i in sorted(random.Random(seed).sample(range(len(valid_pairs)), pairs_budget))]
    )
    out.extend(chosen)
    return out, {
        "single_moves_admissible": n_single,
        "single_moves_total": len(singles),
        "pairwise_admissible": len(valid_pairs),
        "pairwise_selected": len(chosen),
        "pairs_budget": pairs_budget,
        "seed": seed,
        "step_sizes": sorted({int(k) for k in (step_sizes or ())}),
    }


def neighbour_id(moves: Sequence[Move]) -> str:
    """Join the labels of the moves into one neighbour ID."""
    return "__".join(m.label() for m in moves)


def summarize(selected_cost: float, evaluated: Sequence[Mapping]) -> Dict:
    """Best neighbour against the selected policy. Costs in EUR, positive = cost. Neighbours without a cost (a
    chain that did not complete) are counted, never the best."""
    done = [e for e in evaluated if e.get("cost_eur") is not None]
    best = min(done, key=lambda e: (e["cost_eur"], e["id"])) if done else None
    return {
        "selected_cost_eur": selected_cost,
        "evaluated": len(evaluated),
        "completed": len(done),
        "failed": len(evaluated) - len(done),
        "best_neighbour": best["id"] if best else None,
        "best_neighbour_cost_eur": best["cost_eur"] if best else None,
        "best_minus_selected_eur": (best["cost_eur"] - selected_cost) if best else None,
        "best_minus_selected_pct": (
            100.0 * (best["cost_eur"] - selected_cost) / abs(selected_cost) if best and selected_cost else None
        ),
        "selected_is_local_optimum": (best["cost_eur"] >= selected_cost) if best else None,
        "cheaper_neighbours": sum(1 for e in done if e["cost_eur"] < selected_cost),
    }


# --- interpolation error distribution ------------------------------------------------------------


def _stats(values: Sequence[float]) -> Dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    q = np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "p10": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "max": float(a.max()),
    }


def interpolation_error_distribution(result: Mapping) -> Dict:
    """Every off-grid point of a hybrid run (interpolation_error per stage: validation LPs at cell centres, exact
    D_k against the interpolated D_k) pooled, with the distribution of the signed and absolute errors in EUR and
    percent, per stage and over all stages, the points themselves included. The same for the coarse-grid
    errors (coarse_grid_error, per node count). Reads only what the run already wrote, no LP."""

    def pool(per_stage: Mapping) -> Dict:
        rows = []
        for year, block in sorted((per_stage or {}).items(), key=lambda kv: int(kv[0])):
            for r in (block or {}).get("points") or []:
                rows.append({"stage": int(year), **r})
        by_stage = {}
        for y in sorted({r["stage"] for r in rows}):
            sel = [r for r in rows if r["stage"] == y]
            by_stage[str(y)] = {
                "abs_pct": _stats([r["error_pct"] for r in sel]),
                "error_eur": _stats([r["error_eur"] for r in sel]),
            }
        finite = [r for r in rows if math.isfinite(r["error_pct"])]
        return {
            "points": rows,
            "abs_pct": _stats([r["error_pct"] for r in finite]),
            "abs_eur": _stats([abs(r["error_eur"]) for r in rows]),
            "error_eur": _stats([r["error_eur"] for r in rows]),
            "above_a_threshold": sum(1 for r in rows if r.get("verdict") != "below both thresholds"),
            "by_stage": by_stage,
        }

    coarse = {
        str(m): pool(per)
        for m, per in sorted((result.get("coarse_grid_error") or {}).items(), key=lambda kv: int(kv[0]))
    }
    return {
        "run_id": result.get("run_id"),
        "grid_nodes": result.get("grid_nodes"),
        "validation": pool(result.get("interpolation_error") or {}),
        "coarse_grid": coarse,
    }


# --- CLI ------------------------------------------------------------------------------------------


def _eval_chain(job):
    """One exact chain in a worker process. Returns (id, cost_eur or None, tco_vintage_eur, error)."""
    from .stage_eval import run_chain

    nid, configs, scenario, folder, stages_of, space, check_c3, threads = job
    if threads is not None:
        from .stage_eval import THREADS_ENV

        os.environ[THREADS_ENV] = str(threads)
    try:
        rec = run_chain(
            [Path(c) for c in configs],
            Path(scenario),
            Path(folder),
            label=nid,
            electrification_stage=stages_of,
            space=space,
            check_c3_target=check_c3,
        )
    except Exception as exc:  # a failed neighbour is a result, the search goes on
        return nid, None, None, f"{type(exc).__name__}: {exc}"[:500]
    if not rec.get("complete") or rec.get("tco_eur") is None:
        return nid, None, None, rec.get("error") or "chain incomplete"
    vint = rec.get("tco_vintage_eur")
    return nid, -float(rec["tco_eur"]), (-float(vint) if vint is not None else None), None


def load_policy_run(folder: Path) -> Dict:
    """Read the result JSON of a finished hybrid run folder, raise FileNotFoundError if absent."""
    from .provenance import RESULT_FILE as ADP_RESULT

    path = Path(folder) / ADP_RESULT
    if not path.is_file():
        raise FileNotFoundError(f"no {ADP_RESULT} in {folder}, pass the folder of a finished hybrid run")
    return json.loads(path.read_text(encoding="utf-8"))


def errors_out_folder(policy_run: Path, out: Optional[Path]) -> Path:
    """Folder of --errors-only: never the policy run or a folder inside it (the policy runs are cited, review code
    check 2026-11-18). Default runs/<policy run name>_errors next to the repository's runs."""
    from .hybrid_run import REPO

    policy = Path(policy_run).resolve()
    target = (Path(out) if out is not None else REPO / "runs" / f"{policy.name}_errors").resolve()
    if target == policy or policy in target.parents:
        raise ValueError(f"--errors-only must not write into the policy run {policy}, pass another --out")
    return target


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser of the local search."""
    ap = argparse.ArgumentParser(
        prog="python -m tandem.plan.timing.local_search",
        description="Local search around a selected hybrid ADP policy (D162 M5)",
    )
    ap.add_argument("--policy-run", type=Path, required=True, help="folder of the finished hybrid run")
    ap.add_argument("--workers", type=int, default=1, help="chains in parallel")
    ap.add_argument("--threads-per-lp", type=int, default=None)
    ap.add_argument("--pairs-budget", type=int, default=0, help="pairwise moves at most (0 = single moves only)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the pairwise sample")
    ap.add_argument(
        "--step-sizes",
        default=",".join(str(k) for k in DEFAULT_STEP_SIZES),
        help="trucks per partial move, comma separated, besides whole cohorts ('' = whole cohorts only)",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scenario", type=Path, default=None, help="scenario template, default the policy run's")
    ap.add_argument("--vm", default="(local)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-untagged", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list the neighbours, no solver")
    ap.add_argument(
        "--errors-only",
        action="store_true",
        help="write the interpolation error distribution of the policy run, no solver, no gate",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry point: run the local search around a hybrid policy run and return the exit code.

    With --errors-only, write the interpolation error distribution of the policy run and stop.
    """
    args = build_parser().parse_args(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)
    policy = load_policy_run(args.policy_run)
    errors = interpolation_error_distribution(policy)
    if args.errors_only:
        out = errors_out_folder(args.policy_run, args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "interpolation_error_distribution.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
        print(json.dumps({"validation": {k: errors["validation"][k] for k in ("abs_pct", "abs_eur")}}, indent=2))
        return 0

    from . import provenance as pv
    from .hybrid_run import REPO, band_rule, build_model
    from .run import threads_per_lp, run_variant_module
    from .stage_eval import RevoletionStageSolver, trucks_from_optimizer, unlink_timeseries

    hybrid = policy["hybrid"]
    if hybrid["resolution"] != "stage":
        raise ValueError(
            "local search moves cohorts by whole stages, it needs a policy run on the stage grid "
            f"(resolution 'stage'), got {hybrid['resolution']!r}"
        )
    configs = [REPO / c for c in policy["configs"]]
    scenario = (args.scenario or Path(policy["scenario"])).resolve()
    if not scenario.is_file():
        print(f"scenario template not found: {scenario} (data/ is not in git, pass --scenario)")
        return 2
    space_label = policy["space"]
    c3_in_b = bool(policy.get("c3_floor_in_b") or False)
    years = [int(y) for y in policy["years"]]
    name = f"{policy['run_name']}_local_search"
    out = (args.out if args.out is not None else REPO / "runs" / name).resolve()

    prov = run_id = None
    if not args.dry_run:
        prov = pv.gate(REPO, allow_untagged=args.allow_untagged)
        run_id = pv.check_out_folder(out, args.resume, prov) or pv.build_timing_run_id(name, prov)
    out.mkdir(parents=True, exist_ok=True)
    threads = threads_per_lp(args.workers, args.threads_per_lp)
    solver = RevoletionStageSolver(configs, scenario, out / "work", link_inputs=not args.dry_run)
    config = solver.config
    trucks = trucks_from_optimizer(solver.base)
    _, groups, space, _, _, _ = build_model(
        trucks,
        band_rule(policy["bands"]),
        policy["settings"],
        hybrid,
        years,
        int(config.stage_duration_years),
        float(config.fleet_replacement.icet_max_age_years),
        space_label,
        c3_in_b,
        float(config.wacc),
    )
    stages_of = {v: years.index(int(y)) for v, y in policy["policy_stage_by_truck"].items()}
    step_sizes = [int(k) for k in str(args.step_sizes).split(",") if k.strip()]
    cands, counts = neighbours(space, groups, stages_of, args.pairs_budget, args.seed, step_sizes)
    head = {
        "run_id": run_id,
        "run_name": name,
        "policy_run": str(args.policy_run),
        "policy_run_id": policy.get("run_id"),
        "depot": policy["depot"],
        "space": space_label,
        "c3_floor_in_b": c3_in_b,
        "bands": policy["bands"],
        "years": years,
        "hybrid": hybrid,
        "configs": policy["configs"],
        "scenario": str(scenario),
        "workers": args.workers,
        "threads_per_lp": threads,
        "neighbour_counts": counts,
        "code_version": prov.git_sha if prov else None,
        "model_version": prov.model_version if prov else None,
        "chains_to_evaluate": 1 + len(cands),
    }
    (out / "plan.json").write_text(
        json.dumps(
            {**head, "neighbours": [{"id": neighbour_id(m), "moves": [x.to_dict() for x in m]} for m, _ in cands]},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(head, indent=2, default=str))
    if args.dry_run:
        return 0

    rv = run_variant_module()
    command = "python -m tandem.plan.timing.local_search " + " ".join(shlex.quote(a) for a in argv_list)
    manifest = pv.TimingManifest(out, REPO, run_id, prov, name, configs, scenario, command, head)
    manifest.write(pv.STATUS_RUNNING)
    pv.write_run_md(out, run_id, prov, "running", args.vm, head, configs, scenario, REPO, rv, command)
    started = time.time()
    check_c3 = space_label == "A" or c3_in_b
    jobs = [
        (
            "selected",
            [str(c) for c in configs],
            str(scenario),
            str(out / "chains" / "selected"),
            stages_of,
            space_label,
            check_c3,
            threads,
        )
    ]
    jobs += [
        (
            neighbour_id(m),
            [str(c) for c in configs],
            str(scenario),
            str(out / "chains" / neighbour_id(m)),
            cand,
            space_label,
            check_c3,
            threads,
        )
        for m, cand in cands
    ]
    try:
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_eval_chain, jobs))
        else:
            rows = [_eval_chain(j) for j in jobs]
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"[:500]
        manifest.write(pv.STATUS_FAILED, reason)
        pv.write_run_md(out, run_id, prov, f"FAILED ({reason})", args.vm, head, configs, scenario, REPO, rv, command)
        raise
    finally:
        unlink_timeseries(out / "work")
    sel = rows[0]
    moves_of = {neighbour_id(m): m for m, _ in cands}
    evaluated = [
        {
            "id": nid,
            "moves": [x.to_dict() for x in moves_of[nid]],
            "cost_eur": cost,
            "cost_vintage_eur": vint,
            "error": err,
        }
        for nid, cost, vint, err in rows[1:]
    ]
    reported = policy.get("policy_chain", {}).get("tco_eur")
    result = dict(head)
    result.update(
        {
            "selected": {
                "cost_eur": sel[1],
                "cost_vintage_eur": sel[2],
                "error": sel[3],
                "reported_cost_eur": -float(reported) if reported is not None else None,
                "policy_stage_by_truck": policy["policy_stage_by_truck"],
            },
            "policy_chain": {
                "complete": sel[1] is not None,
                "tco_eur": -sel[1] if sel[1] is not None else None,
                "tco_vintage_eur": -sel[2] if sel[2] is not None else None,
            },
            "summary": summarize(sel[1], evaluated) if sel[1] is not None else None,
            "neighbours": evaluated,
            "interpolation_error_distribution": errors,
            "wall_hours": (time.time() - started) / 3600.0,
        }
    )
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    ok = sel[1] is not None
    reason = None if ok else f"selected policy chain failed: {sel[3]}"
    manifest.write(pv.STATUS_DONE if ok else pv.STATUS_FAILED, reason, result)
    pv.write_run_md(
        out,
        run_id,
        prov,
        "done" if ok else f"FAILED ({reason})",
        args.vm,
        head,
        configs,
        scenario,
        REPO,
        rv,
        command,
        result,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
