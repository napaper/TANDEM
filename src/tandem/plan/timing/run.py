"""Exact timing DP for one depot (D66, D85, D87): CLI.

    python -m tandem.plan.timing.run --depot depot_a --space A --bands quantile2 --workers 4 \
        [--out runs/<name>] [--vm <host>] [--resume] [--dry-run]

Steps of a full run, each cached in the run folder so an interrupted run resumes (--resume):

0. Start gate (D52, as scripts/run_variant.py): a clean tree with a model version, on the VM the
   .git_commit and .model_version stamps of `make sync-up`. Refused before any folder is written,
   unless --allow-untagged (local tests only). Run ID '<date>_<depot>_adp_<space>[_c3]_<bands>_<version>'
   (timing.provenance). manifest.yaml (status running) and RUN.md are written at the start and
   completed or marked failed at the end, whatever happens in between (project rule 1).
1. Base optimizer on the depot's base chain (scripts/run_variant.py BASE_RUN), trucks, groups (D87 (1)
   bands, (2) tie-break) and space A or B (D87 (3)).
2. Reference chain: the production six-stage chain in the same code version. Its stage outputs are
   the fixed inheritance of the per-state evaluation (D87 (6) a), its TCO the sequential yardstick.
3. Stage cost of every admissible state, -npv_discounted_tco (D57, D87 (5) a), in parallel.
4. Backward DP, exact for these stage costs, end condition of the space in 2050.
5. Exact recomputation of the optimal path through the normal chain on a PathFleetState (D87 (6)),
   TCO and TCO with vintage (D76, D87 (5) a) from the regular code. Its stage results are the kpis
   of the manifest.
6. Markov check of D87 (6) on a seeded sample. Sample sizes and seed from configs/checks/timing_dp.yaml,
   overridable per run (--markov-extra-states, --markov-max-predecessors, --markov-seed), pending
   decision D90.

The depot's timeseries/ is linked into the run folder, never copied. With --workers > 1 every stage LP
gets total cores / workers solver threads (--threads-per-lp to set it, the core count from TANDEM_CORES
if set, else the CPUs this process may use), passed to REVOL-E-TION as REVOLETION_SOLVER_THREADS.

--dry-run does step 1 only (no solver, no gate, no manifest): groups, states per stage and the LP
count of every step. Needs the depot data under data/ (not in git), pass --scenario when the tree has
none. Solves are for run-orchestrator, project rule 4 and D85 apply.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import yaml

REPO = Path(__file__).resolve().parents[4]
SETTINGS_FILE = REPO / "configs" / "checks" / "timing_dp.yaml"
SETTINGS_BLOCK = "timing_dp"
SETTINGS_KEYS = (
    "tie_break",
    "c3_floor_in_b",
    "markov_threshold_pct",
    "markov_threshold_eur",
    "markov_extra_states_per_stage",
    "markov_max_predecessors",
    "seed",
)
CORES_ENV = "TANDEM_CORES"
"""Core count of the machine for the default thread bound, e.g. set by run-orchestrator on the VM.
Without it the CPUs this process may use (os.sched_getaffinity, else os.cpu_count)."""


def load_settings(path: Path = SETTINGS_FILE) -> Dict:
    """Read the timing DP settings block from the YAML file and return it as a dict.

    Every key of SETTINGS_KEYS is required. A missing block, a missing key or an unknown key raises ValueError.
    """
    block = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get(SETTINGS_BLOCK)
    if not block:
        raise ValueError(f"no '{SETTINGS_BLOCK}' block in {path}")
    missing = [k for k in SETTINGS_KEYS if k not in block]
    unknown = sorted(set(block) - set(SETTINGS_KEYS))
    if missing or unknown:
        raise ValueError(f"{SETTINGS_BLOCK}: missing keys {missing}, unknown keys {unknown}")
    return dict(block)


def markov_settings(
    settings: Mapping, extra: Optional[int] = None, max_predecessors: Optional[int] = None, seed: Optional[int] = None
) -> Dict:
    """The Markov sample of one run (pending decision D90): CLI values where given, else the config.
    max_predecessors 0 means no cap."""
    out = {
        "extra_states_per_stage": int(settings["markov_extra_states_per_stage"] if extra is None else extra),
        "max_predecessors": settings["markov_max_predecessors"] if max_predecessors is None else max_predecessors,
        "seed": int(settings["seed"] if seed is None else seed),
        "threshold_pct": float(settings["markov_threshold_pct"]),
        "threshold_eur": float(settings["markov_threshold_eur"]),
    }
    if out["max_predecessors"] is not None:
        if int(out["max_predecessors"]) < 0:
            raise ValueError(f"Markov max_predecessors must be >= 0 (0 = no cap), got {out['max_predecessors']}")
        out["max_predecessors"] = int(out["max_predecessors"]) or None
    if out["extra_states_per_stage"] < 0:
        raise ValueError(f"Markov extra_states_per_stage must be >= 0, got {out['extra_states_per_stage']}")
    return out


def available_cores(environ: Optional[Mapping[str, str]] = None) -> int:
    """Return the core count for the default thread bound.

    Takes TANDEM_CORES if set (a whole number >= 1, else ValueError), otherwise the CPUs this process may use.
    """
    environ = os.environ if environ is None else environ
    raw = str(environ.get(CORES_ENV, "")).strip()
    if raw:
        if not raw.isdigit() or int(raw) < 1:
            raise ValueError(f"{CORES_ENV} must be a whole number >= 1, got {raw!r}")
        return int(raw)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def threads_per_lp(
    workers: int, explicit: Optional[int] = None, environ: Optional[Mapping[str, str]] = None
) -> Optional[int]:
    """Solver threads per stage LP. An explicit value always wins. With one worker None (the solver's
    default, as in production). With several: total cores // workers, at least 1."""
    if explicit is not None:
        if explicit < 1:
            raise ValueError("--threads-per-lp must be >= 1")
        return int(explicit)
    if workers <= 1:
        return None
    return max(1, available_cores(environ) // workers)


def band_rule(label: str):
    """'single', 'per_truck' or 'quantile<k>' (D87 (1))."""
    from .groups import BandRule

    if label == "single":
        return BandRule.single()
    if label == "per_truck":
        return BandRule.per_truck()
    if label.startswith("quantile") and label[len("quantile") :].isdigit():
        return BandRule.quantile(int(label[len("quantile") :]))
    raise ValueError(f"bands must be single, per_truck or quantile<k>, got {label!r}")


def run_variant_module():
    """Load scripts/run_variant.py as a module and return it."""
    spec = importlib.util.spec_from_file_location("run_variant_timing", REPO / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def depot_chain(depot: str):
    """(config paths, scenario path, base variant) of the depot's base run, from scripts/run_variant.py,
    the one place the variants are defined."""
    mod = run_variant_module()
    # BASE_RUN names the German base runs (D69 a, tests pin it). The ADP also runs Depot C on its base chain
    # (since v4.8), which needs the HGV levy in the closed form (VehicleCostParams.levy_*).
    bases = {**mod.BASE_RUN, "uk_depot_c": "uk_depot_c_base"}
    if depot not in bases:
        raise ValueError(f"unknown depot {depot!r}, known: {sorted(bases)}")
    variant = mod.VARIANTS[bases[depot]]
    return ([REPO / c for c in variant["configs"]], REPO / variant.get("scenario", mod.SCENARIO), bases[depot])


def lp_plan(space, markov_extra: int, markov_max_pred: Optional[int], num_stages: int) -> Dict:
    """LP count of every step, the upper bound for the Markov check (sample of the policy state plus
    the extra states, each with at most markov_max_pred predecessors)."""
    states = [space.count_states(t) for t in range(num_stages)]
    markov = 0
    for t in range(1, num_stages):
        n_states = min(states[t], 1 + markov_extra)
        markov += n_states * (min(states[t - 1], markov_max_pred) if markov_max_pred else states[t - 1])
    return {
        "states_per_stage": states,
        "lp_states": sum(states),
        "lp_reference_chain": num_stages,
        "lp_recomputation": num_stages,
        "lp_markov_upper_bound": markov,
        "lp_total_upper_bound": sum(states) + 2 * num_stages + markov,
    }


def project_wall_time(
    states_per_stage: Sequence[int], seconds_per_stage: Sequence[float], workers: int, contention: float = 1.0
) -> Dict:
    """Serial solver time of the per-state LPs and a naive wall time with `workers` parallel solves,
    each slowed by `contention`. Only the state LPs, the chains add 2 x their own time."""
    serial = sum(n * s for n, s in zip(states_per_stage, seconds_per_stage))
    return {
        "serial_hours": serial / 3600.0,
        "wall_hours": serial * contention / max(1, workers) / 3600.0,
        "workers": workers,
        "contention": contention,
    }


def _groups_report(groups) -> List[Dict]:
    return [
        {
            "key": list(g.key),
            "size": g.size,
            "members": list(g.members),
            "km_range": list(g.km_range),
            "due_stages": list(g.due_stages),
        }
        for g in groups.groups
    ]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the timing DP command line."""
    ap = argparse.ArgumentParser(
        prog="python -m tandem.plan.timing.run", description="Exact timing DP (D66, D85, D87) for one depot"
    )
    ap.add_argument("--depot", required=True)
    ap.add_argument("--space", required=True, choices=["A", "B"])
    ap.add_argument("--bands", required=True, help="single, per_truck or quantile<k> (D87 (1))")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="run folder, default runs/<run name>")
    ap.add_argument(
        "--scenario", type=Path, default=None, help="scenario template, default the base run's under data/ of this tree"
    )
    ap.add_argument("--settings", type=Path, default=SETTINGS_FILE)
    ap.add_argument("--c3-floor-in-b", action="store_true", help="variant D87 (3) b")
    ap.add_argument("--no-markov", action="store_true", help="skip the Markov check")
    ap.add_argument(
        "--markov-extra-states",
        type=int,
        default=None,
        help="states per stage besides the policy state (default from the settings, D90 pending)",
    )
    ap.add_argument(
        "--markov-max-predecessors",
        type=int,
        default=None,
        help="cap of predecessors per checked state, 0 = none (default from the settings, D90 pending)",
    )
    ap.add_argument("--markov-seed", type=int, default=None, help="seed of the sample (default from the settings)")
    ap.add_argument(
        "--threads-per-lp",
        type=int,
        default=None,
        help=f"solver threads per LP, default with --workers > 1: cores // workers "
        f"(cores from {CORES_ENV} or the CPUs of this process)",
    )
    ap.add_argument("--vm", default="(local)", help="host name for RUN.md")
    ap.add_argument("--resume", action="store_true", help="continue a started, not finished run in --out")
    ap.add_argument(
        "--allow-untagged",
        action="store_true",
        help="local tests only: start without a clean, tagged commit, the run ID ends in "
        "_untagged_<sha7> and the manifest fails the schema on purpose (D52)",
    )
    ap.add_argument("--dry-run", action="store_true", help="count states and LPs only, no solver, no gate")
    ap.add_argument(
        "--lp-seconds", default=None, help="dry run: seconds per stage LP, comma separated per stage, for a projection"
    )
    ap.add_argument(
        "--contention",
        type=float,
        default=1.0,
        help="dry run: slow-down per LP with --workers parallel solves, for the projection",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry of the timing DP: plan the run, then solve, record and report it.

    Writes plan.json, manifest.yaml and RUN.md into the run folder. With --dry-run only the plan is written.
    Returns 0 on success, 1 if a chain is incomplete and 2 if the scenario template is missing.
    """
    args = build_parser().parse_args(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)

    from . import provenance as pv
    from .groups import build_groups
    from .space import build_space

    settings = load_settings(args.settings)
    c3_in_b = bool(settings["c3_floor_in_b"]) or args.c3_floor_in_b
    markov = markov_settings(settings, args.markov_extra_states, args.markov_max_predecessors, args.markov_seed)
    threads = threads_per_lp(args.workers, args.threads_per_lp)
    configs, scenario, base_variant = depot_chain(args.depot)
    scenario = args.scenario.resolve() if args.scenario else scenario
    name = pv.run_name(args.depot, args.space, args.bands, c3_in_b)
    out = (args.out if args.out is not None else REPO / "runs" / name).resolve()
    if not scenario.is_file():
        print(f"scenario template not found: {scenario} (data/ is not in git, pass --scenario)")
        return 2

    # 0. start gate, before any folder is written (D52)
    prov = run_id = None
    if not args.dry_run:
        prov = pv.gate(REPO, allow_untagged=args.allow_untagged)
        run_id = pv.check_out_folder(out, args.resume, prov) or pv.build_timing_run_id(name, prov)
    out.mkdir(parents=True, exist_ok=True)
    command = "python -m tandem.plan.timing.run " + " ".join(shlex.quote(a) for a in argv_list)

    from .stage_eval import RevoletionStageSolver, THREADS_ENV, trucks_from_optimizer, unlink_timeseries

    if threads is not None:
        os.environ[THREADS_ENV] = str(threads)  # inherited by every REVOL-E-TION subprocess
    solver = RevoletionStageSolver(configs, scenario, out / "work", link_inputs=not args.dry_run)
    config = solver.config
    years = list(config.stages)
    trucks = trucks_from_optimizer(solver.base)
    groups = build_groups(trucks, band_rule(args.bands), tie_break=settings["tie_break"])
    space = build_space(groups, len(years), args.space, c3_floor_in_b=c3_in_b)
    plan = lp_plan(space, markov["extra_states_per_stage"], markov["max_predecessors"], len(years))
    head = {
        "run_id": run_id,
        "run_name": name,
        "depot": args.depot,
        "base_variant": base_variant,
        "space": args.space,
        "bands": args.bands,
        "c3_floor_in_b": c3_in_b if args.space == "B" else None,
        "tie_break": settings["tie_break"],
        "workers": args.workers,
        "threads_per_lp": threads,
        "markov": None if args.no_markov else markov,
        "years": years,
        "configs": [str(c.relative_to(REPO)) for c in configs],
        "scenario": str(scenario),
        "code_version": prov.git_sha if prov else None,
        "model_version": prov.model_version if prov else None,
        "settings": settings,
        "groups": _groups_report(groups),
        "out_of_scope": list(groups.out_of_scope),
        "plan": plan,
    }
    if args.lp_seconds:
        secs = [float(x) for x in args.lp_seconds.split(",")]
        if len(secs) != len(years):
            raise ValueError(f"--lp-seconds needs {len(years)} values")
        head["projection"] = project_wall_time(plan["states_per_stage"], secs, args.workers, args.contention)
    (out / "plan.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: head[k] for k in ("run_id", "depot", "space", "bands", "c3_floor_in_b", "threads_per_lp", "plan")},
            indent=2,
        )
    )
    if "projection" in head:
        print(json.dumps(head["projection"], indent=2))
    if args.dry_run:
        return 0

    rv = run_variant_module()
    manifest = pv.TimingManifest(out, REPO, run_id, prov, name, configs, scenario, command, head)
    manifest.write(pv.STATUS_RUNNING)
    pv.write_run_md(out, run_id, prov, "running", args.vm, head, configs, scenario, REPO, rv, command)
    result = None
    try:
        result = _solve(args, out, solver, config, years, groups, space, configs, scenario, c3_in_b, markov, head, prov)
    except BaseException as exc:  # recorded in manifest and RUN.md, then re-raised
        reason = f"{type(exc).__name__}: {exc}"[:500]
        manifest.write(pv.STATUS_FAILED, reason)
        pv.write_run_md(out, run_id, prov, f"FAILED ({reason})", args.vm, head, configs, scenario, REPO, rv, command)
        raise
    finally:
        unlink_timeseries(out / "work")
    ok = bool(result.get("policy_chain", {}).get("complete") and result.get("reference_chain", {}).get("complete"))
    status = pv.STATUS_DONE if ok else pv.STATUS_FAILED
    reason = None if ok else "reference or policy chain incomplete"
    manifest.write(status, reason, result)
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
    print(f"[{run_id}] {'done' if ok else 'FAILED'}")
    return 0 if ok else 1


def _solve(args, out, solver, config, years, groups, space, configs, scenario, c3_in_b, markov, head, prov):
    from .dp import backward_dp, evaluate_states, markov_check, markov_sample, recompute_path
    from .groups import vehicle_number
    from .provenance import RESULT_FILE
    from .stage_eval import CachedStageEvaluator, chain_digest, group_batch_evaluator, run_chain

    started = time.time()
    chain = chain_digest(configs, scenario, prov.git_sha)
    evaluator = CachedStageEvaluator(solver, out / "lp_cache", chain=chain, config=config, workers=args.workers)

    # 2. reference chain, fixed inheritance (D87 (6) a)
    ref = run_chain(configs, scenario, out / "reference_chain", label="reference")
    if not ref["complete"]:
        return {"reference_chain": {"complete": False, "error": ref.get("error")}, "policy_chain": {}}
    inheritance = [None] + [s["outputs"] for s in ref["stages"][:-1]]

    # 3. and 4. per-state costs, backward DP
    batch = group_batch_evaluator(groups, years, evaluator, progress=True)
    costs, outputs = evaluate_states(space, batch, inheritance)
    dp = backward_dp(space, costs)
    stages_of = {v: s for v, s in groups.electrification_stages(dp.path).items() if s is not None}

    # consistency: a reference state the per-state evaluation also solved must give the reference
    # chain's own stage cost (same scenario, same inheritance)
    consistency = []
    for s in ref["stages"]:
        bet = [v for v in s["bet_ids"] if v not in groups.out_of_scope]
        n = groups.counts_for_vehicles(bet)
        if groups.is_oldest_first(bet) and space.is_state(s["stage_index"], n):
            c = costs[s["stage_index"]][n]
            consistency.append(
                {
                    "year": s["year"],
                    "state": list(n),
                    "reference_cost_eur": s["cost_eur"],
                    "state_cost_eur": c,
                    "difference_eur": c - s["cost_eur"],
                }
            )
        else:
            consistency.append({"year": s["year"], "state": list(n), "comparable": False})

    # 5. exact recomputation through the regular chain
    summary: Dict = {}

    def chain_costs(path):
        rec = run_chain(
            configs,
            scenario,
            out / "policy_chain",
            label="policy",
            electrification_stage=stages_of,
            space=args.space,
            check_c3_target=(args.space == "A" or c3_in_b),
        )
        summary.update(rec)
        return [s["cost_eur"] if s["cost_eur"] is not None else math.inf for s in rec["stages"]] + [math.inf] * (
            len(years) - len(rec["stages"])
        )

    recomputed = recompute_path(dp, chain_costs)

    # 6. Markov check (D87 (6), sample pending D90)
    markov_report = None
    if not args.no_markov:
        sample = markov_sample(space, dp.path, markov["extra_states_per_stage"], markov["seed"])
        markov_report = markov_check(
            space,
            costs,
            outputs,
            sample,
            batch,
            threshold_eur=markov["threshold_eur"],
            threshold_pct=markov["threshold_pct"],
            max_predecessors=markov["max_predecessors"],
            seed=markov["seed"],
            policy=dp.path,
        )

    result = dict(head)
    result.update(
        {
            "dp": dp.to_dict(),
            "policy_by_truck": {
                v: years[s] for v, s in sorted(stages_of.items(), key=lambda kv: (kv[1], vehicle_number(kv[0])))
            },
            "policy_bet_by_stage": {
                str(y): sorted(groups.vehicles_for_counts(n), key=vehicle_number) for y, n in zip(years, dp.path)
            },
            "recomputation": recomputed,
            "policy_chain": {k: summary.get(k) for k in ("complete", "tco_eur", "tco_vintage_eur", "error")},
            "reference_chain": {k: ref[k] for k in ("complete", "tco_eur", "tco_vintage_eur")},
            "reference_bet_by_stage": {str(s["year"]): s["bet_ids"] for s in ref["stages"]},
            "reference_consistency": consistency,
            "policy_minus_reference_tco_eur": (summary["tco_eur"] - ref["tco_eur"])
            if summary.get("tco_eur") is not None
            else None,
            "markov_check": markov_report,
            "wall_hours": (time.time() - started) / 3600.0,
        }
    )
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(
        f"DP value {dp.value:,.0f} EUR, recomputed {recomputed['recomputed_value']:,.0f} EUR, "
        f"reference TCO {ref['tco_eur']:,.0f} EUR, policy TCO {summary.get('tco_eur')}"
    )
    return result


if __name__ == "__main__":
    sys.exit(main())
