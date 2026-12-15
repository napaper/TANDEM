"""
Check M2 of the internal project notes (D8, D8-R2, D55): the production vehicle order against
the cheapest stage-1 vehicle set the rules allow, on a run variant's own config chain.

What is compared. Since D16 and D37 every in-scope truck that is still on ICET in stage 2 is
two stages old and is replaced by a BET (fleet_state.FleetState.advance_stage), so the only
vehicle choice of a run is which trucks fill the C3 target of stage 1 (D8-R2, addendum
2026-09-10). This module evaluates that choice. That holds for fleet_replacement.start_age
'zero' (all runs up to v2.1). With 'distribution' (D25, D44 B6, D80 a) the younger trucks
age out only in stage 3, and a stage-1 set with more old trucks than the production set can
leave a free choice in stage 2. The check still covers stage 1 only. Every candidate set of stage 1 goes through
exactly the production path of SequentialStageOptimizer: the stage scenario from
ScenarioBuilder, REVOL-E-TION as a subprocess, ResultsParser, and the diesel and ICET terms of
_diesel_opex_for_stage (D41 b, D54, with toll on also D25). The cost of a set is -npv_discounted_tco (D57), so the
production set's figure equals stage 1 of the base run. Unlike coupled_search (D8, Depot A,
180-day template, two reduced stages) nothing here is depot-specific: depot, template and
stack come from the variant.

The space. With the D37 class rule (fleet_replacement.electrification_scope 'public') class 1
fills first: if the target fits into class 1 the space is every k-subset of the class-1 trucks,
otherwise all of class 1 is fixed and the rest is chosen from class 2.
`respect_class_order: false` opens the whole scope instead, which measures what the class rule
itself costs.

Two modes, chosen by the size of the space against `max_enumerated_sets`:
- 'enumeration': every set is solved, rank and gap are exact for stage 1 (Depot A).
- 'sampled': the space is far too large (Depot B, 13 of 27 class-1 trucks, about 2e7 sets).
  Solved are the production set, the c2_margin set, `sample_size` seeded random sets and the
  optimum of a linear surrogate fitted on all of them (cost = a + sum of one coefficient per
  truck, D8 measured R^2 0.996 for exactly this form). Reported are the rank among the solved
  sets, the gap to the cheapest solved set, which is a LOWER bound of the true gap, and the
  surrogate's own fit (R^2, leave-one-out error). That bounds the claim, it does not prove it.
  With `local_search` (D65 d, 2026-10-20) the full one-swap neighbourhood of the production
  set is solved as well: every set that swaps exactly one chosen truck of the production set
  against one pool truck outside it (Depot B 13 x 14 = 182 sets). The binding verdict of the
  sampled case is D65: no swap may improve the production set by gap_threshold_eur or more,
  nor by gap_threshold_pct or more of its own cost. The D64 bound stays as information.

Stage linking. A stage-1 set also hands its installed capacity to stage 2. With `full_chains`
the full six-stage run is repeated for the production set and for the cheapest other solved
set, which measures how much of the stage-1 gap survives over the horizon (D8 measured
0.02 percent for the hand-forward effect).

Settings come from the config block `vehicle_order_check` (configs/checks/
vehicle_order_check.yaml), never from this module. The block is ignored by
MultiStageConfig.

Run as (scripts/run_variant.py does this for the check_ variants):
    python -m tandem.plan.order_check -c <chain...> -s <template> --output runs/<variant> \
        --run-id <id> [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .fleet_state import BET, FleetState

CHECK_BLOCK = "vehicle_order_check"
SUMMARY_FILE = "order_check_summary.json"


def _num(vid: str) -> int:
    try:
        return int(vid[len("bev") :])
    except ValueError:
        return 10**9


def _sorted_ids(ids) -> List[str]:
    return sorted(ids, key=lambda v: (_num(v), v))


def set_key(ids) -> str:
    """Order-independent, filesystem-safe name of a vehicle set (as coupled_search._set_key)."""
    return "-".join(_sorted_ids(ids))


# --- settings ----------------------------------------------------------------------------------


@dataclass
class CheckSettings:
    """The `vehicle_order_check` block. Every key is required, nothing is defaulted here."""

    respect_class_order: bool
    max_enumerated_sets: int
    sample_size: int
    seed: int
    workers: int
    full_chains: bool
    gap_threshold_pct: float
    gap_threshold_eur: float
    local_search: bool

    @classmethod
    def from_chain(cls, config_paths: Sequence[Path]) -> "CheckSettings":
        """Merge the YAML config chain (last file wins) and read the ``vehicle_order_check`` block.

        Raises ValueError if the block is absent, a key is missing or an unknown key is present.
        """
        from .config_loader import deep_merge

        merged: Dict = {}
        for p in config_paths:
            merged = deep_merge(merged, yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {})
        block = merged.get(CHECK_BLOCK)
        if not block:
            raise ValueError(
                f"no '{CHECK_BLOCK}' block in the config chain, append configs/checks/vehicle_order_check.yaml"
            )
        missing = [f for f in cls.__dataclass_fields__ if f not in block]
        if missing:
            raise ValueError(f"{CHECK_BLOCK}: missing keys {missing}")
        unknown = set(block) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{CHECK_BLOCK}: unknown keys {sorted(unknown)}")
        return cls(**{k: block[k] for k in cls.__dataclass_fields__})


# --- the space ---------------------------------------------------------------------------------


@dataclass
class CandidateSpace:
    """Stage-1 sets the rules allow: `fixed` plus any `k` trucks of `pool`."""

    fixed: List[str]
    pool: List[str]
    k: int

    @property
    def size(self) -> int:
        """Number of candidate sets, the binomial coefficient of the pool size over k."""
        return math.comb(len(self.pool), self.k)

    def contains(self, ids: Sequence[str]) -> bool:
        """True if ``ids`` holds all fixed trucks plus exactly k further trucks, all from the pool."""
        s = set(ids)
        return set(self.fixed) <= s and len(s - set(self.fixed)) == self.k and (s - set(self.fixed)) <= set(self.pool)

    def make(self, chosen: Sequence[str]) -> List[str]:
        """Return the candidate set made of the fixed trucks plus ``chosen``, sorted by truck ID."""
        return _sorted_ids(list(self.fixed) + list(chosen))

    def enumerate(self) -> List[List[str]]:
        """Return every candidate set of the space."""
        return [self.make(c) for c in combinations(self.pool, self.k)]

    def sample(self, n: int, seed: int, exclude: Sequence[Sequence[str]] = ()) -> List[List[str]]:
        """`n` distinct random sets, none of them in `exclude`, reproducible for a seed."""
        taken = {set_key(s) for s in exclude}
        available = self.size - len([s for s in exclude if self.contains(s)])
        n = min(n, available)
        rng = random.Random(seed)
        out: List[List[str]] = []
        while len(out) < n:
            s = self.make(rng.sample(self.pool, self.k))
            key = set_key(s)
            if key not in taken:
                taken.add(key)
                out.append(s)
        return out


def _forced_this_stage(state: FleetState, stage_index: int) -> List[str]:
    """In-scope ICET trucks that age out at advance_stage(stage_index), by the rule of
    advance_stage itself (FleetState.icet_ages_out, D80 a)."""
    return [
        vid
        for vid, st in state.states.items()
        if st.powertrain != BET and state.icet_ages_out(vid, stage_index) and state.in_scope(vid)
    ]


def candidate_space(state: FleetState, stage_index: int, target: int, respect_class_order: bool) -> CandidateSpace:
    """The stage-1 sets the production rules could pick for `target` BET. Only stage 1 is
    supported: from stage 2 on the age replacement leaves no choice (module docstring)."""
    if stage_index != 0 or state.history:
        raise ValueError("the order check covers stage 1 of a fresh fleet state only")
    forced = _forced_this_stage(state, stage_index)
    need = max(0, target - len(forced))
    eligible = [vid for vid in state._priority_order if vid not in forced]
    if respect_class_order and state.scope == "public":
        c1 = [v for v in eligible if state.scores[v].electrification_class == 1]
        c2 = [v for v in eligible if state.scores[v].electrification_class == 2]
        if need <= len(c1):
            return CandidateSpace(fixed=_sorted_ids(forced), pool=_sorted_ids(c1), k=need)
        return CandidateSpace(fixed=_sorted_ids(forced + c1), pool=_sorted_ids(c2), k=need - len(c1))
    return CandidateSpace(fixed=_sorted_ids(forced), pool=_sorted_ids(eligible), k=need)


def one_swap_neighbourhood(space: CandidateSpace, production: Sequence[str]) -> List[Dict]:
    """D65 (d): every set that swaps exactly one chosen truck of `production` (a truck of the
    pool part, the fixed trucks never move) against one pool truck outside `production`. Each
    entry is {'set', 'out', 'in'}. k * (len(pool) - k) distinct sets, all in `space`, the
    production set itself is not among them."""
    if not space.contains(production):
        raise ValueError(f"the production set {list(production)} is not in the candidate space")
    chosen = set(production) - set(space.fixed)
    outside = [v for v in space.pool if v not in chosen]
    out: List[Dict] = []
    for v_out in _sorted_ids(chosen):
        rest = chosen - {v_out}
        for v_in in _sorted_ids(outside):
            out.append({"set": space.make(list(rest) + [v_in]), "out": v_out, "in": v_in})
    return out


def production_set(state: FleetState, stage_index: int, target: int) -> List[str]:
    """What the configured rule electrifies in stage 1 (on a copy, the state is untouched)."""
    trial = copy.deepcopy(state)
    trial.advance_stage(stage_index, target)
    return trial.electrified_vehicle_ids(stage_index)


# --- evaluation of the solved sets -------------------------------------------------------------


def rank_and_gap(costs: Dict[str, float], key: str) -> Tuple[int, float, float]:
    """Rank of `key` (1 = cheapest, ties share the rank), gap to the cheapest in EUR and in
    percent of the candidate's own cost (the D8 convention, decision D8)."""
    best = min(costs.values())
    own = costs[key]
    rank = 1 + sum(1 for c in costs.values() if c < own)
    gap = own - best
    return rank, gap, (100.0 * gap / own if own else 0.0)


def d8_verdict(gap_pct: float, gap_eur: float, threshold_pct: float, threshold_eur: float) -> str:
    """The D8 staffel applied as in D8: keep the rule only if the gap is below both thresholds."""
    return "below both thresholds" if gap_pct < threshold_pct and gap_eur < threshold_eur else "above a threshold"


def d64_bound(predicted_gap_eur: float, loo_mae_eur: float) -> float:
    """D64 (2026-10-20), sampled mode only: the surrogate's predicted gap of the production set
    plus twice the surrogate's leave-one-out MAE. The measured gap is only a lower bound there,
    this is the figure the check is judged by."""
    return predicted_gap_eur + 2.0 * loo_mae_eur


def d64_verdict(bound_eur: float, bound_pct: float, threshold_pct: float, threshold_eur: float) -> str:
    """D64 applies the D8 staffel to the bound: below gap_threshold_eur and, as the relative
    threshold, the bound in percent of the production set's own cost below gap_threshold_pct."""
    return d8_verdict(bound_pct, bound_eur, threshold_pct, threshold_eur)


def d65_verdict(gain_eur: float, gain_pct: float, threshold_pct: float, threshold_eur: float) -> str:
    """D65 (d), 2026-10-20: the D8 staffel applied to the best one-swap gain over the production
    set (strict, as d8_verdict). A negative gain means no swap improves the production set."""
    return "passed" if gain_eur < threshold_eur and gain_pct < threshold_pct else "not passed"


def local_search_report(
    production: Sequence[str],
    neighbours: Sequence[Dict],
    costs: Dict[str, float],
    threshold_pct: float,
    threshold_eur: float,
) -> Dict:
    """Evaluate the solved one-swap neighbourhood against the production set. `costs` holds the
    successful stage-1 costs by set_key. Gain = production cost minus swap cost (positive is an
    improvement), in percent of the production set's own cost (D8 convention). Verdict
    'not evaluable' without a production cost, 'incomplete' if neighbours failed and the solved
    ones do not already fail the check."""
    prod_cost = costs.get(set_key(production))
    solved = [n for n in neighbours if set_key(n["set"]) in costs]
    failed = [set_key(n["set"]) for n in neighbours if set_key(n["set"]) not in costs]
    report: Dict = {
        "neighbourhood_size": len(neighbours),
        "solved": len(solved),
        "failed": len(failed),
        "failed_sets": failed,
        "best_swap": None,
        "n_improving": None,
        "d65_verdict": "not evaluable",
    }
    if prod_cost is None or not solved:
        return report
    swaps = []
    for n in solved:
        cost = costs[set_key(n["set"])]
        gain = prod_cost - cost
        swaps.append(
            {
                "out": n["out"],
                "in": n["in"],
                "set": n["set"],
                "cost_eur": cost,
                "gain_eur": gain,
                "gain_pct": 100.0 * gain / prod_cost if prod_cost else 0.0,
            }
        )
    best = max(swaps, key=lambda w: (w["gain_eur"], -_num(w["out"]), -_num(w["in"])))
    verdict = d65_verdict(best["gain_eur"], best["gain_pct"], threshold_pct, threshold_eur)
    if failed and verdict == "passed":
        verdict = "incomplete"
    report.update(
        best_swap=best,
        n_improving=sum(1 for w in swaps if w["gain_eur"] > 0),
        d65_verdict=verdict,
        production_cost_eur=prod_cost,
        improving_swaps=sorted((w for w in swaps if w["gain_eur"] > 0), key=lambda w: -w["gain_eur"]),
    )
    return report


@dataclass
class SurrogateFit:
    """Linear surrogate of stage-1 cost per vehicle set: intercept and coefficient per truck in EUR,
    in-sample R^2, mean absolute leave-one-out error in EUR and the number of solved sets.
    """

    intercept: float
    coefficients: Dict[str, float]
    r2: float
    loo_mae: float
    n: int


def fit_linear_surrogate(costs_by_set: Dict[Tuple[str, ...], float], pool: Sequence[str]) -> SurrogateFit:
    """cost(S) = a + sum_{v in S} b_v by least squares over the solved sets (D8 Weg 2). With a
    fixed set size the coefficients are determined only up to a common shift, which does not
    change the ranking; lstsq returns the minimum-norm solution. R^2 in sample and the mean
    absolute leave-one-out error, so the fit is judged outside the point it predicts."""
    pool = list(pool)
    sets = list(costs_by_set)
    X = np.array([[1.0] + [1.0 if v in s else 0.0 for v in pool] for s in sets])
    y = np.array([costs_by_set[s] for s in sets])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    errors = []
    for i in range(len(sets)):
        mask = np.arange(len(sets)) != i
        b_i, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        errors.append(abs(float(X[i] @ b_i) - y[i]))
    return SurrogateFit(
        intercept=float(beta[0]),
        coefficients=dict(zip(pool, map(float, beta[1:]))),
        r2=r2,
        loo_mae=float(np.mean(errors)) if errors else float("nan"),
        n=len(sets),
    )


def surrogate_best(fit: SurrogateFit, pool: Sequence[str], k: int) -> List[str]:
    """Exact optimum of the linear surrogate over all k-subsets of `pool`: the k lowest
    coefficients (ties by vehicle number)."""
    return _sorted_ids(sorted(pool, key=lambda v: (fit.coefficients[v], _num(v)))[:k])


# --- solving (needs the solver, run by run-orchestrator) ---------------------------------------


class StageOneEvaluator:
    """Solves stage 1 for one vehicle set through SequentialStageOptimizer's own methods.

    One optimizer is built (C2 screen, savings, km) and deep-copied per set. All sets share
    one input directory (`output`, with timeseries/ copied once, as coupled_search does), each
    writes its stage scenario to stages_<set>/ and its REVOL-E-TION result to
    revoletion/<set>/. The stage bev log is telematics and deleted after the solve."""

    def __init__(self, config_paths: Sequence[Path], scenario: Path, output: Path):
        from .config_loader import MultiStageConfig
        from .sequential_optimizer import SequentialStageOptimizer

        self.config_paths = [Path(p) for p in config_paths]
        self.scenario = Path(scenario)
        self.output = Path(output)
        self.evaluations = self.output / "evaluations"
        self.evaluations.mkdir(parents=True, exist_ok=True)
        config = MultiStageConfig.from_yaml_chain([str(p) for p in self.config_paths])
        if not config.fleet_replacement.diesel_opex_in_objective:
            raise ValueError(
                "M2 is defined with diesel in the plan costs (D8-R2, D55): the chain needs "
                "fleet_replacement.diesel_opex_in_objective true"
            )
        self.base = SequentialStageOptimizer(config, self.scenario, self.output, run_name="order_check")
        self.year = config.stages[0]

    @property
    def fleet_state(self) -> FleetState:
        """Fleet state of the base optimizer."""
        return self.base.fleet_state

    def target(self) -> int:
        """Number of trucks that stage 1 must electrify under the forced electrification rule."""
        from .fleet_state import forced_electrification_target

        return forced_electrification_target(0, len(self.base.config.stages), self.fleet_state.electrifiable_count)

    def copy_timeseries(self) -> None:
        """Copy the timeseries/ folder next to the scenario template into the shared output folder."""
        source = self.scenario.parent.parent / "timeseries"
        shutil.copytree(source, self.output / "timeseries", dirs_exist_ok=True)

    def evaluate(self, ids: Sequence[str]) -> Dict:
        """Solve stage 1 with the trucks ``ids`` electrified and return set, status, cost in EUR and the result.

        The cost is the negated discounted TCO of the stage. The result is cached as evaluations/<set>.json and read
        from there on a repeated call. The stage BEV logs are deleted after the solve.
        """
        key = set_key(ids)
        cache = self.evaluations / f"{key}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        cand = copy.deepcopy(self.base)
        cand.config.stage_scenarios_dir = self.output / f"stages_{key}"
        cand.config.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
        cand.revoletion_output_dir = self.output / "revoletion" / key
        cand.revoletion_output_dir.mkdir(parents=True, exist_ok=True)
        cand.fleet_state.set_stage1_electrification(list(ids))
        started = time.time()
        scenario_path = cand._generate_stage_scenario(self.year, 0)
        result_dir = cand._run_revoletion(scenario_path, self.year)
        result = cand.results_parser.parse_stage_results(result_dir=result_dir, stage_year=self.year)
        result["fleet_electrified"] = cand.fleet_state.electrified_count()
        result.update(cand._diesel_opex_for_stage(0, self.year, result))
        for log in cand.config.stage_scenarios_dir.glob("bev_log_stage_*.csv"):
            log.unlink()
        tco = result.get("npv_discounted_tco", result.get("npv_discounted_incl_diesel"))
        out = {
            "set": _sorted_ids(ids),
            "status": result.get("status"),
            "cost_eur": -tco if tco is not None else None,
            "cost_basis": "npv_discounted_tco" if "npv_discounted_tco" in result else "npv_discounted_incl_diesel",
            "wall_seconds": time.time() - started,
            "result": result,
        }
        cache.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        return out

    def evaluate_many(self, sets: Sequence[Sequence[str]], workers: int) -> Dict[str, Dict]:
        """Evaluate several sets in parallel threads and return the results keyed by set key.

        Duplicate sets are solved once. A failed solve is printed and left out of the result.
        """
        out: Dict[str, Dict] = {}
        todo = []
        for s in sets:
            key = set_key(s)
            if key not in out and key not in {set_key(t) for t in todo}:
                todo.append(s)
        print(f"  {len(todo)} stage-1 solves, {workers} workers", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(self.evaluate, s): set_key(s) for s in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                key = futures[fut]
                try:
                    out[key] = fut.result()
                except Exception as exc:  # one failed solve must not lose the others
                    print(f"  [{i}/{len(todo)}] FAILED {key}: {exc}", flush=True)
                    continue
                cost = out[key]["cost_eur"]
                shown = f"{cost:,.2f} EUR" if cost is not None else "no cost"
                print(f"  [{i}/{len(todo)}] {key} {shown}, status {out[key].get('status')}", flush=True)
        return out

    def full_chain(self, ids: Sequence[str], label: str) -> Dict:
        """The whole six-stage run with `ids` electrified in stage 1, in chains/<label>/."""
        from .config_loader import MultiStageConfig
        from .sequential_optimizer import SequentialStageOptimizer

        folder = self.output / "chains" / label
        cache = folder / "chain_summary.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.output / "timeseries", folder / "timeseries", dirs_exist_ok=True)
        config = MultiStageConfig.from_yaml_chain([str(p) for p in self.config_paths])
        opt = SequentialStageOptimizer(
            config, self.scenario, folder, run_name=f"order_check_{label}", stage1_electrified_override=list(ids)
        )
        opt.optimize()
        per_stage = {
            int(y): r.get("npv_discounted_tco", r.get("npv_discounted_incl_diesel"))
            for y, r in opt.stage_results.items()
        }
        out = {
            "set": _sorted_ids(ids),
            "status": [r.get("status") for r in opt.stage_results.values()],
            "cost_by_stage_eur": {y: (-v if v is not None else None) for y, v in per_stage.items()},
            "cost_eur": -sum(per_stage.values()) if all(v is not None for v in per_stage.values()) else None,
        }
        cache.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        shutil.rmtree(folder / "timeseries", ignore_errors=True)
        for log in folder.rglob("bev_log_stage_*.csv"):
            log.unlink()
        return out


def plan_check(state: FleetState, target: int, settings: CheckSettings) -> Dict:
    """Everything that can be said before any solve: space, mode, the sets of both rules."""
    space = candidate_space(state, 0, target, settings.respect_class_order)
    prod = production_set(state, 0, target)
    margin_state = copy.deepcopy(state)
    margin_state.priority = "c2_margin"
    margin = production_set(margin_state, 0, target)
    mode = "enumeration" if space.size <= settings.max_enumerated_sets else "sampled"
    return {"space": space, "production": prod, "c2_margin": margin, "mode": mode}


def run_check(evaluator: StageOneEvaluator, settings: CheckSettings, run_id: Optional[str]) -> Dict:
    """Run the stage-1 vehicle order check and return its summary dict.

    Solves all candidate sets (enumeration) or a sample plus the surrogate best set (sampled), optionally the
    one-swap neighbours of the production set and the full chains. Ranks the production set against the best
    solved set and writes order_check_summary.json into the evaluator output folder.
    """
    state = evaluator.fleet_state
    target = evaluator.target()
    plan = plan_check(state, target, settings)
    space: CandidateSpace = plan["space"]
    prod, margin = plan["production"], plan["c2_margin"]
    for label, s in (("production", prod), ("c2_margin", margin)):
        if not space.contains(s):
            raise AssertionError(
                f"the {label} set {s} is not in the candidate space, the space does not describe the production rules"
            )
    print(
        f"order check: target {target}, space {space.size} sets ({plan['mode']}), "
        f"production {prod}, c2_margin {margin}",
        flush=True,
    )
    evaluator.copy_timeseries()

    if plan["mode"] == "enumeration":
        sets = space.enumerate()
        solved = evaluator.evaluate_many(sets, settings.workers)
        fit = None
        surrogate_set = None
    else:
        sets = [prod, margin] + space.sample(settings.sample_size, settings.seed, exclude=[prod, margin])
        solved = evaluator.evaluate_many(sets, settings.workers)
        costs_by_tuple = {tuple(v["set"]): v["cost_eur"] for v in solved.values() if v["cost_eur"] is not None}
        fit = fit_linear_surrogate(
            {tuple(sorted(set(s) - set(space.fixed))): c for s, c in costs_by_tuple.items()}, space.pool
        )
        surrogate_set = space.make(surrogate_best(fit, space.pool, space.k))
        solved.update(evaluator.evaluate_many([surrogate_set], 1))

    neighbours: Optional[List[Dict]] = None
    if plan["mode"] == "sampled" and settings.local_search:
        # D65 (d): the one-swap neighbourhood of the production set, after the surrogate fit so
        # the fit stays on the v2.0 sample. Sets already solved are not solved again.
        neighbours = one_swap_neighbourhood(space, prod)
        nb_sets = [n["set"] for n in neighbours]
        print(f"local search: {len(nb_sets)} one-swap neighbours of the production set", flush=True)
        solved.update(evaluator.evaluate_many([s for s in nb_sets if set_key(s) not in solved], settings.workers))
        sets = list(sets) + nb_sets

    costs = {
        k: v["cost_eur"] for k, v in solved.items() if v["cost_eur"] is not None and v.get("status") == "successful"
    }
    failed = sorted(set(solved) - set(costs)) + sorted({set_key(s) for s in sets} - set(solved))
    best_key = min(costs, key=costs.get)

    def report(ids: Sequence[str]) -> Dict:
        key = set_key(ids)
        if key not in costs:
            return {"set": _sorted_ids(ids), "solved": False}
        rank, gap, pct = rank_and_gap(costs, key)
        return {
            "set": _sorted_ids(ids),
            "solved": True,
            "cost_eur": costs[key],
            "rank": rank,
            "of": len(costs),
            "gap_eur": gap,
            "gap_pct": pct,
            "d8_verdict": d8_verdict(pct, gap, settings.gap_threshold_pct, settings.gap_threshold_eur),
        }

    production_report = report(prod)
    surrogate_report = None
    if fit is not None:
        predicted_gap = sum(fit.coefficients[v] for v in set(prod) - set(space.fixed)) - sum(
            fit.coefficients[v] for v in set(surrogate_set) - set(space.fixed)
        )
        bound = d64_bound(predicted_gap, fit.loo_mae)
        surrogate_report = {
            "r2": fit.r2,
            "loo_mae_eur": fit.loo_mae,
            "n": fit.n,
            "best_set": surrogate_set,
            "best_set_report": report(surrogate_set),
            "predicted_gap_production_eur": predicted_gap,
            "d64_bound_eur": bound,
        }
        if production_report.get("solved"):
            own = production_report["cost_eur"]
            bound_pct = 100.0 * bound / own if own else 0.0
            production_report["d64_bound_eur"] = bound
            production_report["d64_bound_pct"] = bound_pct
            production_report["d64_verdict"] = d64_verdict(
                bound, bound_pct, settings.gap_threshold_pct, settings.gap_threshold_eur
            )

    local_search = None
    if neighbours is not None:
        local_search = local_search_report(
            prod, neighbours, costs, settings.gap_threshold_pct, settings.gap_threshold_eur
        )
        if production_report.get("solved"):
            production_report["d65_verdict"] = local_search["d65_verdict"]

    summary = {
        "run_id": run_id,
        "check": "M2 (the internal project notes), D55",
        "configs": [p.as_posix() for p in evaluator.config_paths],
        "scenario": evaluator.scenario.as_posix(),
        "settings": asdict(settings),
        "stage_year": evaluator.year,
        "priority_rule": state.priority,
        "fleet_size": state.fleet_size,
        "electrifiable_count": state.electrifiable_count,
        "target": target,
        "space": {"fixed": space.fixed, "pool": space.pool, "k": space.k, "size": space.size},
        "mode": plan["mode"],
        "cost_definition": (
            "-npv_discounted_tco of stage 1 (D57): REVOL-E-TION stage NPV minus diesel fuel "
            "and maintenance (D41 b) minus ICET capital (D54) minus diesel and BET toll with "
            "toll on (D25, tandem.plan.toll, the per-truck function of the D55 order), "
            "discounted to the base year. "
            "The whole fleet, class 3 and excluded trucks included."
        ),
        "rank_definition": (
            "enumeration: rank among all sets of the space. sampled: rank among the solved "
            "sets only (sample, surrogate optimum and, with local_search, the one-swap "
            "neighbourhood of the production set), and the gap is to the cheapest solved "
            "set, a lower bound of the gap to the true optimum. The surrogate is fitted on "
            "the sample only."
        ),
        "binding_verdict": ("d8" if plan["mode"] == "enumeration" else "d65" if local_search is not None else "d64"),
        "solved": len(costs),
        "failed": failed,
        "production": production_report,
        "c2_margin": report(margin),
        "best_solved": report(solved[best_key]["set"]),
        "surrogate": surrogate_report,
        "local_search": local_search,
        "ranking": sorted(
            ({"set": solved[k]["set"], "cost_eur": c} for k, c in costs.items()), key=lambda r: r["cost_eur"]
        ),
    }

    if settings.full_chains:
        other = next((r["set"] for r in summary["ranking"] if set_key(r["set"]) != set_key(prod)), None)
        chains = {"production": evaluator.full_chain(prod, "production")}
        if other is not None:
            chains["best_other"] = evaluator.full_chain(other, "best_other")
        if all(c.get("cost_eur") is not None for c in chains.values()) and "best_other" in chains:
            gap = chains["production"]["cost_eur"] - chains["best_other"]["cost_eur"]
            chains["gap_production_minus_best_other_eur"] = gap
            chains["gap_pct"] = 100.0 * gap / chains["production"]["cost_eur"]
            stage1_gap = costs[set_key(prod)] - costs[set_key(other)]
            chains["stage1_gap_eur"] = stage1_gap
            chains["handforward_effect_eur"] = gap - stage1_gap
        summary["full_chains"] = chains

    (evaluator.output / SUMMARY_FILE).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry of the order check, with --dry-run only the space and the sets of both rules.

    Returns 0 if no set failed and the production set was solved, else 1.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", nargs="+", required=True, help="config chain, last wins")
    ap.add_argument("-s", "--scenario", required=True, help="scenario template CSV")
    ap.add_argument("--output", required=True, help="output folder (runs/<variant>)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="build the fleet state and print space, mode and the sets of both rules, no solve",
    )
    a = ap.parse_args(argv)
    paths = [Path(p).resolve() for p in a.config]
    settings = CheckSettings.from_chain(paths)
    output = Path(a.output).resolve()
    if a.dry_run:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            evaluator = StageOneEvaluator(paths, Path(a.scenario).resolve(), Path(tmp))
            target = evaluator.target()
            plan = plan_check(evaluator.fleet_state, target, settings)
            space = plan["space"]
            print(
                json.dumps(
                    {
                        "fleet_size": evaluator.fleet_state.fleet_size,
                        "electrifiable_count": evaluator.fleet_state.electrifiable_count,
                        "target_stage1": target,
                        "mode": plan["mode"],
                        "space": {"fixed": space.fixed, "pool": space.pool, "k": space.k, "size": space.size},
                        "production": plan["production"],
                        "c2_margin": plan["c2_margin"],
                        "planned_solves": (
                            space.size
                            if plan["mode"] == "enumeration"
                            else min(space.size, settings.sample_size + 3)
                            + (space.k * (len(space.pool) - space.k) if settings.local_search else 0)
                        ),
                        "local_search_neighbours": (
                            space.k * (len(space.pool) - space.k)
                            if plan["mode"] == "sampled" and settings.local_search
                            else 0
                        ),
                        "full_chains": settings.full_chains,
                    },
                    indent=2,
                )
            )
        return 0
    output.mkdir(parents=True, exist_ok=True)
    evaluator = StageOneEvaluator(paths, Path(a.scenario).resolve(), output)
    summary = run_check(evaluator, settings, a.run_id)
    p = summary["production"]
    if p.get("solved"):
        print(
            f"\nproduction {p['set']}: rank {p['rank']} of {p['of']}, gap {p['gap_eur']:,.2f} EUR "
            f"({p['gap_pct']:.4f} %), {p['d8_verdict']}"
        )
        if "d64_verdict" in p:
            print(
                f"D64 bound (predicted gap + 2 x LOO-MAE) {p['d64_bound_eur']:,.2f} EUR "
                f"({p['d64_bound_pct']:.4f} %), {p['d64_verdict']}"
            )
        ls = summary.get("local_search")
        if ls and ls.get("best_swap"):
            b = ls["best_swap"]
            print(
                f"D65 local search: {ls['solved']} of {ls['neighbourhood_size']} swaps solved, best swap "
                f"{b['out']} -> {b['in']} gain {b['gain_eur']:,.2f} EUR ({b['gain_pct']:.4f} %), "
                f"{ls['n_improving']} improving, {ls['d65_verdict']} (binding)"
            )
    print(f"written {output / SUMMARY_FILE}")
    return 0 if not summary["failed"] and p.get("solved") else 1


if __name__ == "__main__":
    raise SystemExit(main())
