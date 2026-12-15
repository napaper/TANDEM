"""Exact backward DP over the decision spaces of the timing decision (D66, D85, D87). No solver.

The stage cost of a state is supplied from outside, here only the dynamic programme lives:

- evaluate_states: asks a batch evaluator for the cost of every admissible state of every stage,
  each with the fixed inheritance of its stage (D87 (6) a: 'per state with fixed inheritance').
- backward_dp: V_T(n) = c_T(n), V_t(n) = c_t(n) + min over admissible successors m of V_{t+1}(m),
  value = min over the states of stage 0. Exact for the given stage costs.
- recompute_path: the exact forward recomputation of the optimal path through a chain function
  (in production the normal sequential stage chain on a PathFleetState), compared with the DP value.
- markov_check: D87 (6), the spread of the stage cost of sampled states over their predecessors'
  inheritance, judged by the D8 staffel as in D65 (order_check.d8_verdict).

A stage cost of math.inf marks a state whose stage LP did not solve. Such a state is never on the
optimal path and is counted in DPResult.infeasible_states. Ties are broken towards the
lexicographically smallest state (fewer BET in the first groups), so the policy is reproducible.

Costs are minimised: cost = -npv_discounted_tco of the stage (D57), a positive number in EUR of
the base year for the depots of this paper.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

from .space import DecisionSpace

State = Tuple[int, ...]
StageCosts = Sequence[Mapping[State, float]]
BatchEvaluator = Callable[[List[Tuple[int, State, Optional[Mapping]]]], List[Tuple[float, Mapping]]]
"""Takes requests (stage index, state, inheritance), returns (cost, outputs) per request in the
same order. `outputs` is what the stage hands to the next one (stage_eval.inheritance_from_result)."""


@dataclass
class DPResult:
    """Result of the backward recursion: optimal value and path, value function and successor per stage.

    `infeasible_states` counts per stage the states without a finite stage cost.
    """

    value: float
    path: Tuple[State, ...]
    value_function: List[Dict[State, float]]
    successor: List[Dict[State, Optional[State]]]
    infeasible_states: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Compact JSON-ready summary: value, path, infeasible state counts and number of states per stage."""
        return {
            "value": self.value,
            "path": [list(n) for n in self.path],
            "infeasible_states": list(self.infeasible_states),
            "states_per_stage": [len(v) for v in self.value_function],
        }


def _check_costs(space: DecisionSpace, costs: StageCosts) -> None:
    if len(costs) != space.num_stages:
        raise ValueError(f"need stage costs for {space.num_stages} stages, got {len(costs)}")
    for t in range(space.num_stages):
        missing = [n for n in space.iter_states(t) if n not in costs[t]]
        if missing:
            raise ValueError(f"stage {t}: no stage cost for {len(missing)} admissible states, e.g. {missing[0]}")
        bad = [(n, c) for n, c in costs[t].items() if c is None or (isinstance(c, float) and math.isnan(c))]
        if bad:
            raise ValueError(f"stage {t}: stage cost must be a number or inf, got {bad[0]}")


def backward_dp(space: DecisionSpace, costs: StageCosts) -> DPResult:
    """Exact backward recursion over `space` for the stage costs `costs[t][state]`."""
    _check_costs(space, costs)
    last = space.num_stages - 1
    value: List[Dict[State, float]] = [dict() for _ in range(space.num_stages)]
    succ: List[Dict[State, Optional[State]]] = [dict() for _ in range(space.num_stages)]
    for n in space.iter_states(last):
        value[last][n] = float(costs[last][n])
        succ[last][n] = None
    for t in range(last - 1, -1, -1):
        for n in space.iter_states(t):
            c = float(costs[t][n])
            best, arg = math.inf, None
            if c < math.inf:
                for m in space.iter_actions(t + 1, n):  # lexicographic order, strict < keeps the first
                    v = value[t + 1][m]
                    if v < best:
                        best, arg = v, m
            value[t][n] = c + best if arg is not None else math.inf
            succ[t][n] = arg
    start, best = None, math.inf
    for n in space.iter_states(0):
        if value[0][n] < best:
            start, best = n, value[0][n]
    if start is None:
        raise ValueError("no feasible path: every path meets a state without a finite stage cost")
    path = [start]
    for t in range(last):
        path.append(succ[t][path[-1]])
    infeasible = [
        sum(1 for n in space.iter_states(t) if not float(costs[t][n]) < math.inf) for t in range(space.num_stages)
    ]
    return DPResult(value=best, path=tuple(path), value_function=value, successor=succ, infeasible_states=infeasible)


def path_cost(costs: StageCosts, path: Sequence[State]) -> float:
    """Sum of the stage costs `costs[t][state]` along `path`."""
    return float(sum(costs[t][tuple(n)] for t, n in enumerate(path)))


def iter_paths(space: DecisionSpace):
    """Every admissible full path, depth first in lexicographic order. For tests and tiny spaces."""

    def rec(t, prev, acc):
        if t == space.num_stages:
            yield tuple(acc)
            return
        for n in space.iter_states(0) if t == 0 else space.iter_actions(t, prev):
            yield from rec(t + 1, n, acc + [n])

    yield from rec(0, None, [])


def brute_force(space: DecisionSpace, costs: StageCosts, return_all: bool = False):
    """(best value, optimal paths) by full enumeration, the yardstick for backward_dp on tiny
    instances. With return_all the second item is every admissible path instead."""
    best, arg, every = math.inf, [], []
    for p in iter_paths(space):
        if return_all:
            every.append(p)
        v = path_cost(costs, p)
        if v < best - 1e-12:
            best, arg = v, [p]
        elif abs(v - best) <= 1e-12:
            arg.append(p)
    return best, (every if return_all else arg)


# --- evaluation of all states ---------------------------------------------------------------


def evaluate_states(
    space: DecisionSpace, evaluate_batch: BatchEvaluator, inheritance_by_stage: Sequence[Optional[Mapping]]
):
    """Cost and outputs of every admissible state, each with the fixed inheritance of its stage
    (D87 (6) a). One batch for all stages, the stage LPs are independent of each other once the
    inheritance is fixed, so the evaluator may solve them in parallel.

    Returns (costs, outputs), both one dict per stage keyed by state."""
    if len(inheritance_by_stage) != space.num_stages:
        raise ValueError(f"need one inheritance per stage ({space.num_stages}), got {len(inheritance_by_stage)}")
    requests = [(t, n, inheritance_by_stage[t]) for t in range(space.num_stages) for n in space.iter_states(t)]
    results = evaluate_batch(requests)
    if len(results) != len(requests):
        raise ValueError(f"evaluator returned {len(results)} results for {len(requests)} requests")
    costs: List[Dict[State, float]] = [dict() for _ in range(space.num_stages)]
    outputs: List[Dict[State, Mapping]] = [dict() for _ in range(space.num_stages)]
    for (t, n, _), (cost, out) in zip(requests, results):
        costs[t][n] = math.inf if cost is None else float(cost)
        outputs[t][n] = out
    return costs, outputs


def recompute_path(dp: DPResult, chain: Callable[[Tuple[State, ...]], Sequence[float]]) -> Dict:
    """Exact forward recomputation of the DP path. `chain(path)` returns the stage costs of the path
    computed with every stage inheriting from its own predecessor (in production the sequential
    chain on a PathFleetState). Reports the recomputed value and its gap to the DP value."""
    by_stage = [float(c) for c in chain(dp.path)]
    if len(by_stage) != len(dp.path):
        raise ValueError(f"chain returned {len(by_stage)} stage costs for {len(dp.path)} stages")
    total = float(sum(by_stage))
    return {
        "path": [list(n) for n in dp.path],
        "dp_value": dp.value,
        "recomputed_value": total,
        "cost_by_stage": by_stage,
        "gap": total - dp.value,
        "gap_pct": (100.0 * (total - dp.value) / abs(dp.value)) if dp.value else None,
    }


# --- Markov check, D87 (6) ------------------------------------------------------------------


def markov_spread(
    cost_by_predecessor: Mapping[Hashable, float], reference_cost: float, threshold_eur: float, threshold_pct: float
) -> Dict:
    """Spread of one state's stage cost over the inheritance of its predecessors, in EUR and in
    percent of the stage cost the DP used (fixed inheritance, the D8 convention of a percentage of
    the own cost). Verdict by the D8 staffel as in D65 (order_check.d8_verdict)."""
    from ..order_check import d8_verdict

    finite = [float(c) for c in cost_by_predecessor.values() if c is not None and float(c) < math.inf]
    out = {
        "n_solved": len(finite),
        "n_failed": len(cost_by_predecessor) - len(finite),
        "spread_eur": None,
        "spread_pct": None,
        "max_abs_deviation_eur": None,
        "verdict": "not evaluable",
    }
    if not finite or reference_cost is None or not float(reference_cost) < math.inf:
        return out
    spread = max(finite) - min(finite)
    pct = 100.0 * spread / abs(reference_cost) if reference_cost else math.inf
    out.update(
        spread_eur=spread,
        spread_pct=pct,
        max_abs_deviation_eur=max(abs(c - reference_cost) for c in finite),
        verdict=d8_verdict(pct, spread, threshold_pct, threshold_eur),
    )
    return out


def markov_sample(
    space: DecisionSpace, policy: Sequence[State], extra_per_stage: int, seed: int
) -> Dict[int, List[State]]:
    """States to check per stage t >= 1: the policy state plus up to `extra_per_stage` further
    states drawn with `seed` among those with more than one predecessor (a state with a single
    predecessor has no spread)."""
    rng = random.Random(seed)
    out: Dict[int, List[State]] = {}
    for t in range(1, space.num_stages):
        chosen = [tuple(policy[t])]
        pool = [n for n in space.iter_states(t) if n != chosen[0] and len(_predecessors(space, t, n)) > 1]
        if extra_per_stage > 0 and pool:
            chosen += rng.sample(pool, min(extra_per_stage, len(pool)))
        out[t] = chosen
    return out


def _predecessors(space: DecisionSpace, t: int, n: State) -> List[State]:
    return [p for p in space.iter_states(t - 1) if all(a <= b for a, b in zip(p, n))]


def markov_check(
    space: DecisionSpace,
    costs: StageCosts,
    outputs: Sequence[Mapping[State, Mapping]],
    sample: Mapping[int, Sequence[State]],
    evaluate_batch: BatchEvaluator,
    *,
    threshold_eur: float,
    threshold_pct: float,
    max_predecessors: Optional[int] = None,
    seed: int = 0,
    policy: Optional[Sequence[State]] = None,
) -> Dict:
    """D87 (6): for every sampled state n of stage t, solve stage t again with the inheritance of
    each admissible predecessor p of stage t - 1 (the outputs of p's own per-state LP) and measure
    the spread of the stage cost. Below the D8 staffel for every state, the per-state evaluation
    with fixed inheritance is adequate. `max_predecessors` caps the predecessors per state by a
    seeded draw, the policy's own predecessor is always kept."""
    rng = random.Random(seed)
    plan = []
    for t in sorted(sample):
        if t < 1:
            raise ValueError("stage 0 has no predecessor, the Markov check starts in stage 1")
        for n in sample[t]:
            n = tuple(n)
            # a predecessor whose own LP did not solve hands nothing over, it cannot be checked
            preds = [p for p in _predecessors(space, t, n) if float(costs[t - 1][p]) < math.inf]
            total = len(preds)
            if max_predecessors is not None and total > max_predecessors:
                keep = []
                if policy is not None and tuple(policy[t]) == n and tuple(policy[t - 1]) in preds:
                    keep.append(tuple(policy[t - 1]))
                rest = [p for p in preds if p not in keep]
                keep += rng.sample(rest, max_predecessors - len(keep))
                preds = sorted(keep)
            plan.append((t, n, preds, total))
    requests = [(t, n, outputs[t - 1][p]) for t, n, preds, _ in plan for p in preds]
    results = evaluate_batch(requests) if requests else []
    it = iter(results)
    states = []
    for t, n, preds, total in plan:
        by_pred = {p: next(it)[0] for p in preds}
        entry = markov_spread(
            {p: (math.inf if c is None else c) for p, c in by_pred.items()}, costs[t][n], threshold_eur, threshold_pct
        )
        entry.update(
            stage=t,
            state=list(n),
            dp_cost=costs[t][n],
            n_predecessors=len(preds),
            n_predecessors_total=total,
            predecessors=[list(p) for p in preds],
            cost_by_predecessor=[by_pred[p] for p in preds],
        )
        states.append(entry)
    verdicts = [e["verdict"] for e in states]
    if not states or any(v == "not evaluable" for v in verdicts):
        verdict = "not evaluable"
    elif all(v == "below both thresholds" for v in verdicts):
        verdict = "below both thresholds"
    else:
        verdict = "above a threshold"
    return {
        "verdict": verdict,
        "threshold_eur": threshold_eur,
        "threshold_pct": threshold_pct,
        "states_checked": len(states),
        "lp_count": len(requests),
        "states": states,
    }
