"""
Select a plan with a surrogate-linearized cost per vehicle (D8 path 2, step 3).

The question. Path 1 prices a candidate plan by actually solving it, which is
exact but costs one solve per distinct stage set. Path 2 estimates a linear
marginal cost per vehicle from a small calibration sample and then optimizes
against that estimate with no solver calls at all. Path 2 is the only one of the
two that scales to the full six-stage build and to Depot B's 80 vehicles, so the
question is not whether it is cheaper, which is obvious, but how much the plan it
picks costs compared with the plan path 1 proves optimal.

The test is out of sample on purpose. Fitting the surrogate on the full
enumeration and then reporting that it reproduces the enumeration would be
circular and would flatter path 2. Instead the surrogate is calibrated on a small
random sample of stage evaluations, standing in for the handful of runs that D8
envisages, and the plan it then selects is priced with the true costs from the
full enumeration. The reported penalty is what a user of path 2 would actually pay
for never having solved the rest of the space.

The model. Stage cost is approximated as a constant plus a per-vehicle term,

    cost_w(S) ~ a_w + sum over v in S of b_w[v]

where a_w absorbs everything independent of which vehicles are electrified, which
at a depot is most of the bill, and b_w[v] is the marginal cost of putting vehicle
v on the depot in stage w. Both are fitted against stage costs that are already
discounted to the base year, so no further discounting is applied when the two
stages are added.

Why the resulting optimization is easy. With a separable linear objective the
outer choice reduces to ranking vehicles by their coefficients, so no branch and
bound is needed. The plan space is enumerated here regardless, because it is small
and because enumerating keeps the comparison with path 1 exactly like for like. A
genuine mixed integer formulation only becomes necessary once side constraints
couple the vehicle choices, for example an investment budget per stage or a grid
connection cap.

Run as:
    python -m tandem.plan.surrogate --run-id <id> [--calibration-size 12] [--seed 20260903]
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .coupled_search import (
    STAGE_TARGETS,
    STAGES,
    SearchPaths,
    _load_all,
    _set_key,
    load_context,
)


@dataclass
class SurrogateFit:
    """A least-squares fit of per-vehicle marginal cost for one stage."""

    stage_year: int
    intercept: float
    coefficients: Dict[str, float]
    n_calibration_sets: int
    r_squared: float
    mean_abs_residual_eur: float

    def predict(self, vehicle_ids: Sequence[str]) -> float:
        """Return the predicted stage cost in EUR: intercept plus the coefficients of the given vehicles.

        Vehicles without a coefficient contribute zero.
        """
        return self.intercept + sum(self.coefficients.get(v, 0.0) for v in vehicle_ids)

    def to_dict(self) -> Dict:
        """Return the fit as a JSON-ready dict of intercept, per-vehicle coefficients and fit quality."""
        return {
            "stage_year": self.stage_year,
            "intercept_eur": self.intercept,
            "coefficients_eur_per_vehicle": self.coefficients,
            "n_calibration_sets": self.n_calibration_sets,
            "r_squared_in_sample": self.r_squared,
            "mean_abs_residual_eur_in_sample": self.mean_abs_residual_eur,
        }


def fit_stage_surrogate(
    samples: List[Tuple[List[str], float]],
    vehicles: Sequence[str],
    stage_year: int,
) -> SurrogateFit:
    """Fit `cost ~ intercept + sum of per-vehicle coefficients` by least squares.

    With fewer samples than vehicles the system is underdetermined, so lstsq's
    minimum-norm solution is used, which spreads the explanation across vehicles
    rather than loading it onto whichever happens to come first.
    """
    if not samples:
        raise ValueError("need at least one calibration sample")

    index = {v: i for i, v in enumerate(vehicles)}
    design = np.zeros((len(samples), len(vehicles) + 1), dtype=float)
    target = np.zeros(len(samples), dtype=float)
    for row, (vehicle_ids, cost) in enumerate(samples):
        design[row, -1] = 1.0
        for vehicle_id in vehicle_ids:
            design[row, index[vehicle_id]] = 1.0
        target[row] = cost

    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    errors = target - design @ solution
    denominator = float(((target - target.mean()) ** 2).sum())

    return SurrogateFit(
        stage_year=stage_year,
        intercept=float(solution[-1]),
        coefficients={v: float(solution[index[v]]) for v in vehicles},
        n_calibration_sets=len(samples),
        r_squared=1.0 - float((errors**2).sum()) / denominator if denominator > 0 else 1.0,
        mean_abs_residual_eur=float(np.abs(errors).mean()),
    )


def out_of_sample_error(fit: SurrogateFit, held_out: List[Tuple[List[str], float]]) -> Dict[str, float]:
    """How wrong the fit is on sets it never saw. This, not the in-sample fit, says
    whether the surrogate can be trusted to rank plans it has not solved."""
    if not held_out:
        return {}
    errors = np.array([fit.predict(ids) - cost for ids, cost in held_out], dtype=float)
    targets = np.array([cost for _, cost in held_out], dtype=float)
    denominator = float(((targets - targets.mean()) ** 2).sum())
    return {
        "n_held_out": len(held_out),
        "r_squared_out_of_sample": 1.0 - float((errors**2).sum()) / denominator if denominator > 0 else 1.0,
        "mean_abs_error_eur": float(np.abs(errors).mean()),
        "max_abs_error_eur": float(np.abs(errors).max()),
    }


def main() -> None:
    """Command line entry point: calibrate the surrogate on a random sample, rank all plans and price its pick.

    Needs the stage1 and stage2 phases of coupled_search for the run ID. Writes surrogate_summary.json
    into the run folder and prints the summary.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--calibration-size",
        type=int,
        default=12,
        help="stage evaluations per stage the surrogate may calibrate on, standing in for "
        "the handful of runs path 2 would actually pay for",
    )
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()

    repo_root = Path.cwd()
    paths = SearchPaths(repo_root=repo_root, run_dir=repo_root / "runs" / args.run_id)
    priority_order, _, _, _, _ = load_context(paths)

    stage1 = {e.set_key: e for e in _load_all(paths, "s1_")}
    stage2 = {e.set_key: e for e in _load_all(paths, "s2_")}
    if not stage1 or not stage2:
        raise SystemExit("run the stage1 and stage2 phases of coupled_search first")

    greedy_s1 = _set_key(priority_order[: STAGE_TARGETS[0]])
    greedy_s2 = _set_key(priority_order[: STAGE_TARGETS[1]])

    def stage_cost(evaluation) -> Optional[float]:
        """Stage cost as a positive number, already discounted to the base year."""
        npv = evaluation.results.get("npv_discounted")
        return -npv if npv is not None else None

    stage1_samples = [(e.vehicle_ids, stage_cost(e)) for e in stage1.values() if stage_cost(e) is not None]
    stage2_samples = [(e.vehicle_ids, stage_cost(e)) for e in stage2.values() if stage_cost(e) is not None]

    rng = random.Random(args.seed)
    calib1 = rng.sample(stage1_samples, min(args.calibration_size, len(stage1_samples)))
    calib2 = rng.sample(stage2_samples, min(args.calibration_size, len(stage2_samples)))
    calib1_keys = {_set_key(ids) for ids, _ in calib1}
    calib2_keys = {_set_key(ids) for ids, _ in calib2}
    held1 = [s for s in stage1_samples if _set_key(s[0]) not in calib1_keys]
    held2 = [s for s in stage2_samples if _set_key(s[0]) not in calib2_keys]

    fit1 = fit_stage_surrogate(calib1, priority_order, STAGES[0])
    fit2 = fit_stage_surrogate(calib2, priority_order, STAGES[1])
    oos1 = out_of_sample_error(fit1, held1)
    oos2 = out_of_sample_error(fit2, held2)

    true_cost1 = {k: stage_cost(e) for k, e in stage1.items()}
    true_cost2 = {k: stage_cost(e) for k, e in stage2.items()}

    plans = []
    for s1_key, e1 in stage1.items():
        s1_set = set(e1.vehicle_ids)
        for s2_key, e2 in stage2.items():
            if not s1_set.issubset(set(e2.vehicle_ids)):
                continue
            if true_cost1.get(s1_key) is None or true_cost2.get(s2_key) is None:
                continue
            plans.append(
                {
                    "stage1_set": s1_key,
                    "stage2_set": s2_key,
                    # Both terms are already discounted to the base year.
                    "surrogate_npc_eur": fit1.predict(e1.vehicle_ids) + fit2.predict(e2.vehicle_ids),
                    "true_npc_eur": true_cost1[s1_key] + true_cost2[s2_key],
                    "is_greedy": s1_key == greedy_s1 and s2_key == greedy_s2,
                }
            )

    if not plans:
        raise SystemExit("no plans could be combined")

    by_true = sorted(plans, key=lambda p: p["true_npc_eur"])
    by_surrogate = sorted(plans, key=lambda p: p["surrogate_npc_eur"])

    true_best = by_true[0]
    pick = by_surrogate[0]
    greedy = next(p for p in plans if p["is_greedy"])

    penalty_eur = pick["true_npc_eur"] - true_best["true_npc_eur"]
    penalty_pct = 100.0 * penalty_eur / true_best["true_npc_eur"]
    pick_rank = next(i for i, p in enumerate(by_true) if p is pick) + 1
    greedy_rank = next(i for i, p in enumerate(by_true) if p["is_greedy"]) + 1

    summary = {
        "definitions": {
            "true_npc_eur": (
                "Total discounted NPC of the plan, from the full enumeration. Positive number, "
                "a cost. Already contains the residual credit each stage applies."
            ),
            "surrogate_npc_eur": (
                "The same quantity with both stage costs replaced by the linear surrogate's "
                "prediction. Used only to rank plans, never reported as a cost."
            ),
            "surrogate_penalty_eur": (
                "True cost of the plan the surrogate picks minus the true cost of the plan the "
                "full enumeration proves optimal. This is what following path 2 costs."
            ),
        },
        "calibration": {
            "sets_per_stage": args.calibration_size,
            "seed": args.seed,
            "solves_used_by_path_2": 2 * args.calibration_size,
            "solves_used_by_path_1": len(stage1) + len(stage2),
            "note": (
                "Calibration sets are drawn at random with a fixed seed, not hand-picked, so the "
                "penalty is not the product of a lucky sample."
            ),
        },
        "fit": {
            "stage1": {**fit1.to_dict(), **oos1},
            "stage2": {**fit2.to_dict(), **oos2},
        },
        "result": {
            "true_optimum": true_best,
            "surrogate_pick": pick,
            "greedy": greedy,
            "surrogate_penalty_eur": penalty_eur,
            "surrogate_penalty_pct": penalty_pct,
            "surrogate_pick_rank_by_true_cost": pick_rank,
            "greedy_rank_by_true_cost": greedy_rank,
            "n_plans": len(plans),
        },
    }

    out_path = paths.run_dir / "surrogate_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(
        f"calibration    : {args.calibration_size} sets per stage "
        f"({2 * args.calibration_size} solves vs {len(stage1) + len(stage2)} for path 1)\n"
        f"stage 1 fit    : R2 in {fit1.r_squared:.4f}, out {oos1.get('r_squared_out_of_sample', float('nan')):.4f}, "
        f"mean abs err {oos1.get('mean_abs_error_eur', float('nan')):,.0f} EUR\n"
        f"stage 2 fit    : R2 in {fit2.r_squared:.4f}, out {oos2.get('r_squared_out_of_sample', float('nan')):.4f}, "
        f"mean abs err {oos2.get('mean_abs_error_eur', float('nan')):,.0f} EUR\n"
        f"true optimum   : {true_best['stage1_set']} -> {true_best['stage2_set']}  "
        f"{true_best['true_npc_eur']:,.2f} EUR\n"
        f"surrogate picks: {pick['stage1_set']} -> {pick['stage2_set']}  {pick['true_npc_eur']:,.2f} EUR "
        f"(rank {pick_rank} of {len(plans)})\n"
        f"greedy         : {greedy['stage1_set']} -> {greedy['stage2_set']}  {greedy['true_npc_eur']:,.2f} EUR "
        f"(rank {greedy_rank} of {len(plans)})\n"
        f"path 2 penalty : {penalty_eur:,.2f} EUR ({penalty_pct:.4f} %)\n"
        f"\nSummary written to {out_path}"
    )


if __name__ == "__main__":
    main()
