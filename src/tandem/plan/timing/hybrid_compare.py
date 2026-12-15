"""Compare a hybrid ADP run against the exact five-year DP (D107 (ii)). Reads two result files, no
solver, no LP cache (D107 (iii): the exact run's LP values are never reused, only its reported result).

    python -m tandem.plan.timing.hybrid_compare --hybrid runs/<hybrid run>/adp_result.json \
        --exact runs/_adp_v3.5/depot_a_adp_b_quantile2/adp_result.json [--out <file>]

The measure is the TCO of the recomputed policy (policy chain of the hybrid run) against the TCO of the exact
optimum (policy chain of the exact run), judged by the D8 staffel of configs/checks/timing_dp.yaml. The gap of
the hybrid's DP value to its recomputation and its split into the bet_years weighting and chain minus grid
(hybrid.depot_gap_decomposition) are reported separately and do not enter the verdict.

Checks of D107: V1 (class axes, stage grid) should miss the exact policy, V2 (group axes, stage grid) must hit it
(same fleet in every stage, TCO equal up to the solver tolerance), V3 (group axes, annual grid) is judged by the
staffel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

SAME_RUN_KEYS = ("depot", "space", "bands", "c3_floor_in_b", "years")


def hybrid_bet_by_stage(result: Mapping) -> Dict[str, List[str]]:
    """BET per stage year of the hybrid policy as the policy chain ran it (policy_stage_by_truck)."""
    years = [int(y) for y in result["years"]]
    first = {v: int(y) for v, y in result["policy_stage_by_truck"].items()}
    return {str(y): sorted((v for v, s in first.items() if s <= y), key=_number) for y in years}


def _number(vid: str) -> int:
    from .groups import vehicle_number

    return vehicle_number(vid)


def compare_with_exact(hybrid: Mapping, exact: Mapping, *, threshold_eur: float, threshold_pct: float) -> Dict:
    """TCO and fleet of the hybrid policy against the exact optimum. TCO values are negative (cost), so
    extra_cost_eur = exact TCO minus hybrid TCO is positive when the hybrid policy costs more."""
    from ..order_check import d8_verdict

    mismatch = {k: [hybrid.get(k), exact.get(k)] for k in SAME_RUN_KEYS if hybrid.get(k) != exact.get(k)}
    if mismatch:
        raise ValueError(f"hybrid and exact run differ in {mismatch}, not comparable")
    for name, res in (("hybrid", hybrid), ("exact", exact)):
        if not (res.get("policy_chain") or {}).get("complete"):
            raise ValueError(f"{name} run {res.get('run_id')}: policy chain not complete, nothing to compare")
    h_tco = float(hybrid["policy_chain"]["tco_eur"])
    e_tco = float(exact["policy_chain"]["tco_eur"])
    extra = e_tco - h_tco
    pct = 100.0 * extra / abs(e_tco)

    def vintage():
        a, b = hybrid["policy_chain"].get("tco_vintage_eur"), exact["policy_chain"].get("tco_vintage_eur")
        return None if a is None or b is None else float(b) - float(a)

    h_bet = hybrid_bet_by_stage(hybrid)
    e_bet = {str(y): sorted(v, key=_number) for y, v in exact["policy_bet_by_stage"].items()}
    same = {y: h_bet[y] == e_bet.get(y) for y in h_bet}
    rec = hybrid.get("recomputation") or {}
    ref_h = (hybrid.get("reference_chain") or {}).get("tco_eur")
    ref_e = (exact.get("reference_chain") or {}).get("tco_eur")
    return {
        "hybrid_run_id": hybrid.get("run_id"),
        "exact_run_id": exact.get("run_id"),
        "hybrid_settings": hybrid.get("hybrid"),
        "grid_exact_at_states": (hybrid.get("plan") or {}).get("grid_exact_at_states"),
        "measure": "TCO of the recomputed hybrid policy against the TCO of the exact optimum (D107 ii)",
        "hybrid_policy_tco_eur": h_tco,
        "exact_policy_tco_eur": e_tco,
        "extra_cost_eur": extra,
        "extra_cost_pct": pct,
        "extra_cost_vintage_eur": vintage(),
        "verdict": d8_verdict(pct, extra, threshold_pct, threshold_eur),
        "threshold_eur": threshold_eur,
        "threshold_pct": threshold_pct,
        "same_fleet_by_stage": same,
        "same_policy": all(same.values()),
        "bet_count_by_stage": {y: [len(h_bet[y]), len(e_bet.get(y, []))] for y in h_bet},
        "hybrid_bet_by_stage": h_bet,
        "exact_bet_by_stage": e_bet,
        "reference_tco_difference_eur": (None if ref_h is None or ref_e is None else float(ref_h) - float(ref_e)),
        "reported_separately": {
            "hybrid_dp_value_eur": rec.get("dp_value"),
            "hybrid_recomputed_value_eur": rec.get("recomputed_value"),
            "hybrid_gap_eur": rec.get("gap"),
            "weighting_gap_eur": rec.get("weighting_gap_eur"),
            "weighting_gap_by_stage_eur": rec.get("weighting_gap_by_stage_eur"),
            "chain_minus_grid_eur": rec.get("chain_minus_grid_eur"),
            "chain_minus_grid_by_stage_eur": rec.get("chain_minus_grid_by_stage_eur"),
            "exact_gap_eur": (exact.get("recomputation") or {}).get("gap"),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry: compare a hybrid ADP result with the exact DP result and print the comparison as JSON.

    The thresholds come from the settings file. Returns exit code 0.
    """
    from .run import load_settings

    ap = argparse.ArgumentParser(
        prog="python -m tandem.plan.timing.hybrid_compare",
        description="Hybrid ADP policy against the exact five-year optimum (D107 ii)",
    )
    ap.add_argument("--hybrid", required=True, type=Path, help="adp_result.json of the hybrid run")
    ap.add_argument("--exact", required=True, type=Path, help="adp_result.json of the exact five-year DP")
    ap.add_argument("--out", type=Path, default=None, help="write the comparison as JSON here")
    args = ap.parse_args(argv)
    settings = load_settings()
    out = compare_with_exact(
        json.loads(args.hybrid.read_text(encoding="utf-8")),
        json.loads(args.exact.read_text(encoding="utf-8")),
        threshold_eur=float(settings["markov_threshold_eur"]),
        threshold_pct=float(settings["markov_threshold_pct"]),
    )
    text = json.dumps(out, indent=2)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
