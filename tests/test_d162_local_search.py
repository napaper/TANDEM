"""D162, review M5: local search around a selected ADP policy (tandem.plan.timing.local_search). Pure, no solver.

Toy fleet of tests/test_d66_groups.py, synthetic numbers only."""

import json

import pytest

from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.hybrid import build_period_space, build_periods, retime_trucks
from tandem.plan.timing.local_search import (
    Move,
    admissible,
    apply_moves,
    cohorts,
    count_path,
    interpolation_error_distribution,
    main,
    neighbour_id,
    neighbours,
    single_moves,
    summarize,
)
from tests.test_d66_groups import _toy
from tests.test_d97_hybrid import MAX_AGE, YEARS


def _space(label="B"):
    periods = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, periods), BandRule.single(), tie_break="annual_km_desc")
    return groups, build_period_space(groups, periods, len(YEARS), label, c3_floor_in_b=False)


def _policy(groups):
    """Class 1 group: first two members in stage 1, the other two in stage 3. Class 2: both in stage 2."""
    g1, g2 = groups.groups
    return {g1.members[0]: 1, g1.members[1]: 1, g1.members[2]: 3, g1.members[3]: 3, g2.members[0]: 2, g2.members[1]: 2}


def test_cohorts_and_single_moves():
    groups, space = _space()
    pol = _policy(groups)
    co = cohorts(groups, pol)
    assert [(k, s, len(t)) for k, s, t in co] == [((1, 0), 1, 2), ((1, 0), 3, 2), ((2, 0), 2, 2)]
    moves = single_moves(groups, pol, space.num_stages)
    assert len(moves) == 6  # three cohorts, each one earlier and one later
    assert all(abs(m.to_stage - m.from_stage) == 1 for m in moves)


def test_moves_keep_oldest_first_and_the_space():
    groups, space = _space()
    pol = _policy(groups)
    assert admissible(space, groups, pol)
    cands, counts = neighbours(space, groups, pol, pairs_budget=0, seed=0)
    assert counts["single_moves_admissible"] == len(cands) <= 6
    for moves, cand in cands:
        assert len(moves) == 1
        assert admissible(space, groups, cand)
        assert cand != pol
        for k in range(space.num_stages):
            assert groups.is_oldest_first([v for v, s in cand.items() if s <= k])
    # moving a cohort past the last stage leaves space B (terminal condition), it is never a candidate
    last = Move((1, 0), 3, 6, tuple(v for v, s in pol.items() if s == 3 and v in groups.groups[0].members))
    assert not admissible(space, groups, apply_moves(pol, [last]))


def test_pairwise_moves_respect_the_budget_and_the_seed():
    groups, space = _space()
    pol = _policy(groups)
    all_pairs, c_all = neighbours(space, groups, pol, pairs_budget=10_000, seed=0)
    n_pairs = c_all["pairwise_admissible"]
    assert n_pairs > 2
    some, c_some = neighbours(space, groups, pol, pairs_budget=2, seed=3)
    assert c_some["pairwise_selected"] == 2
    again, _ = neighbours(space, groups, pol, pairs_budget=2, seed=3)
    assert [neighbour_id(m) for m, _ in some] == [neighbour_id(m) for m, _ in again]
    keys = [tuple(sorted(c.items())) for _, c in all_pairs]
    assert len(keys) == len(set(keys))  # no duplicate assignment
    with pytest.raises(ValueError):
        neighbours(space, groups, pol, pairs_budget=-1, seed=0)


def test_policy_outside_the_space_raises():
    groups, space = _space()
    pol = _policy(groups)
    pol[groups.groups[0].members[0]] = 4  # older truck after a younger one in the same group
    with pytest.raises(ValueError):
        neighbours(space, groups, pol, 0, 0)


def test_count_path_matches_the_assignment():
    groups, space = _space()
    path = count_path(groups, _policy(groups), space.num_stages)
    assert path == [(0, 0), (2, 0), (2, 2), (4, 2), (4, 2), (4, 2)]


def test_summary_finds_the_best_neighbour():
    ev = [{"id": "a", "cost_eur": 105.0}, {"id": "b", "cost_eur": 98.0}, {"id": "c", "cost_eur": None}]
    s = summarize(100.0, ev)
    assert s["evaluated"] == 3 and s["completed"] == 2 and s["failed"] == 1
    assert s["best_neighbour"] == "b" and s["best_minus_selected_eur"] == pytest.approx(-2.0)
    assert s["selected_is_local_optimum"] is False and s["cheaper_neighbours"] == 1
    assert summarize(100.0, ev[:1])["selected_is_local_optimum"] is True


def _fake_result():
    pt = lambda p, err, pct, verdict="below both thresholds": {  # noqa: E731
        "point": p,
        "exact_eur": 100.0,
        "interpolated_eur": 100.0 + err,
        "error_eur": err,
        "error_pct": pct,
        "verdict": verdict,
    }
    return {
        "run_id": "x",
        "grid_nodes": [],
        "interpolation_error": {
            "2030": {"points": [pt([1, 2], 1.0, 1.0), pt([3, 1], -3.0, 3.0)]},
            "2035": {"points": [pt([2, 2], 7.0, 7.0, "above a threshold")]},
        },
        "coarse_grid_error": {"2": {"2030": {"points": [pt([1, 1], 2.0, 2.0)]}}},
    }


def test_error_distribution_pools_every_point():
    d = interpolation_error_distribution(_fake_result())
    v = d["validation"]
    assert v["abs_pct"]["n"] == 3 and v["abs_pct"]["max"] == 7.0 and v["abs_pct"]["median"] == 3.0
    assert v["error_eur"]["min"] == -3.0
    assert v["above_a_threshold"] == 1
    assert set(v["by_stage"]) == {"2030", "2035"} and v["by_stage"]["2030"]["abs_pct"]["n"] == 2
    assert d["coarse_grid"]["2"]["abs_pct"]["n"] == 1
    assert interpolation_error_distribution({})["validation"]["abs_pct"] == {"n": 0}


def test_errors_only_needs_no_solver(tmp_path):
    run = tmp_path / "policy"
    run.mkdir()
    (run / "adp_result.json").write_text(json.dumps(_fake_result()), encoding="utf-8")
    assert main(["--policy-run", str(run), "--errors-only", "--out", str(tmp_path / "o")]) == 0
    out = json.loads((tmp_path / "o" / "interpolation_error_distribution.json").read_text(encoding="utf-8"))
    assert out["validation"]["abs_pct"]["n"] == 3


# --- code check 2026-11-18: partial moves and the errors folder -----------------------------------


def test_partial_moves_take_the_oldest_earlier_and_the_youngest_later():
    from tandem.plan.timing.local_search import cohorts as _cohorts

    groups, space = _space()
    pol = _policy(groups)
    whole = single_moves(groups, pol, space.num_stages)
    fine = single_moves(groups, pol, space.num_stages, (1, 2, 5))
    assert len(fine) > len(whole) and all(not m.partial for m in whole)
    by_cohort = {(k, s): t for k, s, t in _cohorts(groups, pol)}
    for m in fine:
        cohort = by_cohort[(m.group, m.from_stage)]
        if not m.partial:
            assert m.trucks == cohort
            continue
        assert 1 <= len(m.trucks) < len(cohort) and "_k" in m.label()
        assert m.trucks == (cohort[: len(m.trucks)] if m.to_stage < m.from_stage else cohort[-len(m.trucks) :])
    with pytest.raises(ValueError):
        single_moves(groups, pol, space.num_stages, (0,))
    coarse, _ = neighbours(space, groups, pol, pairs_budget=0, seed=0)
    cands, counts = neighbours(space, groups, pol, pairs_budget=0, seed=0, step_sizes=(1, 2, 5))
    assert len(cands) > len(coarse) and counts["step_sizes"] == [1, 2, 5]
    assert all(admissible(space, groups, cand) for _, cand in cands)


def test_errors_only_never_writes_into_the_policy_run(tmp_path):
    from tandem.plan.timing.local_search import errors_out_folder

    run = tmp_path / "runs" / "depot_b_adp_hybrid_stage_group_n3_b_quantile2"
    run.mkdir(parents=True)
    with pytest.raises(ValueError):
        errors_out_folder(run, run)
    with pytest.raises(ValueError):
        errors_out_folder(run, run / "sub")
    assert errors_out_folder(run, None).name == "depot_b_adp_hybrid_stage_group_n3_b_quantile2_errors"
    assert errors_out_folder(run, tmp_path / "x") == (tmp_path / "x").resolve()
