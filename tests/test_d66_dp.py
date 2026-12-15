"""D66 / D85 / D87: the exact backward DP over the decision spaces, the forward recomputation of a
policy and the Markov check of D87 (6). Pure, no solver: the stage costs are synthetic functions of
the toy fleet of tests/test_d66_groups.py, never model values."""

import itertools
import math

import pytest

from tests.test_d66_groups import _toy
from tandem.plan.timing.dp import (
    DPResult,
    backward_dp,
    brute_force,
    evaluate_states,
    markov_check,
    markov_sample,
    markov_spread,
    path_cost,
    recompute_path,
)
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.space import build_space

SPACES = [("A", False), ("B", False), ("B", True)]


def _groups(rule=None):
    return build_groups(_toy(), rule or BandRule.single(), tie_break="annual_km_desc")


def _synthetic_cost(t, n):
    """A synthetic stage cost with interior optima, so that neither 'all early' nor 'all late' wins.
    Not a model value."""
    a, b = n
    return (3.0 - t) * a + 1.7 * (a - 2 * t) ** 2 + 0.9 * (b - t) ** 2 + 0.3 * a * b + 0.01 * t * (a + 3 * b)


def _costs(space, fn=_synthetic_cost):
    return [{n: fn(t, n) for n in space.iter_states(t)} for t in range(space.num_stages)]


@pytest.mark.parametrize("mode,floor", SPACES)
def test_dp_equals_brute_force_on_the_toy(mode, floor):
    space = build_space(_groups(), 3, mode, c3_floor_in_b=floor)
    costs = _costs(space)
    dp = backward_dp(space, costs)
    bf_value, bf_paths = brute_force(space, costs)
    assert isinstance(dp, DPResult)
    assert dp.value == pytest.approx(bf_value, abs=1e-9)
    assert dp.path in bf_paths
    assert space.contains_path(dp.path)
    assert path_cost(costs, dp.path) == pytest.approx(dp.value, abs=1e-9)


@pytest.mark.parametrize("mode,floor", SPACES)
def test_dp_equals_brute_force_with_two_bands(mode, floor):
    space = build_space(_groups(BandRule.quantile(2)), 3, mode, c3_floor_in_b=floor)

    def fn(t, n):
        return sum((x - (t + 1) * (i + 1) / 2.0) ** 2 * (1.0 + 0.3 * i) for i, x in enumerate(n)) - 0.5 * t * n[0]

    costs = _costs(space, fn)
    dp = backward_dp(space, costs)
    bf_value, bf_paths = brute_force(space, costs)
    assert dp.value == pytest.approx(bf_value, abs=1e-9)
    assert dp.path in bf_paths


def test_value_function_is_the_cost_to_go():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    costs = _costs(space)
    dp = backward_dp(space, costs)
    last = space.num_stages - 1
    for n, v in dp.value_function[last].items():
        assert v == costs[last][n]
    for t in range(last):
        for n, v in dp.value_function[t].items():
            best = min(dp.value_function[t + 1][m] for m in space.iter_actions(t + 1, n))
            assert v == pytest.approx(costs[t][n] + best)
    assert dp.value == min(dp.value_function[0].values())


def test_infeasible_states_are_avoided_and_counted():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    costs = _costs(space)
    free = backward_dp(space, costs)
    blocked = free.path[1]
    costs[1][blocked] = math.inf  # e.g. the stage LP of this state is infeasible
    dp = backward_dp(space, costs)
    assert blocked not in dp.path
    assert dp.infeasible_states == [0, 1, 0]
    bf_value, _ = brute_force(space, costs)
    assert dp.value == pytest.approx(bf_value)


def test_every_state_needs_a_cost():
    space = build_space(_groups(), 3, "A", c3_floor_in_b=False)
    costs = _costs(space)
    costs[0].pop(next(iter(costs[0])))
    with pytest.raises(ValueError, match="no stage cost"):
        backward_dp(space, costs)


def test_no_feasible_path_raises():
    space = build_space(_groups(), 3, "A", c3_floor_in_b=False)
    costs = _costs(space)
    costs[2] = {n: math.inf for n in costs[2]}
    with pytest.raises(ValueError, match="no feasible path"):
        backward_dp(space, costs)


def test_ties_are_broken_deterministically():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    flat = [{n: 1.0 for n in space.iter_states(t)} for t in range(3)]
    dp = backward_dp(space, flat)
    # all paths cost the same: the lexicographically smallest state wins in every stage
    assert dp.path == (min(space.iter_states(0)), min(space.iter_actions(1, min(space.iter_states(0)))), space.upper())
    assert backward_dp(space, flat).path == dp.path


# --- evaluation of all states and recomputation ---------------------------------------------


class ToyStageModel:
    """A toy 'stage LP': cost of a state given what the previous stage hands over. `coupling` 0 is a
    Markov stage cost (independent of the inheritance), > 0 makes it depend on the predecessor."""

    def __init__(self, coupling=0.0):
        self.coupling = coupling
        self.calls = []

    def outputs(self, t, n):
        return {"installed": float(sum(n)) + t}

    def cost(self, t, n, inheritance):
        inherited = 0.0 if inheritance is None else inheritance["installed"]
        return _synthetic_cost(t, n) + self.coupling * abs(sum(n) - inherited)

    def evaluate_batch(self, requests):
        out = []
        for t, n, inh in requests:
            self.calls.append((t, n))
            out.append((self.cost(t, n, inh), self.outputs(t, n)))
        return out


def _reference_inheritance(model, path):
    """Fixed inheritance per stage (D87 (6) a): the outputs of a reference path, None in stage 0."""
    return [None] + [model.outputs(t, n) for t, n in enumerate(path[:-1])]


def test_evaluate_states_covers_every_state_once():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    model = ToyStageModel()
    ref = [(2, 0), (3, 2), (4, 2)]
    costs, outputs = evaluate_states(space, model.evaluate_batch, _reference_inheritance(model, ref))
    assert [len(c) for c in costs] == [space.count_states(t) for t in range(3)]
    assert len(model.calls) == sum(space.count_states(t) for t in range(3))
    assert outputs[1][(3, 2)] == model.outputs(1, (3, 2))


def test_recomputation_equals_dp_value_for_a_markov_toy():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    model = ToyStageModel(coupling=0.0)
    ref = [(2, 0), (3, 2), (4, 2)]
    costs, _ = evaluate_states(space, model.evaluate_batch, _reference_inheritance(model, ref))
    dp = backward_dp(space, costs)

    def chain(path):  # the exact chain: every stage inherits from its own predecessor on the path
        inh, out = None, []
        for t, n in enumerate(path):
            out.append(model.cost(t, n, inh))
            inh = model.outputs(t, n)
        return out

    rec = recompute_path(dp, chain)
    assert rec["recomputed_value"] == pytest.approx(dp.value, abs=1e-9)
    assert rec["gap"] == pytest.approx(0.0, abs=1e-9)
    assert rec["cost_by_stage"] == pytest.approx([costs[t][n] for t, n in enumerate(dp.path)])


def test_recomputation_shows_the_gap_of_a_coupled_toy():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    model = ToyStageModel(coupling=5.0)
    ref = [(4, 2), (4, 2), (4, 2)]
    costs, _ = evaluate_states(space, model.evaluate_batch, _reference_inheritance(model, ref))
    dp = backward_dp(space, costs)

    def chain(path):
        inh, out = None, []
        for t, n in enumerate(path):
            out.append(model.cost(t, n, inh))
            inh = model.outputs(t, n)
        return out

    rec = recompute_path(dp, chain)
    assert rec["gap"] == pytest.approx(rec["recomputed_value"] - dp.value)
    assert rec["gap"] != pytest.approx(0.0)


# --- Markov check, D87 (6) ------------------------------------------------------------------


def test_markov_spread_uses_the_d8_staffel():
    ok = markov_spread(
        {(0, 0): 100_000.0, (1, 0): 100_100.0}, reference_cost=100_000.0, threshold_eur=10_000.0, threshold_pct=0.5
    )
    assert ok["spread_eur"] == pytest.approx(100.0)
    assert ok["spread_pct"] == pytest.approx(0.1)
    assert ok["verdict"] == "below both thresholds"
    bad = markov_spread(
        {(0, 0): 100_000.0, (1, 0): 101_000.0}, reference_cost=100_000.0, threshold_eur=10_000.0, threshold_pct=0.5
    )
    assert bad["verdict"] == "above a threshold"
    none = markov_spread({(0, 0): math.inf}, reference_cost=1.0, threshold_eur=1.0, threshold_pct=1.0)
    assert none["verdict"] == "not evaluable"


def test_markov_sample_contains_the_policy_and_is_seeded():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    path = ((2, 0), (3, 2), (4, 2))
    s1 = markov_sample(space, path, extra_per_stage=3, seed=7)
    s2 = markov_sample(space, path, extra_per_stage=3, seed=7)
    assert s1 == s2
    assert 0 not in s1  # stage 0 has no predecessor
    for t in (1, 2):
        assert path[t] in s1[t]
        assert len(set(s1[t])) == len(s1[t])
        assert all(space.is_state(t, n) for n in s1[t])


def _toy_markov(coupling):
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    model = ToyStageModel(coupling=coupling)
    ref = [(2, 0), (3, 2), (4, 2)]
    costs, outputs = evaluate_states(space, model.evaluate_batch, _reference_inheritance(model, ref))
    dp = backward_dp(space, costs)
    sample = markov_sample(space, dp.path, extra_per_stage=2, seed=1)
    return markov_check(space, costs, outputs, sample, model.evaluate_batch, threshold_eur=0.5, threshold_pct=1e-6)


def test_markov_check_passes_a_markov_toy():
    rep = _toy_markov(0.0)
    assert rep["verdict"] == "below both thresholds"
    assert rep["states_checked"] >= 2
    for entry in rep["states"]:
        assert entry["spread_eur"] == pytest.approx(0.0)
        assert entry["n_predecessors"] >= 1


def test_markov_check_flags_a_coupled_toy():
    rep = _toy_markov(5.0)
    assert rep["verdict"] == "above a threshold"
    assert max(e["spread_eur"] for e in rep["states"]) > 0.5


def test_markov_check_caps_predecessors_and_keeps_the_policy_one():
    space = build_space(_groups(), 3, "B", c3_floor_in_b=False)
    model = ToyStageModel(coupling=1.0)
    ref = [(2, 0), (3, 2), (4, 2)]
    costs, outputs = evaluate_states(space, model.evaluate_batch, _reference_inheritance(model, ref))
    dp = backward_dp(space, costs)
    sample = {2: [dp.path[2]]}
    rep = markov_check(
        space,
        costs,
        outputs,
        sample,
        model.evaluate_batch,
        threshold_eur=1.0,
        threshold_pct=1.0,
        max_predecessors=2,
        seed=3,
        policy=dp.path,
    )
    entry = rep["states"][0]
    assert entry["n_predecessors"] == 2
    assert list(dp.path[1]) in [list(p) for p in entry["predecessors"]]
    all_preds = [p for p in space.iter_states(1) if all(a <= b for a, b in zip(p, dp.path[2]))]
    assert entry["n_predecessors_total"] == len(all_preds)


def test_brute_force_enumerates_every_path():
    space = build_space(_groups(), 3, "A", c3_floor_in_b=False)
    costs = _costs(space)
    _, paths = brute_force(space, costs, return_all=True)
    assert len(paths) == space.count_paths()
    assert len(set(paths)) == len(paths)
    assert all(space.contains_path(p) for p in paths)
    assert len(list(itertools.islice(paths, 3))) == 3
