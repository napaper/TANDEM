"""D66 / D85: admissible states and actions of the timing decision, spaces A and B. Pure, no solver.

A: the age rule (D80 a) is the latest moment, the C3 ramp stays the floor. B: a due diesel may be
renewed as a diesel, terminal condition every truck in scope BET in the last stage. Whether the C3
floor also binds in B is open (decision D87), so the tests run B both ways."""

import itertools

import pytest

from tests.d66_support import depot_trucks, load_fixture, num_stages
from tests.test_d66_groups import _toy
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.space import build_space

DEPOTS = ("depot_a", "depot_b")
RULES = {"single": BandRule.single(), "quantile2": BandRule.quantile(2), "per_truck": BandRule.per_truck()}


def _toy_groups():
    return build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")


def _brute_states(space, t):
    ranges = [range(lo, hi + 1) for lo, hi in zip(space.lower(t), space.upper())]
    return [n for n in itertools.product(*ranges) if space.is_state(t, n)]


def test_c3_floor_flag_in_b_has_no_default():
    with pytest.raises(TypeError):
        build_space(_toy_groups(), 3, "B")  # noqa
    with pytest.raises(ValueError):
        build_space(_toy_groups(), 3, "C", c3_floor_in_b=False)


def test_toy_sizes_by_hand():
    a = build_space(_toy_groups(), 3, "A", c3_floor_in_b=False)
    assert a.c3_floor == (2, 4, 6)
    assert [a.count_states(t) for t in range(3)] == [12, 3, 1]
    b = build_space(_toy_groups(), 3, "B", c3_floor_in_b=False)
    assert [b.count_states(t) for t in range(3)] == [15, 15, 1]
    bf = build_space(_toy_groups(), 3, "B", c3_floor_in_b=True)
    assert [bf.count_states(t) for t in range(3)] == [12, 6, 1]
    assert a.count_transitions(1) == 27
    assert a.count_paths() == 27


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
def test_counts_match_enumeration_toy(mode, floor):
    s = build_space(_toy_groups(), 3, mode, c3_floor_in_b=floor)
    for t in range(3):
        states = _brute_states(s, t)
        assert s.count_states(t) == len(states) == len(list(s.iter_states(t)))
    for t in range(1, 3):
        pairs = sum(1 for p in s.iter_states(t - 1) for _ in s.iter_actions(t, p))
        assert s.count_transitions(t) == pairs
    paths = sum(1 for _ in _iter_paths(s))
    assert s.count_paths() == paths


def _iter_paths(space):
    def rec(t, prev, acc):
        if t == space.num_stages:
            yield tuple(acc)
            return
        succ = space.iter_states(0) if t == 0 else space.iter_actions(t, prev)
        for n in succ:
            yield from rec(t + 1, n, acc + [n])

    yield from rec(0, None, [])


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
def test_counts_match_enumeration_depot_a(mode, floor):
    gs = build_groups(depot_trucks("depot_a"), BandRule.quantile(2), tie_break="vehicle_number")
    s = build_space(gs, num_stages(), mode, c3_floor_in_b=floor)
    for t in range(num_stages()):
        assert s.count_states(t) == len(_brute_states(s, t))
    for t in (1, 2):
        pairs = sum(1 for p in s.iter_states(t - 1) for _ in s.iter_actions(t, p))
        assert s.count_transitions(t) == pairs


def test_actions_are_monotone_and_decreasing_paths_rejected():
    s = build_space(_toy_groups(), 3, "B", c3_floor_in_b=False)
    for prev in s.iter_states(0):
        for n in s.iter_actions(1, prev):
            assert all(b >= a for a, b in zip(prev, n))
            assert s.is_state(1, n)
    assert not s.contains_path([(2, 1), (1, 1), (4, 2)])
    assert s.contains_path([(0, 0), (1, 1), (4, 2)])
    assert not s.contains_path([(0, 0), (1, 1), (3, 2)])  # terminal condition of B


def test_a_needs_due_trucks():
    a = build_space(_toy_groups(), 3, "A", c3_floor_in_b=False)
    assert a.lower(1) == (2, 2)
    assert not a.is_state(1, (1, 2))
    assert a.due_vehicles(1) == ("bev2", "bev3", "bev4", "bev5")


@pytest.mark.parametrize("depot", DEPOTS)
@pytest.mark.parametrize("rule", ["single", "quantile2"])
def test_a_is_subset_of_b(depot, rule):
    gs = build_groups(depot_trucks(depot), RULES[rule], tie_break="vehicle_number")
    a = build_space(gs, num_stages(), "A", c3_floor_in_b=False)
    for floor in (False, True):
        b = build_space(gs, num_stages(), "B", c3_floor_in_b=floor)
        for t in range(num_stages()):
            assert all(b.is_state(t, n) for n in a.iter_states(t))
            assert a.count_states(t) <= b.count_states(t)
            if t >= 1:
                assert a.count_transitions(t) <= b.count_transitions(t)


def test_a_is_subset_of_b_per_truck_depot_a():
    gs = build_groups(depot_trucks("depot_a"), BandRule.per_truck(), tie_break="vehicle_number")
    a = build_space(gs, num_stages(), "A", c3_floor_in_b=False)
    b = build_space(gs, num_stages(), "B", c3_floor_in_b=True)
    for t in range(num_stages()):
        assert all(b.is_state(t, n) for n in a.iter_states(t))


@pytest.mark.parametrize("depot", DEPOTS)
@pytest.mark.parametrize("rule", list(RULES))
def test_reference_path_v3_1_lies_in_a_and_b(depot, rule):
    data = load_fixture()["depots"][depot]
    gs = build_groups(depot_trucks(depot), RULES[rule], tie_break="vehicle_number")
    path = [gs.counts_for_vehicles(set(data["bet_by_stage"][str(y)])) for y in data["years"]]
    assert [sum(n) for n in path] == [len(data["bet_by_stage"][str(y)]) for y in data["years"]]
    for mode, floor in (("A", False), ("B", False), ("B", True)):
        s = build_space(gs, num_stages(), mode, c3_floor_in_b=floor)
        assert s.contains_path(path), (mode, floor)


@pytest.mark.parametrize("depot", DEPOTS)
def test_reference_ramp_counts(depot):
    """The v3.1 ramp as recorded in the internal run register: Depot A 2/5/11, Depot B 13/54/79 (then flat)."""
    data = load_fixture()["depots"][depot]
    counts = [len(data["bet_by_stage"][str(y)]) for y in data["years"]]
    expected = {"depot_a": [2, 5, 11, 11, 11, 11], "depot_b": [13, 54, 79, 79, 79, 79]}[depot]
    assert counts == expected


@pytest.mark.parametrize("depot", DEPOTS)
def test_a_has_no_freedom_from_the_third_stage(depot):
    """With the KBA start ages every original diesel is due by stage index 2 (2035), so A has a
    single state from there on (D85 Befund)."""
    gs = build_groups(depot_trucks(depot), BandRule.quantile(2), tie_break="vehicle_number")
    a = build_space(gs, num_stages(), "A", c3_floor_in_b=False)
    assert [a.count_states(t) for t in range(2, num_stages())] == [1] * (num_stages() - 2)
    assert a.count_states(0) > 1 and a.count_states(1) > 1


def test_lp_counts_report_is_consistent():
    gs = build_groups(depot_trucks("depot_a"), BandRule.quantile(2), tie_break="vehicle_number")
    s = build_space(gs, num_stages(), "A", c3_floor_in_b=False)
    rep = s.lp_counts()
    assert rep["states_per_stage"] == [s.count_states(t) for t in range(num_stages())]
    assert rep["lp_per_state"] == sum(rep["states_per_stage"])
    assert rep["lp_per_transition"] == rep["states_per_stage"][0] + sum(
        s.count_transitions(t) for t in range(1, num_stages())
    )
    assert rep["paths"] == s.count_paths()
