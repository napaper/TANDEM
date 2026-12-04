"""
Tests for the plan-space logic of the coupled search over electrification sets.

Only the parts that do not need a solver are tested here: set identity, the shape
of the enumerated plan space, and the subset rule that makes a plan monotonic.
The solver-facing parts are exercised by the run itself, which records its own
evidence in the internal run register.
"""

import math
from itertools import combinations

import pytest

from tandem.plan.coupled_search import STAGE_TARGETS, _set_key


class TestSetIdentity:
    def test_key_is_order_independent(self):
        """A stage's cost depends on which vehicles are electrified, not on the
        order they are listed in, so both orderings must share one cache entry
        instead of being solved twice."""
        assert _set_key(["bev7", "bev14", "bev6"]) == _set_key(["bev6", "bev7", "bev14"])

    def test_key_sorts_numerically_not_lexically(self):
        # "bev10" must not sort before "bev6" the way plain string sorting would.
        assert _set_key(["bev10", "bev6"]) == "bev6-bev10"

    def test_distinct_sets_get_distinct_keys(self):
        assert _set_key(["bev1", "bev2"]) != _set_key(["bev1", "bev3"])


class TestPlanSpace:
    FEASIBLE = ["bev7", "bev14", "bev6", "bev4", "bev1", "bev8", "bev16", "bev13", "bev10"]

    def test_the_reduced_case_has_1680_plans(self):
        """The number the search claims to enumerate in full. If the reduced case
        ever changes shape, this fails rather than the report quietly describing a
        different space than the one that was solved."""
        first, second = STAGE_TARGETS
        n = len(self.FEASIBLE)
        plans = [
            (s1, s2)
            for s1 in combinations(self.FEASIBLE, first)
            for s2 in combinations(self.FEASIBLE, second)
            if set(s1).issubset(set(s2))
        ]
        assert len(plans) == 1680
        assert len(plans) == math.comb(n, first) * math.comb(n - first, second - first)

    def test_separable_enumeration_costs_far_fewer_solves_than_plans(self):
        """168 solves cover 1680 plans, which is the whole reason a full
        enumeration is affordable at all."""
        first, second = STAGE_TARGETS
        n = len(self.FEASIBLE)
        distinct_solves = math.comb(n, first) + math.comb(n, second)
        assert distinct_solves == 168
        assert distinct_solves < 1680 / 9

    def test_a_plan_must_be_monotonic(self):
        """Once electrified, a vehicle stays electrified (decision D8), so
        a stage-1 set that is not a subset of the stage-2 set is not a plan."""
        s1 = {"bev7", "bev14", "bev6"}
        assert s1.issubset({"bev7", "bev14", "bev6", "bev4", "bev1", "bev8"})
        assert not s1.issubset({"bev7", "bev14", "bev4", "bev1", "bev8", "bev16"})

    @pytest.mark.parametrize("target", STAGE_TARGETS)
    def test_targets_fit_inside_the_feasible_set(self, target):
        assert target <= len(self.FEASIBLE)
