"""
Tests for the coupled-MILP prototype (docs/decisions.md D8,
src/tandem/plan/coupled_prototype.py). Pure-logic tests only - no REVOL-E-TION
solve here (that is exercised manually via the prototype's own run, see D8's
"Prototyp-Ergebnis"), just the schedule validation and comparison helpers a real
run depends on.
"""
import pytest

from tandem.plan.coupled_prototype import (
    CandidateSchedule,
    build_baseline_candidate,
    total_discounted_npv,
    validate_schedule,
)


class TestValidateSchedule:
    def test_accepts_valid_monotonic_schedule(self):
        candidate = CandidateSchedule(
            name="ok",
            stage_vehicle_ids={0: ["bev7", "bev14", "bev6"], 1: ["bev7", "bev14", "bev6", "bev4"]},
        )
        validate_schedule(candidate, feasible_ids={"bev7", "bev14", "bev6", "bev4"})

    def test_rejects_vehicle_outside_c2_feasible_set(self):
        candidate = CandidateSchedule(name="bad", stage_vehicle_ids={0: ["bev7", "bev3"]})
        with pytest.raises(ValueError, match="outside the C2-feasible"):
            validate_schedule(candidate, feasible_ids={"bev7", "bev14"})

    def test_rejects_non_monotonic_schedule(self):
        candidate = CandidateSchedule(
            name="bad",
            stage_vehicle_ids={0: ["bev7", "bev14"], 1: ["bev7"]},
        )
        with pytest.raises(ValueError, match="not monotonic"):
            validate_schedule(candidate, feasible_ids={"bev7", "bev14"})

    def test_equal_stage_is_monotonic(self):
        """Keeping exactly the same set stage-to-stage is valid (no growth required)."""
        candidate = CandidateSchedule(name="flat", stage_vehicle_ids={0: ["bev7"], 1: ["bev7"]})
        validate_schedule(candidate, feasible_ids={"bev7"})


class TestBuildBaselineCandidate:
    def test_matches_priority_order_exactly(self):
        """Must reproduce fleet_state.FleetState._priority_order's greedy choice
        exactly, or the "not worse than the interim heuristic" comparison in D8
        is not a fair one."""
        priority_order = ["bev7", "bev14", "bev6", "bev4", "bev1", "bev8", "bev16", "bev13", "bev10"]
        candidate = build_baseline_candidate(priority_order, stage_targets=[3, 6])

        assert candidate.stage_vehicle_ids[0] == ["bev7", "bev14", "bev6"]
        assert candidate.stage_vehicle_ids[1] == ["bev7", "bev14", "bev6", "bev4", "bev1", "bev8"]

    def test_is_monotonic_by_construction(self):
        priority_order = [f"bev{i}" for i in range(9)]
        candidate = build_baseline_candidate(priority_order, stage_targets=[2, 5, 9])
        validate_schedule(candidate, feasible_ids=set(priority_order))


class TestTotalDiscountedNpv:
    def test_sums_available_values(self):
        stage_results = {2025: {"npv_discounted": -100.0}, 2030: {"npv_discounted": -50.0}}
        assert total_discounted_npv(stage_results) == pytest.approx(-150.0)

    def test_skips_none_values(self):
        stage_results = {2025: {"npv_discounted": -100.0}, 2030: {"npv_discounted": None}}
        assert total_discounted_npv(stage_results) == pytest.approx(-100.0)

    def test_returns_none_if_nothing_available(self):
        assert total_discounted_npv({2025: {"npv_discounted": None}}) is None
