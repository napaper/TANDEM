"""
Tests for the surrogate fit of the stage cost over the electrified vehicle set.

The fit is the only part of path 2 that can be wrong quietly: if it silently
mis-recovers coefficients, the plan it picks is still a plan and nothing looks
broken. So the recovery of a known linear cost is asserted exactly, and the
out-of-sample error is asserted to be the thing that is reported rather than the
in-sample fit, which is always flattering.
"""

import pytest

from tandem.plan.surrogate import fit_stage_surrogate, out_of_sample_error

VEHICLES = ["bev1", "bev2", "bev3", "bev4", "bev5"]
TRUE_INTERCEPT = 1_000_000.0
TRUE_COEFFICIENTS = {"bev1": 10_000.0, "bev2": 12_000.0, "bev3": 9_000.0, "bev4": 15_000.0, "bev5": 11_000.0}


def synthetic_cost(vehicle_ids):
    return TRUE_INTERCEPT + sum(TRUE_COEFFICIENTS[v] for v in vehicle_ids)


ALL_TRIPLES = [
    ["bev1", "bev2", "bev3"],
    ["bev1", "bev2", "bev4"],
    ["bev1", "bev3", "bev5"],
    ["bev2", "bev4", "bev5"],
    ["bev3", "bev4", "bev5"],
    ["bev1", "bev4", "bev5"],
    ["bev2", "bev3", "bev4"],
    ["bev1", "bev2", "bev5"],
]


class TestFit:
    def test_recovers_a_known_linear_cost_on_unseen_sets(self):
        """If stage cost really were linear in the vehicle set, the surrogate would
        be exact. This checks the machinery, not the modeling assumption."""
        samples = [(ids, synthetic_cost(ids)) for ids in ALL_TRIPLES]
        fit = fit_stage_surrogate(samples, VEHICLES, 2025)

        unseen = ["bev2", "bev3", "bev5"]
        assert fit.predict(unseen) == pytest.approx(synthetic_cost(unseen), rel=1e-9)
        assert fit.r_squared == pytest.approx(1.0)

    def test_intercept_and_coefficients_are_only_identified_up_to_a_shift(self):
        """Every calibration set has the same size, so adding a constant to every
        coefficient and subtracting three times that from the intercept fits
        equally well. Only sums over a fixed-size set are identified, which is all
        the ranking needs. This is why the coefficients must not be quoted on their
        own as a per-vehicle cost."""
        samples = [(ids, synthetic_cost(ids)) for ids in ALL_TRIPLES]
        fit = fit_stage_surrogate(samples, VEHICLES, 2025)

        # Predictions are right even though the split between intercept and
        # coefficients need not match the generating values.
        for ids in ALL_TRIPLES:
            assert fit.predict(ids) == pytest.approx(synthetic_cost(ids), rel=1e-9)

    def test_ranking_is_preserved_even_when_levels_are_not(self):
        samples = [(ids, synthetic_cost(ids)) for ids in ALL_TRIPLES]
        fit = fit_stage_surrogate(samples, VEHICLES, 2025)

        candidates = [["bev1", "bev3", "bev5"], ["bev2", "bev4", "bev5"], ["bev1", "bev2", "bev3"]]
        by_fit = sorted(candidates, key=fit.predict)
        by_true = sorted(candidates, key=synthetic_cost)
        assert by_fit == by_true

    def test_empty_calibration_is_refused(self):
        with pytest.raises(ValueError):
            fit_stage_surrogate([], VEHICLES, 2025)


class TestOutOfSample:
    def test_reports_error_on_sets_the_fit_never_saw(self):
        samples = [(ids, synthetic_cost(ids)) for ids in ALL_TRIPLES[:5]]
        held_out = [(ids, synthetic_cost(ids)) for ids in ALL_TRIPLES[5:]]
        fit = fit_stage_surrogate(samples, VEHICLES, 2025)

        report = out_of_sample_error(fit, held_out)

        assert report["n_held_out"] == 3
        assert set(report) >= {"r_squared_out_of_sample", "mean_abs_error_eur", "max_abs_error_eur"}

    def test_no_held_out_sets_reports_nothing_rather_than_a_perfect_score(self):
        fit = fit_stage_surrogate([(ALL_TRIPLES[0], 1.0)], VEHICLES, 2025)
        assert out_of_sample_error(fit, []) == {}
