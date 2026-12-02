"""
D64, decided 2026-10-20: criterion of check M2 in the sampled case.

Since D65 (d), same day, the binding criterion of the sampled case is the local search, the D64
fields stay in the report as information. Original D64 text: M2 passes when the surrogate's predicted gap of the production set plus twice the surrogate's
leave-one-out MAE is below gap_threshold_eur (10,000 EUR) and the relative D8 threshold
(0.5 percent) holds. order_check reports `d64_bound_eur` and `d64_verdict` next to
`d8_verdict` of the production set, in sampled mode only. The relative threshold is applied
to the bound in percent of the production set's own cost (the D8 convention of rank_and_gap).
"""
import random

import pytest

from tests.test_d55_vehicle_order import _FakeEvaluator, _settings


def test_bound_is_predicted_gap_plus_twice_loo_mae():
    from tandem.plan.order_check import d64_bound

    assert d64_bound(8_655.363515526056, 1_043.3600836906942) == pytest.approx(10_742.08, abs=0.01)


def test_verdict_of_the_v2_0_depot_b_check_fails():
    """The figures of 2026-10-19_depot_b_check_vehicle_order_sampled_v2.0 (D64: not passed)."""
    from tandem.plan.order_check import d64_bound, d64_verdict

    bound = d64_bound(8_655.36, 1_043.36)
    own = 18_976_792.55
    assert d64_verdict(bound, 100.0 * bound / own, 0.5, 10_000.0) == "above a threshold"


def test_verdict_uses_both_thresholds():
    from tandem.plan.order_check import d64_verdict

    assert d64_verdict(9_000.0, 0.05, 0.5, 10_000.0) == "below both thresholds"
    assert d64_verdict(10_000.0, 0.05, 0.5, 10_000.0) == "above a threshold"  # strict, as d8_verdict
    assert d64_verdict(9_000.0, 0.6, 0.5, 10_000.0) == "above a threshold"


def _sampled_summary(tmp_path, noise):
    from tandem.plan.order_check import run_check

    rng = random.Random(7)
    n = 14
    km = [rng.uniform(1, 100) for _ in range(n)]
    weight = {f"bev{i}": rng.uniform(-50, 50) for i in range(n)}
    jitter = {}

    def cost(s):
        key = tuple(sorted(s))
        if key not in jitter:
            jitter[key] = rng.uniform(-noise, noise)
        return 5000.0 + sum(weight[v] for v in s) + jitter[key]

    ev = _FakeEvaluator(tmp_path, [1] * n, km, cost)
    ev._target = 6
    return run_check(ev, _settings(max_enumerated_sets=50, sample_size=40, gap_threshold_eur=30.0), None)


def test_sampled_run_reports_bound_and_verdict_next_to_d8(tmp_path):
    summary = _sampled_summary(tmp_path, noise=3.0)
    assert summary["mode"] == "sampled"
    sur, prod = summary["surrogate"], summary["production"]
    expected = sur["predicted_gap_production_eur"] + 2.0 * sur["loo_mae_eur"]
    assert sur["loo_mae_eur"] > 0.0
    assert sur["d64_bound_eur"] == pytest.approx(expected)
    assert prod["d64_bound_eur"] == pytest.approx(expected)
    assert prod["d64_bound_pct"] == pytest.approx(100.0 * expected / prod["cost_eur"])
    assert "d8_verdict" in prod and "d64_verdict" in prod
    want = "below both thresholds" if expected < 30.0 and prod["d64_bound_pct"] < 0.5 else "above a threshold"
    assert prod["d64_verdict"] == want


def test_large_surrogate_error_fails_the_check_even_with_a_small_measured_gap(tmp_path):
    summary = _sampled_summary(tmp_path, noise=40.0)
    prod = summary["production"]
    assert summary["surrogate"]["loo_mae_eur"] * 2.0 > 30.0
    assert prod["d64_verdict"] == "above a threshold"


def test_enumeration_reports_no_d64_fields(tmp_path):
    from tandem.plan.order_check import run_check

    km = [5.0, 9.0, 1.0, 7.0, 3.0, 8.0]
    weight = {f"bev{i}": w for i, w in enumerate([10.0, 1.0, 30.0, 2.0, 20.0, 50.0])}
    ev = _FakeEvaluator(tmp_path, [1, 1, 1, 1, 1, 2], km, lambda s: 1000.0 + sum(weight[v] for v in s))
    ev._target = 2
    summary = run_check(ev, _settings(), None)
    assert summary["mode"] == "enumeration"
    assert "d64_verdict" not in summary["production"] and summary["surrogate"] is None


def test_depot_b_sample_size_is_the_v2_1_setting():
    """configs/checks/vehicle_order_check.yaml: D64 had raised the sample to 200, D65 (d) set it
    back to the v2.0 sample of 60 and added the local search (tests/test_d65_local_search.py)."""
    from pathlib import Path

    import yaml

    block = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs/checks/vehicle_order_check.yaml")
                           .read_text(encoding="utf-8"))["vehicle_order_check"]
    assert block["sample_size"] == 60
    assert block["seed"] == 55  # same seed: the v2.0 sample
