"""
D65 (d), decided 2026-10-20: check M2 in the sampled case by local search.

In sampled mode tandem.plan.order_check additionally solves the full one-swap neighbourhood of
the PRODUCTION set: every set obtained by swapping exactly one chosen truck of the production
set against one truck of the candidate pool that is not in it. Fixed trucks (class 1 when the
target spills into class 2, forced replacements) never move, so the neighbourhood respects the
same rules as the sampled space. For Depot B that is 13 x 14 = 182 stage-1 solves.

Verdict D65 (the D8 staffel, strict as d8_verdict): passed if the best swap improves the
production set by less than gap_threshold_eur AND less than gap_threshold_pct of the production
set's own stage-1 cost. Otherwise not passed, and the best swap names what the greedy rule
misses. The random sample stays (sample_size 60, seed 55, reproduces v2.0), D64 stays as
information. The stage solver is mocked here (tests/test_d55_vehicle_order._FakeEvaluator).
"""
import math
from pathlib import Path

import pytest
import yaml

from tests.test_d55_vehicle_order import _FakeEvaluator, _settings

REPO = Path(__file__).resolve().parents[1]


# --- neighbourhood generation --------------------------------------------------------------------

def _space(fixed, pool, k):
    from tandem.plan.order_check import CandidateSpace
    return CandidateSpace(fixed=list(fixed), pool=list(pool), k=k)


def test_neighbourhood_size_is_k_times_pool_minus_k_and_has_no_duplicates():
    from tandem.plan.order_check import one_swap_neighbourhood, set_key

    pool = [f"bev{i}" for i in range(27)]
    space = _space([], pool, 13)
    prod = space.make(pool[:13])
    nb = one_swap_neighbourhood(space, prod)
    assert len(nb) == 13 * 14 == 182  # the Depot B figure of D65
    keys = [set_key(n["set"]) for n in nb]
    assert len(set(keys)) == len(keys)
    assert set_key(prod) not in keys


def test_every_neighbour_differs_by_one_swap_and_stays_in_the_space():
    from tandem.plan.order_check import one_swap_neighbourhood

    fixed = ["bev0", "bev1", "bev2"]
    pool = [f"bev{i}" for i in range(3, 11)]
    space = _space(fixed, pool, 3)
    prod = space.make(["bev4", "bev7", "bev9"])
    nb = one_swap_neighbourhood(space, prod)
    assert len(nb) == 3 * 5
    for n in nb:
        s = set(n["set"])
        assert space.contains(n["set"])
        assert set(fixed) <= s                       # fixed trucks never move
        assert set(prod) - s == {n["out"]} and s - set(prod) == {n["in"]}
        assert n["out"] in set(prod) - set(fixed) and n["in"] in set(pool) - set(prod)


def test_neighbourhood_rejects_a_production_set_outside_the_space():
    from tandem.plan.order_check import one_swap_neighbourhood

    space = _space(["bev0"], ["bev1", "bev2", "bev3"], 1)
    with pytest.raises(ValueError):
        one_swap_neighbourhood(space, ["bev1", "bev2"])  # bev0 missing


# --- verdict at the thresholds --------------------------------------------------------------------

def test_verdict_at_the_thresholds():
    from tandem.plan.order_check import d65_verdict

    assert d65_verdict(9_999.99, 0.1, 0.5, 10_000.0) == "passed"
    assert d65_verdict(10_000.0, 0.1, 0.5, 10_000.0) == "not passed"   # strict, as d8_verdict
    assert d65_verdict(10_000.01, 0.1, 0.5, 10_000.0) == "not passed"
    assert d65_verdict(5_000.0, 0.5, 0.5, 10_000.0) == "not passed"
    assert d65_verdict(5_000.0, 0.49, 0.5, 10_000.0) == "passed"
    assert d65_verdict(-250.0, -0.01, 0.5, 10_000.0) == "passed"       # no swap improves


# --- run_check with a mocked stage solver ---------------------------------------------------------

def _sampled(tmp_path, weight, classes, km, target, **kw):
    from tandem.plan.order_check import run_check

    ev = _FakeEvaluator(tmp_path, classes, km, lambda s: 100_000.0 + sum(weight[v] for v in s))
    ev._target = target
    settings = _settings(**{"max_enumerated_sets": 50, "sample_size": 20, "local_search": True, **kw})
    return ev, run_check(ev, settings, None)


def test_report_structure_and_a_passing_production_set(tmp_path):
    n = 14
    km = [float(n - i) for i in range(n)]               # production takes bev0..bev5 (highest km)
    weight = {f"bev{i}": float(i) for i in range(n)}     # and that is the optimum, every swap is worse
    ev, summary = _sampled(tmp_path, weight, [1] * n, km, 6)
    assert summary["mode"] == "sampled"
    ls = summary["local_search"]
    assert set(ls) >= {"neighbourhood_size", "solved", "failed", "best_swap", "n_improving", "d65_verdict"}
    assert set(ls["best_swap"]) >= {"out", "in", "cost_eur", "gain_eur", "gain_pct"}
    assert ls["neighbourhood_size"] == 6 * 8 and ls["solved"] == 48 and ls["failed"] == 0
    assert ls["n_improving"] == 0
    assert ls["best_swap"]["out"] == "bev5" and ls["best_swap"]["in"] == "bev6"
    assert ls["best_swap"]["gain_eur"] == pytest.approx(-1.0)
    assert ls["d65_verdict"] == "passed"
    assert summary["production"]["d65_verdict"] == "passed"
    assert "d64_verdict" in summary["production"]       # D64 stays as information
    assert summary["binding_verdict"] == "d65"


def test_a_swap_above_the_threshold_fails_and_is_named(tmp_path):
    n = 14
    km = [float(n - i) for i in range(n)]
    weight = {f"bev{i}": 0.0 for i in range(n)}
    weight["bev2"] = 12_000.0                            # a production truck that costs a lot
    weight["bev9"] = -500.0                              # the cheapest truck outside
    ev, summary = _sampled(tmp_path, weight, [1] * n, km, 6)
    ls = summary["local_search"]
    prod_cost = summary["production"]["cost_eur"]
    assert ls["best_swap"]["out"] == "bev2" and ls["best_swap"]["in"] == "bev9"
    assert ls["best_swap"]["gain_eur"] == pytest.approx(12_500.0)
    assert ls["best_swap"]["gain_pct"] == pytest.approx(100.0 * 12_500.0 / prod_cost)
    assert ls["n_improving"] == 8 + 5                    # bev2 out against any of the 8 outside,
                                                         # and any other production truck for bev9
    assert ls["d65_verdict"] == "not passed"


def test_class_rule_holds_in_the_neighbourhood(tmp_path):

    classes = [1, 1, 1] + [2] * 8
    km = [float(20 - i) for i in range(11)]
    weight = {f"bev{i}": float(i) for i in range(11)}
    ev, summary = _sampled(tmp_path, weight, classes, km, 5, max_enumerated_sets=10)
    assert summary["space"]["fixed"] == ["bev0", "bev1", "bev2"] and summary["space"]["k"] == 2
    ls = summary["local_search"]
    assert ls["neighbourhood_size"] == 2 * 6
    for key in ev.solved:
        assert {"bev0", "bev1", "bev2"} <= set(key.split("-"))


def test_failed_neighbours_are_counted_and_make_the_verdict_incomplete(tmp_path):
    from tandem.plan.order_check import run_check, set_key

    n = 10
    km = [float(n - i) for i in range(n)]
    weight = {f"bev{i}": float(i) for i in range(n)}

    class _Failing(_FakeEvaluator):
        def evaluate_many(self, sets, workers):
            out = super().evaluate_many(sets, workers)
            out.pop(set_key(["bev0", "bev1", "bev2", "bev9"]), None)
            return out

    ev = _Failing(tmp_path, [1] * n, km, lambda s: 100_000.0 + sum(weight[v] for v in s))
    ev._target = 4
    summary = run_check(ev, _settings(max_enumerated_sets=50, sample_size=5, local_search=True), None)
    ls = summary["local_search"]
    assert ls["failed"] == 1 and ls["solved"] == ls["neighbourhood_size"] - 1
    assert ls["d65_verdict"] == "incomplete"


def test_full_chain_other_set_is_the_cheapest_over_sample_and_neighbourhood(tmp_path):
    from tandem.plan.order_check import set_key

    n = 14
    km = [float(n - i) for i in range(n)]
    weight = {f"bev{i}": float(i) for i in range(n)}
    ev, summary = _sampled(tmp_path, weight, [1] * n, km, 6)
    prod = summary["production"]["set"]
    others = [r for r in summary["ranking"] if set_key(r["set"]) != set_key(prod)]
    cheapest = min(others, key=lambda r: r["cost_eur"])["set"]
    assert summary["full_chains"]["best_other"]["set"] == cheapest
    # the best neighbour (swap bev5 for bev6) is the cheapest other set here, the sample alone may miss it
    assert set(cheapest) == set(prod) - {"bev5"} | {"bev6"}


def test_switch_off_and_enumeration_mode_are_unaffected(tmp_path):
    from tandem.plan.order_check import run_check

    n = 14
    km = [float(n - i) for i in range(n)]
    weight = {f"bev{i}": float(i) for i in range(n)}
    for sub in ("off", "enum"):
        (tmp_path / sub).mkdir()
    ev = _FakeEvaluator(tmp_path / "off", [1] * n, km, lambda s: 100_000.0 + sum(weight[v] for v in s))
    ev._target = 6
    summary = run_check(ev, _settings(max_enumerated_sets=50, sample_size=20, local_search=False), None)
    assert summary["local_search"] is None and len(set(ev.solved)) <= 20 + 3

    km6 = [5.0, 9.0, 1.0, 7.0, 3.0, 8.0]
    w6 = {f"bev{i}": w for i, w in enumerate([10.0, 1.0, 30.0, 2.0, 20.0, 50.0])}
    ev = _FakeEvaluator(tmp_path / "enum", [1, 1, 1, 1, 1, 2], km6, lambda s: 1000.0 + sum(w6[v] for v in s))
    ev._target = 2
    summary = run_check(ev, _settings(local_search=True), None)
    assert summary["mode"] == "enumeration" and summary["local_search"] is None
    assert len(ev.solved) == math.comb(5, 2)
    assert "d65_verdict" not in summary["production"]


# --- config ---------------------------------------------------------------------------------------

def test_config_switch_and_v2_0_sample():
    block = yaml.safe_load((REPO / "configs/checks/vehicle_order_check.yaml")
                           .read_text(encoding="utf-8"))["vehicle_order_check"]
    assert block["local_search"] is True
    assert block["sample_size"] == 60 and block["seed"] == 55  # reproduces the v2.0 sample


def test_settings_require_the_switch(tmp_path):
    from tandem.plan.order_check import CheckSettings

    block = yaml.safe_load((REPO / "configs/checks/vehicle_order_check.yaml")
                           .read_text(encoding="utf-8"))["vehicle_order_check"]
    block.pop("local_search")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"vehicle_order_check": block}), encoding="utf-8")
    with pytest.raises(ValueError, match="local_search"):
        CheckSettings.from_chain([p])
