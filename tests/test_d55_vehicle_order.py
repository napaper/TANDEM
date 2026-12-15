"""D55 (a), decided 2026-10-19: which trucks are electrified first.

Before D55 the production picked the trucks of each stage by C2 margin
(fleet_state.FleetState._priority_order). D8-R2 measured that this order is near-worst once
diesel enters the plan costs (rank 1679 of 1680). D55 (a): pick by the diesel cost a truck
saves in that stage (fuel plus maintenance, D41 discounting, plus the ICET capital of D54),
within C2 and the D37 class rules (class 1 before class 2). Ties by C2 margin, then by
vehicle number. Switch fleet_replacement.priority: 'diesel_savings' (configs/base.yaml) or
'c2_margin' (the v1.0 order, bit-identical).

Checks:
1. Order criterion on synthetic fleets, class rule, ties, override, missing savings.
2. 'c2_margin' (and the dataclass default) is bit-identical to the order before D55, stage by
   stage, on random fleets. The count per stage never depends on the rule.
3. The savings per truck are the D41 / D54 accounting of one truck on ICET in one stage.
4. Config: base.yaml sets diesel_savings, a v1.0 snapshot without the key stays c2_margin,
   unknown values are rejected.
5. The M2 check (tandem.plan.order_check): candidate space, sampling, linear surrogate,
   rank and gap.
"""

from __future__ import annotations

import math
import re
import random
from pathlib import Path

import pytest
import yaml

from tandem.plan.config_loader import FleetReplacementConfig, MultiStageConfig
from tandem.plan.fleet_state import (
    BET,
    ICET,
    PRIORITY_RULES,
    FleetState,
    VehicleScore,
    forced_electrification_target,
)

REPO = Path(__file__).resolve().parents[1]


def _base_run(depot):
    """Base run of a depot (D69 a: Depot B is depot_b_charger_50kw), from scripts/run_variant.BASE_RUN."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_variant_base", REPO / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BASE_RUN[depot]


def _score(vid, margin, cls=None, excluded=False):
    return VehicleScore(
        vehicle_id=vid,
        range_feasible_day_frac=1.0,
        charge_feasible_day_frac=1.0,
        infeasible_day_frac=0.0,
        excluded=excluded,
        range_margin=margin,
        charge_margin=margin,
        electrification_class=cls,
    )


def _old_order(scores, scope):
    """The order exactly as fleet_state built it before D55, restated for the bit-identity check."""

    def in_scope(s):
        if scope == "none":
            return False
        if scope == "public":
            return s.electrification_class in (1, 2)
        return not s.excluded

    order = sorted(
        (s.vehicle_id for s in scores if in_scope(s)),
        key=lambda vid: next(x for x in scores if x.vehicle_id == vid).priority_margin,
        reverse=True,
    )
    if scope == "public":
        order = sorted(order, key=lambda vid: next(x for x in scores if x.vehicle_id == vid).electrification_class)
    return order


# --- 1. the order criterion -------------------------------------------------------------------


class TestDieselSavingsOrder:
    # margin order bev0 > bev1 > bev2 > bev3 > bev4, savings order the reverse
    SCORES = [_score(f"bev{i}", 1.0 - 0.1 * i, cls=1) for i in range(5)]
    SAVINGS = {0: {f"bev{i}": 1000.0 * (i + 1) for i in range(5)}}

    def _state(self, scores=None, scope="public", priority="diesel_savings", savings=None, age=2):
        state = FleetState(
            scores or self.SCORES, icet_max_age_stages=age, bet_max_age_stages=2, scope=scope, priority=priority
        )
        if priority == "diesel_savings":
            state.set_diesel_savings(savings or self.SAVINGS)
        return state

    def test_highest_saving_first(self):
        state = self._state()
        snap = state.advance_stage(0, 2)
        assert {v for v, p in snap.items() if p == BET} == {"bev4", "bev3"}

    def test_c2_margin_takes_the_old_pick(self):
        state = self._state(priority="c2_margin")
        snap = state.advance_stage(0, 2)
        assert {v for v, p in snap.items() if p == BET} == {"bev0", "bev1"}

    def test_class_1_before_class_2_whatever_the_saving(self):
        scores = [
            _score("bev0", 0.9, cls=1),
            _score("bev1", 0.8, cls=2),
            _score("bev2", 0.7, cls=2),
            _score("bev3", 0.6, cls=1),
            _score("bev4", 0.5, cls=3),
        ]
        savings = {0: {"bev0": 1.0, "bev1": 9.0, "bev2": 8.0, "bev3": 2.0, "bev4": 99.0}}
        state = self._state(scores=scores, savings=savings)
        assert state.stage_order(0) == ["bev3", "bev0", "bev1", "bev2"]
        snap = state.advance_stage(0, 3)
        assert {v for v, p in snap.items() if p == BET} == {"bev0", "bev3", "bev1"}
        assert snap["bev4"] == ICET  # class 3 never, also not with the largest saving

    def test_depot_scope_ignores_the_classes_and_keeps_the_c2_mask(self):
        scores = [_score("bev0", 0.9), _score("bev1", 0.8, excluded=True), _score("bev2", 0.1)]
        state = self._state(scores=scores, scope="depot", savings={0: {"bev0": 1.0, "bev1": 50.0, "bev2": 5.0}})
        assert state.stage_order(0) == ["bev2", "bev0"]

    def test_ties_by_margin_then_vehicle_number(self):
        scores = [
            _score("bev10", 0.5, cls=1),
            _score("bev2", 0.5, cls=1),
            _score("bev3", 0.9, cls=1),
            _score("bev1", 0.1, cls=1),
        ]
        savings = {0: {"bev10": 7.0, "bev2": 7.0, "bev3": 7.0, "bev1": 8.0}}
        state = self._state(scores=scores, savings=savings)
        assert state.stage_order(0) == ["bev1", "bev3", "bev2", "bev10"]

    def test_nan_margin_sorts_last_among_ties(self):
        scores = [_score("bev0", float("nan"), cls=1), _score("bev1", 0.2, cls=1)]
        state = self._state(scores=scores, savings={0: {"bev0": 1.0, "bev1": 1.0}})
        assert state.stage_order(0) == ["bev1", "bev0"]

    def test_order_is_read_per_stage(self):
        savings = {0: {f"bev{i}": float(i) for i in range(5)}, 1: {f"bev{i}": float(-i) for i in range(5)}}
        state = self._state(savings=savings, age=3)
        state.advance_stage(0, 1)
        snap = state.advance_stage(1, 2)
        assert {v for v, p in snap.items() if p == BET} == {"bev4", "bev0"}

    def test_missing_savings_raise_instead_of_falling_back(self):
        state = FleetState(
            self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public", priority="diesel_savings"
        )
        with pytest.raises(ValueError, match="D55"):
            state.advance_stage(0, 2)

    def test_no_choice_needs_no_savings(self):
        state = FleetState(
            self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public", priority="diesel_savings"
        )
        state.advance_stage(0, 0)  # nothing to pick, nothing to rank
        snap = state.advance_stage(1, 5)  # age replacement only
        assert all(p == BET for p in snap.values())

    def test_savings_must_cover_the_scope(self):
        state = FleetState(
            self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, scope="public", priority="diesel_savings"
        )
        with pytest.raises(ValueError, match="bev4"):
            state.set_diesel_savings({0: {f"bev{i}": 1.0 for i in range(4)}})
        with pytest.raises(ValueError, match="finite"):
            state.set_diesel_savings({0: {**{f"bev{i}": 1.0 for i in range(4)}, "bev4": float("nan")}})

    def test_stage1_override_still_wins(self):
        state = self._state()
        state.set_stage1_electrification(["bev0", "bev2"])
        snap = state.advance_stage(0, 2)
        assert {v for v, p in snap.items() if p == BET} == {"bev0", "bev2"}

    def test_unknown_rule_is_rejected(self):
        assert PRIORITY_RULES == ("c2_margin", "diesel_savings")
        with pytest.raises(ValueError, match="priority"):
            FleetState(self.SCORES, icet_max_age_stages=2, bet_max_age_stages=2, priority="km")


# --- 2. c2_margin is the old behaviour, bit for bit; the count never depends on the rule ------


def _random_fleet(rng, n, scope):
    scores = []
    for i in range(n):
        margin = rng.choice([rng.random(), 0.5, float(rng.randint(0, 3))])  # with ties
        cls = rng.choice([1, 2, 3]) if scope == "public" else None
        scores.append(_score(f"bev{i}", margin, cls=cls, excluded=rng.random() < 0.3))
    rng.shuffle(scores)
    return scores


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("scope", ["depot", "public"])
def test_c2_margin_is_bit_identical_to_the_order_before_d55(seed, scope):
    rng = random.Random(seed)
    scores = _random_fleet(rng, rng.randint(3, 30), scope)
    default = FleetState(scores, icet_max_age_stages=rng.randint(1, 4), bet_max_age_stages=2, scope=scope)
    explicit = FleetState(
        scores, icet_max_age_stages=default.icet_max_age_stages, bet_max_age_stages=2, scope=scope, priority="c2_margin"
    )
    assert default.priority == "c2_margin"
    assert default._priority_order == explicit._priority_order == _old_order(scores, scope)
    assert default.stage_order(0) == _old_order(scores, scope)
    for stage in range(6):
        target = forced_electrification_target(stage, 6, default.electrifiable_count)
        try:
            a = default.advance_stage(stage, target)
        except ValueError:
            with pytest.raises(ValueError):
                explicit.advance_stage(stage, target)
            break
        assert explicit.advance_stage(stage, target) == a


@pytest.mark.parametrize("seed", range(25))
def test_the_rule_changes_which_trucks_never_how_many(seed):
    rng = random.Random(seed)
    scores = _random_fleet(rng, rng.randint(3, 30), "public")
    age = rng.randint(2, 4)
    margin = FleetState(scores, icet_max_age_stages=age, bet_max_age_stages=2, scope="public")
    diesel = FleetState(
        scores, icet_max_age_stages=age, bet_max_age_stages=2, scope="public", priority="diesel_savings"
    )
    diesel.set_diesel_savings({i: {s.vehicle_id: rng.random() * 1e5 for s in scores} for i in range(6)})
    for stage in range(6):
        target = forced_electrification_target(stage, 6, margin.electrifiable_count)
        a, b = margin.advance_stage(stage, target), diesel.advance_stage(stage, target)
        assert sum(p == BET for p in a.values()) == sum(p == BET for p in b.values())
        assert (
            margin.class_report(stage)["class_1"]["electrified"] == diesel.class_report(stage)["class_1"]["electrified"]
        )


# --- 3. the savings are the D41 / D54 accounting of one truck ---------------------------------


def test_saving_of_one_truck_is_the_series_accounting():
    from tandem.plan.diesel_opex import (
        diesel_opex_split_present_value,
        diesel_savings_by_vehicle,
        icet_capex_for_stage_present_value,
    )
    from tandem.plan.residual import discount_factor

    km = {"bev0": 80_000.0, "bev1": 20_000.0, "bev2": 0.0}
    wacc, rate, maint = 0.063725, 0.425, 18_350.0
    to_base = discount_factor(2030, 2025, wacc)
    out = diesel_savings_by_vehicle(km, rate, 5, wacc, to_base, maint, 133_000.0, 8)
    for vid in km:
        fuel, mnt = diesel_opex_split_present_value({vid: ICET}, km, rate, 5, wacc, maint)
        capex = icet_capex_for_stage_present_value(1, 133_000.0, 8, 5, wacc)
        assert out[vid] == pytest.approx((fuel + mnt + capex) * to_base)
    # fleet sum = what the series books for the same trucks on ICET
    fuel, mnt = diesel_opex_split_present_value({v: ICET for v in km}, km, rate, 5, wacc, maint)
    capex = icet_capex_for_stage_present_value(3, 133_000.0, 8, 5, wacc)
    assert sum(out.values()) == pytest.approx((fuel + mnt + capex) * to_base)
    # maintenance and capital are equal per truck, so the order is the km order
    assert sorted(km, key=out.get, reverse=True) == ["bev0", "bev1", "bev2"]
    # without ICET capital (no icet_costs block) only fuel and maintenance
    bare = diesel_savings_by_vehicle(km, rate, 5, wacc, to_base, maint)
    assert out["bev0"] - bare["bev0"] == pytest.approx(
        icet_capex_for_stage_present_value(1, 133_000.0, 8, 5, wacc) * to_base
    )


# --- 4. config ------------------------------------------------------------------------------


def test_base_yaml_sets_diesel_savings_and_the_dataclass_default_is_the_old_rule():
    assert FleetReplacementConfig().priority == "c2_margin"
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    assert raw["fleet_replacement"]["priority"] == "diesel_savings"
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml")])
    assert cfg.fleet_replacement.priority == "diesel_savings"


def test_a_v1_0_snapshot_without_the_key_keeps_the_margin_order(tmp_path):
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    del raw["fleet_replacement"]["priority"]
    path = tmp_path / "base_v1_0.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = MultiStageConfig.from_yaml_chain([str(path), str(REPO / "configs/depots/depot_a.yaml")])
    assert cfg.fleet_replacement.priority == "c2_margin"


def test_unknown_priority_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("fleet_replacement:\n  priority: annual_km\n", encoding="utf-8")
    with pytest.raises(ValueError, match="priority"):
        MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(path)])


def test_c2_margin_sensitivity_file_changes_only_the_rule():
    raw = yaml.safe_load((REPO / "configs/sensitivity/vehicle_order_c2_margin.yaml").read_text(encoding="utf-8"))
    assert raw == {"fleet_replacement": {"priority": "c2_margin"}}


def test_matrix_row_documents_the_rule():
    import csv

    rows = list(csv.DictReader(open(REPO / "docs/parameters_matrix.csv", encoding="utf-8")))
    row = next(r for r in rows if r["key_code"] == "fleet_replacement.priority")
    assert row["wert"] == "diesel_savings"
    assert row["ziel_config"] == "yaml:fleet_replacement.priority"
    assert "D55" in row["quelle"] and row["status"] == "GESETZT"


# --- 5. the M2 check, pure parts ---------------------------------------------------------------


class TestOrderCheckSpace:
    def _state(self, classes, savings=None):
        scores = [_score(f"bev{i}", 1.0 - 0.01 * i, cls=c) for i, c in enumerate(classes)]
        state = FleetState(
            scores, icet_max_age_stages=2, bet_max_age_stages=2, scope="public", priority="diesel_savings"
        )
        state.set_diesel_savings(savings or {0: {s.vehicle_id: float(i) for i, s in enumerate(scores)}})
        return state

    def test_target_within_class_1(self):
        from tandem.plan.order_check import candidate_space

        state = self._state([1, 1, 1, 2, 2, 3])
        space = candidate_space(state, 0, 2, respect_class_order=True)
        assert space.fixed == [] and space.pool == ["bev0", "bev1", "bev2"] and space.k == 2
        assert space.size == 3

    def test_target_beyond_class_1_fixes_class_1(self):
        from tandem.plan.order_check import candidate_space

        state = self._state([1, 2, 1, 2, 2, 3])
        space = candidate_space(state, 0, 4, respect_class_order=True)
        assert space.fixed == ["bev0", "bev2"] and space.pool == ["bev1", "bev3", "bev4"] and space.k == 2

    def test_without_the_class_rule_the_whole_scope(self):
        from tandem.plan.order_check import candidate_space

        state = self._state([1, 2, 1, 2, 2, 3])
        space = candidate_space(state, 0, 2, respect_class_order=False)
        assert space.fixed == [] and space.pool == ["bev0", "bev1", "bev2", "bev3", "bev4"]
        assert space.size == math.comb(5, 2)

    def test_the_production_set_lies_in_the_space(self):
        from tandem.plan.order_check import candidate_space, production_set

        state = self._state([1, 1, 1, 2, 2, 3])
        space = candidate_space(state, 0, 2, respect_class_order=True)
        prod = production_set(state, 0, 2)
        assert prod == ["bev1", "bev2"]  # highest savings in class 1
        assert space.contains(prod)

    def test_enumeration_and_sampling(self):
        from tandem.plan.order_check import candidate_space

        state = self._state([1] * 8)
        space = candidate_space(state, 0, 3, respect_class_order=True)
        sets = space.enumerate()
        assert len(sets) == math.comb(8, 3) == len(set(map(tuple, sets)))
        sample = space.sample(10, seed=7, exclude=[sets[0]])
        assert len(sample) == 10 and sets[0] not in sample
        assert sample == space.sample(10, seed=7, exclude=[sets[0]])  # seeded, reproducible
        assert all(space.contains(s) for s in sample)


def test_rank_and_gap():
    from tandem.plan.order_check import rank_and_gap

    costs = {"a": 100.0, "b": 90.0, "c": 110.0, "d": 90.0}
    assert rank_and_gap(costs, "a") == (3, pytest.approx(10.0), pytest.approx(10.0))
    assert rank_and_gap(costs, "b")[:2] == (1, 0.0)
    assert rank_and_gap(costs, "d")[:2] == (1, 0.0)  # ties share the rank


def test_linear_surrogate_recovers_an_additive_cost():
    from tandem.plan.order_check import fit_linear_surrogate, surrogate_best

    rng = random.Random(3)
    pool = [f"bev{i}" for i in range(10)]
    coeff = {v: rng.uniform(-5, 5) for v in pool}
    sets = [sorted(rng.sample(pool, 4)) for _ in range(30)]
    costs = {tuple(s): 1000.0 + sum(coeff[v] for v in s) for s in sets}
    fit = fit_linear_surrogate(costs, pool)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.loo_mae == pytest.approx(0.0, abs=1e-6)
    best = surrogate_best(fit, pool, 4)
    assert set(best) == set(sorted(pool, key=coeff.get)[:4])


def test_verdict_uses_both_d8_thresholds():
    from tandem.plan.order_check import d8_verdict

    assert d8_verdict(0.1, 3_000.0, 0.5, 10_000.0) == "below both thresholds"
    assert d8_verdict(0.1, 30_000.0, 0.5, 10_000.0) == "above a threshold"
    assert d8_verdict(0.8, 3_000.0, 0.5, 10_000.0) == "above a threshold"


# --- 6. the check variants and how run_variant runs them -----------------------------------------


def _run_variant():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_variant_d55", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECKS = {"depot_a": "depot_a_check_vehicle_order_enumeration", "depot_b": "depot_b_check_vehicle_order_sampled"}


@pytest.mark.parametrize("depot", sorted(CHECKS))
def test_check_variant_is_the_base_chain_plus_the_check_file(depot):
    variants = _run_variant().VARIANTS
    spec = variants[CHECKS[depot]]
    assert spec["configs"] == variants[_base_run(depot)]["configs"] + ["configs/checks/vehicle_order_check.yaml"]
    assert spec.get("scenario") == variants[_base_run(depot)].get("scenario")
    assert spec["entry"] == "tandem.plan.order_check"
    # the check block does not reach the model, the merged model config is the base run's
    a = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in spec["configs"]])
    b = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in variants[_base_run(depot)]["configs"]])
    assert repr(a) == repr(b)


def test_series_v3_6_has_50_runs_and_2_checks():
    """23 runs up to v2.1, plus 8 Depot B sweeps and 12 v3.0 bands (2026-10-27), 4 status quo cases (2026-10-28),
    1 Depot B 15-min check (v3.4, 2026-11-01), 2 debugmode checks V7 (v3.6, 2026-11-03). Since then: 2 frozen diesel
    twins (v3.8), Depot C base and diesel-only (2026-11-09/10), 18 vehicle price pairs (D121 b, D122 b) and 2 CO2
    budget scenarios (D123 b) on 2026-11-11, 74 runs. Then 11 D125/D127 cases on 2026-11-11: UBA diesel path pair and
    flat public charging price on Depot A and B (6), Depot C Hoppe diesel with and without CO2 as pairs and the Hoppe
    MCS price (5), D127 swap of the Depot C cases (net 0) and 4 GHG quota cases (D124), 89 runs on 2026-11-11.
    Later variants (D115 b UK frame pair, D115 c flat 0.40 probe) need no edit here: instead of a hard count the
    test asserts that the 89 never shrink and that every run variant is documented in the internal run register,
    so an added variant without a ledger entry fails, an added and documented one passes."""
    variants = _run_variant().VARIANTS
    # D159: the illustrative example variants (synthetic depot of the quickstart) are no runs of the ledger.
    runs = [n for n, s in variants.items() if not s.get("entry") and not s.get("illustrative")]
    checks = [n for n, s in variants.items() if s.get("entry")]
    assert len(runs) >= 89 and {"depot_a_diesel_only", "depot_b_diesel_only"} <= set(runs)
    ledger = (REPO / "runs" / "INDEX.md").read_text(encoding="utf-8")
    undocumented = [n for n in runs if not re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", ledger)]
    assert undocumented == []
    assert sorted(checks) == sorted(CHECKS.values())


def test_check_settings_are_read_from_the_chain_and_complete(tmp_path):
    from tandem.plan.order_check import CheckSettings

    variants = _run_variant().VARIANTS
    s = CheckSettings.from_chain([REPO / c for c in variants[CHECKS["depot_a"]]["configs"]])
    assert s.respect_class_order is True and s.gap_threshold_pct == 0.5 and s.gap_threshold_eur == 10000
    with pytest.raises(ValueError, match="vehicle_order_check"):
        CheckSettings.from_chain([REPO / c for c in variants["depot_a_base"]["configs"]])
    bad = tmp_path / "bad.yaml"
    bad.write_text("vehicle_order_check:\n  seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        CheckSettings.from_chain([bad])


def test_strip_telematics_reaches_into_a_check_folder_and_keeps_the_run_format(tmp_path):
    rv = _run_variant()
    run = tmp_path / "run"
    (run / "stages").mkdir(parents=True)
    (run / "stages" / "bev_log_stage_2025.csv").write_text("x", encoding="utf-8")
    (run / "timeseries").mkdir()
    (run / "timeseries" / "bev_log_365d.csv").write_text("x", encoding="utf-8")
    names = [n for n, _, _ in rv.strip_telematics(run)]
    assert names == ["bev_log_stage_2025.csv", "timeseries/bev_log_365d.csv"]  # as before D55

    chk = tmp_path / "check"
    for d in ("stages_bev1-bev4", "chains/production/stages", "chains/production/timeseries", "timeseries"):
        (chk / d).mkdir(parents=True)
    (chk / "stages_bev1-bev4" / "bev_log_stage_2025.csv").write_text("x", encoding="utf-8")
    (chk / "stages_bev1-bev4" / "scenario_stage_2025.csv").write_text("keep", encoding="utf-8")
    (chk / "chains/production/stages/bev_log_stage_2030.csv").write_text("x", encoding="utf-8")
    (chk / "chains/production/timeseries/bev_log_365d.csv").write_text("x", encoding="utf-8")
    (chk / "timeseries" / "bev_log_365d.csv").write_text("x", encoding="utf-8")
    rv.strip_telematics(chk)
    left = sorted(p.relative_to(chk).as_posix() for p in chk.rglob("*") if p.is_file())
    assert left == ["REMOVED_TELEMATICS.md", "stages_bev1-bev4/scenario_stage_2025.csv"]


def test_execute_check_runs_the_entry_into_the_prepared_folder(tmp_path, monkeypatch):
    rv = _run_variant()
    name = CHECKS["depot_a"]
    monkeypatch.setattr(rv, "RUNS", tmp_path / "runs")
    seen = {}

    class _Prov:
        model_version, git_sha = "v1.1", "c" * 40

    monkeypatch.setattr(rv, "provenance", lambda allow_untagged=False: _Prov())

    def fake_run(cmd, cwd=None, env=None):
        seen["cmd"], seen["env"] = cmd, env
        out = Path(cmd[cmd.index("--output") + 1])
        (out / "timeseries").mkdir(parents=True, exist_ok=True)
        (out / "timeseries" / "bev_log_365d.csv").write_text("x", encoding="utf-8")
        (out / "order_check_summary.json").write_text("{}", encoding="utf-8")

        class R:
            returncode = 0

        return R()

    monkeypatch.setattr(rv.subprocess, "run", fake_run)
    assert rv.execute(name, "(test)") == 0
    folder = tmp_path / "runs" / name
    assert seen["cmd"][3] == "tandem.plan.order_check"
    assert seen["env"]["PYTHONUTF8"] == "1" and seen["env"]["PYTHONIOENCODING"] == "utf-8"
    assert seen["cmd"][seen["cmd"].index("--run-id") + 1].endswith(f"_{name}_v1.1")
    assert not (folder / "timeseries").exists()
    assert "- **Status:** done" in (folder / "RUN.md").read_text(encoding="utf-8")


# --- 7. real inputs: c2_margin reproduces v1.0, diesel_savings changes only stage 1 -------------

DEPOTS = {
    "depot_a": ("configs/depots/depot_a.yaml", "data/processed/inputs/depot_a/scenarios/base_180d.csv"),
    "depot_b": ("configs/depots/depot_b_180d.yaml", "data/processed/inputs/depot_b/scenarios/base_180d.csv"),
}


def _v1_0_stage_log_hashes(depot):
    """SHA-256 of the stage logs of the collected v1.0 run (REMOVED_TELEMATICS.md, written on the
    VM, so LF line endings)."""
    import re

    # Archived when series v2.0 took over runs/<depot>_base (2026-10-20).
    path = REPO / "runs" / "_archive" / "2026-10-19_check_v1.0" / f"{depot}_base" / "REMOVED_TELEMATICS.md"
    if not path.is_file():
        return None
    return dict(re.findall(r"\| `bev_log_stage_(\d{4})\.csv` \| `([0-9a-f]{64})`", path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("depot", sorted(DEPOTS))
def test_c2_margin_regenerates_the_v1_0_stage_logs_bit_for_bit(tmp_path, depot):
    import hashlib
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    dcfg, scen = DEPOTS[depot]
    hashes = _v1_0_stage_log_hashes(depot)
    if not hashes or not (REPO / scen).parent.parent.joinpath("timeseries", "bev_log_365d.csv").is_file():
        pytest.skip("v1.0 run or 365-day log not present")
    # v1.0 ran with every age counter at 0, the stage-2030 log needs that again since D25 / D44 B6
    # (configs/base.yaml start_age 'distribution' moves the start-stage-0 trucks to 2035).
    chain = [
        "configs/base.yaml",
        dcfg,
        "configs/sensitivity/co2_pathway_none.yaml",
        "configs/sensitivity/diesel_opex_ets2.yaml",
        "configs/sensitivity/start_age_zero.yaml",
        "tests/fixtures/no_charging_park.yaml",  # v1.0 had one charge point per BET (D71 park off)
        "configs/sensitivity/toll_off.yaml",
    ]  # v1.0 had no toll (D25), the toll changes the D55 savings
    picked = {}
    for rule, extra in (("c2_margin", ["configs/sensitivity/vehicle_order_c2_margin.yaml"]), ("diesel_savings", [])):
        cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain + extra])
        assert cfg.fleet_replacement.priority == rule
        opt = SequentialStageOptimizer(cfg, REPO / scen, tmp_path / rule)
        logs = {}
        for idx, year in enumerate(cfg.stages[:2]):
            opt._generate_stage_scenario(year, idx)
            opt.stage_results[year] = {}
            data = (cfg.stage_scenarios_dir / f"bev_log_stage_{year}.csv").read_bytes().replace(b"\r\n", b"\n")
            logs[str(year)] = hashlib.sha256(data).hexdigest()
        picked[rule] = (opt.fleet_state.history[0], logs)
    margin_snap, margin_logs = picked["c2_margin"]
    diesel_snap, diesel_logs = picked["diesel_savings"]
    assert margin_logs == {y: hashes[y] for y in ("2025", "2030")}  # v1.0, bit for bit
    assert diesel_logs["2030"] == hashes["2030"]  # from stage 2 no choice
    assert sum(p == BET for p in diesel_snap.values()) == sum(p == BET for p in margin_snap.values())


# --- 8. run_check end to end with a fake solver ---------------------------------------------------


class _FakeEvaluator:
    """Stands in for StageOneEvaluator: additive cost per truck, so the optimum is known."""

    def __init__(self, tmp_path, classes, km, cost_of):
        from tandem.plan.order_check import set_key

        scores = [_score(f"bev{i}", 1.0 - 0.01 * i, cls=c) for i, c in enumerate(classes)]
        self.fleet_state = FleetState(
            scores, icet_max_age_stages=2, bet_max_age_stages=2, scope="public", priority="diesel_savings"
        )
        self.fleet_state.set_diesel_savings({0: {s.vehicle_id: km[i] for i, s in enumerate(scores)}})
        self.cost_of, self.set_key = cost_of, set_key
        self.output, self.year = tmp_path, 2025
        self.config_paths, self.scenario = [tmp_path / "base.yaml"], tmp_path / "t.csv"
        self.solved, self.chains = [], []
        self._target = None

    def target(self):
        return self._target

    def copy_timeseries(self):
        pass

    def evaluate_many(self, sets, workers):
        out = {}
        for s in sets:
            self.solved.append(self.set_key(s))
            out[self.set_key(s)] = {"set": list(s), "status": "successful", "cost_eur": self.cost_of(s)}
        return out

    def full_chain(self, ids, label):
        self.chains.append(label)
        return {"set": list(ids), "cost_eur": 10 * self.cost_of(ids) + (1.0 if label == "production" else 0.0)}


def _settings(**kw):
    from tandem.plan.order_check import CheckSettings

    base = dict(
        respect_class_order=True,
        max_enumerated_sets=100,
        sample_size=30,
        seed=1,
        workers=1,
        full_chains=True,
        gap_threshold_pct=0.5,
        gap_threshold_eur=10_000.0,
        local_search=False,
    )  # D65 local search is tested in test_d65_local_search.py
    base.update(kw)
    return CheckSettings(**base)


def test_run_check_enumerates_and_ranks(tmp_path):
    from tandem.plan.order_check import SUMMARY_FILE, run_check
    import json

    km = [5.0, 9.0, 1.0, 7.0, 3.0, 8.0]
    weight = {f"bev{i}": w for i, w in enumerate([10.0, 1.0, 30.0, 2.0, 20.0, 50.0])}
    ev = _FakeEvaluator(tmp_path, [1, 1, 1, 1, 1, 2], km, lambda s: 1000.0 + sum(weight[v] for v in s))
    ev._target = 2
    summary = run_check(ev, _settings(), "2026-10-20_depot_a_check_vehicle_order_enumeration_v1.1")
    assert summary["mode"] == "enumeration" and summary["space"]["size"] == 10  # C(5, 2), class 1 only
    assert summary["production"]["set"] == ["bev1", "bev3"]  # highest km in class 1
    assert summary["production"]["rank"] == 1 and summary["production"]["gap_eur"] == 0.0
    assert summary["c2_margin"]["set"] == ["bev0", "bev1"]
    assert summary["c2_margin"]["gap_eur"] == pytest.approx(10.0 - 2.0)
    assert summary["full_chains"]["handforward_effect_eur"] == pytest.approx(
        summary["full_chains"]["gap_production_minus_best_other_eur"] - summary["full_chains"]["stage1_gap_eur"]
    )
    assert json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))["run_id"].endswith("_v1.1")


def test_run_check_samples_a_large_space_and_solves_the_surrogate_optimum(tmp_path):
    from tandem.plan.order_check import run_check

    rng = random.Random(5)
    n = 14
    km = [rng.uniform(1, 100) for _ in range(n)]
    weight = {f"bev{i}": rng.uniform(-50, 50) for i in range(n)}
    ev = _FakeEvaluator(tmp_path, [1] * n, km, lambda s: 5000.0 + sum(weight[v] for v in s))
    ev._target = 6
    summary = run_check(ev, _settings(max_enumerated_sets=50, sample_size=25), None)
    assert summary["mode"] == "sampled" and summary["space"]["size"] == math.comb(14, 6)
    assert summary["solved"] == 25 + 3 or summary["solved"] == 25 + 2  # surrogate set may be a solved one
    sur = summary["surrogate"]
    assert sur["r2"] == pytest.approx(1.0)
    assert set(sur["best_set"]) == set(sorted(weight, key=weight.get)[:6])  # the true optimum
    assert summary["best_solved"]["set"] == sur["best_set"]
    assert summary["production"]["rank"] >= 1


@pytest.mark.skipif(
    not (REPO / "data/processed/inputs/depot_a/timeseries/bev_log_365d.csv").is_file(), reason="365-day log not present"
)
def test_dry_run_on_the_depot_a_base_chain(capsys):
    import json
    from tandem.plan.order_check import main

    variants = _run_variant().VARIANTS
    spec = variants[CHECKS["depot_a"]]
    chain = spec["configs"] + ["tests/fixtures/toll_shares_synthetic.yaml"]  # D25: synthetic shares, no real file
    assert (
        main(
            [
                "-c",
                *[str(REPO / c) for c in chain],
                "-s",
                str(REPO / spec["scenario"] if "scenario" in spec else REPO / _run_variant().SCENARIO),
                "--output",
                "unused",
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    plan = json.loads(out[out.index("{") :])
    assert plan["mode"] == "enumeration" and plan["planned_solves"] == plan["space"]["size"]
    assert set(plan["production"]) <= set(plan["space"]["pool"]) | set(plan["space"]["fixed"])
    assert len(plan["production"]) == len(plan["c2_margin"]) == plan["target_stage1"]
