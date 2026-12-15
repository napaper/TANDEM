"""D25 / D44 B6 (decided 2026-10-15): start ages of the existing diesel fleet from KBA FZ 15.

Evidence: docs/parameters_matrix.csv section "D44, entschieden 2026-10-15".
The values live in configs/base.yaml block `vehicle_start_age`, the switch is
`fleet_replacement.start_age`.

Checks:
(a) The assignment. Vehicles sorted by vehicle number, vehicle i of n gets the age at the
    quantile (i - 0.5) / n of the stock truncated at 7.7 a. D80 (a, Anna 2026-10-27): a truck
    is replaced in the first stage k with start age + 5 k >= 7.7, no rounding to the stage grid
    (the floor(age / 5) rule of model/kba-start-ages gave Depot A 5 / 13, Depot B 24 / 59).
    With the KBA quantiles: Depot A (18) 10 in 2030, 8 in 2035, Depot B (83) 44 and 39. Since D108 (6)
    (2026-11-10) the stock is Tab. 16 (semitrailer tractors), with Tab. 13 it was Depot B 47 and 36.
(b) The old case. `start_age: zero` (and every config without the key, i.e. every snapshot up
    to v2.1) gives the fleet logic of v2.1 bit for bit.
(c) The staggered ramp of Depot A and Depot B with the full fleet in scope, pure fleet logic,
    no LP.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

from tandem.plan.config_loader import (
    FleetReplacementConfig,
    MultiStageConfig,
    VehicleStartAgeConfig,
)
from tandem.plan.fleet_state import (
    BET,
    ICET,
    START_AGE_MODES,
    FleetState,
    VehicleScore,
    assign_start_ages,
    first_replacement_stages,
    forced_electrification_target,
)

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/base.yaml"
DEPOT_CONFIGS = {
    "depot_a": REPO / "configs/depots/depot_a.yaml",
    "depot_b": REPO / "configs/depots/depot_b_180d.yaml",
    "uk_depot_c": REPO / "configs/depots/uk_depot_c.yaml",
}  # D108 (6): also Tab. 16
# n, replaced in 2030 (stage index 1), replaced in 2035 (stage index 2). D80 (a) continuous rule:
# every KBA bin from 3.5 a up reaches 7.7 a by 2030, the bins 0.5 to 2.5 a only in 2035.
# D108 (6): Tab. 16, docs/parameters_matrix.csv (6). Depot C (21) 11 and 10.
NOTES_SPLIT = {"depot_a": (18, 10, 8), "depot_b": (83, 44, 39), "uk_depot_c": (21, 11, 10)}


def _base_start_age_cfg() -> VehicleStartAgeConfig:
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))["vehicle_start_age"]
    return VehicleStartAgeConfig.from_dict(raw)


def _first_stages(ids, max_age=7.7):
    return first_replacement_stages(assign_start_ages(ids, _base_start_age_cfg()), max_age, 5)


def _scores(n, cls=1, margins=None):
    margins = margins or [1.0] * n  # equal margins: the stable sort keeps the vehicle-number order
    return [
        VehicleScore(
            vehicle_id=f"bev{i}",
            range_feasible_day_frac=1.0,
            charge_feasible_day_frac=1.0,
            infeasible_day_frac=0.0,
            excluded=False,
            range_margin=margins[i],
            charge_margin=margins[i],
            electrification_class=cls,
        )
        for i in range(n)
    ]


def _ramp(state: FleetState, n_stages: int = 6):
    out = []
    for k in range(n_stages):
        state.advance_stage(k, forced_electrification_target(k, n_stages, state.electrifiable_count))
        out.append(state.electrified_count())
    return out


# --- (a) the assignment -------------------------------------------------------------------------


class TestAssignment:
    def test_base_yaml_block_parses(self):
        cfg = _base_start_age_cfg()
        assert cfg.source == "kba_fz15_2022_tab16"  # D108 (6)
        assert cfg.assignment == "quantile_by_vehicle_id"
        assert cfg.truncate_at_years == 7.7
        assert cfg.stock_reference_year == 2022
        assert sum(cfg.stock_by_registration_year.values()) == 188993  # Tab. 16, 2014 to 2021, NOTES D108 (6)

    @pytest.mark.parametrize("depot", sorted(NOTES_SPLIT))
    def test_split_matches_notes(self, depot):
        n, n_old, n_young = NOTES_SPLIT[depot]
        ids = [f"bev{i}" for i in range(n)]
        stages = _first_stages(ids)
        assert sum(1 for s in stages.values() if s == 1) == n_old
        assert sum(1 for s in stages.values() if s == 2) == n_young
        assert set(stages.values()) == {1, 2}  # nobody at 7.7 a in 2025 (truncated stock)
        # The highest vehicle numbers carry the oldest ages, they go first.
        assert [vid for vid in ids if stages[vid] == 1] == ids[n_young:]

    def test_continuous_rule_against_old_rounding(self):
        # D80: the floor/ceil rule replaced only start age stage 1 (ages >= 5 a) in 2030.
        ids = [f"bev{i}" for i in range(18)]
        ages = assign_start_ages(ids, _base_start_age_cfg())
        old_rule_2030 = sum(1 for a in ages.values() if a // 5 == 1)
        assert old_rule_2030 == 4  # Tab. 16 (D108 6), with Tab. 13 it was 5
        new = _first_stages(ids)
        assert sum(1 for s in new.values() if s == 1) == 10
        # Every truck: start age + elapsed years at its replacement >= 7.7, one stage earlier < 7.7.
        for vid, k in new.items():
            assert ages[vid] + 5 * k >= 7.7
            assert k == 0 or ages[vid] + 5 * (k - 1) < 7.7

    @pytest.mark.parametrize("age,expected", [(0.0, 2), (2.7, 1), (2.69, 2), (7.7, 0), (7.69, 1), (12.0, 0)])
    def test_first_replacement_stage_boundaries(self, age, expected):
        assert first_replacement_stages({"bev0": age}, 7.7, 5) == {"bev0": expected}

    @pytest.mark.parametrize("bad", [{"bev0": -1.0}, {"bev0": float("nan")}])
    def test_first_replacement_stage_rejects_bad_ages(self, bad):
        with pytest.raises(ValueError):
            first_replacement_stages(bad, 7.7, 5)

    def test_ages_are_bin_midpoints_and_monotone_in_vehicle_number(self):
        ids = [f"bev{i}" for i in range(18)]
        ages = assign_start_ages(ids, _base_start_age_cfg())
        assert set(ages.values()) <= {0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5}
        seq = [ages[v] for v in ids]
        assert seq == sorted(seq)
        assert seq[0] == 0.5 and seq[-1] == 7.5

    def test_sorted_numerically_not_lexicographically(self):
        # bev10 must come after bev9, not after bev1.
        ids = [f"bev{i}" for i in (10, 2, 0, 9, 1)]
        ages = assign_start_ages(ids, _base_start_age_cfg())
        order = sorted(ids, key=lambda v: int(v[3:]))
        assert [ages[v] for v in order] == sorted(ages.values())

    def test_truncation_drops_older_registration_years(self):
        raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))["vehicle_start_age"]
        raw = copy.deepcopy(raw)
        raw["stock_by_registration_year"][2013] = 10**6  # age 8.5 a, above 7.7 a
        ages = assign_start_ages([f"bev{i}" for i in range(83)], VehicleStartAgeConfig.from_dict(raw))
        assert max(ages.values()) == 7.5

    def test_old_trucks_are_replaced_in_2030_young_in_2035(self):
        # Scope 'none': nobody becomes BET, an ICET at its replacement age is renewed as ICET
        # with a fresh counter, so the renewals per stage are visible directly.
        n, n_old, n_young = NOTES_SPLIT["depot_a"]
        ids = [f"bev{i}" for i in range(n)]
        state = FleetState(
            _scores(n),
            icet_max_age_stages=2,
            bet_max_age_stages=2,
            scope="none",
            first_replacement_stage=_first_stages(ids),
        )
        renewed = []
        for k in range(5):
            before = {v: s.age_stages for v, s in state.states.items()}
            state.advance_stage(k, 0)
            # A renewal resets the counter, anything else ages it by exactly one stage.
            renewed.append(
                sorted((v for v, s in state.states.items() if s.age_stages != before[v] + 1), key=lambda v: int(v[3:]))
            )
        assert renewed[0] == []  # 2025: nobody at 7.7 a yet
        assert renewed[1] == ids[n_young:]  # 2030: the 10 with 3.5 a or more in 2025
        assert renewed[2] == ids[:n_young]  # 2035: the 8 with 0.5 to 2.5 a
        assert renewed[3] == ids[n_young:]  # 2040: the renewed ICET of 2030, 2 stages old
        assert renewed[4] == ids[:n_young]

    def test_icet_ages_out_matches_advance_stage(self):
        # order_check reads icet_ages_out before advance_stage, it must be the rule advance applies.
        n = 18
        ids = [f"bev{i}" for i in range(n)]
        state = FleetState(_scores(n), 2, 2, scope="none", first_replacement_stage=_first_stages(ids))
        for k in range(4):
            predicted = {v for v in ids if state.icet_ages_out(v, k)}
            before = {v: s.age_stages for v, s in state.states.items()}
            state.advance_stage(k, 0)
            renewed = {v for v, s in state.states.items() if s.age_stages != before[v] + 1}
            assert predicted == renewed

    def test_stage_gap_raises_with_start_ages(self):
        state = FleetState(_scores(3), 2, 2, first_replacement_stage={"bev0": 1, "bev1": 2, "bev2": 2})
        with pytest.raises(ValueError, match="without gaps"):
            state.advance_stage(1, 0)

    @pytest.mark.parametrize(
        "bad",
        [
            {"assignment": "uniform"},
            {"stock_by_registration_year": {}},
            {"truncate_at_years": 0.4},
            {"source": ""},
        ],
    )
    def test_invalid_blocks_raise(self, bad):
        raw = copy.deepcopy(yaml.safe_load(BASE.read_text(encoding="utf-8"))["vehicle_start_age"])
        raw.update(bad)
        with pytest.raises((ValueError, NotImplementedError)):
            assign_start_ages([f"bev{i}" for i in range(18)], VehicleStartAgeConfig.from_dict(raw))

    def test_missing_key_raises(self):
        raw = copy.deepcopy(yaml.safe_load(BASE.read_text(encoding="utf-8"))["vehicle_start_age"])
        del raw["stock_reference_year"]
        with pytest.raises(ValueError):
            VehicleStartAgeConfig.from_dict(raw)


# --- (b) the old case, bit for bit ------------------------------------------------------------


class TestOldCaseBitIdentical:
    def test_dataclass_default_is_zero(self):
        assert FleetReplacementConfig().start_age == "zero"
        assert START_AGE_MODES == ("zero", "distribution")

    def test_none_and_zero_ages_give_identical_histories_and_counters(self):
        # start_age_stages=None is the v2.1 constructor. The 'zero' mode passes None, so the
        # whole state (powertrain and age counter per vehicle per stage) must be the v2.1 one:
        # every vehicle starts with age_stages 0, the counter after stage 2025 is 1.
        a = FleetState(_scores(18), icet_max_age_stages=2, bet_max_age_stages=2)
        assert all(s.age_stages == 0 for s in a.states.values())
        assert a.first_replacement_stage is None
        ramp = _ramp(a)
        assert ramp == [3, 18, 18, 18, 18, 18]  # the synchronous ageing cliff of D16/D25

    def test_v21_reference_ramps(self):
        # Pinned against the v2.1 logic for the two fleets with the full fleet in scope.
        assert _ramp(FleetState(_scores(18), 2, 2)) == [3, 18, 18, 18, 18, 18]
        assert _ramp(FleetState(_scores(83), 2, 2)) == [14, 83, 83, 83, 83, 83]

    def test_config_without_key_loads_zero(self, tmp_path):
        # A config snapshot up to v2.1 has the vehicle_start_age block but no switch.
        base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
        base["fleet_replacement"].pop("start_age", None)
        p = tmp_path / "base_v21.yaml"
        p.write_text(yaml.safe_dump(base), encoding="utf-8")
        cfg = MultiStageConfig.from_yaml_chain([str(p), str(DEPOT_CONFIGS["depot_a"])])
        assert cfg.fleet_replacement.start_age == "zero"
        assert cfg.vehicle_start_age is None  # the block is not read in the old case

    def test_v21_snapshot_without_reference_year_still_loads(self, tmp_path):
        base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
        base["fleet_replacement"].pop("start_age", None)
        base["vehicle_start_age"].pop("stock_reference_year", None)
        p = tmp_path / "base_v21.yaml"
        p.write_text(yaml.safe_dump(base), encoding="utf-8")
        MultiStageConfig.from_yaml_chain([str(p)])

    def test_explicit_zero_override(self, tmp_path):
        p = tmp_path / "zero.yaml"
        p.write_text("fleet_replacement:\n  start_age: zero\n", encoding="utf-8")
        cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_CONFIGS["depot_a"]), str(p)])
        assert cfg.fleet_replacement.start_age == "zero"
        assert cfg.vehicle_start_age is None

    def test_sensitivity_file_restores_zero(self):
        path = REPO / "configs/sensitivity/start_age_zero.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data == {"fleet_replacement": {"start_age": "zero"}}


# --- the production switch ---------------------------------------------------------------------


class TestProductionSwitch:
    @pytest.mark.parametrize("depot", sorted(DEPOT_CONFIGS))
    def test_base_chain_uses_distribution_with_depot_source(self, depot):
        cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_CONFIGS[depot])])
        assert cfg.fleet_replacement.start_age == "distribution"
        assert cfg.vehicle_start_age is not None
        assert cfg.vehicle_start_age.source == "kba_fz15_2022_tab16"  # D108 (6)
        depot_raw = yaml.safe_load(DEPOT_CONFIGS[depot].read_text(encoding="utf-8"))
        assert depot_raw["vehicle_start_age"]["source"] == cfg.vehicle_start_age.source  # D25, per depot

    def test_distribution_without_block_raises(self, tmp_path):
        base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
        base.pop("vehicle_start_age")
        p = tmp_path / "b.yaml"
        p.write_text(yaml.safe_dump(base), encoding="utf-8")
        with pytest.raises(ValueError, match="vehicle_start_age"):
            MultiStageConfig.from_yaml_chain([str(p)])

    def test_unknown_mode_raises(self, tmp_path):
        p = tmp_path / "x.yaml"
        p.write_text("fleet_replacement:\n  start_age: random\n", encoding="utf-8")
        with pytest.raises(ValueError, match="start_age"):
            MultiStageConfig.from_yaml_chain([str(BASE), str(p)])

    def test_run_md_names_start_age_source(self):
        spec = importlib.util.spec_from_file_location("run_variant_d25", REPO / "scripts/run_variant.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mode, source = mod.vehicle_start_age_summary(["configs/base.yaml", "configs/depots/depot_a.yaml"])
        assert (mode, source) == ("distribution", "kba_fz15_2022_tab16")  # D108 (6)
        mode, source = mod.vehicle_start_age_summary(
            ["configs/base.yaml", "configs/depots/depot_a.yaml", "configs/sensitivity/start_age_zero.yaml"]
        )
        assert mode == "zero"


# --- (c) the staggered ramp, pure fleet logic -----------------------------------------------------


class TestStaggeredRamp:
    @pytest.mark.parametrize(
        "depot,expected,legacy",
        [
            ("depot_a", [3, 13, 18, 18, 18, 18], [3, 18, 18, 18, 18, 18]),
            # D108 (6), Tab. 16: 44 instead of 47 trucks age out in 2030 (14 + 44 = 58, Tab. 13 gave 61)
            ("depot_b", [14, 58, 83, 83, 83, 83], [14, 83, 83, 83, 83, 83]),
        ],
    )
    def test_full_scope_ramp(self, depot, expected, legacy):
        n, n_old, n_young = NOTES_SPLIT[depot]
        ids = [f"bev{i}" for i in range(n)]
        state = FleetState(
            _scores(n), icet_max_age_stages=2, bet_max_age_stages=2, first_replacement_stage=_first_stages(ids)
        )
        ramp = _ramp(state)
        assert ramp == expected
        assert _ramp(FleetState(_scores(n), 2, 2)) == legacy
        # 2025 takes the C3 target from the head of the order (young trucks here), 2030 adds
        # the n_old trucks at 7.7 a on top of it, 2035 the rest.
        assert ramp[1] == ramp[0] + n_old
        # BET are never reverted, the ramp is monotone.
        assert ramp == sorted(ramp)

    def test_forced_count_does_not_double_count_early_electrified_old_trucks(self):
        # If the 2025 order picks old trucks, they are not counted again in 2030.
        n, n_old, n_young = NOTES_SPLIT["depot_a"]
        ids = [f"bev{i}" for i in range(n)]
        margins = [float(i) for i in range(n)]  # highest vehicle number first = old trucks first
        state = FleetState(_scores(n, margins=margins), 2, 2, first_replacement_stage=_first_stages(ids))
        ramp = _ramp(state)
        assert ramp[0] == 3
        assert ramp[1] == 10  # 3 old already BET, the other 7 old forced: 10, not 13
        assert ramp[2] == 18

    def test_bet_never_reverts_and_replaced_bet_ages(self):
        n = 18
        ids = [f"bev{i}" for i in range(n)]
        state = FleetState(_scores(n), 2, 2, first_replacement_stage=_first_stages(ids))
        prev = set()
        for k in range(6):
            state.advance_stage(k, forced_electrification_target(k, 6, state.electrifiable_count))
            now = {v for v, p in state.history[k].items() if p == BET}
            assert prev <= now
            prev = now
        assert all(p == BET for p in state.history[5].values())
        assert all(p in (ICET, BET) for p in state.history[0].values())

    def test_start_age_ids_must_match_the_fleet(self):
        with pytest.raises(ValueError):
            FleetState(_scores(3), 2, 2, first_replacement_stage={"bev0": 0, "bev1": 1})
        with pytest.raises(ValueError):
            FleetState(_scores(2), 2, 2, first_replacement_stage={"bev0": 0, "bev1": -1})
