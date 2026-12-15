"""D58 (v2.0): per-vehicle records per stage in multi_stage_results.json.

Anna wants every result filterable by D37 electrification class. Up to v1.0 a stage held only
class counts. Checks:
1. One record per truck, class and powertrain equal the fleet state, electrified_in_stage is
   the first BET stage.
2. Sums. ICET shares of fuel, maintenance and ICET capital equal the stage totals of
   _diesel_opex_for_stage, BET costs equal REVOL-E-TION's Fleet block (and capex_prj_fleet).
3. diesel_only (scope 'none', no BET, no Fleet block) works, BET terms are zero.
4. Strict JSON (no NaN, no Infinity), no time series.
5. Against the real v1.0 run depot_a_base stage 2025 (skipped without the run folder).
6. analysis/results_by_class.py splits by class and refuses a v1.0 run with a clear message.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from tandem.plan.diesel_opex import (
    diesel_opex_split_present_value,
    diesel_terms_by_vehicle,
    icet_capex_for_stage_present_value,
)
from tandem.plan.fleet_state import BET, FleetState, VehicleScore, forced_electrification_target
from tandem.plan.vehicle_records import build_vehicle_records, fleet_totals, read_vehicle_blocks

REPO = Path(__file__).resolve().parents[1]
YEARS = [2025, 2030, 2035]
WACC, DUR, RATE, MAINT, CAPEX, LS = 0.05, 5, 0.4, 7000.0, 133000.0, 8


def _scores(classes):
    return [
        VehicleScore(
            vehicle_id=f"bev{i}",
            range_feasible_day_frac=1.0,
            charge_feasible_day_frac=1.0,
            infeasible_day_frac=0.01 * i,
            excluded=c != 1,
            range_margin=1.0 - 0.1 * i,
            charge_margin=1.0 - 0.1 * i,
            depot_failed_days=i,
            backup_failed_days=0 if c < 3 else 3,
            driving_days=250,
            electrification_class=c,
            adaptation_day_frac=0.0 if c < 3 else 0.012,
        )
        for i, c in enumerate(classes)
    ]


def _summary(tmp_path, stage, n_bet, costs):
    """A minimal REVOL-E-TION summary: n_bet ElectricVehicle blocks and the Fleet block as their sum."""
    rows = [("scenario", "name", "x")]
    total = {k: 0.0 for k in costs[0]} if n_bet else {}
    for i in range(n_bet):
        rows.append((f"bev{i}", "classname", "ElectricVehicle"))
        for k, v in costs[i].items():
            rows.append((f"bev{i}", k, v))
            total[k] += v
    if n_bet:
        rows.append(("vehicles", "classname", "Fleet"))
        rows += [("vehicles", k, v) for k, v in total.items()]
    path = tmp_path / f"s{stage}_summary.csv"
    pd.DataFrame(rows, columns=["block", "key", "depot"]).to_csv(path, index=False)
    return path


def _costs(n):
    return [
        {
            "capex_prj": 1000.0 + i,
            "capex_dis": 1100.0 + i,
            "mntex_dis": 50.0 + i,
            "opex_dis": 70.0 + i,
            "energy_ext_ac_yrl": 0.0,
            "energy_ext_dc_yrl": 2000.0 * (i % 2),
        }
        for i in range(n)
    ]


def _run_chain(tmp_path, classes, scope):
    state = FleetState(_scores(classes), icet_max_age_stages=3, bet_max_age_stages=3, scope=scope)
    km = {f"bev{i}": 40000.0 + 1000 * i for i in range(len(classes))}
    out = []
    for idx, year in enumerate(YEARS):
        state.advance_stage(idx, forced_electrification_target(idx, len(YEARS), state.electrifiable_count))
        to_base = 1.0 / (1 + WACC) ** (year - YEARS[0])
        terms = diesel_terms_by_vehicle(state.history[idx], km, RATE, DUR, WACC, to_base, MAINT, CAPEX, LS)
        n_bet = len(state.electrified_vehicle_ids(idx))
        units, fleet = read_vehicle_blocks(_summary(tmp_path, idx, n_bet, _costs(n_bet)))
        recs = build_vehicle_records(
            state, idx, YEARS, discount_factor=to_base, annual_km=km, diesel_terms=terms, bet_blocks=units
        )
        # stage totals exactly as SequentialStageOptimizer._diesel_opex_for_stage books them
        fuel, maint = diesel_opex_split_present_value(state.history[idx], km, RATE, DUR, WACC, MAINT)
        n_icet = sum(1 for p in state.history[idx].values() if p != BET)
        totals = {
            "diesel_fuel_discounted_eur": fuel * to_base,
            "diesel_maintenance_discounted_eur": maint * to_base,
            "icet_capex_discounted_eur": icet_capex_for_stage_present_value(n_icet, CAPEX, LS, DUR, WACC) * to_base,
            "capex_prj_fleet": fleet.get("capex_prj", 0.0),
        }
        totals.update(fleet_totals(fleet, to_base))
        out.append((state, idx, recs, totals))
    return out


def _sum(recs, field):
    return sum(r[field] for r in recs)


@pytest.mark.parametrize("scope", ["public", "none"])
def test_records_match_fleet_state_and_sum_to_stage_totals(tmp_path, scope):
    for state, idx, recs, totals in _run_chain(tmp_path, [1, 1, 2, 2, 3, 3], scope):
        assert [r["id"] for r in recs] == [f"bev{i}" for i in range(6)]
        for r in recs:
            assert r["class"] == state.scores[r["id"]].electrification_class
            assert r["powertrain"] == ("bet" if state.history[idx][r["id"]] == BET else "icet")
            assert r["in_scope"] == state.in_scope(r["id"])
            first = next((YEARS[i] for i in range(idx + 1) if state.history[i][r["id"]] == BET), None)
            assert r["electrified_in_stage"] == first
        for field in ("diesel_fuel_discounted_eur", "diesel_maintenance_discounted_eur", "icet_capex_discounted_eur"):
            assert _sum(recs, field) == pytest.approx(totals[field], rel=1e-12, abs=1e-9)
        assert _sum(recs, "bet_capex_prj_eur") == pytest.approx(totals["capex_prj_fleet"], rel=1e-12, abs=1e-9)
        assert _sum(recs, "bet_capex_discounted_eur") == pytest.approx(totals["fleet_capex_discounted_eur"], abs=1e-9)
        assert _sum(recs, "bet_mntex_discounted_eur") == pytest.approx(totals["fleet_mntex_discounted_eur"], abs=1e-9)
        assert _sum(recs, "bet_opex_discounted_eur") == pytest.approx(totals["fleet_opex_discounted_eur"], abs=1e-9)


def test_diesel_only_has_no_bet_and_zero_bet_terms(tmp_path):
    for _, _, recs, totals in _run_chain(tmp_path, [1, 1, 2, 2, 3, 3], "none"):
        assert all(r["powertrain"] == "icet" and not r["in_scope"] for r in recs)
        assert all(r["bet_capex_discounted_eur"] == 0.0 and r["uses_external_charging"] is None for r in recs)
        assert totals["fleet_capex_discounted_eur"] == 0.0
        assert all(r["electrified_in_stage"] is None for r in recs)


def test_class_3_is_out_of_scope_under_public_and_external_charging_is_read_from_dispatch(tmp_path):
    chain = _run_chain(tmp_path, [1, 1, 2, 2, 3, 3], "public")
    state, idx, recs, _ = chain[-1]
    by_id = {r["id"]: r for r in recs}
    assert not by_id["bev4"]["in_scope"] and by_id["bev4"]["class"] == 3
    bet = [r for r in recs if r["powertrain"] == "bet"]
    assert bet and all(r["uses_external_charging"] == (r["ext_dc_kwh_per_year"] > 0) for r in bet)
    assert by_id["bev3"]["c2_needs_external_charging"] is True  # depot fails on 3 days, class 2


def test_strict_json_and_aggregates_only(tmp_path):
    scores = _scores([1, 2])
    scores[0].range_margin = scores[0].charge_margin = float("-inf")
    state = FleetState(scores, icet_max_age_stages=3, bet_max_age_stages=3, scope="public")
    state.advance_stage(0, 1)
    recs = build_vehicle_records(
        state, 0, YEARS, discount_factor=1.0, annual_km=None, diesel_terms=None, bet_blocks=None
    )
    text = json.dumps(recs, allow_nan=False)
    assert recs[0]["c2_margin"] is None
    for r in recs:
        assert not any(isinstance(v, (list, dict)) for v in r.values())  # no time series
    assert recs[1]["diesel_fuel_discounted_eur"] is None  # diesel term not computed, never 0
    assert "Infinity" not in text


def test_block_names_must_map_to_the_fleet_state(tmp_path):
    state = FleetState(_scores([1, 1]), icet_max_age_stages=3, bet_max_age_stages=3, scope="public")
    state.advance_stage(0, 1)
    with pytest.raises(ValueError, match="cannot be mapped"):
        build_vehicle_records(
            state, 0, YEARS, discount_factor=1.0, annual_km=None, diesel_terms=None, bet_blocks={"bev0": {}, "bev1": {}}
        )


# --- 5. the real v1.0 run, stage 2025 ------------------------------------------------------------

# The v1.0 check run, archived when series v2.0 took over runs/depot_a_base (2026-10-20).
V10 = REPO / "runs" / "_archive" / "2026-10-19_check_v1.0" / "depot_a_base"


def _v10_present():
    return (V10 / "multi_stage_results.json").is_file() and (
        REPO / "data/processed/inputs/depot_a/timeseries/bev_log_365d.csv"
    ).is_file()


@pytest.mark.skipif(not _v10_present(), reason="v1.0 run folder or 365-day log not present")
def test_against_the_v1_0_run_stage_2025(tmp_path):
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    chain = sorted(V10.glob("config_*.yaml"))
    cfg = MultiStageConfig.from_yaml_chain([str(p) for p in chain])
    assert cfg.fleet_replacement.priority == "c2_margin"  # v1.0 snapshot, reproduces its pick (D55)
    opt = SequentialStageOptimizer(
        cfg, REPO / "data/processed/inputs/depot_a/scenarios/base_180d.csv", tmp_path / "run"
    )
    stored = json.loads((V10 / "multi_stage_results.json").read_text(encoding="utf-8"))["2025"]
    stage = dict(stored)
    stage["result_dir"] = str(next((V10 / "revoletion").glob("*_scenario_stage_2025")))
    opt.fleet_state.advance_stage(
        0, forced_electrification_target(0, len(cfg.stages), opt.fleet_state.electrifiable_count)
    )
    fields = opt._vehicle_fields_for_stage(0, 2025, stage)
    recs = fields["vehicles"]
    assert len(recs) == stored["fleet_size"]
    assert sum(r["powertrain"] == "bet" for r in recs) == stored["fleet_electrified"]
    for cls in (1, 2, 3):
        entry = stored["electrification_classes"][f"class_{cls}"]
        assert sum(r["class"] == cls for r in recs) == entry["available"]
        assert sum(r["class"] == cls and r["powertrain"] == "bet" for r in recs) == entry["electrified"]
    assert _sum(recs, "bet_capex_prj_eur") == pytest.approx(stored["capex_prj_fleet"], rel=1e-12)
    assert _sum(recs, "diesel_opex_discounted_eur") == pytest.approx(stored["diesel_opex_discounted_eur"], rel=1e-9)
    assert _sum(recs, "diesel_opex_eur") == pytest.approx(stored["diesel_opex_eur"], rel=1e-9)
    json.dumps(fields, allow_nan=False)


# --- 6. analysis helper -------------------------------------------------------------------------


def _helper():
    spec = importlib.util.spec_from_file_location("results_by_class", REPO / "analysis/results_by_class.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_run(tmp_path, scope):
    stages = {}
    for state, idx, recs, totals in _run_chain(tmp_path, [1, 1, 2, 2, 3, 3], scope):
        stages[str(YEARS[idx])] = {"status": "successful", "fleet_size": 6, "vehicles": recs, **totals}
    folder = tmp_path / f"run_{scope}"
    folder.mkdir()
    (folder / "multi_stage_results.json").write_text(json.dumps(stages), encoding="utf-8")
    return folder


def test_helper_splits_by_class_and_sums_back(tmp_path):
    rbc = _helper()
    folder = _write_run(tmp_path, "public")
    table = rbc.split_by_class(folder, "icet_capex_discounted_eur")
    stages = json.loads((folder / "multi_stage_results.json").read_text())
    for year, s in stages.items():
        assert table.loc[int(year)].sum() == pytest.approx(s["icet_capex_discounted_eur"])
    assert list(table.columns) == [1, 2, 3]
    counts = rbc.split_by_class(folder, "count", powertrain="bet")
    assert counts.loc[2035].sum() == sum(r["powertrain"] == "bet" for r in stages["2035"]["vehicles"])
    with pytest.raises(rbc.VehicleRecordsError, match="not a per-vehicle field"):
        rbc.split_by_class(folder, "npv_discounted")


def test_helper_refuses_a_v1_0_run_with_a_clear_message(tmp_path):
    rbc = _helper()
    folder = tmp_path / "v10"
    folder.mkdir()
    (folder / "multi_stage_results.json").write_text(
        json.dumps({"2025": {"status": "successful", "electrification_classes": {}}})
    )
    with pytest.raises(rbc.VehicleRecordsError, match="v2.0"):
        rbc.load_vehicle_records(folder)
    assert rbc.has_vehicle_records(folder) is False


def _write_costed_run(tmp_path, scope, depot_cost):
    stages = {}
    for state, idx, recs, totals in _run_chain(tmp_path, [1, 1, 2, 2, 3, 3], scope):
        fleet = sum(
            totals[f] for f in ("fleet_capex_discounted_eur", "fleet_mntex_discounted_eur", "fleet_opex_discounted_eur")
        )
        npv = -(fleet + depot_cost)
        tco = (
            npv
            - totals["diesel_fuel_discounted_eur"]
            - totals["diesel_maintenance_discounted_eur"]
            - totals["icet_capex_discounted_eur"]
        )
        stages[str(YEARS[idx])] = {
            "status": "successful",
            "vehicles": recs,
            "npv_discounted": npv,
            "npv_discounted_tco": tco,
            **totals,
        }
    folder = tmp_path / f"costed_{scope}"
    folder.mkdir()
    (folder / "multi_stage_results.json").write_text(json.dumps(stages), encoding="utf-8")
    return folder, stages


def test_tco_by_class_adds_up_to_the_stage_tco_and_keeps_the_depot_apart(tmp_path):
    rbc = _helper()
    folder, stages = _write_costed_run(tmp_path, "public", depot_cost=1234.5)
    table = rbc.tco_by_class(folder)
    for year, s in stages.items():
        assert table.loc[int(year)].sum() == pytest.approx(-s["npv_discounted_tco"], rel=1e-12)
        assert table.loc[int(year), rbc.DEPOT] == pytest.approx(1234.5)


def test_tco_comparison_by_class(tmp_path):
    spec = importlib.util.spec_from_file_location("tco_cmp_d58", REPO / "analysis/tco_comparison.py")
    tco = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = tco  # dataclasses resolve their module while the class is built
    spec.loader.exec_module(tco)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base, bs = _write_costed_run(tmp_path / "a", "public", depot_cost=1000.0)
    cf, cs = _write_costed_run(tmp_path / "b", "none", depot_cost=800.0)
    df = tco.compare_by_class(base, cf)
    assert df["base"].sum() == pytest.approx(-sum(s["npv_discounted_tco"] for s in bs.values()))
    assert df["diesel_only"].sum() == pytest.approx(-sum(s["npv_discounted_tco"] for s in cs.values()))
    assert set(df.index) == {1, 2, 3, "depot_not_allocated"}
    v10 = tmp_path / "v10"
    v10.mkdir()
    (v10 / "multi_stage_results.json").write_text(json.dumps({"2025": {"status": "successful"}}))
    with pytest.raises(tco.ProvenanceError, match="per-vehicle records"):
        tco.compare_by_class(v10, cf)
