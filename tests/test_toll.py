"""D25, D31: German truck toll per truck, reported and in the D55 order, never in the LP.

Checks, all on fixtures (the real share files of scripts/toll_share_from_db.py are not read):
1. Mapping model id -> local vehicle_id: label rule, fleet rule of the year log, the sidecar
   written and read in the same format, the join of a share file onto the model ids, every
   failure raises (missing map, other forwarder, missing truck), depot_mean only when configured.
2. Term arithmetic and discounting: km x share x rate, diesel and BET apart, discounted at the end
   of each year like the diesel fuel (D41 b) and to the base year with the one discount formula.
3. Stage terms: npv_discounted_tco carries both toll terms, base and diesel-only alike, the
   per-vehicle records sum to the stage terms, the manifest reports both terms.
4. Selection: the D55 saving of a truck includes its toll difference, from the same per-truck
   function the stage terms (and so the M2 order check) use.
5. Sensitivities: toll_off, toll_share_low/high (p05/p95), the EU 75 % BET case.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig, TollConfig
from tandem.plan.diesel_opex import acc_discount_factor, diesel_opex_split_present_value
from tandem.plan.fleet_state import BET, ICET
from tandem.plan.residual import discount_factor
from tandem.plan.toll import (
    TOLL_VEHICLE_FIELDS,
    load_tolled_shares,
    read_vehicle_map,
    toll_savings_by_vehicle,
    toll_stage_terms,
    toll_terms_by_vehicle,
    vehicle_map_path,
)

REPO = Path(__file__).resolve().parents[1]
WACC = 0.063725
BASE_CHAIN = [
    "configs/base.yaml",
    "configs/depots/depot_a.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]


def _toll(**kw):
    raw = {
        "enabled": True,
        "diesel_eur_per_km": 0.348,
        "bet_eur_per_km_trajectory": {2025: 0.0, 2030: 0.118, 2035: 0.168, 2040: 0.168, 2045: 0.168, 2050: 0.168},
        "forwarder": "9",
        "tolled_share_file": "shares.csv",
    }
    raw.update(kw)
    return TollConfig.from_dict(raw)


def _fixture_depot(tmp_path, local_ids=(30, 10, 20), shares=None, forwarder="9", columns=None):
    """A log path with its vehicle map (bev<i> -> sorted local ids) and a share file."""
    from tandem.prepare.bev_log_builder import write_vehicle_map

    log = tmp_path / "timeseries" / "bev_log_365d.csv"
    ids = sorted(local_ids)
    write_vehicle_map({f"bev{i}": vid for i, vid in enumerate(ids)}, log, forwarder)
    shares = shares if shares is not None else {10: 0.2, 20: 0.5, 30: 0.9}
    df = pd.DataFrame(
        {
            "vehicle_id": list(shares),
            "tolled_share": list(shares.values()),
            "p05": [max(0.0, s - 0.1) for s in shares.values()],
            "p95": [min(1.0, s + 0.05) for s in shares.values()],
            "n_tracks": 15,
        }
    )
    if columns is not None:
        df = df[columns]
    path = tmp_path / "shares.csv"
    df.to_csv(path, index=False)
    return log, path


# --- 1. mapping -------------------------------------------------------------------------------------


def test_label_rule_and_sidecar_format_are_one_definition(tmp_path):
    from tandem.prepare import bev_log_builder as b

    assert [b.model_vehicle_label(i) for i in range(3)] == ["bev0", "bev1", "bev2"]
    with pytest.raises(ValueError):
        b.model_vehicle_label(-1)
    assert b.VEHICLE_MAP_SUFFIX == "_vehicle_map.csv"
    log = tmp_path / "bev_log_365d.csv"
    assert b.vehicle_map_path(log) == vehicle_map_path(log)
    b.write_vehicle_map({"bev0": 7, "bev1": 9}, log, "1")
    df = read_vehicle_map(log)
    assert df.to_dict("list") == {"model_id": ["bev0", "bev1"], "vehicle_id": [7, 9], "freight_forwarder": ["1", "1"]}
    with pytest.raises(ValueError):  # labels out of order
        b.write_vehicle_map({"bev1": 7, "bev0": 9}, log, "1")
    with pytest.raises(ValueError):  # no forwarder
        b.write_vehicle_map({"bev0": 7}, log, None)


def test_fleet_rule_is_the_window_overlap_sorted_and_build_uses_it():
    from tandem.prepare.bev_log_builder import build_bev_log, make_index
    from tandem.prepare.year_profile import fleet_vehicle_ids

    tracks = pd.DataFrame(
        {
            "vehicle_id": [42, 7, 13, 99],
            "start_time": [
                f"{t}+02:00" for t in ("2021-09-07 08:00", "2021-09-08 08:00", "2021-09-01 08:00", "2021-09-09 23:30")
            ],
            "stop_time": [
                f"{t}+02:00" for t in ("2021-09-07 10:00", "2021-09-08 09:00", "2021-09-01 09:00", "2021-09-10 01:00")
            ],
            "distance_km": [100.0, 50.0, 10.0, 20.0],
            "energy_consumption_kwh_cleaned": [120.0, 60.0, 12.0, 24.0],
        }
    )
    # 13 drives only before the window, 99 overlaps its end (times with offset as in the tracks table)
    ids = fleet_vehicle_ids(tracks, "2021-09-06", "2021-09-10", "Europe/Berlin")
    assert ids == [7, 42, 99]
    log = build_bev_log(tracks, make_index("2021-09-06", "2021-09-11"), vehicle_ids=ids)
    assert log.attrs["vehicle_map"] == {"bev0": 7, "bev1": 42, "bev2": 99}


def test_share_file_is_joined_through_the_map_not_by_position(tmp_path):
    log, path = _fixture_depot(tmp_path)  # bev0=10, bev1=20, bev2=30
    shares = load_tolled_shares(_toll(tolled_share_file=str(path)), ["bev0", "bev1", "bev2"], log)
    assert shares.share_by_vehicle == {"bev0": 0.2, "bev1": 0.5, "bev2": 0.9}
    assert set(shares.source_by_vehicle.values()) == {"measured"}
    assert shares.local_id_by_vehicle == {"bev0": 10, "bev1": 20, "bev2": 30}
    low = load_tolled_shares(_toll(tolled_share_file=str(path), share_column="p05"), ["bev0", "bev1", "bev2"], log)
    assert low.share_by_vehicle == pytest.approx({"bev0": 0.1, "bev1": 0.4, "bev2": 0.8})
    high = load_tolled_shares(_toll(tolled_share_file=str(path), share_column="p95"), ["bev2"], log)
    assert high.share_by_vehicle == pytest.approx({"bev2": 0.95})


def test_missing_truck_raises_unless_depot_mean_is_configured(tmp_path):
    log, path = _fixture_depot(tmp_path, shares={10: 0.2, 30: 0.8})
    with pytest.raises(ValueError, match="bev1 \\(vehicle_id 20\\)"):
        load_tolled_shares(_toll(tolled_share_file=str(path)), ["bev0", "bev1", "bev2"], log)
    shares = load_tolled_shares(
        _toll(tolled_share_file=str(path), missing_truck="depot_mean"), ["bev0", "bev1", "bev2"], log
    )
    assert shares.share_by_vehicle["bev1"] == pytest.approx(0.5)
    assert shares.source_by_vehicle == {"bev0": "measured", "bev1": "depot_mean", "bev2": "measured"}
    assert shares.summary()["trucks_depot_mean"] == ["bev1"]


@pytest.mark.parametrize(
    "case", ["no_map", "other_forwarder", "unknown_model_id", "bad_share", "no_column", "no_file", "todo"]
)
def test_every_broken_input_raises(tmp_path, case):
    log, path = _fixture_depot(tmp_path)
    toll = _toll(tolled_share_file=str(path))
    ids = ["bev0", "bev1", "bev2"]
    if case == "no_map":
        vehicle_map_path(log).unlink()
        exc = FileNotFoundError
    elif case == "other_forwarder":
        toll = _toll(tolled_share_file=str(path), forwarder="1")
        exc = ValueError
    elif case == "unknown_model_id":
        ids = ids + ["bev3"]
        exc = ValueError
    elif case == "bad_share":
        _fixture_depot(tmp_path, shares={10: 0.2, 20: 1.4, 30: 0.9})
        exc = ValueError
    elif case == "no_column":
        _fixture_depot(tmp_path, columns=["vehicle_id", "tolled_share"])
        toll = _toll(tolled_share_file=str(path), share_column="p05")
        exc = ValueError
    elif case == "no_file":
        toll = _toll(tolled_share_file=str(tmp_path / "missing.csv"))
        exc = FileNotFoundError
    else:
        toll = _toll(tolled_share_file="TODO(param)")
        exc = ValueError
    with pytest.raises(exc):
        load_tolled_shares(toll, ids, log)


@pytest.mark.parametrize("depot, ff, n", [("depot_a", "1", 18), ("depot_b", "6", 83)])
def test_real_logs_carry_a_verified_map_of_their_forwarder(depot, ff, n):
    """The maps written by scripts/write_vehicle_map.py (ids only, data/ is not in git)."""
    for stem in ("bev_log_365d", "bev_log_365d_dc_motorway"):
        log = REPO / f"data/processed/inputs/{depot}/timeseries/{stem}.csv"
        if not vehicle_map_path(log).is_file():
            pytest.skip("vehicle map not present (data/ is not in git)")
        df = read_vehicle_map(log)
        assert list(df["model_id"]) == [f"bev{i}" for i in range(n)]
        assert set(df["freight_forwarder"]) == {ff}
        assert list(df["vehicle_id"]) == sorted(df["vehicle_id"])
        header = pd.read_csv(log, header=[0, 1], nrows=0)
        labels = [v for v in dict.fromkeys(header.columns.get_level_values(0)) if v != "time"]
        assert labels == list(df["model_id"])


# --- 2. arithmetic and discounting --------------------------------------------------------------------


def test_terms_are_km_times_share_times_rate_of_the_drivetrain():
    km = {"bev0": 10_000.0, "bev1": 40_000.0}
    share = {"bev0": 0.5, "bev1": 0.25}
    to_base = discount_factor(2035, 2025, WACC)
    out = toll_terms_by_vehicle({"bev0": ICET, "bev1": BET}, km, share, 0.348, 0.168, 5, WACC, to_base)
    annuity = sum(1 / (1 + WACC) ** t for t in range(1, 6))  # end of each year, OccursAt.END
    assert out["bev0"]["toll_diesel_eur"] == pytest.approx(10_000 * 0.5 * 0.348 * 5)
    assert out["bev0"]["toll_diesel_discounted_eur"] == pytest.approx(10_000 * 0.5 * 0.348 * annuity * to_base)
    assert out["bev0"]["toll_bet_eur"] == 0.0 and out["bev0"]["toll_bet_discounted_eur"] == 0.0
    assert out["bev1"]["toll_bet_eur"] == pytest.approx(40_000 * 0.25 * 0.168 * 5)
    assert out["bev1"]["toll_bet_discounted_eur"] == pytest.approx(40_000 * 0.25 * 0.168 * annuity * to_base)
    assert out["bev1"]["toll_diesel_eur"] == 0.0
    assert set(out["bev0"]) == set(TOLL_VEHICLE_FIELDS)


def test_toll_is_discounted_exactly_like_the_diesel_fuel():
    """Single discount source: share 1 and the fuel rate give the fuel term of diesel_opex."""
    km = {"bev0": 73_000.0}
    to_base = discount_factor(2040, 2025, WACC)
    toll = toll_terms_by_vehicle({"bev0": ICET}, km, {"bev0": 1.0}, 0.4373, 0.0, 5, WACC, to_base)
    fuel, _ = diesel_opex_split_present_value({"bev0": ICET}, km, 0.4373, 5, WACC)
    assert toll["bev0"]["toll_diesel_discounted_eur"] == pytest.approx(fuel * to_base, rel=1e-12)
    assert acc_discount_factor(5, WACC, occurs_at_begin=False) == pytest.approx(
        sum(1 / (1 + WACC) ** t for t in range(1, 6))
    )


def test_missing_km_or_share_raises_never_zero():
    with pytest.raises(ValueError):
        toll_terms_by_vehicle({"bev0": ICET}, {}, {"bev0": 0.5}, 0.348, 0.0, 5, WACC, 1.0)
    with pytest.raises(ValueError):
        toll_terms_by_vehicle({"bev0": ICET}, {"bev0": 1.0}, {}, 0.348, 0.0, 5, WACC, 1.0)


def test_stage_terms_are_the_sums_of_the_vehicle_terms():
    km = {f"bev{i}": 10_000.0 * (i + 1) for i in range(4)}
    share = {v: 0.6 for v in km}
    plan = {"bev0": ICET, "bev1": BET, "bev2": ICET, "bev3": BET}
    per = toll_terms_by_vehicle(plan, km, share, 0.348, 0.118, 5, WACC, 0.8)
    st = toll_stage_terms(per, 0.348, 0.118)
    assert st["toll_diesel_discounted_eur"] == pytest.approx(sum(per[v]["toll_diesel_discounted_eur"] for v in km))
    assert st["toll_bet_discounted_eur"] == pytest.approx(sum(per[v]["toll_bet_discounted_eur"] for v in km))
    assert st["toll_discounted_eur"] == pytest.approx(st["toll_diesel_discounted_eur"] + st["toll_bet_discounted_eur"])
    assert st["toll_diesel_rate_eur_per_km"] == 0.348 and st["toll_bet_rate_eur_per_km"] == 0.118


# --- 3. stage terms in the optimizer, TCO, records, manifest --------------------------------------------


def _stub_optimizer(plan, km, shares, toll_on=True):
    """SequentialStageOptimizer without solver or template, enough for the diesel and toll terms."""
    from tandem.plan.config_loader import IcetCostConfig, VehicleMaintenanceConfig
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer
    from tandem.plan.toll import TollShares

    opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
    opt.config = SimpleNamespace(
        stages=[2025, 2030, 2035, 2040, 2045, 2050],
        stage_duration_years=5,
        wacc=WACC,
        fleet_replacement=SimpleNamespace(
            diesel_opex_trajectory={2025: 0.3397, 2030: 0.3769},
            diesel_opex_eur_per_km=0.3397,
            diesel_maintenance_eur_per_year=18350,
        ),
        vehicle_maintenance=VehicleMaintenanceConfig.from_dict(
            {"mode": "per_km", "diesel_eur_per_km": 0.219, "bet_eur_per_km": 0.157}
        ),
        icet_costs=IcetCostConfig(capex_eur_per_vehicle=133_000.0, ls_years=8),
        toll=_toll() if toll_on else TollConfig.from_dict({"enabled": False}),
    )
    opt.fleet_state = SimpleNamespace(history={0: dict(plan), 1: dict(plan)})
    opt._annual_km = dict(km)
    opt._vehicle_km = dict(km)
    opt._toll_shares = (
        TollShares(
            share_by_vehicle=dict(shares),
            source_by_vehicle={v: "measured" for v in shares},
            local_id_by_vehicle={},
            file="x",
            file_sha256="0",
            column="tolled_share",
            forwarder="9",
            depot_mean=0.5,
        )
        if toll_on
        else None
    )
    return opt


KM = {"bev0": 90_000.0, "bev1": 30_000.0, "bev2": 60_000.0}
SHARES = {"bev0": 0.9, "bev1": 0.3, "bev2": 0.6}


@pytest.mark.parametrize("year, idx", [(2025, 0), (2030, 1)])
def test_tco_carries_both_toll_terms_base_and_diesel_only_alike(year, idx):
    base_plan = {"bev0": BET, "bev1": ICET, "bev2": ICET}
    diesel_plan = {v: ICET for v in KM}
    stage = {"npv_discounted": -1_000_000.0}
    on = _stub_optimizer(base_plan, KM, SHARES)._diesel_opex_for_stage(idx, year, dict(stage))
    off = _stub_optimizer(base_plan, KM, SHARES, toll_on=False)._diesel_opex_for_stage(idx, year, dict(stage))
    assert "toll_discounted_eur" not in off
    assert on["npv_discounted_incl_diesel"] == pytest.approx(off["npv_discounted_incl_diesel"])  # D41 kept
    assert on["npv_discounted_tco"] == pytest.approx(off["npv_discounted_tco"] - on["toll_discounted_eur"])
    to_base = discount_factor(year, 2025, WACC)
    annuity = acc_discount_factor(5, WACC, occurs_at_begin=False)
    bet_rate = {2025: 0.0, 2030: 0.118}[year]
    assert on["toll_diesel_discounted_eur"] == pytest.approx((30_000 * 0.3 + 60_000 * 0.6) * 0.348 * annuity * to_base)
    assert on["toll_bet_discounted_eur"] == pytest.approx(90_000 * 0.9 * bet_rate * annuity * to_base)
    # diesel-only counterfactual: same function, every truck on diesel toll, no BET toll
    d = _stub_optimizer(diesel_plan, KM, SHARES)._diesel_opex_for_stage(idx, year, dict(stage))
    assert d["toll_bet_discounted_eur"] == 0.0
    assert d["toll_diesel_discounted_eur"] == pytest.approx(
        sum(KM[v] * SHARES[v] for v in KM) * 0.348 * annuity * to_base
    )


def test_vehicle_records_carry_the_toll_and_sum_to_the_stage_terms():
    from tandem.plan.vehicle_records import TOLL_FIELDS

    plan = {"bev0": BET, "bev1": ICET, "bev2": ICET}
    opt = _stub_optimizer(plan, KM, SHARES)
    terms = opt._toll_terms(1, 2030, plan, KM)
    stage = opt._diesel_opex_for_stage(1, 2030, {"npv_discounted": -1.0})
    assert TOLL_FIELDS == TOLL_VEHICLE_FIELDS
    for key in ("toll_diesel_discounted_eur", "toll_bet_discounted_eur", "toll_diesel_eur", "toll_bet_eur"):
        assert sum(t[key] for t in terms.values()) == pytest.approx(stage[key])
    assert terms["bev0"]["toll_bet_discounted_eur"] > 0 and terms["bev0"]["toll_diesel_discounted_eur"] == 0


def test_build_vehicle_records_writes_toll_fields_or_none():
    from tandem.plan.vehicle_records import TOLL_FIELDS, build_vehicle_records

    def score():
        return SimpleNamespace(
            electrification_class=1,
            priority_margin=0.1,
            infeasible_day_frac=0.0,
            adaptation_day_frac=0.0,
            driving_days=200,
            depot_failed_days=0,
            backup_failed_days=None,
        )

    plan = {"bev0": BET, "bev1": ICET}
    state = SimpleNamespace(
        history={0: plan},
        scores={v: score() for v in plan},
        electrified_vehicle_ids=lambda idx: ["bev0"],
        in_scope=lambda v: True,
    )
    terms = toll_terms_by_vehicle(
        plan, {"bev0": 1e4, "bev1": 2e4}, {"bev0": 0.5, "bev1": 0.5}, 0.348, 0.0, 5, WACC, 1.0
    )
    recs = build_vehicle_records(
        state, 0, [2025], discount_factor=1.0, annual_km=None, diesel_terms=None, bet_blocks=None, toll_terms=terms
    )
    assert recs[1]["toll_diesel_discounted_eur"] == pytest.approx(terms["bev1"]["toll_diesel_discounted_eur"])
    assert recs[0]["tolled_share"] == 0.5
    bare = build_vehicle_records(
        state, 0, [2025], discount_factor=1.0, annual_km=None, diesel_terms=None, bet_blocks=None
    )
    assert all(bare[0][f] is None for f in TOLL_FIELDS)


def test_manifest_reports_both_toll_terms_and_per_stage():
    from tandem.plan.manifest import kpis_from_stage_results

    stages = {
        2025: {
            "stage_year": 2025,
            "npv_discounted": -10.0,
            "npv_discounted_tco": -20.0,
            "toll_diesel_discounted_eur": 3.0,
            "toll_bet_discounted_eur": 0.0,
            "toll_discounted_eur": 3.0,
            "toll_diesel_eur": 4.0,
            "toll_bet_eur": 0.0,
        },
        2030: {
            "stage_year": 2030,
            "npv_discounted": -10.0,
            "npv_discounted_tco": -20.0,
            "toll_diesel_discounted_eur": 1.0,
            "toll_bet_discounted_eur": 2.0,
            "toll_discounted_eur": 3.0,
            "toll_diesel_eur": 1.5,
            "toll_bet_eur": 2.5,
        },
    }
    k = kpis_from_stage_results(stages)
    assert k["toll_diesel_total_discounted_eur"] == 4.0
    assert k["toll_bet_total_discounted_eur"] == 2.0
    assert k["toll_total_discounted_eur"] == 6.0
    assert k["per_stage"]["2030"]["toll_bet_eur"] == 2.5
    schema = json.loads((REPO / "docs/manifest.schema.json").read_text(encoding="utf-8"))
    for name in ("toll_diesel_total_discounted_eur", "toll_bet_total_discounted_eur", "toll_total_discounted_eur"):
        assert schema["properties"]["kpis"]["properties"][name]["description"]
    no_toll = kpis_from_stage_results({2025: {"stage_year": 2025, "npv_discounted": -1.0}})
    assert "toll_total_discounted_eur" not in no_toll


# --- 4. D55 selection ----------------------------------------------------------------------------------


def test_saving_includes_the_toll_difference_from_the_same_function():
    to_base = discount_factor(2030, 2025, WACC)
    sav = toll_savings_by_vehicle(KM, SHARES, 0.348, 0.118, 5, WACC, to_base)
    as_icet = toll_terms_by_vehicle({v: ICET for v in KM}, KM, SHARES, 0.348, 0.118, 5, WACC, to_base)
    as_bet = toll_terms_by_vehicle({v: BET for v in KM}, KM, SHARES, 0.348, 0.118, 5, WACC, to_base)
    for v in KM:
        assert sav[v] == pytest.approx(as_icet[v]["toll_diesel_discounted_eur"] - as_bet[v]["toll_bet_discounted_eur"])
    # at the 2025 rates (BET exempt) the saving is the whole diesel toll
    sav25 = toll_savings_by_vehicle(KM, SHARES, 0.348, 0.0, 5, WACC, 1.0)
    assert sav25["bev1"] == pytest.approx(30_000 * 0.3 * 0.348 * acc_discount_factor(5, WACC, False))


def test_optimizer_savings_are_diesel_savings_plus_toll_difference():
    plan = {v: ICET for v in KM}
    on = _stub_optimizer(plan, KM, SHARES)
    off = _stub_optimizer(plan, KM, SHARES, toll_on=False)
    s_on, s_off = on._diesel_savings_by_stage(KM), off._diesel_savings_by_stage(KM)
    for idx, year in enumerate(on.config.stages[:2]):
        toll = toll_savings_by_vehicle(
            KM, SHARES, 0.348, {2025: 0.0, 2030: 0.118}[year], 5, WACC, discount_factor(year, 2025, WACC)
        )
        for v in KM:
            assert s_on[idx][v] == pytest.approx(s_off[idx][v] + toll[v])


def test_toll_share_can_reverse_the_km_order():
    """Two trucks, the shorter one drives mostly on tolled roads: with toll it saves more."""
    km = {"bev0": 50_000.0, "bev1": 45_000.0}
    shares = {"bev0": 0.1, "bev1": 0.95}
    plan = {v: ICET for v in km}
    off = _stub_optimizer(plan, km, shares, toll_on=False)._diesel_savings_by_stage(km)[0]
    on = _stub_optimizer(plan, km, shares)._diesel_savings_by_stage(km)[0]
    assert off["bev0"] > off["bev1"]
    assert on["bev1"] > on["bev0"]


def test_order_check_prices_sets_with_the_stage_terms_that_carry_the_toll():
    """M2 (order_check.StageOneEvaluator.evaluate) calls _diesel_opex_for_stage, whose toll comes
    from toll_terms_by_vehicle, the function behind the D55 savings."""
    src = (REPO / "src/tandem/plan/order_check.py").read_text(encoding="utf-8")
    assert "cand._diesel_opex_for_stage(0, self.year, result)" in src
    seq = (REPO / "src/tandem/plan/sequential_optimizer.py").read_text(encoding="utf-8")
    assert seq.count("toll_terms_by_vehicle(") == 1  # one call site, _toll_terms
    assert "toll_savings_by_vehicle(" in seq
    toll_src = (REPO / "src/tandem/plan/toll.py").read_text(encoding="utf-8")
    body = toll_src[toll_src.index("def toll_savings_by_vehicle") :]
    assert "toll_terms_by_vehicle(" in body


# --- 5. configs and sensitivities ----------------------------------------------------------------------


def _chain(*extra):
    return MultiStageConfig.from_yaml_chain([str(REPO / c) for c in BASE_CHAIN + list(extra)])


def test_base_chain_reads_the_depot_share_source():
    cfg = _chain()
    assert cfg.toll.enabled and cfg.toll.forwarder == "1"
    assert cfg.toll.tolled_share_file == "data/processed/toll/depot_a_toll_trucks.csv"
    assert cfg.toll.share_column == "tolled_share" and cfg.toll.missing_truck == "raise"
    assert cfg.toll.diesel_rate(2040) == 0.348
    assert [cfg.toll.bet_rate(y) for y in cfg.stages] == [0.0, 0.118, 0.168, 0.168, 0.168, 0.168]
    assert not [k for k in cfg.unsourced_parameters() if k.startswith("toll")]


def test_base_yaml_alone_refuses_a_run_with_toll():
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml")])
    missing = cfg.unsourced_parameters()
    assert "toll.forwarder" in missing and "toll.tolled_share_file" in missing


def test_toll_off_switches_everything_off():
    cfg = _chain("configs/sensitivity/toll_off.yaml")
    assert cfg.toll is not None and not cfg.toll.enabled
    assert cfg.toll.unsourced(cfg.stages) == []
    with pytest.raises(ValueError):
        cfg.toll.diesel_rate(2025)


@pytest.mark.parametrize("name, column", [("toll_share_low", "p05"), ("toll_share_high", "p95")])
def test_share_band_sensitivities_change_only_the_column(name, column):
    base = _chain()
    cfg = _chain(f"configs/sensitivity/{name}.yaml")
    assert cfg.toll.share_column == column
    assert cfg.toll.to_manifest() | {"share_column": "tolled_share"} == base.toll.to_manifest()


def test_eu75_bet_case_still_loads_and_changes_only_the_bet_path():
    base = _chain()
    cfg = _chain("configs/sensitivity/d44a_toll_bet_eu75.yaml")
    assert [cfg.toll.bet_rate(y) for y in cfg.stages] == [0.0, 0.036, 0.052, 0.052, 0.052, 0.052]
    assert cfg.toll.diesel_rate(2030) == base.toll.diesel_rate(2030)
    assert cfg.toll.tolled_share_file == base.toll.tolled_share_file


def test_old_share_key_and_missing_switch_are_rejected():
    with pytest.raises(ValueError, match="tolled_km_share"):
        TollConfig.from_dict({"enabled": True, "tolled_km_share": 0.5})
    with pytest.raises(ValueError, match="enabled"):
        TollConfig.from_dict({"diesel_eur_per_km": 0.348})
    with pytest.raises(ValueError):
        _toll(share_column="median")
    with pytest.raises(ValueError):
        _toll(missing_truck="zero")
    assert TollConfig.from_dict(None) is None
    # a config snapshot up to v2.1 (unwired block with the old key, no switch) loads as no toll
    assert TollConfig.from_dict({"diesel_eur_per_km": 0.348, "tolled_km_share": "TODO(param)"}) is None


def test_v21_snapshot_without_the_block_has_no_toll(tmp_path):
    raw = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))
    raw.pop("toll")
    path = tmp_path / "v21.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert MultiStageConfig.from_yaml_chain([str(path)]).toll is None


# --- 6. real optimizer on the Depot A chain with a fixture share file ------------------------------------


@pytest.mark.skipif(
    not vehicle_map_path(REPO / "data/processed/inputs/depot_a/timeseries/bev_log_365d.csv").is_file(),
    reason="Depot A log or its vehicle map not present (data/ is not in git)",
)
def test_depot_a_optimizer_reads_shares_through_the_map_and_orders_by_them(tmp_path):
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    local = read_vehicle_map(REPO / "data/processed/inputs/depot_a/timeseries/bev_log_365d.csv")
    shares = {int(v): round(0.05 + 0.05 * i, 2) for i, v in enumerate(local["vehicle_id"])}
    share_file = tmp_path / "depot_a_fixture.csv"
    pd.DataFrame(
        {
            "vehicle_id": list(shares),
            "tolled_share": list(shares.values()),
            "p05": list(shares.values()),
            "p95": list(shares.values()),
            "n_tracks": 15,
        }
    ).to_csv(share_file, index=False)
    fixture = tmp_path / "toll_fixture.yaml"
    fixture.write_text(yaml.safe_dump({"toll": {"tolled_share_file": str(share_file)}}), encoding="utf-8")
    scen = REPO / "data/processed/inputs/depot_a/scenarios/base_180d.csv"
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in BASE_CHAIN] + [str(fixture)])
    opt = SequentialStageOptimizer(cfg, scen, tmp_path / "run")
    assert opt._toll_shares.share_by_vehicle == {f"bev{i}": shares[int(v)] for i, v in enumerate(local["vehicle_id"])}
    record = json.loads((tmp_path / "run" / "toll_shares.json").read_text(encoding="utf-8"))
    assert record["trucks"] == 18 and record["forwarder"] == "1"
    cfg_off = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in BASE_CHAIN] + [str(REPO / "configs/sensitivity/toll_off.yaml")]
    )
    off = SequentialStageOptimizer(cfg_off, scen, tmp_path / "off")
    assert off._toll_shares is None
    s_on, s_off = opt._diesel_savings_by_stage(opt._annual_km), off._diesel_savings_by_stage(off._annual_km)
    toll = toll_savings_by_vehicle(opt._annual_km, opt._toll_shares.share_by_vehicle, 0.348, 0.0, 5, cfg.wacc, 1.0)
    for v in toll:
        assert s_on[0][v] == pytest.approx(s_off[0][v] + toll[v])


# --- 6. Time-based charge (UK HGV Road User Levy, docs/parameters_matrix.csv ---------------

UK_LEVY = {
    "enabled": True,
    "diesel_eur_per_km": 0.0,
    "bet_eur_per_km_trajectory": {y: 0.0 for y in (2025, 2030, 2035, 2040, 2045, 2050)},
    "forwarder": None,
    "tolled_share_file": None,
    "diesel_eur_per_vehicle_year": 697,
}


def test_levy_is_added_per_truck_and_year_and_discounted_like_the_toll():
    km = {"bev0": 80_000.0, "bev1": 50_000.0}
    share = {"bev0": 0.0, "bev1": 0.0}
    to_base = discount_factor(2035, 2025, WACC)
    out = toll_terms_by_vehicle({"bev0": ICET, "bev1": BET}, km, share, 0.0, 0.0, 5, WACC, to_base, 697.0, 558.0)
    annuity = acc_discount_factor(5, WACC, occurs_at_begin=False)
    assert out["bev0"]["toll_diesel_eur"] == pytest.approx(697.0 * 5)
    assert out["bev0"]["toll_diesel_discounted_eur"] == pytest.approx(697.0 * annuity * to_base)
    assert out["bev1"]["toll_bet_eur"] == pytest.approx(558.0 * 5)
    # with a per-km toll as well, the two add up
    both = toll_terms_by_vehicle({"bev0": ICET}, km, {"bev0": 0.5}, 0.348, 0.0, 5, WACC, 1.0, 697.0, 0.0)
    assert both["bev0"]["toll_diesel_eur"] == pytest.approx((80_000 * 0.5 * 0.348 + 697.0) * 5)
    sav = toll_savings_by_vehicle(km, share, 0.0, 0.0, 5, WACC, to_base, 697.0, 0.0)
    assert sav["bev0"] == pytest.approx(697.0 * annuity * to_base) == pytest.approx(sav["bev1"])
    st = toll_stage_terms(out, 0.0, 0.0, 697.0, 558.0)
    assert st["toll_diesel_levy_eur_per_vehicle_year"] == 697.0 and st["toll_bet_levy_eur_per_vehicle_year"] == 558.0
    assert "toll_diesel_levy_eur_per_vehicle_year" not in toll_stage_terms(out, 0.348, 0.0)  # DE fields unchanged


def test_levy_config_without_distance_toll_reads_no_share_file(tmp_path):
    toll = TollConfig.from_dict(UK_LEVY)
    assert not toll.reads_shares and toll.unsourced([2025, 2030]) == []
    assert toll.diesel_levy(2030) == 697.0 and toll.bet_levy(2030) == 0.0
    shares = load_tolled_shares(toll, ["bev0", "bev1"], tmp_path / "no_log_needed.csv")
    assert shares.share_by_vehicle == {"bev0": 0.0, "bev1": 0.0} and shares.file is None
    man = toll.to_manifest()
    assert man["diesel_eur_per_vehicle_year"] == 697.0 and man["forwarder"] is None
    # DE: no levy keys, manifest keys as before
    assert "diesel_eur_per_vehicle_year" not in _toll().to_manifest()
    assert _toll().diesel_levy(2030) == 0.0 and _toll().bet_levy(2050) == 0.0


def test_levy_config_rejects_what_it_cannot_price():
    # null share source with a per-km rate other than 0
    assert TollConfig.from_dict(dict(UK_LEVY, diesel_eur_per_km=0.348)).unsourced([2025]) != []
    # TODO(param) charge or path is reported, never priced
    assert "toll.diesel_eur_per_vehicle_year" in TollConfig.from_dict(
        dict(UK_LEVY, diesel_eur_per_vehicle_year="TODO(param)")
    ).unsourced([2025])
    path = {2025: 0, 2030: "TODO(param)"}
    assert "toll.bet_eur_per_vehicle_year_trajectory.2030" in TollConfig.from_dict(
        dict(UK_LEVY, bet_eur_per_vehicle_year_trajectory=path)
    ).unsourced([2025, 2030])
    with pytest.raises(ValueError):
        TollConfig.from_dict(dict(UK_LEVY, tolled_share_file="x.csv"))  # only one of the two null
    with pytest.raises(ValueError):
        TollConfig.from_dict(dict(UK_LEVY, diesel_eur_per_vehicle_year=-1))
    with pytest.raises(ValueError):
        TollConfig.from_dict(dict(UK_LEVY, bet_eur_per_vehicle_year_trajectory={2030: -5}))


def test_optimizer_savings_include_the_levy():
    plan = {v: ICET for v in KM}
    opt = _stub_optimizer(plan, KM, SHARES)
    opt.config.toll = TollConfig.from_dict(UK_LEVY)
    opt._toll_shares = load_tolled_shares(opt.config.toll, list(KM), Path("unused.csv"))
    off = _stub_optimizer(plan, KM, SHARES, toll_on=False)
    s_on, s_off = opt._diesel_savings_by_stage(KM), off._diesel_savings_by_stage(KM)
    levy = 697.0 * acc_discount_factor(5, WACC, occurs_at_begin=False)
    for v in KM:
        assert s_on[0][v] == pytest.approx(s_off[0][v] + levy)
        assert s_on[1][v] == pytest.approx(s_off[1][v] + levy * discount_factor(2030, 2025, WACC))
