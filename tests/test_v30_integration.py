"""v3.0 integration of model/v3.0-fleet-costs and model/v3.0-energy-charging (2026-10-27).

1. One TODO(param) guard: MultiStageConfig.unsourced_parameters / check_runnable cover the keys
   of both branches (D74, D75, D73 d, D71 a, D21) and list every missing key at once.
2. The production chains carry Anna's values of 2026-10-27 and start (no TODO(param) left):
   maintenance per km (D74), tailpipe factor and fuel rate per depot (D75), solar market value
   (D73), roof limit (D73).
3. Depot B derived runs build on the D69 base run (50 kW screening, D69 a, D71 note 5, D77 b).
4. D76 vintage correction with the D71 park: charger vintages per point class and stage.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from tandem.plan.config_loader import TODO_PARAM, MultiStageConfig
from tandem.plan.vintage import build_park_vintages, compute_vintage_correction, park_component

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/base.yaml"
DEPOTS = {"depot_a": REPO / "configs/depots/depot_a.yaml", "depot_b": REPO / "configs/depots/depot_b_180d.yaml"}
YEARS = (2025, 2030, 2035, 2040, 2045, 2050)
# D125: Hoppe et al. 2026 BAU from 2030, 2025 the D108 (3) value (was UBA/Prognos 2026 Tab. 11 0.389 / 0.413 /
# 0.437 / 0.462 / 0.462 / 0.462, before that 0.383 / 0.425 / 0.462 / 0.493 / 0.519 / 0.540).
BASE_FUEL = {2025: 0.389, 2030: 0.597, 2035: 0.692, 2040: 0.806, 2045: 0.803, 2050: 0.739}


def _run_variant():
    spec = importlib.util.spec_from_file_location("run_variant_v30", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- 1. one guard ---------------------------------------------------------------------------


def test_guard_lists_the_keys_of_both_branches_at_once(tmp_path):
    todo = tmp_path / "todo.yaml"
    todo.write_text(
        yaml.safe_dump(
            {
                "vehicle_maintenance": {"diesel_eur_per_km": TODO_PARAM},
                "diesel_tailpipe_co2": {"kg_per_km": TODO_PARAM},
                "pv_feedin_tariff": {"eur_per_kwh": {2040: TODO_PARAM}},
                "pv_roof": {"size_block_max_kwp": TODO_PARAM},
                "charging_park": {"min_window_h": TODO_PARAM},
            }
        )
    )
    cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOTS["depot_a"]), str(todo)])
    missing = cfg.unsourced_parameters()
    assert missing == [
        "vehicle_maintenance.diesel_eur_per_km",
        "diesel_tailpipe_co2.kg_per_km",
        "pv_feedin_tariff.eur_per_kwh.2040",
        "pv_roof.size_block_max_kwp",
        "charging_park.min_window_h",
    ]
    with pytest.raises(ValueError) as exc:
        cfg.check_runnable()
    for key in missing:
        assert key in str(exc.value)


# --- 2. production chains with Anna's values -------------------------------------------------


@pytest.mark.parametrize(
    "variant", ["depot_a_base", "depot_b_charger_50kw", "depot_b_base", "depot_a_diesel_only", "depot_b_diesel_only"]
)
def test_production_chains_have_no_todo_left(variant):
    spec = _run_variant().VARIANTS[variant]
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in spec["configs"]])
    assert cfg.unsourced_parameters() == []
    cfg.check_runnable()


@pytest.mark.parametrize("depot, litres, kg, roof", [("depot_a", 25.1, 0.670, 340.0), ("depot_b", 26.0, 0.694, 233)])
def test_depot_values(depot, litres, kg, roof):
    cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOTS[depot])])
    assert cfg.vehicle_maintenance.mode == "per_km"
    assert cfg.vehicle_maintenance.diesel_eur_per_km == 0.219
    assert cfg.vehicle_maintenance.bet_eur_per_km == 0.157
    assert cfg.diesel_tailpipe_co2.kg_per_km_value() == kg
    assert kg == pytest.approx(litres / 100 * 2.67, abs=5e-4)  # GLEC v2.0, docs/parameters_matrix.csv
    assert cfg.pv_roof_size_block_max_kwp == roof
    assert [cfg.pv_feedin_tariff.price_eur_per_kwh(y) for y in YEARS] == [0.04508] * 6
    fr = cfg.fleet_replacement
    assert fr.diesel_opex_eur_per_km == fr.diesel_opex_trajectory[2025]
    # Base path (28.3 l/100 km) scaled by the questionnaire consumption. Since D108 (3) the depot rate is
    # computed from the litre price directly, so it agrees up to the 0.001 rounding of the base path.
    for year in YEARS:
        assert fr.diesel_opex_trajectory[year] == pytest.approx(BASE_FUEL[year] * litres / 28.3, abs=5e-4)


def test_base_fuel_path_is_still_the_28_3_litre_basis():
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))["fleet_replacement"]
    assert raw["diesel_opex_trajectory"] == BASE_FUEL


# --- 3. Depot B base run (D69 a) -------------------------------------------------------------


def test_depot_b_derived_runs_build_on_the_50kw_base_run():
    rv = _run_variant()
    assert rv.BASE_RUN == {"depot_a": "depot_a_base", "depot_b": "depot_b_charger_50kw"}
    base = rv.VARIANTS["depot_b_charger_50kw"]["configs"]
    assert base[-1] == "configs/charging_levels/depot_50kw.yaml"
    for name in (
        "depot_b_costs_frozen_2025",
        "depot_b_public_dc_motorway_only",
        "depot_b_diesel_only",
        "depot_b_check_vehicle_order_sampled",
    ):
        assert "configs/charging_levels/depot_50kw.yaml" in rv.VARIANTS[name]["configs"], name
    assert "configs/charging_levels/depot_50kw.yaml" not in rv.VARIANTS["depot_b_base"]["configs"]
    assert rv.VARIANTS["depot_b_charger_350kw"]["configs"][-1] == "configs/charging_levels/depot_350kw.yaml"


# --- 4. vintage correction with the park ----------------------------------------------------


def test_park_vintages_per_class_and_stage():
    parks = {
        2025: {"points": {"50": 2}},
        2030: None,
        2035: {"points": {"50": 5, "150": 1}},
        2040: {"points": {"50": 5, "150": 1}},
    }
    factor = {2025: 1.0, 2030: 0.9, 2035: 0.9, 2040: 0.9}
    price = {50: 100.0, 150: 300.0}
    vintages = build_park_vintages(parks, 10.0, lambda y, kw: price[int(kw)] * factor[y])
    got = [(v.component, v.install_year, v.quantity, v.price_at_install, v.retire_year) for v in vintages]
    assert got == [
        ("charger_50kw", 2025, 2.0, 100.0, 2035.0),
        ("charger_50kw", 2035, 3.0, 90.0, 2045.0),
        ("charger_150kw", 2035, 1.0, 270.0, 2045.0),
    ]
    prices = {y: {park_component(kw): price[kw] * factor[y] for kw in price} for y in factor}
    corr = compute_vintage_correction(
        vintages, list(factor), prices, base_year=2025, wacc=0.0, stage_duration_years=5.0
    )
    # Only the two 2025 points differ from the replacement basis, in 2030 (2035 they retire).
    assert corr.by_stage[2025] == 0.0
    assert corr.by_stage[2030] > 0.0
    assert corr.by_stage[2035] == 0.0 and corr.by_stage[2040] == 0.0


def test_shrinking_park_is_refused():
    with pytest.raises(ValueError, match="fewer"):
        build_park_vintages({2025: {"points": {"50": 3}}, 2030: {"points": {"50": 2}}}, 10.0, lambda y, kw: 1.0)
