"""D162 (Applied Energy review M6, M7, Anna 2026-11-18): the run variants and config files for the review runs.

Checks the stacks, not results: every new variant loads, changes what it says against its base run, and has the
diesel-only twin its TCO difference needs. The quota revenues are recomputed from docs/parameters_matrix.csv."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig

REPO = Path(__file__).resolve().parents[1]


def _rv():
    spec = importlib.util.spec_from_file_location("run_variant_d162", REPO / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RV = _rv()
V = RV.VARIANTS


def _cfg(name):
    return MultiStageConfig.from_yaml_chain([str(REPO / c) for c in V[name]["configs"]])


def _tonnes(factor):
    """t CO2e per BET and year (docs/parameters_matrix.csv: 54,800 kWh x 0.0036 GJ/kWh x factor x
    (94 - 0.4 x 113) kg/GJ."""
    return 54_800 * 0.0036 * factor * (94 - 0.4 * 113) / 1000.0


FACTORS = {2025: 2.4, 2030: 4.0, 2035: 2.5, 2040: 1.0, 2045: 1.0, 2050: 1.0}


@pytest.mark.parametrize("price", [100, 150])
def test_quota_files_are_tonnes_times_price(price):
    rates = yaml.safe_load((REPO / f"configs/sensitivity/d162_ghg_quota_{price}.yaml").read_text())["ghg_quota"]
    assert rates["enabled"] is True
    for y, f in FACTORS.items():
        assert rates["revenue_eur_per_bet_year"][y] == round(_tonnes(f) * price)
    base = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))["ghg_quota"]
    for y, f in FACTORS.items():  # the same rule reproduces the base case at 260 / 1.02 EUR2025/t
        assert base["revenue_eur_per_bet_year"][y] == round(_tonnes(f) * 260 / 1.02)


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
@pytest.mark.parametrize("price", [100, 150])
def test_quota_variants_change_only_the_quota(depot, price):
    name = f"{depot}_sens_ghg_quota_{price}"
    assert V[name]["configs"] == V[RV.BASE_RUN[depot]]["configs"] + [f"configs/sensitivity/d162_ghg_quota_{price}.yaml"]
    assert _cfg(name).ghg_quota.rate(2030) == round(_tonnes(4.0) * price)
    assert "uk_depot_c_sens_ghg_quota_100" not in V  # Depot C earns no German quota


def test_frozen_costs_at_depot_c_with_twin():
    base = V["uk_depot_c_base"]["configs"]
    frozen = V["uk_depot_c_costs_frozen_2025"]["configs"]
    assert (
        frozen
        == base[: base.index("configs/sensitivity/diesel_opex_ets2.yaml")]
        + ["configs/no_tech_learning.yaml"]
        + base[base.index("configs/sensitivity/diesel_opex_ets2.yaml") :]
    )
    assert V["uk_depot_c_diesel_only_costs_frozen_2025"]["configs"] == frozen + ["configs/scenarios/diesel_only.yaml"]
    cfg = _cfg("uk_depot_c_costs_frozen_2025")
    assert not cfg.icet_costs.capex_eur_by_year
    assert _cfg("uk_depot_c_base").icet_costs.capex_eur_by_year


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
@pytest.mark.parametrize("case", ["wacc", "electricity_price"])
@pytest.mark.parametrize("side", ["low", "high"])
def test_sweeps_have_diesel_twins(depot, case, side):
    bet = V[f"{depot}_sens_{case}_{side}"]
    twin = V[f"{depot}_diesel_only_sens_{case}_{side}"]
    assert twin["configs"] == bet["configs"] + ["configs/scenarios/diesel_only.yaml"]
    assert twin.get("scenario") == bet.get("scenario")


def test_factorial_at_depot_a_covers_every_cell_once():
    levels = RV.FACTORIAL_A_LEVELS
    cells = [(w, v, d) for w in levels["wacc"] for v in levels["vp"] for d in levels["diesel"]]
    assert len(cells) == 18
    new = 0
    for cell in cells:
        if cell in RV.FACTORIAL_A_EXISTING:
            assert RV.FACTORIAL_A_EXISTING[cell] in V
            assert RV.factorial_a_name(*cell) not in V
            continue
        new += 1
        name = RV.factorial_a_name(*cell)
        files = [levels["wacc"][cell[0]], levels["vp"][cell[1]], levels["diesel"][cell[2]]]
        assert V[name]["configs"] == V["depot_a_base"]["configs"] + [f for f in files if f]
        assert V[RV.factorial_a_name(*cell, True)]["configs"] == V[name]["configs"] + [
            "configs/scenarios/diesel_only.yaml"
        ]
        assert sum(f is not None for f in files) >= 2
    assert new == 12
    cfg = _cfg(RV.factorial_a_name("high", "hc_ltm", "uba"))
    assert cfg.wacc == pytest.approx(0.0775)


def test_existing_factorial_cells_have_their_twins():
    for cell, bet in RV.FACTORIAL_A_EXISTING.items():
        twin = bet.replace("depot_a_", "depot_a_diesel_only_", 1) if bet != "depot_a_base" else "depot_a_diesel_only"
        assert twin in V, twin


def _overrides(name):
    return {(o["block"], o["key"]): o["value"] for o in _cfg(name).scenario_overrides}


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
def test_peak15_runs_bill_the_15_minute_peak(depot):
    bet = f"{depot}_check_timestep_15min_peak15"
    twin = f"{depot}_diesel_only_check_timestep_15min_peak15"
    assert V[twin]["configs"] == V[bet]["configs"] + ["configs/scenarios/diesel_only.yaml"]
    ov = _overrides(bet)
    assert ov[("scenario", "timestep")] == "15min"
    assert ov[("grid", "peak_period_measurement")] == "15min"
    old = _overrides(f"{depot}_check_timestep_15min")  # the check runs keep the template's 1h measurement
    assert ("grid", "peak_period_measurement") not in old
    if depot == "depot_b":  # the 50 kW level of the Depot B base run survives the list merge
        level = {
            (o["block"], o["key"]): o["value"]
            for o in yaml.safe_load((REPO / "configs/charging_levels/depot_50kw.yaml").read_text())[
                "scenario_overrides"
            ]
        }
        for k, v in level.items():
            assert ov[k] == v


def test_hybrid_extra_config_suffix_and_check(tmp_path):
    from tandem.plan.timing.hybrid_run import extra_configs, sens_suffix

    files = extra_configs([Path("configs/sensitivity/d108_vehicle_prices_hoppe_hc_ltm.yaml")])
    assert sens_suffix(files) == "_sens_d108_vehicle_prices_hoppe_hc_ltm"
    assert sens_suffix([]) == ""
    with pytest.raises(FileNotFoundError):
        extra_configs([Path("configs/sensitivity/nope.yaml")])
    outside = tmp_path / "x.yaml"
    outside.write_text("{}")
    with pytest.raises(ValueError):
        extra_configs([outside])


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
def test_hourly_billing_15min_runs_have_diesel_twins(depot):
    """Code check 2026-11-18: 15-min step with hourly billing has its own diesel twin, so step and billing period
    separate (1h/1h -> 15min/1h -> 15min/15min, each against its twin)."""
    bet = f"{depot}_check_timestep_15min"
    twin = f"{depot}_diesel_only_check_timestep_15min"
    assert V[twin]["configs"] == V[bet]["configs"] + ["configs/scenarios/diesel_only.yaml"]
    ov = _overrides(twin)
    assert ov[("scenario", "timestep")] == "15min"
    assert ("grid", "peak_period_measurement") not in ov
