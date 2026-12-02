"""
Parameter alignment with chapter 4 (docs/decisions.md D23, D24, D26, D27).

The values themselves live in one place, docs/parameters_matrix.csv (the master),
and are propagated by scripts/apply_parameters.py. These tests do not pin those
values a second time. They check two things instead:

1. The master and every config or scenario template it targets agree, for both
   depots (test_master_has_no_drift). A hand edit in a config or a forgotten
   `apply_parameters.py --write` fails here.
2. Relations between values that a single wrong edit would silently break:
   maintenance counted twice, the C2 window drifting away from the dispatch window,
   a charger cost that does not belong to the charger power, half of a tariff
   package, a real WACC that is not derived from its nominal basis, an ETS2 diesel
   path that is not rebased onto the fuel-only rate, toll leaking into an objective.

The scenario templates live under data/ and are not in git. Tests that need them
skip when they are absent, the config-only tests always run.
"""

import csv
import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_YAML = REPO_ROOT / "configs" / "base.yaml"
TRENDS_YAML = REPO_ROOT / "configs" / "trends_2050.yaml"
SENSITIVITY_DIR = REPO_ROOT / "configs" / "sensitivity"
DEPOTS = {
    "depot_a": REPO_ROOT / "data/processed/inputs/depot_a/scenarios/base_180d.csv",
    "depot_b": REPO_ROOT / "data/processed/inputs/depot_b/scenarios/base_180d.csv",
    # D159: the synthetic example depot carries a copy of the German template, tracked in git
    "example": REPO_ROOT / "examples/example_depot/scenarios/base.csv",
}

# D108 (3), decided 2026-11-10: the diesel fuel path is the official UBA/Prognos 2026 Tab. 11 path
# (configs/trends_2050.yaml dieselpreis, end-user price incl. VAT in EUR2024/l):
# rate[year] = gross / 1.19 x 1.022 (CPI 2024 to 2025) x litres per km. Tab. 11 contains the CO2
# surcharge, so no CO2 term is added (no double counting). The chapter 4 bounds rise like the base
# path (additive). Replaces the D44 A2 formula 0.383 + 0.7735e-3 x (P - P2025).
CPI_2024_TO_2025 = 1.022
DIESEL_BOUND_FILES = {
    SENSITIVITY_DIR / "diesel_fuel_low.yaml": 0.189,
    SENSITIVITY_DIR / "diesel_fuel_high.yaml": 0.510,
}
DEPOT_LITRES_PER_KM = {"configs/depots/depot_a.yaml": 0.251, "configs/depots/depot_b_180d.yaml": 0.26}
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045, 2050]

# D125, decided 2026-11-11: from 2030 the base diesel path and the public DC (MCS) price come from Hoppe et al. 2026,
# BAU (fuelPricekWh.csv of the authors' dataset, copied to params/diesel_costs/sources/hoppe2026_dataset/). Every
# value there is EUR2020/kWh. Diesel rate = sum of the components x 1.219 (CPI 2020 to 2025) x 9.97 kWh/l (SI Note 3
# p.11) x litres per km. MCS price = sum x 1.219. Stage 2025 keeps the previous value (Hoppe starts in 2030). The
# UBA/Prognos path of D108 (3) is the sensitivity d125_diesel_uba_prognos_<depot>.yaml.
HOPPE_CSV = REPO_ROOT / "params/diesel_costs/sources/hoppe2026_dataset/fuelPricekWh.csv"
CPI_2020_TO_2025 = 1.219
HOPPE_KWH_PER_LITRE = 9.97
HOPPE_YEARS = [2030, 2035, 2040, 2045, 2050]
UK_LITRES_PER_KM = 0.283


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _scenario(depot: str) -> dict:
    path = DEPOTS[depot]
    if not path.exists():
        pytest.skip(f"scenario template {path} not present (data/ is not in git)")
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    values = {(r[0].strip(), r[1].strip()): r[2].strip() for r in rows[1:] if len(r) >= 3}
    values[("_meta", "path")] = path
    return values


def _num(value) -> float:
    return float(value)


@pytest.fixture(scope="module")
def base():
    return _load_yaml(BASE_YAML)


@pytest.fixture(params=sorted(DEPOTS))
def scen(request):
    return _scenario(request.param)


def _load_apply_parameters():
    spec = importlib.util.spec_from_file_location(
        "apply_parameters_under_test", REPO_ROOT / "scripts" / "apply_parameters.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- workflow


def test_master_has_no_drift():
    """Every master row equals its target, in base.yaml, the depot configs, the
    sensitivity configs and both scenario templates."""
    for path in DEPOTS.values():
        if not path.exists():
            pytest.skip(f"scenario template {path} not present (data/ is not in git)")
    ap = _load_apply_parameters()
    plan = ap.plan()
    assert plan.changes == [], f"config differs from master: {plan.changes}"
    assert plan.missing == [], f"master target not found: {plan.missing}"


def test_master_reaches_both_depots():
    """A plain csv: target is shared by both depots, depot-specific values use
    csvM: and csvS:. Without this the Depot B template silently keeps old values."""
    ap = _load_apply_parameters()
    assert set(ap.SCENARIOS) == {"M", "S"}
    assert ap.targets_of("csv:bev/ls") == ["M", "S"]
    assert ap.targets_of("csvM:bev/ls") == ["M"]
    assert ap.targets_of("csvS:bev/ls") == ["S"]


def test_config_chains_still_load(base):
    from tandem.plan.config_loader import MultiStageConfig

    for depot_cfg in ("configs/depots/depot_a.yaml", "configs/depots/depot_b_180d.yaml"):
        cfg = MultiStageConfig.from_yaml_chain([str(BASE_YAML), str(REPO_ROOT / depot_cfg)])
        assert cfg.fleet_replacement.diesel_opex_in_objective is False
        assert cfg.fleet_replacement.diesel_maintenance_eur_per_year > 0


# --------------------------------------------------------------------------- D26 maintenance


def test_bet_maintenance_is_counted_once(scen):
    """Chapter 4 carries BET vehicle maintenance in opex_spec_dist (0.13 EUR/km,
    Bakker 2025 Table 3) and sets the battery maintenance to 0. Both at once would
    count the battery twice."""
    if _num(scen[("bev", "opex_spec_dist")]) > 0:
        assert _num(scen[("bev", "mntex_spec")]) == 0.0
        assert _num(scen[("bev", "opex_spec")]) == 0.0


def test_bet_distance_rate_matches_the_log_unit(scen):
    """REVOL-E-TION multiplies opex_spec_dist with the bev_log column 'dist'. The
    legacy logs hold metres, the D20 builder writes km. Whatever the log, the
    resulting annual cost per truck must be a per-km rate times a plausible truck
    mileage, not that times 1000."""
    log = scen[("_meta", "path")].parent.parent / f"{scen[('vehicles', 'filename')]}.csv"
    if not log.exists():
        pytest.skip(f"{log} not present")
    df = pd.read_csv(log, header=[0, 1], index_col=0)
    days = _num(scen[("scenario", "sim_duration")])
    vehicles = sorted(set(df.columns.get_level_values(0)))
    annual_dist = sorted(df[(v, "dist")].astype(float).sum() * 365.0 / days for v in vehicles)
    median = annual_dist[len(annual_dist) // 2]
    annual_cost = _num(scen[("bev", "opex_spec_dist")]) * median
    # 0.05 to 0.30 EUR/km times 10,000 to 200,000 km/a, generous on both sides.
    assert 500.0 <= annual_cost <= 60_000.0, f"{annual_cost:.0f} EUR/a per truck"


def test_diesel_rate_is_fuel_only_and_maintenance_is_separate(base):
    """0.49 EUR/km contained 0.18 EUR/km maintenance. After D26 the km rate carries
    fuel only and maintenance is the separate annual amount, never both."""
    fr = base["fleet_replacement"]
    assert fr["diesel_opex_in_objective"] is False
    assert fr["diesel_maintenance_eur_per_year"] > 0
    assert fr["diesel_opex_trajectory"][2025] == pytest.approx(fr["diesel_opex_eur_per_km"], abs=1e-9)


def _tab11_rate(year: int, litres_per_km: float) -> float:
    gross = _load_yaml(TRENDS_YAML)["trends"]["dieselpreis"]["werte"][year]
    return gross / 1.19 * CPI_2024_TO_2025 * litres_per_km


def _hoppe_sum(country: str, carrier: str, scen: str = "Current policies", without=()) -> dict:
    """Sum of the BAU components of one energy carrier per year from the authors' fuelPricekWh.csv, EUR2020/kWh."""
    out = {}
    with open(HOPPE_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if (r["energyCarrierParameterScenario"] == "BAU" and r["paperScen"] == scen and r["country"] == country
                    and r["energyCarrier"] == carrier and r["parameter"] not in without):
                out[int(r["period"])] = out.get(int(r["period"]), 0.0) + float(r["value"].replace(",", "."))
    assert sorted(out) == HOPPE_YEARS, (country, carrier, scen)
    return out


def _hoppe_diesel_rate(year: int, litres_per_km: float, country: str = "DE", without=()) -> float:
    per_kwh = _hoppe_sum(country, "Diesel mix", without=without)[year]
    return per_kwh * CPI_2020_TO_2025 * HOPPE_KWH_PER_LITRE * litres_per_km


def test_hoppe_source_values_are_the_documented_ones():
    """D125: the copied dataset still gives the sums of params/diesel_costs/NOTES.md 10.2 and
    params/bet_vehicle/NOTES.md 9.1, and 'without CO2' is the authors' own Removed-CO2-price case."""
    assert _hoppe_sum("DE", "Diesel mix")[2030] == pytest.approx(0.173532, abs=1e-6)
    assert _hoppe_sum("DE", "MCS")[2030] == pytest.approx(0.455413, abs=1e-6)
    no_co2 = _hoppe_sum("UK", "Diesel mix", scen="Sensitivity | Current Policies | Removed CO2 price")
    for year, value in _hoppe_sum("UK", "Diesel mix", without=("CO2 tax",)).items():
        assert value == pytest.approx(no_co2[year], abs=1e-9), year


def test_base_diesel_path_is_hoppe_bau_from_2030():
    """D125: configs/base.yaml path = Hoppe BAU DE x 1.219 x 9.97 x 0.283 l/km from 2030, nothing added.
    2025 keeps the D108 (3) value, Tab. 11 gross / 1.19 x CPI x 0.283 l/km."""
    gross = _load_yaml(TRENDS_YAML)["trends"]["dieselpreis"]["werte"]
    assert gross == {2025: 1.6, 2030: 1.7, 2035: 1.8, 2040: 1.9, 2045: 1.9, 2050: 1.9}
    fr = _load_yaml(BASE_YAML)["fleet_replacement"]
    assert sorted(fr["diesel_opex_trajectory"]) == STAGE_YEARS
    assert fr["diesel_opex_eur_per_km"] == pytest.approx(fr["diesel_opex_trajectory"][2025], abs=1e-9)
    assert fr["diesel_opex_trajectory"][2025] == pytest.approx(_tab11_rate(2025, 0.283), abs=5e-4)
    for year in HOPPE_YEARS:
        assert fr["diesel_opex_trajectory"][year] == pytest.approx(_hoppe_diesel_rate(year, 0.283), abs=5e-4), year


@pytest.mark.parametrize("depot,litres", sorted(DEPOT_LITRES_PER_KM.items()))
def test_depot_diesel_path_is_hoppe_at_the_depot_consumption(depot, litres):
    fr = _load_yaml(REPO_ROOT / depot)["fleet_replacement"]
    assert fr["diesel_opex_eur_per_km"] == pytest.approx(fr["diesel_opex_trajectory"][2025], abs=1e-9)
    assert fr["diesel_opex_trajectory"][2025] == pytest.approx(_tab11_rate(2025, litres), abs=5e-5), depot
    for year in HOPPE_YEARS:
        expected = _hoppe_diesel_rate(year, litres)
        assert fr["diesel_opex_trajectory"][year] == pytest.approx(expected, abs=5e-5), (depot, year)


@pytest.mark.parametrize("depot,litres", sorted(DEPOT_LITRES_PER_KM.items()))
def test_uba_sensitivity_is_the_former_tab11_path_at_the_depot_consumption(depot, litres):
    """D125: the former base path per depot, one file each, so the depot consumption stays in the rate."""
    stem = Path(depot).stem.split("_")[0]
    fr = _load_yaml(SENSITIVITY_DIR / f"d125_diesel_uba_prognos_{stem}.yaml")["fleet_replacement"]
    assert fr["diesel_opex_in_objective"] is True
    assert fr["diesel_opex_eur_per_km"] == pytest.approx(fr["diesel_opex_trajectory"][2025], abs=1e-9)
    assert sorted(fr["diesel_opex_trajectory"]) == STAGE_YEARS
    for year, value in fr["diesel_opex_trajectory"].items():
        assert value == pytest.approx(_tab11_rate(year, litres), abs=5e-5), (depot, year)


@pytest.mark.parametrize("name,without", [("d127_uk_diesel_hoppe_with_co2", ()),
                                          ("d127_uk_diesel_hoppe_without_co2", ("CO2 tax",))])
def test_uk_hoppe_diesel_files_follow_the_uk_path(name, without):
    """D127 prepared: Hoppe BAU UK with and without its CO2 component, 2025 keeps today's UK rate of uk.yaml."""
    uk = _load_yaml(REPO_ROOT / "configs/countries/uk.yaml")["fleet_replacement"]
    fr = _load_yaml(SENSITIVITY_DIR / f"{name}.yaml")["fleet_replacement"]
    assert fr["diesel_opex_in_objective"] is True
    assert fr["diesel_opex_eur_per_km"] == uk["diesel_opex_eur_per_km"] == fr["diesel_opex_trajectory"][2025]
    assert sorted(fr["diesel_opex_trajectory"]) == STAGE_YEARS
    for year in HOPPE_YEARS:
        expected = _hoppe_diesel_rate(year, UK_LITRES_PER_KM, country="UK", without=without)
        assert fr["diesel_opex_trajectory"][year] == pytest.approx(expected, abs=5e-4), (name, year)


@pytest.mark.parametrize("path,country", [(BASE_YAML, "DE"),
                                          (SENSITIVITY_DIR / "d125_uk_public_charging_hoppe.yaml", "UK")],
                         ids=["base_DE", "uk_sensitivity"])
def test_public_dc_price_path_is_hoppe_mcs(path, country):
    """D125 and D128 (1): bev,opex_spec_ext_dc from 2030 = (Hoppe MCS BAU minus VAT) x 1.219, in EUR/Wh, 2025 the
    template's 0.0005. VAT = r / (1 + r) x (wholesale + network + taxes), r = 0.19 (DE), 0.20 (UK)."""
    row = _load_yaml(path)["scenario_paths"]["bev,opex_spec_ext_dc"]
    assert sorted(row) == STAGE_YEARS
    assert row[2025] == 0.0005
    mcs = _hoppe_sum(country, "MCS")
    no_vat_base = _hoppe_sum(country, "MCS", without=("Station", "Grid extension",
                                                      "Station Overhead, Profit and Mark-Up"))
    r = {"DE": 0.19, "UK": 0.20}[country]
    for year in HOPPE_YEARS:
        net = mcs[year] - r / (1.0 + r) * no_vat_base[year]
        assert row[year] * 1000.0 == pytest.approx(net * CPI_2020_TO_2025, abs=5e-5), (country, year)


def test_flat_public_dc_sensitivity_and_uk_switch():
    """D125: the former flat 0.50 EUR/kWh as a sensitivity. D127 (b): Depot C carries the Hoppe UK MCS path in
    configs/depots/uk_depot_c.yaml, equal to the prepared d125_uk_public_charging_hoppe.yaml."""
    flat = _load_yaml(SENSITIVITY_DIR / "d125_public_charging_flat_050.yaml")["scenario_paths"]["bev,opex_spec_ext_dc"]
    assert flat == {y: 0.0005 for y in STAGE_YEARS}
    assert "scenario_paths" not in _load_yaml(REPO_ROOT / "configs/countries/uk.yaml")
    uk_depot = _load_yaml(REPO_ROOT / "configs/depots/uk_depot_c.yaml")["scenario_paths"]
    prepared = _load_yaml(SENSITIVITY_DIR / "d125_uk_public_charging_hoppe.yaml")["scenario_paths"]
    assert uk_depot == prepared


@pytest.mark.parametrize("path,bound", sorted(DIESEL_BOUND_FILES.items()), ids=lambda x: getattr(x, "name", x))
def test_chapter4_bounds_rise_like_the_uba_path(path, bound):
    """Unchanged by D125: the chapter 4 bounds still rise like the UBA/Prognos path at 0.283 l/km
    (params/diesel_costs/NOTES.md 9.4 and 10.5), not like the Hoppe base path."""
    fr = _load_yaml(path)["fleet_replacement"]
    assert fr["diesel_opex_eur_per_km"] == pytest.approx(bound)
    for year, value in fr["diesel_opex_trajectory"].items():
        rise = round(_tab11_rate(year, 0.283), 3) - round(_tab11_rate(2025, 0.283), 3)  # the former base path
        assert value == pytest.approx(bound + rise, abs=5e-4), year


def test_high_co2_price_sensitivity_adds_only_the_price_difference():
    """d44a_co2_price_high.yaml: UBA path plus 0.7735e-3 t/km x (P_Guenther - P_UBA). The UBA price
    is already inside Tab. 11, adding the whole Guenther price would count CO2 twice. Unchanged by D125, the
    file is still rebased on the UBA path and not on the Hoppe base case (params/diesel_costs/NOTES.md 10.5)."""
    trends = _load_yaml(TRENDS_YAML)["trends"]
    intensity_t_per_km = trends["icet_co2_intensitaet"]["wert"] / 1000.0
    p_uba = trends["ets2_co2_preis"]["werte"]
    p_high = trends["ets2_co2_preis"]["werte_sensitivitaet_hoch"]
    fr = _load_yaml(SENSITIVITY_DIR / "d44a_co2_price_high.yaml")["fleet_replacement"]
    assert fr["diesel_opex_in_objective"] is True
    for year, value in fr["diesel_opex_trajectory"].items():
        uba_base = round(_tab11_rate(year, 0.283), 3)  # the former base path of configs/base.yaml, rounded to 0.001
        expected = uba_base + intensity_t_per_km * (p_high[year] - p_uba[year])
        assert value == pytest.approx(expected, abs=5e-4), year


def test_uba_co2_price_is_tab8_with_the_cpi():
    """D108: VPI repo-wide, Tab. 8 real column 53 / 106 / 152 / 191 / 224 / 251 EUR2024/t x 1.022."""
    tab8 = {2025: 53, 2030: 106, 2035: 152, 2040: 191, 2045: 224, 2050: 251}
    price = _load_yaml(TRENDS_YAML)["trends"]["ets2_co2_preis"]["werte"]
    for year, value in tab8.items():
        assert price[year] == pytest.approx(value * CPI_2024_TO_2025, abs=0.05), year


# --------------------------------------------------------------------------- D24 SOC window


def test_c2_window_equals_dispatch_window(base, scen):
    """C2 sizes the usable energy as (1 - soc_buffer_frac) x capacity. Dispatch uses
    the bev SOC window. Both must describe the same 15 to 90 percent window."""
    soc_min = _num(scen[("bev", "soc_min")])
    soc_max = _num(scen[("bev", "soc_max")])
    assert 1.0 - base["fleet_replacement"]["soc_buffer_frac"] == pytest.approx(soc_max - soc_min)
    assert _num(scen[("bev", "soc_return")]) == pytest.approx(soc_min)
    assert _num(scen[("bev", "soc_target")]) <= soc_max


# --------------------------------------------------------------------------- D23 charger levels


def test_charger_cost_belongs_to_the_charge_power(base, scen):
    levels = base["depot_charging_levels"]
    assert sorted(levels) == [50, 150, 350]
    kw = _num(scen[("bev", "pwr_chg_max")]) / 1000.0
    assert kw in levels, f"depot power {kw} kW is not a D23 level"
    assert _num(scen[("bev", "capex_fix_charger")]) == levels[int(kw)]["capex_eur"]


def test_charger_maintenance_belongs_to_the_charge_power(base, scen):
    """D44 A5: bev,mntex_fix_glider is the maintenance of the template's own charge
    point, 2 percent of its level cost per year (Bakker 2025 Tab. 3)."""
    levels = base["depot_charging_levels"]
    kw = int(_num(scen[("bev", "pwr_chg_max")]) / 1000.0)
    assert _num(scen[("bev", "mntex_fix_glider")]) == levels[kw]["mntex_eur_per_year"]
    for level in levels.values():
        assert level["mntex_eur_per_year"] == round(0.02 * level["capex_eur"])


def test_charge_power_sensitivities_carry_their_level_cost(base):
    """Every config that sets a D23 level power pays that level's charge point (D23) and
    declares the level, so that the code writes the level's maintenance (D44 A5,
    ScenarioBuilder._apply_charging_level). The maintenance itself is never duplicated
    into the file, it comes from depot_charging_levels in configs/base.yaml."""
    levels = base["depot_charging_levels"]
    paths = sorted(SENSITIVITY_DIR.glob("*.yaml")) + sorted(
        (REPO_ROOT / "configs" / "charging_levels").glob("*.yaml"))
    seen = []
    for path in paths:
        cfg = _load_yaml(path)
        by_key = {(o["block"], o["key"]): o["value"] for o in (cfg.get("scenario_overrides") or [])}
        power = by_key.get(("bev", "pwr_chg_max"))
        if power is None or int(power / 1000) not in levels:
            continue
        kw = int(power / 1000)
        seen.append(path.name)
        assert by_key.get(("bev", "capex_fix_charger")) == levels[kw]["capex_eur"], path.name
        assert cfg.get("depot_charging_level_kw") == kw, path.name
        assert ("bev", "mntex_fix_glider") not in by_key, f"{path.name}: maintenance comes from the level"
    assert "c2_charge_high.yaml" in seen
    assert {"depot_50kw.yaml", "depot_150kw.yaml", "depot_350kw.yaml"} <= set(seen)


# --------------------------------------------------------------------------- D27


def test_tariff_is_the_chapter4_package(scen):
    """Constant energy price together with the yearly demand charge. Half of the
    package would be a tariff that does not exist."""
    float(scen[("public", "opex_spec_g2s")])  # a number, not a timeseries file
    assert scen[("grid", "peak_period")] == "year"
    assert scen[("grid", "peakshaving")] == "True"


def test_pv_feedin_is_its_own_renewable_only_market(scen):
    assert "pv_feedin" in scen[("grid", "markets")]
    assert scen[("pv_feedin", "res_only")] == "True"
    assert _num(scen[("pv_feedin", "pwr_g2s")]) == 0.0
    assert _num(scen[("pv_feedin", "opex_spec_s2g")]) < 0.0


def test_ac_coupling_without_a_central_converter(scen):
    for block in ("pv", "ess", "vehicles", "dem", "grid"):
        assert scen[(block, "system")] == "ac", block
    assert scen[("core", "invest_acdc")] == "False"
    assert _num(scen[("core", "size_acdc_preexisting")]) == 0.0
    assert _num(scen[("core", "capex_spec")]) == 0.0


def test_greenfield_pv_and_ess_existing_grid(scen):
    assert _num(scen[("pv", "size_block_preexisting")]) == 0.0
    assert _num(scen[("ess", "size_storage_preexisting")]) == 0.0
    assert _num(scen[("grid", "size_g2s_preexisting")]) > 0.0


def test_unidirectional_charging(scen):
    assert _num(scen[("bev", "pwr_dis_max")]) == 0.0


def test_real_wacc_is_derived_from_its_nominal_basis(base):
    eco = base["economics"]
    expected = (1.0 + eco["wacc_nominal_basis"]) / (1.0 + eco["inflation_target"]) - 1.0
    assert eco["wacc"] == pytest.approx(expected, abs=1e-6)


def test_fraunhofer_wacc_is_kept_as_sensitivity():
    assert _load_yaml(SENSITIVITY_DIR / "wacc_fraunhofer_real.yaml")["economics"]["wacc"] == 0.035


# --------------------------------------------------------------------------- BET battery price


def test_base_battery_cost_starts_at_the_template_price(base, scen):
    """D46 preparation: base.yaml writes bev,capex_spec in every stage. Its 2025 value must be
    the template's, otherwise the base run would change without a decision."""
    assert base["technology_costs"]["bev"]["base_cost_per_wh"] == pytest.approx(
        _num(scen[("bev", "capex_spec")]))


# --------------------------------------------------------------------------- toll


def test_toll_parameters_exist_with_share_per_depot(base):
    """D25, D31: rates in base.yaml, the share source per depot. base.yaml keeps TODO(param) for the
    source, so a depot without a measured file cannot run."""
    toll = base["toll"]
    assert toll["enabled"] is True
    assert toll["diesel_eur_per_km"] > 0
    assert str(toll["bet_exempt_until"]) == "2031-06-30"
    assert "tolled_km_share" not in toll
    assert toll["forwarder"] == "TODO(param)" and toll["tolled_share_file"] == "TODO(param)"
    assert toll["missing_truck"] == "raise"
    for depot, ff in (("depot_a", "1"), ("depot_b_180d", "6")):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "depots" / f"{depot}.yaml").read_text(encoding="utf-8"))
        assert str(cfg["toll"]["forwarder"]) == ff
        share_file = cfg["toll"]["tolled_share_file"]  # per-depot file, the public export renames the prefix
        assert share_file.startswith("data/processed/toll/") and share_file.endswith("_toll_trucks.csv")


def test_toll_is_not_in_the_lp():
    """D25 wires the toll as reported terms and into the D55 order, never into the REVOL-E-TION LP:
    only tandem.plan.toll, the config, the optimizer's reporting and order, records, manifest and the
    M2 text may name it, the scenario builder (the LP's input) must not."""
    pattern = re.compile(r"toll")
    allowed = {"toll.py", "config_loader.py", "sequential_optimizer.py", "vehicle_records.py", "manifest.py",
               "order_check.py"}
    hits = [
        f"{p.relative_to(REPO_ROOT)}:{i}"
        for p in (REPO_ROOT / "src" / "tandem" / "plan").glob("*.py") if p.name not in allowed
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []
    revoletion = [p for p in (REPO_ROOT / "src" / "revoletion").rglob("*.py")
                  if pattern.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert revoletion == []
