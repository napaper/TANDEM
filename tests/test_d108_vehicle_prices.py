"""D108 (2), decided 2026-11-10: BET and diesel truck prices after Hoppe et al. 2026 (MC_MTM, DE,
tractor-trailer) for 2030 to 2050 and ICCT WP 2023-28 Table C1 for 2025, EUR2025 with the CPI.

Values recomputed from the authors' data (salesPrices.csv, vehicleParameters.csv, GitHub
johannah-pik/TCOanalysis a14148d = Zenodo v1.0.3): glider incl. trailer + e-motor + power
electronics (26 EUR/kW in 2030, not the 33 of SI p. 5), battery EUR/kWh x ICM, diesel glider +
engine + aftertreatment, times 1.219 (CPI 2020 to 2025). 2025: ICCT 152k and 354k EUR2023 x 1.045,
the BET split as glider+drive of Hoppe 2030 plus the residual per kWh at 760 kWh.
Evidence: docs/parameters_matrix.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import IcetCostConfig, MultiStageConfig, parse_scenario_paths
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "base.yaml"
COL = "synthetic"
STAGES = (2025, 2030, 2035, 2040, 2045, 2050)
CPI_2020, CPI_2023 = 1.219, 1.045

# Hoppe MC_MTM, EUR2020 (salesPrices.csv): glider + e-motor + power electronics, battery EUR/kWh x ICM,
# ICET glider + engine + aftertreatment.
HOPPE_GLIDER_DRIVE = {
    2030: 91000 + 10920 + 11830,
    2035: 93000 + 9779 + 10223.5,
    2040: 95000 + 8890 + 9779,
    2045: 96500 + 8445.5 + 8890,
    2050: 98000 + 8001 + 8445.5,
}
HOPPE_BATTERY_KWH = {2030: 120 * 1.30, 2035: 103 * 1.27, 2040: 86 * 1.27, 2045: 80 * 1.27, 2050: 80 * 1.27}
HOPPE_ICET = {
    2030: 91000 + 32893 + 9690.1,
    2035: 93000 + 33337.5 + 9690.1,
    2040: 95000 + 33782 + 9690.1,
    2045: 96500 + 34004.25 + 9690.1,
    2050: 98000 + 34226.5 + 9690.1,
}
ICCT_DIESEL_2023, ICCT_BEV_2023, ICCT_BEV_KWH = 152_000, 354_000, 760

GLIDER = {y: v * CPI_2020 for y, v in HOPPE_GLIDER_DRIVE.items()}
GLIDER[2025] = GLIDER[2030]
BATTERY_WH = {y: v * CPI_2020 / 1000 for y, v in HOPPE_BATTERY_KWH.items()}
BATTERY_WH[2025] = (ICCT_BEV_2023 * CPI_2023 - GLIDER[2025]) / ICCT_BEV_KWH / 1000
ICET = {y: v * CPI_2020 for y, v in HOPPE_ICET.items()}
ICET[2025] = ICCT_DIESEL_2023 * CPI_2023

TEMPLATE_ROWS = [
    ("scenario", "prj_duration", "25"),
    ("scenario", "wacc", "0.05"),
    ("scenario", "invest_max", ""),
    ("scenario", "co2_max", "None"),
    ("pv", "capex_spec", "0.9"),
    ("pv", "size_block_preexisting", "0"),
    ("ess", "capex_spec", "0.432"),
    ("ess", "size_storage_preexisting", "0"),
    ("ess", "crate_chg", "0.5"),
    ("ess", "crate_dis", "0.5"),
    ("grid", "capex_spec", "0"),
    ("grid", "co2_spec_g2s", "0.35"),
    ("grid", "opex_spec_peak", "0.18279"),
    ("grid", "peak_period", "year"),
    ("public", "opex_spec_g2s", "0.000134"),
    ("dem", "consumption_yrl", "1000000"),
    ("vehicles", "filename", "timeseries/bev_log"),
    ("bev", "num", "2"),
    ("bev", "size_storage_preexisting", "572000"),
    ("bev", "ls", "8"),
    ("bev", "capex_spec", "0.3043"),
    ("bev", "capex_fix_glider", "138661"),
    ("bev", "opex_spec_ext_dc", "0.0005"),  # D125: scenario_paths writes this row, strict on a missing row
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "capex_fix_charger", "25549"),
    ("bev", "mntex_fix_glider", "511"),
    ("bev", "opex_spec_dist", "0.13"),
    ("pv", "size_block_max", "None"),
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),
]


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _config(tmp_path: Path, *extra: str, inline: dict | None = None) -> MultiStageConfig:
    chain = [str(BASE)] + [str(REPO / p) for p in extra]
    if inline is not None:
        p = tmp_path / "inline.yaml"
        p.write_text(yaml.safe_dump(inline), encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _stage(tmp_path: Path, cfg: MultiStageConfig, year: int) -> dict:
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    out = ScenarioBuilder(path, cfg).create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


# --------------------------------------------------------------------------- values in base.yaml


def test_battery_path_is_hoppe_with_markup_and_the_icct_split_for_2025(tmp_path):
    bev = _config(tmp_path).tech_costs["bev"]
    assert bev.base_cost == pytest.approx(BATTERY_WH[2025], abs=1e-6)
    for year in STAGES:
        assert bev.get_cost(year) == pytest.approx(BATTERY_WH[year], abs=1e-6), year


def test_glider_path_is_hoppe_glider_plus_drivetrain(tmp_path):
    path = _config(tmp_path).scenario_paths[("bev", "capex_fix_glider")]
    assert sorted(path) == list(STAGES)
    for year in STAGES:
        assert path[year] == pytest.approx(GLIDER[year], abs=0.5), year


def test_icet_price_path_is_hoppe_and_icct(tmp_path):
    ic = _config(tmp_path).icet_costs
    assert ic.capex_eur_per_vehicle == pytest.approx(ICET[2025], abs=0.5)
    for year in STAGES:
        assert ic.capex_for(year) == pytest.approx(ICET[year], abs=0.5), year
    assert ic.ls_years == 8


def test_icct_2025_bet_price_is_met_at_760_kwh(tmp_path):
    """The 2025 split reproduces the ICCT retail price 354k EUR2023 at its own 760 kWh."""
    cfg = _config(tmp_path)
    price = cfg.scenario_paths[("bev", "capex_fix_glider")][2025] + 760_000 * cfg.tech_costs["bev"].get_cost(2025)
    assert price == pytest.approx(ICCT_BEV_2023 * CPI_2023, abs=1.0)


def test_power_electronics_is_the_dataset_value_not_the_si_text():
    """26 EUR/kW (dataset, used by the paper's results), not 33 (SI p. 5 text): 350 kW x 26 x 1.30."""
    assert HOPPE_GLIDER_DRIVE[2030] - 91000 - 10920 == pytest.approx(350 * 26 * 1.30)


# --------------------------------------------------------------------------- stage scenarios


@pytest.mark.parametrize("year", STAGES)
def test_stage_scenario_carries_glider_and_battery_of_the_year(tmp_path, year):
    scen = _stage(tmp_path, _config(tmp_path), year)
    assert float(scen[("bev", "capex_fix_glider")]) == pytest.approx(GLIDER[year], abs=0.5)
    assert float(scen[("bev", "capex_spec")]) == pytest.approx(BATTERY_WH[year], abs=1e-6)


def test_an_override_of_the_glider_still_wins(tmp_path):
    cfg = _config(
        tmp_path, inline={"scenario_overrides": [{"block": "bev", "key": "capex_fix_glider", "value": 100000}]}
    )
    assert float(_stage(tmp_path, cfg, 2040)[("bev", "capex_fix_glider")]) == 100000


def test_no_tech_learning_freezes_glider_battery_and_icet_at_2025(tmp_path):
    cfg = _config(tmp_path, "configs/no_tech_learning.yaml")
    scen = _stage(tmp_path, cfg, 2050)
    assert float(scen[("bev", "capex_fix_glider")]) == pytest.approx(138661)  # template = 2025 value
    assert float(scen[("bev", "capex_spec")]) == pytest.approx(BATTERY_WH[2025], abs=1e-6)
    assert cfg.icet_costs.capex_for(2050) == pytest.approx(ICET[2025], abs=0.5)


@pytest.mark.parametrize(
    "name,scenario", [("d108_vehicle_prices_hoppe_lc_htm", "LC_HTM"), ("d108_vehicle_prices_hoppe_hc_ltm", "HC_LTM")]
)
def test_hoppe_sensitivities_keep_2025_and_change_2030_on(tmp_path, name, scenario):
    base = _config(tmp_path)
    sens = _config(tmp_path, f"configs/sensitivity/{name}.yaml")
    assert sens.tech_costs["bev"].get_cost(2025) == pytest.approx(base.tech_costs["bev"].get_cost(2025))
    assert sens.icet_costs.capex_for(2025) == pytest.approx(base.icet_costs.capex_for(2025))
    lower = scenario == "LC_HTM"
    for year in STAGES[1:]:
        b, s = base.tech_costs["bev"].get_cost(year), sens.tech_costs["bev"].get_cost(year)
        assert (s < b) if lower else (s > b), year
        assert (sens.icet_costs.capex_for(year) < base.icet_costs.capex_for(year)) == lower, year


# --------------------------------------------------------------------------- mechanics


def test_scenario_paths_parser():
    assert parse_scenario_paths(None) is None
    assert parse_scenario_paths({"bev,capex_fix_glider": None}) is None
    out = parse_scenario_paths({"ess, crate_chg": {2025: 0.5, 2030: 1.0}})
    assert out == {("ess", "crate_chg"): {2025: 0.5, 2030: 1.0}}
    with pytest.raises(ValueError):
        parse_scenario_paths({"ess.crate_chg": {2025: 0.5}})
    with pytest.raises(ValueError):
        parse_scenario_paths([{"block": "ess"}])


def test_a_path_on_a_missing_row_raises(tmp_path):
    cfg = _config(tmp_path, inline={"scenario_paths": {"bev,no_such_key": {2025: 1.0, 2050: 1.0}}})
    with pytest.raises(ValueError, match="not a row"):
        _stage(tmp_path, cfg, 2030)


def test_icet_path_must_start_at_the_flat_value():
    with pytest.raises(ValueError):
        IcetCostConfig.from_dict(
            {"capex_eur_per_vehicle": 133000, "ls_years": 8, "capex_eur_by_year": {2025: 158840, 2030: 162838}}
        )
    flat = IcetCostConfig.from_dict({"capex_eur_per_vehicle": 133000, "ls_years": 8})
    assert flat.capex_for(2050) == 133000


def test_sequential_path_books_the_icet_price_of_the_stage_year():
    import inspect

    from tandem.plan import sequential_optimizer

    src = inspect.getsource(sequential_optimizer.SequentialStageOptimizer)
    assert "ic.capex_eur_per_vehicle" not in src
    assert src.count("ic.capex_for(year)") >= 3
