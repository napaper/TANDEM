"""D125, decided 2026-11-11: diesel path and public DC (MCS) charging price after Hoppe et al. 2026 (BAU).

The public DC price is a stage path of the template row bev,opex_spec_ext_dc (configs/base.yaml scenario_paths),
written by ScenarioBuilder._apply_scenario_paths. Depot C keeps the template value while D127 is open
(configs/depots/uk_depot_c.yaml switches the row off with null). The flat 0.50 EUR/kWh is a sensitivity.
Values against the authors' dataset: tests/test_parameter_alignment.py. Evidence: docs/parameters_matrix.csv
section 9, docs/parameters_matrix.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
COL = "synthetic"
DE_CHAIN = ["configs/base.yaml", "configs/depots/depot_a.yaml"]
UK_CHAIN = ["configs/base.yaml", "configs/countries/uk.yaml", "configs/depots/uk_depot_c.yaml"]
HOPPE_DE = {
    2025: 0.0005,
    2030: 0.000517,
    2035: 0.0003971,
    2040: 0.0003289,
    2045: 0.0003029,
    2050: 0.0002874,
}  # net of VAT, D128 (1)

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
    ("bev", "opex_spec_ext_ac", "0.0004"),
    ("bev", "opex_spec_ext_dc", "0.0005"),
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "capex_fix_charger", "25549"),
    ("bev", "mntex_fix_glider", "511"),
    ("bev", "opex_spec_dist", "0.13"),
    ("pv", "size_block_max", "None"),
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),
]


def _stage(tmp_path: Path, chain: list[str], year: int) -> dict:
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain])
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    out = ScenarioBuilder(path, cfg).create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


def test_de_chain_carries_the_hoppe_path_in_the_config():
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in DE_CHAIN])
    assert cfg.scenario_paths[("bev", "opex_spec_ext_dc")] == HOPPE_DE


@pytest.mark.parametrize("year", [2025, 2030, 2040, 2050])
def test_de_stage_scenario_writes_the_hoppe_price(tmp_path, year):
    scen = _stage(tmp_path, ["configs/base.yaml"], year)
    assert float(scen[("bev", "opex_spec_ext_dc")]) == pytest.approx(HOPPE_DE[year])
    assert float(scen[("bev", "opex_spec_ext_ac")]) == pytest.approx(0.0004)  # AC price unchanged


def test_uk_base_chain_is_the_hoppe_uk_case_after_d127():
    """D127 (b): Depot C base = Hoppe UK MCS price and Hoppe UK diesel without ETS2, equal to the prepared files."""
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in UK_CHAIN])
    prepared = MultiStageConfig.from_yaml_chain(
        [
            str(REPO / c)
            for c in UK_CHAIN
            + [
                "configs/sensitivity/d125_uk_public_charging_hoppe.yaml",
                "configs/sensitivity/d127_uk_diesel_hoppe_without_co2.yaml",
            ]
        ]
    )
    assert cfg.scenario_paths[("bev", "opex_spec_ext_dc")] == prepared.scenario_paths[("bev", "opex_spec_ext_dc")]
    assert cfg.scenario_paths[("bev", "opex_spec_ext_dc")][2040] == pytest.approx(0.0003407)
    assert ("bev", "capex_fix_glider") in cfg.scenario_paths  # the other stage paths of base.yaml stay
    assert cfg.fleet_replacement.diesel_opex_trajectory == prepared.fleet_replacement.diesel_opex_trajectory
    green = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in UK_CHAIN + ["configs/sensitivity/d127_uk_diesel_green_book.yaml"]]
    )
    assert green.fleet_replacement.diesel_opex_trajectory[2030] == 0.389


def test_flat_sensitivity_restores_050_in_every_stage():
    chain = DE_CHAIN + ["configs/sensitivity/d125_public_charging_flat_050.yaml"]
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain])
    assert set(cfg.scenario_paths[("bev", "opex_spec_ext_dc")].values()) == {0.0005}


def test_depot_a_diesel_path_and_uba_sensitivity():
    base = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in DE_CHAIN]).fleet_replacement
    assert base.diesel_opex_trajectory == {
        2025: 0.3449,
        2030: 0.5294,
        2035: 0.6134,
        2040: 0.7147,
        2045: 0.7125,
        2050: 0.6551,
    }
    uba = MultiStageConfig.from_yaml_chain(
        [str(REPO / c) for c in DE_CHAIN + ["configs/sensitivity/d125_diesel_uba_prognos_depot_a.yaml"]]
    )
    assert uba.fleet_replacement.diesel_opex_trajectory[2040] == 0.4096
    assert uba.fleet_replacement.diesel_opex_in_objective is True
