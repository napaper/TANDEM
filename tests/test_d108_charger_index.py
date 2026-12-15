"""D108 (1), decided 2026-11-10: charge point cost path after EC SWD(2021) 631 Table 47 to 2050.

The index on 2025 is the mean of the 50 and 150 kW rows of Table 47 (the 100 kW charger of
Basma et al. 2021): 2030 48,888 / 55,119, 2040 43,351.5 / 55,119, 2050 41,268 / 55,119. Only the
table years are configured, 2035 and 2045 are linear between them (interpolate_path).
Evidence: docs/parameters_matrix.csv (1).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import ChargerCostTrajectory, MultiStageConfig
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "base.yaml"
COL = "synthetic"

TABLE_47_MEAN = {2025: 55_119.0, 2030: 48_888.0, 2040: 43_351.5, 2050: 41_268.0}
INDEX = {y: v / TABLE_47_MEAN[2025] for y, v in TABLE_47_MEAN.items()}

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


def _config(tmp_path: Path, *extra: str) -> MultiStageConfig:
    cfg = MultiStageConfig.from_yaml_chain([str(BASE)] + [str(REPO / p) for p in extra])
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _stage(tmp_path: Path, year: int, *extra: str) -> dict:
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    builder = ScenarioBuilder(path, _config(tmp_path, *extra))
    out = builder.create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


def test_base_config_carries_the_table_47_index_at_the_table_years_only():
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))["charger_cost_trajectory"]
    assert raw["base_year"] == 2025
    assert sorted(raw["index_by_year"]) == [2025, 2030, 2040, 2050]
    for year, value in raw["index_by_year"].items():
        assert value == pytest.approx(INDEX[year], abs=5e-5), year


@pytest.mark.parametrize(
    "year,expected",
    [
        (2025, 1.0),
        (2030, INDEX[2030]),
        (2040, INDEX[2040]),
        (2050, INDEX[2050]),
        (2035, (INDEX[2030] + INDEX[2040]) / 2),
        (2045, (INDEX[2040] + INDEX[2050]) / 2),
        (2031, INDEX[2030] + 0.1 * (INDEX[2040] - INDEX[2030])),
    ],
)
def test_factor_follows_the_index_and_is_linear_between_table_years(tmp_path, year, expected):
    traj = _config(tmp_path).charger_cost_trajectory
    assert traj.factor(year) == pytest.approx(expected, abs=5e-5)


def test_factor_no_longer_constant_after_2030(tmp_path):
    traj = _config(tmp_path).charger_cost_trajectory
    assert traj.factor(2050) < traj.factor(2040) < traj.factor(2030) < 1.0


def test_index_form_rejects_a_path_without_the_base_year_at_one():
    with pytest.raises(ValueError):
        ChargerCostTrajectory.from_dict({"base_year": 2025, "index_by_year": {2025: 0.9, 2030: 0.8}})
    with pytest.raises(ValueError):
        ChargerCostTrajectory.from_dict({"base_year": 2025, "index_by_year": {2030: 0.8, 2050: 0.7}})


def test_index_form_refuses_years_outside_the_path():
    traj = ChargerCostTrajectory.from_dict({"base_year": 2025, "index_by_year": {2025: 1.0, 2050: 0.75}})
    with pytest.raises(ValueError):
        traj.factor(2051)
    with pytest.raises(ValueError):
        traj.factor(2020)


def test_rate_form_still_works_bit_for_bit():
    traj = ChargerCostTrajectory.from_dict(
        {"base_year": 2025, "annual_decline_rate": 0.032, "decline_until_year": 2030}
    )
    assert traj.factor(2030) == pytest.approx(0.968**5)
    assert traj.factor(2050) == pytest.approx(0.968**5)


@pytest.mark.parametrize("year", [2030, 2040, 2050])
def test_stage_scenario_scales_the_charger_by_the_index(tmp_path, year):
    scen = _stage(tmp_path, year)
    assert float(scen[("bev", "capex_fix_charger")]) == pytest.approx(25549 * INDEX[year], rel=1e-4)


def test_no_tech_learning_freezes_the_charger(tmp_path):
    scen = _stage(tmp_path, 2050, "configs/no_tech_learning.yaml")
    assert float(scen[("bev", "capex_fix_charger")]) == pytest.approx(25549)
