"""D108 (5), decided 2026-11-10: storage C-rate as a stage path, 0.5 (2025) to 1 (2030), 1 after.

Assumption after Frank, Oebel, Gnann (2025), EVS38, p. 5. Written into ess,crate_chg and
ess,crate_dis of every stage scenario through scenario_paths (ScenarioBuilder._apply_scenario_paths).
Before 2026-11-10 both rows came unchanged from the template (0.5) in every stage.
Evidence: docs/parameters_matrix.csv (5).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "base.yaml"
COL = "synthetic"
EXPECTED = {2025: 0.5, 2030: 1.0, 2035: 1.0, 2040: 1.0, 2045: 1.0, 2050: 1.0}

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


def _stage(tmp_path: Path, year: int, inline: dict | None = None) -> dict:
    chain = [str(BASE)]
    if inline is not None:
        p = tmp_path / "inline.yaml"
        p.write_text(yaml.safe_dump(inline), encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    out = ScenarioBuilder(path, cfg).create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


@pytest.mark.parametrize("year", sorted(EXPECTED))
def test_both_c_rates_follow_the_path(tmp_path, year):
    scen = _stage(tmp_path, year)
    assert float(scen[("ess", "crate_chg")]) == pytest.approx(EXPECTED[year])
    assert float(scen[("ess", "crate_dis")]) == pytest.approx(EXPECTED[year])


def test_years_between_2025_and_2030_are_linear():
    from tandem.plan.config_loader import interpolate_path, parse_scenario_paths

    paths = parse_scenario_paths(yaml.safe_load(BASE.read_text(encoding="utf-8"))["scenario_paths"])
    for row in (("ess", "crate_chg"), ("ess", "crate_dis")):
        assert interpolate_path(paths[row], 2026, "t") == pytest.approx(0.6)
        assert interpolate_path(paths[row], 2028, "t") == pytest.approx(0.8)


def test_base_config_carries_the_frank_values():
    paths = yaml.safe_load(BASE.read_text(encoding="utf-8"))["scenario_paths"]
    for key in ("ess,crate_chg", "ess,crate_dis"):
        assert paths[key][2025] == 0.5 and paths[key][2030] == 1.0
        assert all(v == 1.0 for y, v in paths[key].items() if y >= 2030)


def test_switching_the_path_off_keeps_the_template_rate(tmp_path):
    scen = _stage(tmp_path, 2040, inline={"scenario_paths": {"ess,crate_chg": None, "ess,crate_dis": None}})
    assert float(scen[("ess", "crate_chg")]) == pytest.approx(0.5)
    assert float(scen[("ess", "crate_dis")]) == pytest.approx(0.5)
    # the other rows of the block stay on their path (a mapping merges, a list would be replaced)
    assert float(scen[("bev", "capex_fix_glider")]) == pytest.approx(138563, abs=1)
