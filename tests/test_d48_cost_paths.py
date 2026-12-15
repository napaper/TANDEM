"""D48 and D46 preparation (the internal decision log, decided 2026-10-17).

1. D48 (a): the paper base chains run WITH the cost paths. configs/no_tech_learning.yaml is no
   longer part of any base chain, frozen technology costs are the sensitivity variant
   <depot>_costs_frozen_2025 (named <depot>_run_frozen_costs before D52).
2. D48 (b): grid_tariff_low/high scale the electricity energy price path by low/base and
   high/base, anchored at the path's first year (electricity_price_trajectory.anchor), instead
   of fixing one constant price in every stage.
3. D46 preparation: technology_costs.bev in configs/base.yaml, with the same cost_by_year rule
   as PV. Without a path the base run keeps the flat 2025 battery price.

Battery path values in this file are SYNTHETIC test values, not model parameters. The D46
values from Link et al. 2024 are pending (TODO(param) in configs/base.yaml).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "base.yaml"
NO_LEARNING = "configs/no_tech_learning.yaml"
COL = "synthetic"
STAGES = (2025, 2030, 2035, 2040, 2045, 2050)
SYNTHETIC_BEV_PATH = {2025: 1.0, 2030: 0.8, 2035: 0.7, 2040: 0.6, 2045: 0.55, 2050: 0.5}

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
    ("ess", "crate_dis", "0.5"),  # D108 (5) scenario_paths
    ("grid", "capex_spec", "0"),
    ("grid", "co2_spec_g2s", "0.35"),
    ("grid", "opex_spec_peak", "0.18279"),
    ("grid", "peak_period", "year"),
    ("public", "opex_spec_g2s", "0.000134"),
    ("dem", "consumption_yrl", "1000000"),
    ("vehicles", "filename", "timeseries/bev_log"),
    ("bev", "num", "2"),
    ("bev", "size_storage_preexisting", "572000"),
    ("bev", "ls", "10"),
    ("bev", "capex_spec", "0.304301"),
    ("bev", "capex_fix_glider", "138661"),
    ("bev", "opex_spec_ext_dc", "0.0005"),  # D125: scenario_paths writes this row
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "capex_fix_charger", "25549"),
    ("bev", "mntex_fix_glider", "511"),
    # v3.0 rows the production templates carry and the base chain writes: D74 BET maintenance,
    # D73 (d) roof limit and feed-in price.
    ("bev", "opex_spec_dist", "0.13"),
    ("pv", "size_block_max", "None"),
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),
]


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _template(tmp_path: Path) -> Path:
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEMPLATE_ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    return path


def _config(tmp_path: Path, *extra, inline: dict | None = None) -> MultiStageConfig:
    """base.yaml + extra configs (repo paths) + an optional inline config, in this order."""
    chain = [str(BASE)] + [str(REPO / p) for p in extra]
    if inline is not None:
        p = tmp_path / "inline.yaml"
        p.write_text(yaml.safe_dump(inline), encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _stage_from(tmp_path: Path, cfg: MultiStageConfig, year: int) -> dict:
    builder = ScenarioBuilder(_template(tmp_path), cfg)
    out = builder.create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


def _chain_config(tmp_path: Path, chain: list[str]) -> MultiStageConfig:
    """A chain of repo configs followed by a synthetic battery path, the path LAST so that it
    survives every file of the chain (a later file may still switch it off on purpose)."""
    p = tmp_path / "synthetic_bev_path.yaml"
    p.write_text(yaml.safe_dump({"technology_costs": {"bev": {"cost_by_year": SYNTHETIC_BEV_PATH}}}), encoding="utf-8")
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain] + [str(p)])
    return cfg


def _run_variant():
    spec = importlib.util.spec_from_file_location("run_variant_d48", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. D48 (a)


class TestBaseChainsCarryTheCostPaths:
    DEPOTS = ("depot_a", "depot_b")

    def test_no_base_derived_variant_freezes_costs(self):
        variants = _run_variant().VARIANTS
        for name, spec in variants.items():
            if name.endswith("_costs_frozen_2025"):
                continue
            assert NO_LEARNING not in spec["configs"], name

    @pytest.mark.parametrize("depot", DEPOTS)
    def test_frozen_costs_variant_is_the_base_stack_plus_no_tech_learning(self, depot):
        # D69 (a): the base run of Depot B is depot_b_charger_50kw (run_variant.BASE_RUN).
        rv = _run_variant()
        variants = rv.VARIANTS
        base = variants[rv.BASE_RUN[depot]]
        frozen = variants[f"{depot}_costs_frozen_2025"]
        assert NO_LEARNING in frozen["configs"]
        assert [c for c in frozen["configs"] if c != NO_LEARNING] == base["configs"]
        assert frozen.get("scenario") == base.get("scenario")

    @pytest.mark.parametrize("depot", DEPOTS)
    def test_every_base_derived_variant_starts_with_the_base_stack(self, depot):
        variants = _run_variant().VARIANTS
        base = variants[f"{depot}_base"]["configs"]
        derived = [
            n
            for n in variants
            if n.startswith(f"{depot}_") and any(k in n for k in ("_charger_", "_public_dc_", "_check_", "_sens_"))
        ]
        assert derived, depot
        for name in derived:
            assert variants[name]["configs"][: len(base)] == base, name

    def test_base_stage_runs_the_paths(self, tmp_path):
        """The base chain without no_tech_learning: PV and charger follow their path in 2040."""
        cfg = _config(tmp_path)
        scen = _stage_from(tmp_path, cfg, 2040)
        pv_path = _yaml(BASE)["technology_costs"]["pv"]["cost_by_year"]
        assert float(scen[("pv", "capex_spec")]) == pytest.approx(pv_path[2040])
        assert float(scen[("bev", "capex_fix_charger")]) == pytest.approx(
            25549 * cfg.charger_cost_trajectory.factor(2040)
        )
        assert float(scen[("bev", "capex_fix_charger")]) < 25549


# --------------------------------------------------------------------------- 2. D48 (b)


class TestTariffSensitivityScalesThePath:
    @pytest.mark.parametrize("name", ["grid_tariff_low", "grid_tariff_high"])
    def test_energy_price_path_is_scaled_by_the_anchor(self, tmp_path, name):
        raw = _yaml(BASE)["electricity_price_trajectory"]
        sens = _yaml(REPO / f"configs/sensitivity/{name}.yaml")
        anchor = sens["electricity_price_trajectory"]["anchor"]["energy_eur_per_wh"]
        assert "scenario_overrides" not in sens
        energy = raw["energy_eur_per_wh"]
        cfg = _config(tmp_path, f"configs/sensitivity/{name}.yaml")
        for year in STAGES:
            expected = energy[year] * anchor / energy[2025]
            assert cfg.electricity_price_trajectory["energy_eur_per_wh"][year] == pytest.approx(expected)
        assert cfg.electricity_price_trajectory["peak_eur_per_w_year"] == {
            int(y): float(v) for y, v in raw["peak_eur_per_w_year"].items()
        }

    @pytest.mark.parametrize("name", ["grid_tariff_low", "grid_tariff_high"])
    def test_stage_scenario_carries_the_scaled_price(self, tmp_path, name):
        raw = _yaml(BASE)["electricity_price_trajectory"]
        anchor = _yaml(REPO / f"configs/sensitivity/{name}.yaml")["electricity_price_trajectory"]["anchor"][
            "energy_eur_per_wh"
        ]
        scen = _stage_from(tmp_path, _config(tmp_path, f"configs/sensitivity/{name}.yaml"), 2040)
        energy = raw["energy_eur_per_wh"]
        assert float(scen[("public", "opex_spec_g2s")]) == pytest.approx(energy[2040] * anchor / energy[2025])
        assert float(scen[("grid", "opex_spec_peak")]) == pytest.approx(raw["peak_eur_per_w_year"][2040])

    def test_the_2025_anchor_is_the_sourced_bound(self, tmp_path):
        """2025 runs exactly the chapter-4 bound the matrix carries for the file."""
        import csv

        rows = {r["parameter"]: r for r in csv.DictReader(open(REPO / "docs/parameters_matrix.csv", encoding="utf-8"))}
        for name, row in (
            ("grid_tariff_low", "Strom-Arbeitspreis Sensitivitaet niedrig"),
            ("grid_tariff_high", "Strom-Arbeitspreis Sensitivitaet hoch"),
        ):
            scen = _stage_from(tmp_path, _config(tmp_path, f"configs/sensitivity/{name}.yaml"), 2025)
            assert float(scen[("public", "opex_spec_g2s")]) == pytest.approx(float(rows[row]["wert"]))

    def test_constant_sensitivity_still_wins_over_the_scaled_path(self, tmp_path):
        cfg = _config(
            tmp_path,
            "configs/sensitivity/grid_tariff_low.yaml",
            "configs/sensitivity/d44a_electricity_price_constant.yaml",
        )
        scen = _stage_from(tmp_path, cfg, 2040)
        overrides = {
            (o["block"], o["key"]): o["value"]
            for o in _yaml(REPO / "configs/sensitivity/d44a_electricity_price_constant.yaml")["scenario_overrides"]
        }
        assert float(scen[("public", "opex_spec_g2s")]) == pytest.approx(overrides[("public", "opex_spec_g2s")])

    def test_tariff_sensitivity_combines_with_a_charging_level(self, tmp_path):
        """No scenario_overrides list any more, so a level file keeps its own overrides."""
        cfg = _config(tmp_path, "configs/charging_levels/depot_350kw.yaml", "configs/sensitivity/grid_tariff_high.yaml")
        scen = _stage_from(tmp_path, cfg, 2025)
        assert float(scen[("bev", "pwr_chg_max")]) == pytest.approx(350000)

    @pytest.mark.parametrize(
        "anchor, match",
        [
            ({"energy_eur_per_kwh": 0.1}, "anchor"),
            ({"energy_eur_per_wh": 0.0}, "positive"),
            ("0.1", "anchor"),
        ],
    )
    def test_invalid_anchor_is_rejected(self, tmp_path, anchor, match):
        with pytest.raises(ValueError, match=match):
            _config(tmp_path, inline={"electricity_price_trajectory": {"anchor": anchor}})

    def test_anchor_without_its_path_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="anchor"):
            _config(
                tmp_path,
                inline={
                    "electricity_price_trajectory": {"energy_eur_per_wh": None, "anchor": {"energy_eur_per_wh": 0.0001}}
                },
            )

    def test_null_anchor_keeps_the_base_path(self, tmp_path):
        raw = _yaml(BASE)["electricity_price_trajectory"]["energy_eur_per_wh"]
        cfg = _config(tmp_path, inline={"electricity_price_trajectory": {"anchor": None}})
        assert cfg.electricity_price_trajectory["energy_eur_per_wh"] == {int(y): float(v) for y, v in raw.items()}


# --------------------------------------------------------------------------- 3. D46 preparation


# D108 (2) (replaces the D46 path), docs/parameters_matrix.csv
# "BET-Batterie Stufenwert ... (D108)". The name D46_BASE_PATH is kept for the tests below.
D46_BASE_PATH = {2025: 0.304301, 2030: 0.190164, 2035: 0.159457, 2040: 0.133139, 2045: 0.123850, 2050: 0.123850}
BATTERY_2025 = D46_BASE_PATH[2025]


class TestBatteryCostPath:
    def test_base_carries_a_bev_block_at_the_template_price(self, tmp_path):
        cfg = _config(tmp_path)
        bev = cfg.tech_costs["bev"]
        assert bev.base_year == 2025
        assert bev.base_cost == pytest.approx(BATTERY_2025)

    @pytest.mark.parametrize("year", STAGES)
    def test_base_battery_price_follows_the_d46_path(self, tmp_path, year):
        """D108 (2): Hoppe et al. 2026 path with the ICCT 2023 value for 2025 (was D46, Link et al. 2024)."""
        cfg = _config(tmp_path)
        assert cfg.tech_costs["bev"].cost_by_year == pytest.approx(D46_BASE_PATH)
        scen = _stage_from(tmp_path, cfg, year)
        assert float(scen[("bev", "capex_spec")]) == pytest.approx(D46_BASE_PATH[year])

    @pytest.mark.parametrize("year", STAGES)
    def test_a_path_in_the_base_chain_reaches_the_stage(self, tmp_path, year):
        cfg = _config(tmp_path, inline={"technology_costs": {"bev": {"cost_by_year": SYNTHETIC_BEV_PATH}}})
        scen = _stage_from(tmp_path, cfg, year)
        expected = SYNTHETIC_BEV_PATH[year] * BATTERY_2025 / SYNTHETIC_BEV_PATH[2025]
        assert float(scen[("bev", "capex_spec")]) == pytest.approx(expected)

    @pytest.mark.parametrize("name", ["bet_battery_capex_low", "bet_battery_capex_high"])
    def test_battery_sensitivities_scale_the_path(self, tmp_path, name):
        level = _yaml(REPO / f"configs/sensitivity/{name}.yaml")["technology_costs"]["bev"]["base_cost_per_wh"]
        cfg = _chain_config(tmp_path, ["configs/base.yaml", f"configs/sensitivity/{name}.yaml"])
        for year in STAGES:
            assert cfg.tech_costs["bev"].get_cost(year) == pytest.approx(
                SYNTHETIC_BEV_PATH[year] * level / SYNTHETIC_BEV_PATH[2025]
            )

    @pytest.mark.parametrize("name", ["bet_battery_capex_low", "bet_battery_capex_high"])
    def test_battery_sensitivities_act_without_d15(self, tmp_path, name):
        level = _yaml(REPO / f"configs/sensitivity/{name}.yaml")["technology_costs"]["bev"]["base_cost_per_wh"]
        scen = _stage_from(tmp_path, _config(tmp_path, f"configs/sensitivity/{name}.yaml"), 2030)
        assert float(scen[("bev", "capex_spec")]) == pytest.approx(level * D46_BASE_PATH[2030] / D46_BASE_PATH[2025])

    def test_no_tech_learning_freezes_the_battery_path(self, tmp_path):
        p = tmp_path / "path.yaml"
        p.write_text(
            yaml.safe_dump({"technology_costs": {"bev": {"cost_by_year": SYNTHETIC_BEV_PATH}}}), encoding="utf-8"
        )
        cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(p), str(REPO / NO_LEARNING)])
        assert all(cfg.tech_costs["bev"].get_cost(y) == pytest.approx(BATTERY_2025) for y in STAGES)
