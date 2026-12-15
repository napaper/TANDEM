"""D44 code side (decision D44, decided 2026-10-15): the stage paths and level values
that configs/base.yaml carries since D44 actually reach the stage scenarios.

1. PV stage path (A7): technology_costs.pv.cost_by_year, sensitivities scale the path.
2. Electricity price path (A3 b): electricity_price_trajectory, overrides still win.
3. Charge point cost path (A6): charger_cost_trajectory on bev,capex_fix_charger.
4. No investment budget any more (B4 a): invest_max is never computed by TANDEM.
5. Charge point maintenance per charging level (A5): bev,mntex_fix_glider from the level.

All numbers in the synthetic template below are test values that mirror the Depot A template,
they are not model parameters. The expected stage values are read from the configs, so the
tests pin the wiring, not the values (the values belong to docs/parameters_matrix.csv).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import (
    ChargerCostTrajectory,
    MultiStageConfig,
    TechCostConfig,
)
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "base.yaml"
COL = "synthetic"
STAGES = (2025, 2030, 2035, 2040, 2045, 2050)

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
    ("bev", "capex_spec", "0.165"),
    ("bev", "capex_fix_glider", "138661"),  # D108 (2): scenario_paths writes this row
    ("bev", "opex_spec_ext_dc", "0.0005"),  # D125: scenario_paths writes this row, strict on a missing row
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "capex_fix_charger", "25549"),
    ("bev", "opex_spec_dist", "0.13"),
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),
    ("pv", "size_block_max", ""),
    ("bev", "mntex_fix_glider", "511"),
]


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _template(tmp_path: Path, rows=TEMPLATE_ROWS) -> Path:
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["block", "key", COL]).to_csv(path, index=False)
    return path


def _config(tmp_path: Path, *extra, inline: dict | None = None) -> MultiStageConfig:
    chain = [str(BASE)] + [str(REPO / p) for p in extra]
    if inline is not None:
        p = tmp_path / "inline.yaml"
        p.write_text(yaml.safe_dump(inline), encoding="utf-8")
        chain.append(str(p))
    cfg = MultiStageConfig.from_yaml_chain(chain)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _stage(tmp_path: Path, year: int, *extra, inline=None, rows=TEMPLATE_ROWS) -> dict:
    cfg = _config(tmp_path, *extra, inline=inline)
    builder = ScenarioBuilder(_template(tmp_path, rows), cfg)
    out = builder.create_stage_scenario(year, tmp_path / f"s_{year}.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    return {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])}


def _num(value) -> float:
    return float(value)


# --------------------------------------------------------------------------- 1. PV path (A7)


class TestTechCostPath:
    def test_without_a_path_the_exponential_fallback_is_unchanged(self):
        cost = TechCostConfig(base_year=2025, base_cost=1.0, annual_decline_rate=0.05)
        assert cost.get_cost(2030) == pytest.approx(0.95**5)

    def test_path_values_are_returned_at_the_anchor(self):
        cost = TechCostConfig(2025, 0.9, 0.02, cost_by_year={2025: 0.9, 2030: 0.78})
        assert cost.get_cost(2025) == pytest.approx(0.9)
        assert cost.get_cost(2030) == pytest.approx(0.78)

    def test_a_different_base_cost_scales_the_whole_path(self):
        cost = TechCostConfig(2025, 1.6, 0.02, cost_by_year={2025: 0.9, 2030: 0.78})
        assert cost.get_cost(2025) == pytest.approx(1.6)
        assert cost.get_cost(2030) == pytest.approx(0.78 * 1.6 / 0.9)

    def test_years_between_points_are_interpolated_and_outside_raise(self):
        cost = TechCostConfig(2025, 0.9, 0.02, cost_by_year={2025: 0.9, 2030: 0.78})
        assert cost.get_cost(2027) == pytest.approx(0.9 + 0.4 * (0.78 - 0.9))
        with pytest.raises(ValueError, match="outside"):
            cost.get_cost(2031)

    def test_base_config_parses_the_pv_path(self, tmp_path):
        cfg = _config(tmp_path)
        expected = {int(k): float(v) for k, v in _yaml(BASE)["technology_costs"]["pv"]["cost_by_year"].items()}
        assert cfg.tech_costs["pv"].cost_by_year == expected
        for year, value in expected.items():
            assert cfg.tech_costs["pv"].get_cost(year) == pytest.approx(value)
        assert cfg.tech_costs["ess"].cost_by_year is None

    @pytest.mark.parametrize("name", ["pv_capex_low", "pv_capex_high"])
    def test_pv_sensitivities_scale_the_path(self, tmp_path, name):
        cfg = _config(tmp_path, f"configs/sensitivity/{name}.yaml")
        override = _yaml(REPO / f"configs/sensitivity/{name}.yaml")["technology_costs"]["pv"]["base_cost_per_w"]
        path = _yaml(BASE)["technology_costs"]["pv"]["cost_by_year"]
        for year in STAGES:
            assert cfg.tech_costs["pv"].get_cost(year) == pytest.approx(path[year] * override / path[2025])

    def test_no_tech_learning_still_freezes_pv(self, tmp_path):
        cfg = _config(tmp_path, "configs/no_tech_learning.yaml")
        base = _yaml(BASE)["technology_costs"]["pv"]["base_cost_per_w"]
        assert all(cfg.tech_costs["pv"].get_cost(y) == pytest.approx(base) for y in STAGES)

    @pytest.mark.parametrize(
        "path, match",
        [
            ({2030: 0.78}, "base year"),
            ({2025: 0.9, 2030: 0.0}, "positive"),
        ],
    )
    def test_invalid_paths_are_rejected(self, path, match):
        # Replaced, not merged: deep_merge would keep the base path's 2025 point.
        cfg = _yaml(BASE)
        cfg["technology_costs"]["pv"]["cost_by_year"] = path
        with pytest.raises(ValueError, match=match):
            MultiStageConfig._from_dict(cfg)

    def test_stage_scenario_carries_the_pv_path(self, tmp_path):
        path = _yaml(BASE)["technology_costs"]["pv"]["cost_by_year"]
        assert _num(_stage(tmp_path, 2040)[("pv", "capex_spec")]) == pytest.approx(path[2040])


# --------------------------------------------------------------------------- 2. electricity (A3 b)


class TestElectricityPricePath:
    def test_base_config_parses_both_rows(self, tmp_path):
        cfg = _config(tmp_path)
        raw = _yaml(BASE)["electricity_price_trajectory"]
        assert cfg.electricity_price_trajectory == {key: {int(y): float(v) for y, v in raw[key].items()} for key in raw}

    @pytest.mark.parametrize("year", STAGES)
    def test_stage_scenario_carries_the_price_of_its_year(self, tmp_path, year):
        raw = _yaml(BASE)["electricity_price_trajectory"]
        scen = _stage(tmp_path, year)
        assert _num(scen[("public", "opex_spec_g2s")]) == pytest.approx(raw["energy_eur_per_wh"][year])
        assert _num(scen[("grid", "opex_spec_peak")]) == pytest.approx(raw["peak_eur_per_w_year"][year])

    def test_constant_sensitivity_still_wins(self, tmp_path):
        overrides = {
            (o["block"], o["key"]): o["value"]
            for o in _yaml(REPO / "configs/sensitivity/d44a_electricity_price_constant.yaml")["scenario_overrides"]
        }
        scen = _stage(tmp_path, 2040, "configs/sensitivity/d44a_electricity_price_constant.yaml")
        assert _num(scen[("public", "opex_spec_g2s")]) == pytest.approx(overrides[("public", "opex_spec_g2s")])
        assert _num(scen[("grid", "opex_spec_peak")]) == pytest.approx(overrides[("grid", "opex_spec_peak")])

    # grid_tariff_low/high.yaml: since D48 (b) they scale the energy price path instead of fixing
    # a constant price, tested in tests/test_d48_cost_paths.py (TestTariffSensitivityScalesThePath).

    def test_unknown_key_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="electricity_price_trajectory"):
            _config(tmp_path, inline={"electricity_price_trajectory": {"energy_eur_per_kwh": {2025: 0.1}}})

    def test_demand_charge_path_needs_a_yearly_peak_period(self, tmp_path):
        rows = [r if r[:2] != ("grid", "peak_period") else ("grid", "peak_period", "month") for r in TEMPLATE_ROWS]
        with pytest.raises(ValueError, match="peak_period"):
            _stage(tmp_path, 2030, rows=rows)

    def test_a_missing_target_row_raises(self, tmp_path):
        rows = [r for r in TEMPLATE_ROWS if r[:2] != ("public", "opex_spec_g2s")]
        with pytest.raises(ValueError, match="opex_spec_g2s"):
            _stage(tmp_path, 2030, rows=rows)


# --------------------------------------------------------------------------- 3. charger (A6)


class TestChargerCostPath:
    def test_factor_declines_until_the_end_year_and_stays_flat(self):
        traj = ChargerCostTrajectory(base_year=2025, annual_decline_rate=0.032, decline_until_year=2030)
        assert traj.factor(2025) == 1.0
        assert traj.factor(2030) == pytest.approx(0.968**5)
        assert traj.factor(2050) == pytest.approx(0.968**5)
        with pytest.raises(ValueError):
            traj.factor(2020)

    def test_base_config_parses_the_trajectory(self, tmp_path):
        # D108 (1): base.yaml carries the EC Table 47 index, the A6 rate form is tested above.
        raw = _yaml(BASE)["charger_cost_trajectory"]
        traj = _config(tmp_path).charger_cost_trajectory
        assert traj.base_year == raw["base_year"]
        assert traj.index_by_year == {int(y): float(v) for y, v in raw["index_by_year"].items()}

    @pytest.mark.parametrize("year", STAGES)
    def test_stage_scenario_scales_the_template_charger(self, tmp_path, year):
        traj = _config(tmp_path).charger_cost_trajectory
        scen = _stage(tmp_path, year)
        assert _num(scen[("bev", "capex_fix_charger")]) == pytest.approx(25549 * traj.factor(year))
        assert _num(scen[("bev", "mntex_fix_glider")]) == pytest.approx(511)  # real constant (A5)

    def test_a_charging_level_override_is_the_2025_value_of_the_path(self, tmp_path):
        traj = _config(tmp_path).charger_cost_trajectory
        level = _yaml(BASE)["depot_charging_levels"][350]
        scen = _stage(tmp_path, 2035, "configs/charging_levels/depot_350kw.yaml")
        assert _num(scen[("bev", "capex_fix_charger")]) == pytest.approx(level["capex_eur"] * traj.factor(2035))

    def test_no_tech_learning_freezes_the_charger(self, tmp_path):
        scen = _stage(tmp_path, 2050, "configs/no_tech_learning.yaml")
        assert _num(scen[("bev", "capex_fix_charger")]) == pytest.approx(25549)

    def test_residual_prices_come_from_the_stage_scenario(self):
        """coupled_search prices the BET residual from the generated stage file, so the
        stage-correct charger reaches it without a second computation."""
        import inspect

        from tandem.plan import coupled_search

        src = inspect.getsource(coupled_search.read_stage_prices)
        assert "scenario_stage_" in src and "capex_fix_charger" in src


# --------------------------------------------------------------------------- 4. no budget (B4 a)


class TestNoInvestmentBudget:
    def test_config_and_builder_carry_no_budget(self, tmp_path):
        cfg = _config(tmp_path)
        assert not hasattr(cfg, "invest_budget_per_kwh")
        assert not hasattr(ScenarioBuilder, "_update_invest_max")
        assert "invest_budget_per_kwh" not in (_yaml(BASE).get("economics") or {})

    def test_empty_template_limit_stays_empty(self, tmp_path):
        assert _stage(tmp_path, 2030)[("scenario", "invest_max")] == ""

    def test_explicit_template_limit_is_kept(self, tmp_path):
        rows = [
            r if r[:2] != ("scenario", "invest_max") else ("scenario", "invest_max", "1000000") for r in TEMPLATE_ROWS
        ]
        assert _num(_stage(tmp_path, 2030, rows=rows)[("scenario", "invest_max")]) == 1_000_000

    def test_old_configs_with_the_key_still_load(self, tmp_path):
        cfg = _config(tmp_path, inline={"economics": {"invest_budget_per_kwh": 5.0}})
        assert not hasattr(cfg, "invest_budget_per_kwh")

    def test_binding_report_handles_no_limit(self, tmp_path):
        from tandem.plan.sequential_optimizer import SequentialStageOptimizer

        stages = tmp_path / "stages"
        stages.mkdir()
        pd.DataFrame([("scenario", "invest_max", "")], columns=["block", "key", COL]).to_csv(
            stages / "scenario_stage_2030.csv", index=False
        )
        fake = SimpleNamespace(config=SimpleNamespace(stage_scenarios_dir=stages))
        assert SequentialStageOptimizer._get_stage_invest_max(fake, 2030) is None


# --------------------------------------------------------------------------- 5. maintenance (A5)


class TestChargingLevelMaintenance:
    @pytest.mark.parametrize("kw", [50, 150, 350])
    def test_level_file_sets_the_maintenance_of_its_level(self, tmp_path, kw):
        level = _yaml(BASE)["depot_charging_levels"][kw]
        scen = _stage(tmp_path, 2025, f"configs/charging_levels/depot_{kw}kw.yaml")
        assert _num(scen[("bev", "mntex_fix_glider")]) == pytest.approx(level["mntex_eur_per_year"])
        assert _num(scen[("bev", "pwr_chg_max")]) == pytest.approx(kw * 1000)

    def test_c2_charge_high_sets_the_150_kw_maintenance(self, tmp_path):
        level = _yaml(BASE)["depot_charging_levels"][150]
        scen = _stage(tmp_path, 2025, "configs/sensitivity/c2_charge_high.yaml")
        assert _num(scen[("bev", "mntex_fix_glider")]) == pytest.approx(level["mntex_eur_per_year"])

    def test_effective_template_carries_the_level_maintenance(self, tmp_path):
        level = _yaml(BASE)["depot_charging_levels"][350]
        cfg = _config(tmp_path, "configs/charging_levels/depot_350kw.yaml")
        eff = ScenarioBuilder(_template(tmp_path), cfg).effective_template(COL)
        mask = (eff["block"] == "bev") & (eff["key"] == "mntex_fix_glider")
        assert _num(eff.loc[mask, COL].values[0]) == pytest.approx(level["mntex_eur_per_year"])

    def test_a_chain_that_lost_the_level_overrides_fails(self, tmp_path):
        """A second scenario_overrides list replaces the level's own (deep_merge), the power and
        the charger cost would silently fall back to the template. The level check catches it."""
        cfg = _config(
            tmp_path, "configs/charging_levels/depot_350kw.yaml", "configs/sensitivity/d44b_charger_mntex_kap4.yaml"
        )
        builder = ScenarioBuilder(_template(tmp_path), cfg)
        with pytest.raises(ValueError, match="depot_charging_level_kw"):
            builder.create_stage_scenario(2025, tmp_path / "s.csv", scenario_column=COL)

    def test_unknown_level_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="depot_charging_level_kw"):
            _config(tmp_path, inline={"depot_charging_level_kw": 1000})

    def test_without_a_level_the_template_maintenance_stays(self, tmp_path):
        assert _num(_stage(tmp_path, 2025)[("bev", "mntex_fix_glider")]) == pytest.approx(511)
