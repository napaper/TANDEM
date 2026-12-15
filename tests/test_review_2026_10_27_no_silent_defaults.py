"""Review 2026-10-27: no silent defaults in the result path, one source for discounting.

1. ResultsParser: CO2 is not 0 when the stage's grid factor cannot be read, a missing grid
   energy is not 0, npv 0 is discounted (not None), a successful stage without npv raises,
   an unreadable stage scenario raises instead of being skipped by a bare except.
2. ScenarioBuilder: an override whose row is not in the template raises (was a warning).
3. Discounting: residual.discount_factor, MultiStageConfig.get_discount_factor, vintage and
   analysis/tco_comparison._acc_end all go through the canonical functions.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from tandem.plan import config_loader, diesel_opex, residual, vintage
from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.results_parser import ResultsParser
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
CHAIN = [
    str(REPO / "configs/base.yaml"),
    str(REPO / "configs/depots/depot_a.yaml"),
    str(REPO / "configs/sensitivity/maintenance_lump_sum.yaml"),
]


def _config(tmp_path):
    cfg = MultiStageConfig.from_yaml_chain(CHAIN)
    cfg.stage_scenarios_dir = tmp_path / "run" / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    return cfg


SUMMARY = {
    ("scenario", "npv"): "-1000.0",
    ("scenario", "npc"): "1000.0",
    ("scenario", "capex_prj"): "10.0",
    ("scenario", "opex_prj"): "5.0",
    ("scenario", "sim_duration"): "365",
    ("grid", "energy_out_eval"): "2000000",
    ("grid", "energy_in_eval"): "0",
    ("pv", "energy_out_eval"): "500000",
}


def _stage(tmp_path, cfg, summary=None, scenario_rows=None, status="successful"):
    result_dir = tmp_path / "run" / "revoletion" / "stage_2030"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"status": status}]).to_csv(result_dir / f"{result_dir.name}_status.csv", index=False)
    rows = summary if summary is not None else SUMMARY
    pd.DataFrame([(b, k, v) for (b, k), v in rows.items()], columns=["block", "key", "s"]).to_csv(
        result_dir / "x_summary.csv", index=False
    )
    if scenario_rows is not False:
        rows = scenario_rows or [("scenario", "sim_duration", "365"), ("grid", "co2_spec_g2s", "0.3")]
        pd.DataFrame(rows, columns=["block", "key", "s"]).to_csv(
            cfg.stage_scenarios_dir / "scenario_stage_2030.csv", index=False
        )
    return ResultsParser(cfg).parse_stage_results(result_dir, 2030)


class TestParser:
    def test_regular_stage(self, tmp_path):
        r = _stage(tmp_path, _config(tmp_path))
        assert r["co2_spec_g2s_kg_per_kwh"] == 0.3
        assert r["co2_sim_kg"] == pytest.approx(2000.0 * 0.3)
        assert r["grid_export_sim_kwh"] == 0.0

    def test_missing_grid_factor_raises_instead_of_co2_zero(self, tmp_path):
        with pytest.raises(ValueError, match="co2_spec_g2s"):
            _stage(tmp_path, _config(tmp_path), scenario_rows=[("scenario", "sim_duration", "365")])

    def test_no_stage_scenario_raises(self, tmp_path):
        with pytest.raises(ValueError, match="co2_spec_g2s"):
            _stage(tmp_path, _config(tmp_path), scenario_rows=False)

    def test_non_numeric_grid_factor_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not a number"):
            _stage(
                tmp_path,
                _config(tmp_path),
                scenario_rows=[("scenario", "sim_duration", "365"), ("grid", "co2_spec_g2s", "abc")],
            )

    def test_missing_grid_energy_raises_instead_of_zero(self, tmp_path):
        summary = {k: v for k, v in SUMMARY.items() if k != ("grid", "energy_out_eval")}
        with pytest.raises(ValueError, match="energy_out_eval"):
            _stage(tmp_path, _config(tmp_path), summary=summary)

    def test_npv_zero_is_discounted_not_none(self, tmp_path):
        r = _stage(tmp_path, _config(tmp_path), summary={**SUMMARY, ("scenario", "npv"): "0"})
        assert r["npv_discounted"] == 0.0

    def test_successful_stage_without_npv_raises(self, tmp_path):
        summary = {k: v for k, v in SUMMARY.items() if k != ("scenario", "npv")}
        with pytest.raises(ValueError, match="npv"):
            _stage(tmp_path, _config(tmp_path), summary=summary)


class TestOverrides:
    def test_override_without_row_raises(self, tmp_path):
        cfg = _config(tmp_path)
        cfg.scenario_overrides = [{"block": "pv", "key": "no_such_key", "value": 1}]
        path = tmp_path / "d" / "scenarios" / "base.csv"
        path.parent.mkdir(parents=True)
        pd.DataFrame([("pv", "capex_spec", "1")], columns=["block", "key", "s"]).to_csv(path, index=False)
        builder = ScenarioBuilder.__new__(ScenarioBuilder)
        builder.template_path, builder.config = path, cfg
        df = pd.read_csv(path, dtype=object)
        with pytest.raises(ValueError, match="no_such_key"):
            builder._apply_scenario_overrides(df, "s", quiet=True)
        cfg.scenario_overrides = [{"block": "pv", "key": "capex_spec"}]
        with pytest.raises(ValueError, match="needs block, key and a value"):
            builder._apply_scenario_overrides(df, "s", quiet=True)


class TestDiscountingSingleSource:
    def test_residual_and_config_delegate(self, monkeypatch, tmp_path):
        cfg = _config(tmp_path)
        assert residual.discount_factor(2035, 2025, 0.06) == config_loader.discount_factor(2035, 2025, 0.06)
        assert cfg.get_discount_factor(2035) == config_loader.discount_factor(2035, 2025, cfg.wacc)
        monkeypatch.setattr(config_loader, "discount_factor", lambda *a: 0.25)
        assert residual.discount_factor(2035, 2025, 0.06) == 0.25
        assert cfg.get_discount_factor(2035) == 0.25

    def test_vintage_uses_the_canonical_factor(self, monkeypatch):
        monkeypatch.setattr(vintage, "discount_factor", lambda *a: 0.5)
        v = vintage.CapacityVintage("pv", 2025, 1.0, 1.0, 30)
        out = vintage.compute_vintage_correction(
            [v], [2025, 2030], {2025: {"pv": 1.0}, 2030: {"pv": 0.8}}, 2025, 0.06, 5
        )
        assert out.vintage_charge_eur == pytest.approx(2 * (1 - 25 / 30 * 1.06**-5) * 0.5)  # D154 2 share

    def test_tco_comparison_annuity_is_the_diesel_opex_one(self, monkeypatch):
        spec = importlib.util.spec_from_file_location("tco_cmp_review", REPO / "analysis/tco_comparison.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)  # dataclasses resolve their module
        spec.loader.exec_module(mod)
        assert mod._acc_end(5, 0.063725) == diesel_opex.acc_discount_factor(5, 0.063725, occurs_at_begin=False)
        monkeypatch.setattr(diesel_opex, "acc_discount_factor", lambda *a, **k: 7.0)
        assert mod._acc_end(5, 0.063725) == 7.0
