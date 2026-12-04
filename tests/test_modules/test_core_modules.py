"""Smoke tests for core tandem.plan modules (without REVOL-E-TION).

These tests validate module behavior in isolation using synthetic data,
without invoking the solver or REVOL-E-TION subprocess. Each test verifies
the core transformation logic that must hold regardless of solver changes.
"""
import pytest
from pathlib import Path
import pandas as pd


class TestConfigLoader:
    """Smoke tests for config_loader: loading and merging configs."""

    def test_config_loader_imports(self):
        """Verify config_loader module exists and has dataclasses."""
        from tandem.plan.config_loader import MultiStageConfig, TechCostConfig, BlockConfig
        assert MultiStageConfig is not None
        assert TechCostConfig is not None
        assert BlockConfig is not None

    def test_tech_cost_calculation(self):
        """TechCostConfig should calculate costs with exponential decline."""
        from tandem.plan.config_loader import TechCostConfig

        cost_cfg = TechCostConfig(base_year=2025, base_cost=1000.0, annual_decline_rate=0.05)

        # Cost in base year should match
        assert cost_cfg.get_cost(2025) == 1000.0

        # Cost should decline each year
        cost_2026 = cost_cfg.get_cost(2026)
        assert cost_2026 == 1000.0 * 0.95  # 5% decline
        assert cost_2026 < 1000.0


class TestScenarioBuilder:
    """Smoke tests for scenario_builder: CSV generation and Stage-Linking."""

    def test_scenario_builder_imports(self):
        """Verify scenario_builder module exists and has ScenarioBuilder class."""
        from tandem.plan.scenario_builder import ScenarioBuilder
        assert ScenarioBuilder is not None

    def test_scenario_builder_can_be_instantiated(self, tmp_path):
        """ScenarioBuilder should accept template path and config."""
        from tandem.plan.scenario_builder import ScenarioBuilder
        from tandem.plan.config_loader import MultiStageConfig, TechCostConfig, BlockConfig

        # Create minimal config with all required fields
        config = MultiStageConfig(
            stages=[2025, 2030],
            stage_duration_years=5,
            tech_costs={"pv": TechCostConfig(2025, 1000, 0.05)},
            demand_base_year=2025,
            demand_base_num_vehicles=100,
            demand_annual_growth_rate=0.02,
            emissions_pathway_type="none",
            emissions_base_year=2025,
            emissions_base_limit_kg=500000,
            emissions_final_year=2050,
            emissions_final_limit_kg=100000,
            wacc=0.035,
            investable_blocks=[BlockConfig("pv")],
            demand_blocks=[],
            revoletion_settings_path=Path("."),
            revoletion_results_base_dir=Path("."),
            stage_scenarios_dir=Path("."),
            summary_output_dir=Path("."),
        )

        # Create minimal template CSV
        template_file = tmp_path / "template.csv"
        pd.DataFrame({
            "block": ["pv"],
            "key": ["size_existing"],
            "value": [0.0],
        }).to_csv(template_file, index=False)

        # Should instantiate without error
        builder = ScenarioBuilder(template_file, config)
        assert builder is not None


class TestResultsParser:
    """Smoke tests for results_parser: data structures and NPV discounting."""

    def test_results_parser_imports(self):
        """Verify results_parser module exists and has result dataclasses."""
        from tandem.plan.results_parser import InvestmentResult, StageMetrics
        assert InvestmentResult is not None
        assert StageMetrics is not None

    def test_wh_to_kwh_converts_and_preserves_none(self):
        """LCOE fix (2026-09-02, the internal decision log D-T1): REVOL-E-TION writes lcoe_total
        in its native EUR/Wh unit; results_parser.py must convert it to EUR/kWh, not
        pass it through raw (the bug this guards: lcoe_total read as ~0.001 instead of
        the correct ~x1000 larger EUR/kWh figure)."""
        from tandem.plan.results_parser import _wh_to_kwh

        assert _wh_to_kwh(0.0013879671379674607) == pytest.approx(1.3879671379674607)
        assert _wh_to_kwh(None) is None
        assert _wh_to_kwh(0.0) == 0.0

    def test_investment_result_structure(self):
        """InvestmentResult should hold investment data without error."""
        from tandem.plan.results_parser import InvestmentResult

        result = InvestmentResult(
            block_name="pv",
            size_existing=100.0,
            size_invested=50.0,
            total_size=150.0,
            capex=50000.0,
        )

        assert result.block_name == "pv"
        assert result.total_size == 150.0
        assert result.capex == 50000.0

    def test_stage_metrics_structure(self):
        """StageMetrics should hold stage data without error."""
        from tandem.plan.results_parser import StageMetrics, InvestmentResult

        metrics = StageMetrics(
            stage_year=2025,
            status="successful",
            result_dir="runs/test/",
            npv=-1000000.0,
            capex_prj=500000.0,
            opex_prj=100000.0,
            lcoe_total=0.1,
            investments=[
                InvestmentResult("pv", 100.0, 50.0, 150.0, 50000.0)
            ],
            grid_import_sim_kwh=10000.0,
            grid_export_sim_kwh=2000.0,
            pv_generation_sim_kwh=15000.0,
            co2_sim_kg=500000.0,
            co2_prj_kg=5000000.0,
            co2_extrapolation_factor=10.139,
            discount_factor=0.842,
            npv_discounted=-842000.0,
            sim_duration_days=180.0,
            prj_duration_years=5.0,
        )

        assert metrics.stage_year == 2025
        assert len(metrics.investments) == 1
        assert metrics.npv == -1000000.0
        assert metrics.discount_factor == 0.842


class TestSequentialOptimizer:
    """Smoke tests for sequential_optimizer orchestration."""

    def test_sequential_optimizer_exists(self):
        """Verify sequential_optimizer module exists."""
        from tandem.plan import sequential_optimizer
        assert sequential_optimizer is not None


def _make_stage_result_dir(revoletion_dir, name: str, status: str, with_summary: bool = True):
    """Build a synthetic REVOL-E-TION result directory: <name>/<name>_status.csv (+ _summary.csv)."""
    result_dir = revoletion_dir / name
    result_dir.mkdir(parents=True)
    pd.DataFrame({"status": [status]}).to_csv(result_dir / f"{name}_status.csv", index=False)
    if with_summary:
        pd.DataFrame({"block": ["scenario"], "key": ["capex_prj"], "test": [1.0]}).to_csv(
            result_dir / f"{name}_summary.csv", index=False
        )
    return result_dir


class TestCheckpointResume:
    """
    Checkpoint/resume support (efficiency work of 2026-09): a stage whose
    REVOL-E-TION result already shows status "successful" is parsed instead of
    re-solved. Tested against find_stage_checkpoint() directly (a free function,
    not a SequentialStageOptimizer method) so no full scenario template/bev_log is
    needed - see sequential_optimizer.py's docstring on that function.
    """

    def test_no_checkpoint_returns_none(self, tmp_path):
        from tandem.plan.sequential_optimizer import find_stage_checkpoint
        assert find_stage_checkpoint(tmp_path, 2025) is None

    def test_successful_checkpoint_is_found(self, tmp_path):
        from tandem.plan.sequential_optimizer import find_stage_checkpoint
        result_dir = _make_stage_result_dir(tmp_path, "260101_000000_scenario_stage_2025", "successful")
        assert find_stage_checkpoint(tmp_path, 2025) == result_dir

    def test_failed_checkpoint_is_not_used(self, tmp_path):
        from tandem.plan.sequential_optimizer import find_stage_checkpoint
        _make_stage_result_dir(tmp_path, "260101_000000_scenario_stage_2025", "infeasible")
        assert find_stage_checkpoint(tmp_path, 2025) is None

    def test_missing_summary_is_not_used(self, tmp_path):
        from tandem.plan.sequential_optimizer import find_stage_checkpoint
        _make_stage_result_dir(
            tmp_path, "260101_000000_scenario_stage_2025", "successful", with_summary=False
        )
        assert find_stage_checkpoint(tmp_path, 2025) is None

    def test_other_year_is_not_matched(self, tmp_path):
        from tandem.plan.sequential_optimizer import find_stage_checkpoint
        _make_stage_result_dir(tmp_path, "260101_000000_scenario_stage_2030", "successful")
        assert find_stage_checkpoint(tmp_path, 2025) is None

    def test_most_recent_successful_candidate_wins(self, tmp_path):
        """Two attempts at the same stage (e.g. a retried run): the newer one wins."""
        import time
        from tandem.plan.sequential_optimizer import find_stage_checkpoint

        older = _make_stage_result_dir(tmp_path, "260101_000000_scenario_stage_2025", "successful")
        time.sleep(0.01)
        newer = _make_stage_result_dir(tmp_path, "260101_000100_scenario_stage_2025", "successful")
        assert find_stage_checkpoint(tmp_path, 2025) == newer
        assert find_stage_checkpoint(tmp_path, 2025) != older


# Fleet growth/monotonicity/exclusion/age-replacement behavior is exercised against
# the real fleet_state.py module in tests/test_fleet_state.py (2026-09-02),
# the tautological synthetic-dataframe checks formerly here were replaced by that file.


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
