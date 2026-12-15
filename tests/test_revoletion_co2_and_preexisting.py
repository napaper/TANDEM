"""
Real, solver-backed behavior tests for the two REVOL-E-TION upstream adaptations TANDEM
ships in src/revoletion: the ported CO2 emission-limit constraint (constraints.py) and the
size_preexisting stage-linking keys (scenario_builder.py / configs/base.yaml).

Each test solves a minimal scenario (tests/fixtures/minimal_revoletion_scenario.py) with
Gurobi through the real REVOL-E-TION execution path (tests/fixtures/revoletion_harness.py),
not through the tandem.plan subprocess wrapper, so a failure points at the constraint or the
block schema directly.

These are the three tests item 3 of the model-dev/D-T1 hardening task calls out as the actual
condition for model-dev keeping write access to src/ (see the internal project notes).
"""

import pandas as pd
import pytest

from tests.fixtures.minimal_revoletion_scenario import (
    CO2_SPEC_G2S_DEFAULT,
    write_minimal_scenario,
)
from tests.fixtures.revoletion_harness import run_scenario

# Full-grid emissions for one day of the fixture's fixed demand (2.4 kWh) at the default
# emission factor: 2.4 kWh * 0.35 kg/kWh = 0.84 kg. Used to size a CO2 cap that is either
# clearly binding or clearly slack relative to "serve everything from the grid".
_FULL_GRID_DEMAND_KWH = 2.4
_FULL_GRID_EMISSIONS_KG = _FULL_GRID_DEMAND_KWH * CO2_SPEC_G2S_DEFAULT


def _grid_import_kwh(flows: pd.DataFrame) -> float:
    """Sum the physical grid-to-site import flow (block 'grid', flow 'out') into kWh."""
    return flows[("grid", "out")].sum() / 1000.0


def _gen_output_kwh(flows: pd.DataFrame) -> float:
    return flows[("gen", "out")].sum() / 1000.0


class TestCo2LimitBinds:
    """3a: co2_max actually caps simulated emissions, and is a no-op when set very high."""

    def test_tight_co2_max_forces_fallback_generation(self, tmp_path):
        co2_max_kg = 0.4  # well below the 0.84 kg full-grid baseline
        scenario_csv = tmp_path / "co2_binds.csv"
        write_minimal_scenario(scenario_csv, co2_max=co2_max_kg)

        result = run_scenario(scenario_csv, tmp_path / "out")
        assert result.status == "successful", result.exception

        grid_kwh = _grid_import_kwh(result.flows)
        gen_kwh = _gen_output_kwh(result.flows)
        realized_co2_kg = grid_kwh * CO2_SPEC_G2S_DEFAULT

        # the constraint must actually cap emissions, not just be present
        assert realized_co2_kg <= co2_max_kg + 1e-6
        # and it must be the reason: the model resorts to the pricier CO2-free generator
        # instead of serving the whole (cheaper-if-unconstrained) demand from the grid
        assert gen_kwh > 0
        assert grid_kwh < _FULL_GRID_DEMAND_KWH

    def test_high_co2_max_is_not_binding(self, tmp_path):
        co2_max_kg = 1000.0  # far above the 0.84 kg full-grid baseline
        scenario_csv = tmp_path / "co2_inactive.csv"
        write_minimal_scenario(scenario_csv, co2_max=co2_max_kg)

        result = run_scenario(scenario_csv, tmp_path / "out")
        assert result.status == "successful", result.exception

        grid_kwh = _grid_import_kwh(result.flows)
        gen_kwh = _gen_output_kwh(result.flows)

        # grid is cheaper than gen (GRID_OPEX_SPEC_G2S < GEN_OPEX_SPEC) and unconstrained,
        # so the optimizer should serve demand from the grid alone
        assert grid_kwh == pytest.approx(_FULL_GRID_DEMAND_KWH, rel=1e-6)
        assert gen_kwh == pytest.approx(0.0, abs=1e-9)


class TestCo2TrajectoryIsRespected:
    """
    3b: co2_spec_g2s must be read from the grid block for the current stage, not stuck at the
    hardcoded 0.35 kg/kWh default that a scenario-wide read would silently fall back to.
    """

    def test_lower_stage_emission_factor_allows_more_grid_import(self, tmp_path):
        co2_max_kg = 0.4

        scenario_early = tmp_path / "stage_early.csv"
        write_minimal_scenario(scenario_early, co2_max=co2_max_kg, co2_spec_g2s=0.35)
        result_early = run_scenario(scenario_early, tmp_path / "out_early")
        assert result_early.status == "successful", result_early.exception
        grid_kwh_early = _grid_import_kwh(result_early.flows)

        scenario_late = tmp_path / "stage_late.csv"
        write_minimal_scenario(scenario_late, co2_max=co2_max_kg, co2_spec_g2s=0.20)
        result_late = run_scenario(scenario_late, tmp_path / "out_late")
        assert result_late.status == "successful", result_late.exception
        grid_kwh_late = _grid_import_kwh(result_late.flows)

        # both stages share the same absolute cap; only the grid's own emission factor
        # differs. If the constraint (still, wrongly) used a hardcoded 0.35 kg/kWh
        # regardless of the block's co2_spec_g2s, both runs would allow the exact same
        # grid import (0.4 / 0.35 kWh) - the trajectory value would have no effect.
        assert grid_kwh_late > grid_kwh_early
        assert grid_kwh_early == pytest.approx(co2_max_kg / 0.35, rel=1e-4)
        assert grid_kwh_late == pytest.approx(co2_max_kg / 0.20, rel=1e-4)


class TestPreexistingCarriesForward:
    """
    3c: a grid g2s capacity installed in stage w must arrive as size_g2s_preexisting in
    stage w+1 (both in scenario_builder's CSV write and in REVOL-E-TION's own reading of it),
    not silently fall back to 0.
    """

    def test_scenario_builder_writes_installed_size_into_next_stage(self, tmp_path):
        """Component-level check of ScenarioBuilder._apply_stage_linking (no solver)."""
        from tandem.plan.config_loader import BlockConfig, MultiStageConfig, TechCostConfig
        from tandem.plan.scenario_builder import ScenarioBuilder

        template = tmp_path / "template.csv"
        pd.DataFrame(
            {
                "block": ["scenario", "scenario", "pv", "pv", "grid", "grid"],
                "key": [
                    "prj_duration",
                    "wacc",
                    "size_block_preexisting",
                    "capex_block_preexisting",
                    "size_g2s_preexisting",
                    "size_s2g_preexisting",
                ],
                "base": [5, 0.035, 0.0, "True", 0.0, 0.0],
            }
        ).to_csv(template, index=False)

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
            investable_blocks=[BlockConfig("pv", size_preexisting_key="size_block_preexisting")],
            demand_blocks=[],
            revoletion_settings_path=tmp_path,
            revoletion_results_base_dir=tmp_path,
            stage_scenarios_dir=tmp_path,
            summary_output_dir=tmp_path,
        )

        builder = ScenarioBuilder(template, config)
        prev_results = {"pv_size_total": 123456.0, "grid_size_g2s": 654321.0, "grid_size_s2g": 111.0}
        output_path = tmp_path / "stage_2.csv"
        builder.create_stage_scenario(
            stage_year=2030, output_path=output_path, previous_stage_results=prev_results, scenario_column="base"
        )

        written = pd.read_csv(output_path)
        written = written.set_index(["block", "key"])["base"]
        assert float(written.loc[("pv", "size_block_preexisting")]) == pytest.approx(123456.0)
        assert float(written.loc[("grid", "size_g2s_preexisting")]) == pytest.approx(654321.0)
        assert float(written.loc[("grid", "size_s2g_preexisting")]) == pytest.approx(111.0)

    def test_stage_linking_raises_on_key_mismatch_instead_of_silently_dropping_size(self, tmp_path):
        """A wrong/missing preexisting-size key must fail loudly, not silently keep 0."""
        from tandem.plan.config_loader import BlockConfig, MultiStageConfig, TechCostConfig
        from tandem.plan.scenario_builder import ScenarioBuilder

        template = tmp_path / "template.csv"
        pd.DataFrame(
            {
                "block": ["scenario", "scenario", "pv"],
                "key": ["prj_duration", "wacc", "size_existing"],
                "base": [5, 0.035, 0.0],
            }
        ).to_csv(template, index=False)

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
            investable_blocks=[BlockConfig("pv", size_preexisting_key="size_block_preexisting")],
            demand_blocks=[],
            revoletion_settings_path=tmp_path,
            revoletion_results_base_dir=tmp_path,
            stage_scenarios_dir=tmp_path,
            summary_output_dir=tmp_path,
        )

        builder = ScenarioBuilder(template, config)
        with pytest.raises(ValueError, match="size_block_preexisting"):
            builder.create_stage_scenario(
                stage_year=2030,
                output_path=tmp_path / "stage_2.csv",
                previous_stage_results={"pv_size_total": 123456.0},
                scenario_column="base",
            )

    def test_grid_preexisting_capacity_is_honored_without_reinvestment(self, tmp_path):
        """
        Real solver check: a scenario with no CO2-free fallback source is only feasible if the
        grid's preexisting g2s capacity actually covers demand, since invest_g2s=False leaves
        no other way to add capacity. If the preexisting size were (still) silently dropped to
        0, this solve would come back infeasible instead of successful.
        """
        scenario_csv = tmp_path / "preexisting.csv"
        write_minimal_scenario(
            scenario_csv,
            grid_size_g2s_preexisting=500.0,  # comfortably above the ~100 W constant demand
            invest_g2s=False,
            include_gen=False,
        )

        result = run_scenario(scenario_csv, tmp_path / "out")
        assert result.status == "successful", result.exception

        grid_kwh = _grid_import_kwh(result.flows)
        assert grid_kwh == pytest.approx(_FULL_GRID_DEMAND_KWH, rel=1e-6)
