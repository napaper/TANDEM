"""
Scenario Builder for multi-stage optimization.

Generates stage-specific scenario CSV files with:
- Updated existing capacities (from previous stage)
- Technology costs (for this stage year; PV stage path D44 A7)
- Electricity price of the stage (D44 A3 b)
- Charge point cost path and charging-level maintenance (D44 A6, A5)
- Demand projections (facility consumption growth, not fleet size)
- CO2 limits (decarbonization pathway)
No investment budget: scenario,invest_max passes through from the template (D44 B4 a).
- The stage's electrified vehicle subset (fixed fleet size, single-vehicle
  ICET/BET replacement - see fleet_state.py and the internal decision log C2)
"""

import ast
import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .config_loader import MultiStageConfig
from .fleet_state import select_and_rename_vehicles
from .utils import get_unit


def template_unsourced(template_path: Path, column: Optional[str] = None) -> List[str]:
    """Rows of a scenario template that still carry TODO(param) (project rule 3), as
    'block,key' in file order. `column` None checks every scenario column. A depot whose
    template holds an unsourced site value (Depot C: the pre-existing grid connection, the
    public charging price) loads and can be prepared, SequentialStageOptimizer refuses to run it."""
    df = pd.read_csv(template_path, dtype=str, keep_default_na=False)
    columns = [c for c in df.columns if c not in ("block", "key")] if column is None else [column]
    out = []
    for _, row in df.iterrows():
        if any(str(row[c]).strip().startswith("TODO") for c in columns):
            out.append(f"{row['block']},{row['key']}")
    return out


class ScenarioBuilder:
    """
    Build scenario CSV files for each stage of multi-stage optimization.
    Config-driven implementation - no hardcoded parameters.
    """

    def __init__(self, template_path: Path, config: MultiStageConfig):
        """
        Parameters:
        -----------
        template_path : Path
            Path to base scenario CSV template
        config : MultiStageConfig
            Configuration object with all parameters
        """
        self.template_path = template_path
        # dtype=object keeps every scenario value a plain Python str/whatever read_csv infers
        # per-cell, instead of pandas 3's default of inferring a strict pyarrow-backed string
        # dtype for the whole column (scenario value columns mix numbers, bools, "None" and
        # words like "equal"/"ac"). A strict string column raises TypeError the moment
        # stage-linking or a cost/CO2 update assigns a raw float/bool/int back into it.
        self.template = pd.read_csv(template_path, dtype=object)
        self.config = config
        # Wired keys that were still TODO(param) when a stage was built, their rows left as the
        # template has them (D73 d). tandem.plan.main refuses such a run before this point.
        self.unsourced: set = set()
        # D71 (a): park of the last stage built, None if the park is off (charging_points.py)
        self.last_charging_park: Optional[Dict] = None

        # Validate template has required blocks
        self._validate_template()

        # Optional charging infrastructure (decision D21). Checked here,
        # when a run is built, so an unsourced price or C-rate fails before any
        # stage is written instead of silently running with a placeholder.
        infra = getattr(self.config, 'charging_infrastructure', None)
        if infra is not None:
            infra.check_runnable()
            self._validate_infrastructure_rows(infra)

    def _validate_template(self):
        """Check that template CSV contains all required blocks."""
        existing_blocks = set(self.template['block'].unique())

        # Check investable blocks
        for block_cfg in self.config.investable_blocks:
            if block_cfg.name not in existing_blocks:
                raise ValueError(f"Required investable block '{block_cfg.name}' "
                               f"not found in template. Available: {existing_blocks}")

        # Check demand blocks
        for block_cfg in self.config.demand_blocks:
            if block_cfg.name not in existing_blocks:
                raise ValueError(f"Required demand block '{block_cfg.name}' "
                               f"not found in template. Available: {existing_blocks}")

    def create_stage_scenario(
        self,
        stage_year: int,
        output_path: Path,
        previous_stage_results: Optional[Dict] = None,
        scenario_column: str = None,
        electrified_vehicle_ids: Optional[List[str]] = None,
        co2_non_lp_sim_kg: Optional[float] = None,
    ) -> Path:
        """
        Create scenario CSV for a specific stage.

        Parameters:
        -----------
        stage_year : int
            Year of this stage (e.g., 2025, 2030)
        output_path : Path
            Where to save the generated scenario file
        previous_stage_results : dict, optional
            Results from previous stage (for stage linking)
        scenario_column : str, optional
            Name of scenario column in template to use
        electrified_vehicle_ids : list of str, optional
            Real vehicle ids (e.g. "bev5") electrified in this stage, from
            FleetState.electrified_vehicle_ids() (see fleet_state.py). If given, the
            bev SubFleet is rebuilt to contain only these vehicles' real log data
            (renamed sequentially); if omitted, the template's own bev block is left
            untouched (used by tests that do not exercise fleet replacement).
        co2_non_lp_sim_kg : float, optional
            D123: with emissions.scope 'ttw_grid' the CO2 of the stage the LP cannot change (tailpipe
            of the trucks on ICET, kg per simulated period), subtracted from the LP grid cap. Required
            on that scope whenever the stage has a limit, ignored on 'depot_grid'.

        Returns:
        --------
        Path : Path to created scenario file
        """
        # Copy template
        scenario_df = self.template.copy()

        # Determine which column to use
        if scenario_column is None:
            data_columns = [col for col in scenario_df.columns
                          if col not in ['block', 'key']]
            if not data_columns:
                raise ValueError("No scenario columns found in template")
            scenario_column = data_columns[0]

        # Extract only the selected scenario column
        all_columns = scenario_df.columns.tolist()
        data_columns = [col for col in all_columns if col not in ['block', 'key']]
        columns_to_drop = [col for col in data_columns if col != scenario_column]
        scenario_df = scenario_df.drop(columns=columns_to_drop)

        # Update project duration for this stage
        prj_mask = (scenario_df['block'] == 'scenario') & (scenario_df['key'] == 'prj_duration')
        if prj_mask.any():
            scenario_df.loc[prj_mask, scenario_column] = self.config.stage_duration_years

        # Update WACC from config
        wacc_mask = (scenario_df['block'] == 'scenario') & (scenario_df['key'] == 'wacc')
        if wacc_mask.any():
            scenario_df.loc[wacc_mask, scenario_column] = self.config.wacc

        # 1. Apply stage-linking constraints (if not first stage)
        if previous_stage_results is not None:
            scenario_df = self._apply_stage_linking(
                scenario_df,
                previous_stage_results,
                scenario_column
            )

        # 1b. D84: PV already on the roof, pre-existing without investment cost in every stage.
        # No-op without pv_preexisting (Depot A).
        scenario_df = self._apply_pv_preexisting(scenario_df, scenario_column, previous_stage_results)

        # 2. Update costs for this stage year (technology learning curves)
        scenario_df = self._update_costs(scenario_df, stage_year, scenario_column)

        # 3. Update facility demand (consumption growth only - fleet size is fixed,
        # see _apply_fleet_state below)
        scenario_df = self._update_demand(scenario_df, stage_year, scenario_column)

        # 3a. Another log of the same depot (demand.bev_log_file), before 3b reads it
        scenario_df = self._apply_bev_log_file(scenario_df, scenario_column)

        # 3b. Rebuild the bev SubFleet from this stage's electrified vehicle subset
        # (fixed fleet size, single-vehicle ICET/BET replacement - fleet_state.py)
        if electrified_vehicle_ids is not None:
            scenario_df = self._apply_fleet_state(
                scenario_df, scenario_column, stage_year, electrified_vehicle_ids
            )

        # 4. Update CO2 limits (decarbonization pathway)
        scenario_df = self._update_co2_limits(scenario_df, stage_year, scenario_column,
                                              co2_non_lp_sim_kg=co2_non_lp_sim_kg)

        # 4b. Update grid CO2 factor (grid decarbonization trajectory)
        scenario_df = self._update_grid_co2_factor(scenario_df, stage_year, scenario_column)

        # 4c. Electricity price of this stage (D44 A3 b). Before the overrides, so a
        # sensitivity that fixes a price (d44a_electricity_price_constant.yaml) still wins.
        scenario_df = self._update_electricity_price(scenario_df, stage_year, scenario_column)

        # No step 5 any more: the investment budget (invest_max from an unsourced EUR/kWh
        # rate) was dropped by D44 B4 (a). scenario,invest_max of the template passes through.

        # 5b. Charging infrastructure scenario (D21). No-op when not configured.
        scenario_df = self._apply_charging_infrastructure(scenario_df, scenario_column)

        # 5c. BET maintenance per km (D74 b). No-op with vehicle_maintenance.mode 'lump_sum'.
        scenario_df = self._apply_vehicle_maintenance(scenario_df, scenario_column)
        # 5c to 5e. D73 (d): export at most the pre-existing connection, feed-in price of the
        # stage, roof limit of the PV. Before the overrides, so a sensitivity
        # that sets one of these rows keeps the last word. No-ops when not configured.
        scenario_df = self._apply_grid_export_cap(scenario_df, scenario_column)
        scenario_df = self._update_pv_feedin_tariff(scenario_df, stage_year, scenario_column)
        scenario_df = self._apply_pv_roof_limit(scenario_df, scenario_column)

        # 5f. D108 (2), (5): stage paths of single template rows (BET glider, storage C-rate).
        # Before the overrides, so an override of such a row still wins in every stage.
        scenario_df = self._apply_scenario_paths(scenario_df, stage_year, scenario_column)

        # 6. Apply config-based scenario overrides (for sensitivity analysis)
        scenario_df = self._apply_scenario_overrides(scenario_df, scenario_column)

        # 7. Declared charging level (D44 A5): its maintenance, and a check that power and
        # charge point cost after the overrides really are that level's.
        scenario_df = self._apply_charging_level(scenario_df, scenario_column)

        # 7b. D71 (a): charging point park of the stage. After the level check (the level is
        # the C2 screening power, D69 (5)), before the cost path, which scales the 2025 park
        # cost written here. No-op when not configured or without BET.
        scenario_df = self._apply_charging_park(
            scenario_df, scenario_column, stage_year, previous_stage_results,
            has_fleet=bool(electrified_vehicle_ids))

        # 8. Charge point cost path (D44 A6). AFTER the overrides on purpose: a charging
        # level sets the 2025 cost of its charge point, the path scales it per stage.
        scenario_df = self._update_charger_capex(scenario_df, stage_year, scenario_column)

        # 8b. D126 (a): public charging in the LP CO2 limit (scenario,co2_spec_ext), only on
        # emissions.scope 'ttw_grid' in a stage with a limit. After the overrides, so the factor is the
        # final grid,co2_spec_g2s of the stage, the one the D75 accounting reads back.
        scenario_df = self._apply_public_charging_co2_factor(scenario_df, scenario_column)

        # 9. D84: the existing PV fits under the roof and cannot be mixed with new PV in one block.
        # Last, so roof limit and overrides are final.
        self._check_pv_preexisting(scenario_df, scenario_column)

        # Save to output path
        scenario_df.to_csv(output_path, index=False)
        print(f"  ✓ Scenario: {output_path.name}")

        return output_path

    def _apply_stage_linking(
        self,
        df: pd.DataFrame,
        prev_results: Dict,
        column: str
    ) -> pd.DataFrame:
        """
        Apply stage-linking constraints from previous stage results.

        Generic implementation - loops over investable blocks from config.

        Parameters:
        -----------
        df : DataFrame
            Scenario template
        prev_results : dict
            Previous stage results
        column : str
            Column name to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        inherited_parts = []

        for block_cfg in self.config.investable_blocks:
            # Key in results dict (e.g., 'pv_size_total', 'ess_size_total')
            result_key = f"{block_cfg.name}_size_total"

            if result_key in prev_results and prev_results[result_key] is not None:
                size = prev_results[result_key]

                # Update size_preexisting in scenario CSV (for compatibility with REVOL-E-TION upstream).
                # The key name varies by block/POI type (see BlockConfig.size_preexisting_key). A miss here
                # means the installed capacity from the previous stage would silently stay at whatever the
                # template already has (typically 0), breaking Invariant 1 (Stage-Linking) without a trace -
                # raise instead so a key mismatch is caught immediately.
                mask = (df['block'] == block_cfg.name) & (df['key'] == block_cfg.size_preexisting_key)
                if not mask.any():
                    raise ValueError(
                        f"Stage-linking: block '{block_cfg.name}' has no row "
                        f"'{block_cfg.size_preexisting_key}' in the scenario template - "
                        f"cannot carry forward its installed size {size} to the next stage."
                    )
                df.loc[mask, column] = size

                if size > 0:
                    unit = get_unit(block_cfg.name)
                    if unit in ['kW', 'kWh', 'kWp']:
                        inherited_parts.append(f"{block_cfg.name.upper()} {size/1000:.1f} {unit}")
                    elif unit == 'vehicles':
                        inherited_parts.append(f"{block_cfg.name} {int(size):,} {unit}")
                    else:
                        inherited_parts.append(f"{block_cfg.name} {size:.0f} {unit}")

        # Special handling for grid g2s/s2g (bidirectional connections)
        if 'grid_size_g2s' in prev_results and prev_results['grid_size_g2s'] is not None:
            grid_g2s = prev_results['grid_size_g2s']
            mask = (df['block'] == 'grid') & (df['key'] == 'size_g2s_preexisting')
            if not mask.any():
                raise ValueError(
                    "Stage-linking: block 'grid' has no row 'size_g2s_preexisting' in the "
                    f"scenario template - cannot carry forward its installed g2s size {grid_g2s}."
                )
            df.loc[mask, column] = grid_g2s

        if 'grid_size_s2g' in prev_results and prev_results['grid_size_s2g'] is not None:
            grid_s2g = prev_results['grid_size_s2g']
            mask = (df['block'] == 'grid') & (df['key'] == 'size_s2g_preexisting')
            if not mask.any():
                raise ValueError(
                    "Stage-linking: block 'grid' has no row 'size_s2g_preexisting' in the "
                    f"scenario template - cannot carry forward its installed s2g size {grid_s2g}."
                )
            df.loc[mask, column] = grid_s2g

        # Add grid to inherited display (use g2s as representative)
        if 'grid_size_g2s' in prev_results and prev_results['grid_size_g2s']:
            grid_kw = prev_results['grid_size_g2s'] / 1000
            if grid_kw > 0:
                inherited_parts.append(f"Grid {grid_kw:.1f} kW")

        if inherited_parts:
            print(f"  Inherited: {', '.join(inherited_parts)}")

        return df

    def _update_costs(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        Update technology costs based on stage year.

        Generic implementation - loops over technology costs from config.

        Parameters:
        -----------
        df : DataFrame
            Scenario DataFrame
        stage_year : int
            Year of this stage
        column : str
            Column to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        base_year = self.config.tech_costs[list(self.config.tech_costs.keys())[0]].base_year
        years_elapsed = stage_year - base_year

        # Always apply config base costs, even in base year (years_elapsed == 0)
        # This ensures sensitivity configs with different base_cost are applied
        for tech_name, cost_config in self.config.tech_costs.items():
            # Calculate cost for this stage year
            new_cost = cost_config.get_cost(stage_year)

            # Find matching blocks (pattern match: 'pv' matches 'pv', 'pv1', etc.)
            matching_blocks = [b for b in self.config.investable_blocks
                             if tech_name in b.name]

            for block_cfg in matching_blocks:
                mask = (df['block'] == block_cfg.name) & (df['key'] == block_cfg.cost_param)
                if mask.any():
                    old_cost = df.loc[mask, column].values[0]
                    if pd.notna(old_cost) and old_cost != '' and old_cost != 'None':
                        old_cost = float(old_cost)
                        df.loc[mask, column] = new_cost

                        # Only print if cost actually changed
                        if abs(old_cost - new_cost) > 0.001:
                            total_pct = (new_cost - old_cost) / old_cost * 100
                            if 'pv' in tech_name:
                                print(f"  {tech_name.upper()}: €{old_cost:.2f} → €{new_cost:.2f}/Wp ({total_pct:+.0f}%)")
                            elif 'ess' in tech_name:
                                print(f"  {tech_name.upper()}: €{old_cost:.3f} → €{new_cost:.3f}/Wh ({total_pct:+.0f}%)")
                            else:
                                print(f"  {tech_name}: €{old_cost:.3f} → €{new_cost:.3f} ({total_pct:+.0f}%)")

        df = self._update_bet_capex(df, stage_year, column)
        return df

    # Deliberately NOT routed through blocks.investable, and that is the point.
    # The vehicle block is not an investable block: its size is set by
    # fleet_state, not by the inner LP, and blocks.investable also drives stage
    # linking (size_preexisting), results parsing and the capex split. Adding
    # 'bev' there to get a cost trajectory would silently pull the fleet into all
    # of that machinery. This override therefore touches exactly one cell per
    # stage and nothing else. See decision D15.
    BET_CAPEX_BLOCK = 'bev'
    BET_CAPEX_KEY = 'capex_spec'          # battery share, EUR/Wh
    BET_TECH_NAME = 'bev'

    def _update_bet_capex(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        Apply the BET battery-cost trajectory for this stage, if configured.

        Only the battery share of the BET purchase price declines. The glider
        (`capex_fix_glider`) and the depot charge point (`capex_fix_charger`)
        are left flat, because the learning rate that backs this trajectory is a
        battery-pack learning rate and says nothing about the rest of the truck.

        No-op when `technology_costs` carries no `bev` entry, so the static case
        behaves exactly as before this change.
        """
        cost_config = self.config.tech_costs.get(self.BET_TECH_NAME)
        if cost_config is None:
            return df

        new_cost = cost_config.get_cost(stage_year)
        mask = (df['block'] == self.BET_CAPEX_BLOCK) & (df['key'] == self.BET_CAPEX_KEY)
        if not mask.any():
            print(f"  ⚠ BET capex: {self.BET_CAPEX_BLOCK}.{self.BET_CAPEX_KEY} not found in template")
            return df

        old_cost = df.loc[mask, column].values[0]
        if pd.isna(old_cost) or old_cost in ('', 'None'):
            return df
        old_cost = float(old_cost)
        df.loc[mask, column] = new_cost
        if abs(old_cost - new_cost) > 1e-9:
            pct = (new_cost - old_cost) / old_cost * 100
            print(f"  BET battery: €{old_cost:.4f} → €{new_cost:.4f}/Wh ({pct:+.0f}%)")
        return df

    def _update_demand(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        Update facility consumption based on growth projections.

        Generic implementation - uses config for growth rate and base values. Fleet
        size is NOT part of this anymore (since 2026-09-02): the fleet is fixed at
        the real depot size, see _apply_fleet_state() and fleet_state.py. This method
        only grows demand_blocks entries that declare a consumption_param (currently
        just "dem", the facility's own electricity consumption).

        Parameters:
        -----------
        df : DataFrame
            Scenario DataFrame
        stage_year : int
            Year of this stage
        column : str
            Column to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        years_elapsed = stage_year - self.config.demand_base_year

        if years_elapsed > 0 and self.config.demand_annual_growth_rate > 0:
            growth_factor = (1 + self.config.demand_annual_growth_rate) ** years_elapsed

            # Update each demand block based on config
            for block_cfg in self.config.demand_blocks:
                # Update consumption if this block has consumption_param
                if hasattr(block_cfg, 'consumption_param') and block_cfg.consumption_param:
                    mask = (df['block'] == block_cfg.name) & (df['key'] == block_cfg.consumption_param)
                    if mask.any():
                        base_val = df.loc[mask, column].values[0]
                        if pd.notna(base_val) and base_val != '' and base_val != 'None':
                            base_val = float(base_val)
                            new_val = base_val * growth_factor
                            df.loc[mask, column] = new_val
                            cons_pct = (new_val - base_val) / base_val * 100
                            print(f"  Consumption: {base_val/1e6:.1f} → {new_val/1e6:.1f} MWh (+{cons_pct:.0f}%)")

        return df

    def _apply_fleet_state(
        self,
        df: pd.DataFrame,
        column: str,
        stage_year: int,
        electrified_vehicle_ids: List[str]
    ) -> pd.DataFrame:
        """
        Rebuild the bev SubFleet for this stage from the electrified vehicle subset.

        Fixed fleet size, single-vehicle ICET/BET replacement (since 2026-09-02,
        the internal decision log C2): only the vehicles FleetState.electrified_vehicle_ids()
        selected for this stage carry depot charging load. Their REAL log columns
        (from the stage-1, unmodified bev_log - each real truck keeps its own actual
        duty cycle) are extracted and renamed sequentially bev0..bev{N-1}, because
        REVOL-E-TION derives its SubFleet unit names from the block name and count
        (f"{name}{i}" for i in range(num), see src/revoletion/blocks/blocks.py
        SubFleet.__init__), not from whatever the source columns were called.

        Parameters:
        -----------
        df : DataFrame
            Scenario DataFrame
        column : str
            Column to update
        stage_year : int
            Year of this stage
        electrified_vehicle_ids : list of str
            Real vehicle ids (e.g. "bev5") electrified this stage, in any order.

        Returns:
        --------
        DataFrame : Updated scenario with bev,num set and a new bev_log filename
        """
        num_mask = (df['block'] == 'bev') & (df['key'] == 'num')
        if not num_mask.any():
            raise ValueError("Scenario template has no 'bev,num' row - cannot apply fleet state")
        df.loc[num_mask, column] = len(electrified_vehicle_ids)

        if not electrified_vehicle_ids:
            return self._drop_fleet_block(df, column)

        # "filename" lives on the Fleet block ("vehicles"), not the SubFleet block
        # ("bev") that carries "num" - see the Fleet/SubFleet split in
        # data/processed/inputs/*/scenarios/base_180d.csv.
        filename_mask = (df['block'] == 'vehicles') & (df['key'] == 'filename')
        if not filename_mask.any():
            raise ValueError("Scenario template has no 'vehicles,filename' row - cannot apply fleet state")
        base_filename = df.loc[filename_mask, column].values[0]

        # The bev_log filename in the scenario is relative to the original depot input
        # directory (parent of scenarios/), e.g. "timeseries/bev_log_180d".
        input_dir = self.template_path.parent.parent
        base_log_path = input_dir / f"{base_filename}.csv"
        if not base_log_path.exists():
            raise FileNotFoundError(f"Base bev_log not found: {base_log_path}")

        new_filename = f"bev_log_stage_{stage_year}"
        output_path = self.config.stage_scenarios_dir / f"{new_filename}.csv"
        self._stage_log_path = output_path  # D71 (a): the charging park rewrites its shares
        # D39: in availability mode 'flag' the stage log carries no share columns, so
        # REVOL-E-TION bounds the charging flows with the booleans exactly as before D39.
        from .fleet_state import SHARE_OF
        availability = getattr(self.config, "demand_bev_log_availability", "flag")
        select_and_rename_vehicles(
            base_log_path=base_log_path,
            output_path=output_path,
            electrified_vehicle_ids=electrified_vehicle_ids,
            drop_attributes=tuple(SHARE_OF.values()) if availability == "flag" else (),
        )

        # REVOL-E-TION resolves this filename relative to whatever --input it was
        # given, which sequential_optimizer.py sets to the run's top directory
        # (self.output_dir), not the original depot input directory - so the relative
        # path must be computed from stage_scenarios_dir.parent (== self.output_dir).
        try:
            relative_path = os.path.relpath(
                self.config.stage_scenarios_dir / new_filename,
                self.config.stage_scenarios_dir.parent
            )
        except ValueError:
            # Fallback if on different drives (Windows)
            relative_path = str(self.config.stage_scenarios_dir / new_filename)

        df.loc[filename_mask, column] = relative_path

        print(f"  Fleet: {len(electrified_vehicle_ids)}/{self.config.demand_base_num_vehicles} electrified (BET)")

        return df

    # The Fleet block of the templates, the block that carries vehicles,filename above.
    FLEET_BLOCK = 'vehicles'

    def _drop_fleet_block(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """A stage without any BET (D54, electrification_scope 'none', or a ramp at 0).

        REVOL-E-TION cannot hold an empty SubFleet: SubFleetModel.num has ge=1
        (revoletion/models.py) and a Fleet reads a log with at least one unit. The Fleet block is
        therefore taken out of scenario,blocks, and with it its SubFleets, which only a Fleet
        instantiates (blocks.Fleet.__init__). Its parameter rows stay in the file and are read by
        nobody. The depot energy system (dem, grid, pv, ess) is untouched and still optimised.
        No stage log is written. bev,num is already 0, the count the stage really has.
        """
        mask = (df['block'] == 'scenario') & (df['key'] == 'blocks')
        if not mask.any():
            raise ValueError("Scenario template has no 'scenario,blocks' row - cannot drop the fleet")
        raw = df.loc[mask, column].values[0]
        blocks = ast.literal_eval(raw) if isinstance(raw, str) else dict(raw)
        if blocks.get(self.FLEET_BLOCK) != 'Fleet':
            raise ValueError(f"scenario,blocks has no Fleet block '{self.FLEET_BLOCK}': {blocks}")
        del blocks[self.FLEET_BLOCK]
        df.loc[mask, column] = str(blocks)
        print(f"  Fleet: 0/{self.config.demand_base_num_vehicles} electrified (BET), "
              f"Fleet block '{self.FLEET_BLOCK}' left out of this stage")
        return df

    def _update_co2_limits(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str,
        co2_non_lp_sim_kg: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Update CO2 limits based on decarbonization pathway.

        Uses config.calculate_co2_limit() method (supports multiple pathway types).

        Parameters:
        -----------
        df : DataFrame
            Scenario DataFrame
        stage_year : int
            Year of this stage
        column : str
            Column to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        # Calculate limit from config
        co2_limit_new = self.config.calculate_co2_limit(stage_year)
        scope = getattr(self.config, 'emissions_scope', 'depot_grid')

        if scope == 'ttw_grid':
            # D123 (b): the limit covers Scope 1 plus 2. The LP sees depot grid and, since D126 (a),
            # public charging (_apply_public_charging_co2_factor), so its cap is the limit minus the
            # tailpipe the fleet set fixes (kg per simulated period, co2_accounting).
            from .co2_accounting import ttw_grid_lp_cap_kg
            limited = co2_limit_new < 999999999
            self.last_co2_budget = {
                'co2_budget_scope': scope,
                'co2_budget_limit_sim_kg': float(co2_limit_new) if limited else None,
                'co2_budget_non_lp_sim_kg': (float(co2_non_lp_sim_kg) if co2_non_lp_sim_kg is not None
                                             else None),
                'co2_budget_lp_cap_sim_kg': None,
            }
            if not limited:
                return df
            if co2_non_lp_sim_kg is None:
                raise ValueError(
                    f"emissions.scope 'ttw_grid' (D123): stage {stage_year} has a CO2 limit but the caller "
                    "gave no tailpipe of its fleet set (co2_non_lp_sim_kg). Only SequentialStageOptimizer "
                    "supplies it, coupled_search and other direct callers do not support this scope.")
            cap = ttw_grid_lp_cap_kg(co2_limit_new, co2_non_lp_sim_kg, stage_year)
            co2_mask = (df['block'] == 'scenario') & (df['key'] == 'co2_max')
            if not co2_mask.any():
                raise ValueError(f"emissions.scope 'ttw_grid' (D123): the scenario template has no "
                                 f"scenario,co2_max row, the stage {stage_year} cap cannot be written")
            df.loc[co2_mask, column] = cap
            self.last_co2_budget['co2_budget_lp_cap_sim_kg'] = cap
            print(f"  CO2 budget Scope 1+2 (D123): limit {co2_limit_new/1000:,.1f} t - tailpipe "
                  f"{co2_non_lp_sim_kg/1000:,.1f} t = LP cap depot grid plus public charging "
                  f"{cap/1000:,.1f} t (simulated period)")
            return df

        # Skip if limit is very high (effectively disabled)
        if co2_limit_new >= 999999999:
            return df

        # Update CO2 limit in scenario
        co2_mask = (df['block'] == 'scenario') & (df['key'] == 'co2_max')
        if co2_mask.any():
            co2_limit_old = df.loc[co2_mask, column].values[0]
            df.loc[co2_mask, column] = co2_limit_new

            if pd.notna(co2_limit_old) and co2_limit_old != '' and co2_limit_old != 'None':
                co2_limit_old = float(co2_limit_old)
                pct = (co2_limit_new - co2_limit_old) / co2_limit_old * 100 if co2_limit_old > 0 else 0
                print(f"  CO2 limit: {co2_limit_old/1000:.0f} → {co2_limit_new/1000:.0f} t ({pct:+.0f}%)")
            else:
                print(f"  CO2 limit: {co2_limit_new/1000:.0f} t (pathway enabled)")

        return df

    def _apply_public_charging_co2_factor(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """D126 (a): write scenario,co2_spec_ext, the CO2 factor REVOL-E-TION applies to public AC and DC
        charging inside its co2_max constraint (ninth adaptation, src/revoletion/NOTICE).

        Only on emissions.scope 'ttw_grid' and only in a stage whose limit was written
        (last_co2_budget co2_budget_lp_cap_sim_kg not None). Every other case returns the scenario
        unchanged, so 'depot_grid' chains and the unconstrained stage 1 stay bit-identical to v4.0.
        The factor is the stage's final grid,co2_spec_g2s, the factor co2_accounting applies to public
        charging (public chargers draw from the same grid, D75). The row is appended when the template
        has none."""
        if getattr(self.config, 'emissions_scope', 'depot_grid') != 'ttw_grid':
            return df
        budget = getattr(self, 'last_co2_budget', None)
        if budget is None or budget.get('co2_budget_lp_cap_sim_kg') is None:
            return df
        grid_mask = (df['block'] == 'grid') & (df['key'] == 'co2_spec_g2s')
        if grid_mask.sum() != 1:
            raise ValueError("emissions.scope 'ttw_grid' (D126): the stage scenario needs exactly one "
                             "grid,co2_spec_g2s row, the factor of public charging comes from it")
        try:
            factor = float(df.loc[grid_mask, column].iloc[0])
        except (TypeError, ValueError):
            raise ValueError("emissions.scope 'ttw_grid' (D126): grid,co2_spec_g2s is not a number, "
                             f"got {df.loc[grid_mask, column].iloc[0]!r}")
        ext_mask = (df['block'] == 'scenario') & (df['key'] == 'co2_spec_ext')
        if ext_mask.any():
            df.loc[ext_mask, column] = factor
        else:
            row = pd.DataFrame([{'block': 'scenario', 'key': 'co2_spec_ext', column: factor}])
            df = pd.concat([df, row.astype({column: object})], ignore_index=True)
        budget['co2_budget_public_factor_kg_per_kwh'] = factor
        print(f"  CO2 budget Scope 1+2 (D126): public charging in the LP limit at {factor:.3f} kg/kWh")
        return df

    def _update_grid_co2_factor(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        Update grid CO2 emission factor (co2_spec_g2s) based on decarbonization trajectory.

        Uses config.grid_co2_trajectory if provided, otherwise falls back to default
        BAU trajectory from Seckinger & Radgen (2021).

        Default (BAU scenario, -74% by 2050):
        - 2025: 0.350 kg CO2/kWh (baseline)
        - 2030: 0.300 kg CO2/kWh
        - 2040: 0.220 kg CO2/kWh
        - 2050: 0.182 kg CO2/kWh

        Source: Seckinger & Radgen (2021). Energies 14(9):2527. DOI: 10.3390/en14092527

        Linear interpolation between milestone years for 5-year stage intervals.

        Parameters:
        -----------
        df : DataFrame
            Scenario DataFrame
        stage_year : int
            Year of this stage
        column : str
            Column to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        # Use config trajectory if provided, otherwise default to BAU
        # Default: Seckinger & Radgen (2021) BAU scenario (-74% by 2050)
        default_trajectory = {
            2025: 0.350,
            2030: 0.300,
            2035: 0.260,
            2040: 0.220,
            2045: 0.200,
            2050: 0.182
        }

        grid_co2_trajectory = self.config.grid_co2_trajectory or default_trajectory
        trajectory_source = "config" if self.config.grid_co2_trajectory else "Seckinger BAU"

        # Linear interpolation between milestone years
        milestone_years = sorted(grid_co2_trajectory.keys())

        if stage_year in grid_co2_trajectory:
            co2_factor_new = grid_co2_trajectory[stage_year]
        else:
            # Find bracketing years for interpolation
            prev_year = None
            next_year = None
            for i, year in enumerate(milestone_years):
                if year < stage_year:
                    prev_year = year
                elif year > stage_year:
                    next_year = year
                    break

            if prev_year is None or next_year is None:
                # Outside range, use closest
                co2_factor_new = grid_co2_trajectory[milestone_years[0]] if stage_year < milestone_years[0] \
                                 else grid_co2_trajectory[milestone_years[-1]]
            else:
                # Linear interpolation
                prev_factor = grid_co2_trajectory[prev_year]
                next_factor = grid_co2_trajectory[next_year]
                frac = (stage_year - prev_year) / (next_year - prev_year)
                co2_factor_new = prev_factor + frac * (next_factor - prev_factor)

        # Update grid.co2_spec_g2s in scenario
        co2_factor_mask = (df['block'] == 'grid') & (df['key'] == 'co2_spec_g2s')
        if co2_factor_mask.any():
            co2_factor_old = df.loc[co2_factor_mask, column].values[0]
            df.loc[co2_factor_mask, column] = co2_factor_new

            if pd.notna(co2_factor_old) and co2_factor_old != '' and co2_factor_old != 'None':
                co2_factor_old = float(co2_factor_old)
                print(f"  Grid CO2: {co2_factor_old:.3f} → {co2_factor_new:.3f} kg/kWh ({trajectory_source})")
            else:
                print(f"  Grid CO2: {co2_factor_new:.3f} kg/kWh ({trajectory_source})")

        return df

    def _row_mask(self, df: pd.DataFrame, block: str, key: str, what: str) -> pd.Series:
        """Mask of exactly one scenario row, raising when it is missing. A configured path
        whose target row does not exist would otherwise run silently on the template value."""
        mask = (df['block'] == block) & (df['key'] == key)
        if not mask.any():
            raise ValueError(f"{what}: scenario template has no '{block},{key}' row to write")
        return mask

    def _update_electricity_price(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        D44 A3 (b): write the stage's electricity price into the scenario.

        energy_eur_per_wh -> public,opex_spec_g2s (energy price, EUR/Wh) and
        peak_eur_per_w_year -> grid,opex_spec_peak (demand charge, EUR/W per peak period),
        from config.electricity_price_trajectory, linear between points, error outside the
        path (config_loader.interpolate_path). The demand charge path is per year, so the
        template's grid,peak_period must be 'year'.

        Runs before _apply_scenario_overrides: a sensitivity override of either row keeps the
        last word (configs/sensitivity/d44a_electricity_price_constant.yaml, grid_tariff_*.yaml).
        No-op when no path is configured.
        """
        from .config_loader import ELECTRICITY_PRICE_ROWS, interpolate_path

        trajectory = getattr(self.config, 'electricity_price_trajectory', None)
        if not trajectory:
            return df

        if 'peak_eur_per_w_year' in trajectory:
            period_mask = self._row_mask(df, 'grid', 'peak_period', 'electricity_price_trajectory')
            period = str(df.loc[period_mask, column].values[0]).strip()
            if period != 'year':
                raise ValueError(
                    "electricity_price_trajectory.peak_eur_per_w_year is a price per year, but the "
                    f"template's grid,peak_period is {period!r}. Not converted, set it to 'year'.")

        parts = []
        for key, path in trajectory.items():
            block, row = ELECTRICITY_PRICE_ROWS[key]
            mask = self._row_mask(df, block, row, f"electricity_price_trajectory.{key}")
            value = interpolate_path(path, stage_year, f"electricity_price_trajectory.{key}")
            df.loc[mask, column] = value
            parts.append(f"{block}.{row} {value:.6g}")
        print(f"  Electricity price {stage_year}: {', '.join(parts)}")
        return df

    # D44 A6: the charge point cost row the path scales, on the SubFleet block 'bev'.
    CHARGER_CAPEX_KEY = 'capex_fix_charger'
    CHARGER_MNTEX_KEY = 'mntex_fix_glider'

    def _update_charger_capex(
        self,
        df: pd.DataFrame,
        stage_year: int,
        column: str
    ) -> pd.DataFrame:
        """
        D44 A6: scale bev,capex_fix_charger by charger_cost_trajectory.factor(stage_year).

        Rule: the value in the scenario after all overrides is the 2025 cost of the charge
        point the run pays for (template value, a charging level of configs/charging_levels/,
        or the 1 MW charge point of an infrastructure scenario). The path scales that value,
        it does not replace it. Called after _apply_scenario_overrides for exactly this
        reason, otherwise every charging-level run would pay the 2025 cost in all stages.
        A run that wants a flat charge point cost sets annual_decline_rate 0
        (configs/no_tech_learning.yaml).

        Maintenance (bev,mntex_fix_glider) is not touched, it stays real constant
        (docs/parameters_matrix.csv). No-op without a configured path.
        """
        traj = getattr(self.config, 'charger_cost_trajectory', None)
        if traj is None:
            return df
        mask = self._row_mask(df, self.BET_CAPEX_BLOCK, self.CHARGER_CAPEX_KEY, 'charger_cost_trajectory')
        old = float(df.loc[mask, column].values[0])
        factor = traj.factor(stage_year)
        df.loc[mask, column] = old * factor
        if factor != 1.0:
            print(f"  Charge point: €{old:,.0f} → €{old * factor:,.0f} (x{factor:.4f})")
        return df

    def _apply_charging_level(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        D44 A5: a run that declares depot_charging_level_kw (configs/charging_levels/*.yaml,
        configs/sensitivity/c2_charge_high.yaml) gets that level's charge point maintenance
        depot_charging_levels.<kW>.mntex_eur_per_year in bev,mntex_fix_glider. The value is
        taken from configs/base.yaml, never duplicated into the level file.

        Runs after the overrides and checks that the power bev,pwr_chg_max and the 2025
        charge point cost bev,capex_fix_charger in the scenario are the declared level's.
        That catches the chain where a second scenario_overrides list replaced the level's
        own (config_loader.deep_merge replaces lists), which would otherwise run the template
        power with the level's maintenance. No-op without a declared level.
        """
        kw = getattr(self.config, 'depot_charging_level_kw', None)
        if kw is None:
            return df
        level = self.config.depot_charging_levels[kw]
        what = f"depot_charging_level_kw {kw}"
        power = float(df.loc[self._row_mask(df, self.BET_CAPEX_BLOCK, 'pwr_chg_max', what), column].values[0])
        capex = float(df.loc[self._row_mask(df, self.BET_CAPEX_BLOCK, self.CHARGER_CAPEX_KEY, what),
                             column].values[0])
        if power != kw * 1000.0 or capex != float(level['capex_eur']):
            raise ValueError(
                f"{what}: the scenario runs bev,pwr_chg_max {power:g} W and bev,capex_fix_charger "
                f"{capex:g} EUR, the level is {kw * 1000:g} W and {level['capex_eur']:g} EUR. A later "
                "scenario_overrides list in the chain probably replaced the level's own overrides.")
        mask = self._row_mask(df, self.BET_CAPEX_BLOCK, self.CHARGER_MNTEX_KEY, what)
        df.loc[mask, column] = float(level['mntex_eur_per_year'])
        return df

    def _apply_charging_park(self, df: pd.DataFrame, column: str, stage_year: int,
                             previous_stage_results: Optional[Dict], has_fleet: bool) -> pd.DataFrame:
        """D71 (a): depot charging points of the stage from the heuristic in
        tandem.plan.charging_points (variant B, K = charging_park.moves_per_point_per_day).

        Hand-over without a REVOL-E-TION change: the park's charging blocks are written into
        atbase_share of the stage log (energy per step / (P_nom x step)), bev,pwr_chg_max is set to
        P_nom (largest class of the park). The park's 2025 cost and maintenance are spread evenly
        over the stage's BET in bev,capex_fix_charger and bev,mntex_fix_glider (the sum is the
        park's, the split per truck is not meaningful), _update_charger_capex then applies the cost
        path. Invariant 2: the previous stage's park is the lower bound of this one. The park
        summary goes to <stages>/charging_park_<year>.json and self.last_charging_park."""
        self.last_charging_park = None
        park_cfg = getattr(self.config, 'charging_park', None)
        if park_cfg is None or not park_cfg.enabled or not has_fleet:
            return df
        if isinstance(park_cfg.min_window_h, str) or isinstance(park_cfg.operating_day_start_hour, str):
            self.unsourced.add("charging_park")
            return df
        if getattr(self.config, 'demand_bev_log_availability', 'flag') != 'share':
            raise ValueError("charging_park needs demand.bev_log_availability 'share' (D39), the hand-over "
                             "writes atbase_share")
        levels = getattr(self.config, 'depot_charging_levels', None)
        if not levels:
            raise ValueError("charging_park needs depot_charging_levels (configs/base.yaml)")
        import json

        from . import charging_points as cp
        from .fleet_state import OptimizerVehiclePhysics

        log_path = self._stage_log_path
        physics = OptimizerVehiclePhysics.from_template(df, column)
        n_bet = int(float(df.loc[self._row_mask(df, 'bev', 'num', 'charging_park'), column].values[0]))
        vehicle_ids = [f"bev{i}" for i in range(n_bet)]

        def num(key):
            return float(df.loc[self._row_mask(df, 'bev', key, 'charging_park'), column].values[0])

        traj = getattr(self.config, 'charger_cost_trajectory', None)
        factor = traj.factor(stage_year) if traj is not None else 1.0
        n_min = None
        if previous_stage_results and previous_stage_results.get('charging_park'):
            n_min = {float(k): int(v) for k, v in previous_stage_results['charging_park']['points'].items()}
        log = cp.read_log(log_path, physics.timezone)
        window = (physics.sim_start, physics.sim_start + physics.sim_duration)
        sim_log = log.loc[(log.index >= window[0]) & (log.index < window[1])]
        dt_h = cp.step_hours(sim_log.index)
        original_log = Path(log_path).read_bytes()
        # Screening level of the depot (D69 (5)): the power a truck with its own point gets.
        level_kw = num('pwr_chg_max') / 1000.0
        mask_pwr = self._row_mask(df, 'bev', 'pwr_chg_max', 'charging_park')

        # Repair loop (2026-10-27, v3.1): a truck that fails a day with the shared park plus public
        # charging makes the stage LP infeasible. It gets its own point at the depot's level, as up
        # to v2.1 every BET had, and the park is re-planned for the others, until no truck fails.
        dedicated: List[str] = []
        for _ in range(n_bet + 1):
            Path(log_path).write_bytes(original_log)
            shared_ids = [v for v in vehicle_ids if v not in dedicated]
            if shared_ids:
                park = cp.plan_park(
                    log, shared_ids, cp.ChargePhysics.from_optimizer(physics), levels,
                    wacc=float(self.config.wacc), life_years=num('ls'), capex_factor=factor,
                    penalty_eur_per_kwh=num('opex_spec_ext_dc') * 1000.0,
                    k=park_cfg.moves_per_point_per_day, min_window_h=float(park_cfg.min_window_h),
                    day_start_hour=float(park_cfg.operating_day_start_hour), sim_window=window,
                    n_min=cp.shared_park_floor(n_min, len(dedicated), level_kw))   # D198
            else:   # every truck has its own point
                park = cp.StagePark(n={}, p_nom_kw=0.0, capex_eur=0.0, capex_2025_eur=0.0, mntex_eur_per_year=0.0,
                                    need_kwh=0.0, unserved_kwh=0.0, penalty_eur_per_kwh=num('opex_spec_ext_dc') * 1000.0,
                                    k=park_cfg.moves_per_point_per_day, n_bet=0, windows=0, windows_failed=0,
                                    evaluations=0, energy=np.zeros((len(sim_log), 0)))
            if dedicated:
                park = cp.add_dedicated_points(park, len(dedicated), level_kw, levels, factor)
            p_nom = park.p_nom_kw if park.p_nom_kw > 0 else level_kw
            shares = pd.DataFrame(0.0, index=sim_log.index, columns=vehicle_ids)
            if shared_ids and park.energy is not None:
                shares[shared_ids] = np.clip(park.energy / (p_nom * dt_h), 0.0, 1.0)
            for vid in dedicated:
                # own point at level_kw, expressed against the LP's cap P_nom x share
                shares[vid] = sim_log[(vid, 'atbase_share')].to_numpy(float) * (level_kw / p_nom)
            cp.write_handover(log_path, vehicle_ids, shares)
            df.loc[mask_pwr, column] = p_nom * 1000.0
            check = self._check_park_feasible(log_path, df, column, n_bet)
            failing = [v for v in check['trucks_failing_with_public'] if v not in dedicated]
            if not failing:
                break
            dedicated.extend(sorted(failing))
        else:
            raise RuntimeError(f"charging park {stage_year}: trucks still fail with their own point: {failing}")
        if check['trucks_failing_with_public']:
            raise RuntimeError(f"charging park {stage_year}: trucks fail a day even with their own point at "
                               f"{level_kw:g} kW: {check['trucks_failing_with_public']} (C2 and park disagree)")

        summary = park.summary()
        summary['year'] = stage_year
        summary['capex_factor'] = factor
        summary['dedicated_points'] = {'trucks': dedicated, 'power_kw': level_kw}
        summary['check'] = check
        if dedicated:
            print(f"  Charging park {stage_year}: own {level_kw:g} kW point for {len(dedicated)} truck(s) "
                  f"that fail with the shared park: {', '.join(dedicated)}")
        df.loc[self._row_mask(df, 'bev', self.CHARGER_CAPEX_KEY, 'charging_park'), column] = \
            park.capex_2025_eur / n_bet
        df.loc[self._row_mask(df, 'bev', self.CHARGER_MNTEX_KEY, 'charging_park'), column] = \
            park.mntex_eur_per_year / n_bet
        out = Path(log_path).parent / f"charging_park_{stage_year}.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.last_charging_park = summary
        pts = ", ".join(f"{c} x {p} kW" for p, c in summary['points'].items() if c)
        print(f"  Charging park {stage_year}: {pts or 'none'} for {n_bet} BET (K {park.k}), "
              f"{summary['unserved_share']:.1%} of the depot need not served by the park")
        return df

    def _check_park_feasible(self, log_path, df: pd.DataFrame, column: str, n_bet: int) -> Dict:
        """C2 criterion (ii) on the handed-over log, in the LP's view: with the park's shares at
        P_nom plus public charging, which trucks fail a day. A failing truck makes the stage LP
        infeasible, so this is reported in the park summary (and printed)."""
        from .fleet_state import OptimizerVehiclePhysics, compute_electrification_scores_optimizer_view

        physics = OptimizerVehiclePhysics.from_template(df, column)
        scores = compute_electrification_scores_optimizer_view(
            Path(log_path), n_bet, physics, 1.0, backup="strict", availability="share")
        failing = {s.vehicle_id: int(s.backup_failed_days) for s in scores if s.backup_failed_days}
        if failing:
            print(f"  ⚠ Charging park: {len(failing)} BET fail a day with park plus public charging: {failing}")
        return {"trucks_failing_with_public": failing}

    # ------------------------------------------------------------------ D73 (d)
    @staticmethod
    def _cell(df: pd.DataFrame, column: str, block: str, key: str):
        mask = (df['block'] == block) & (df['key'] == key)
        if not mask.any():
            raise ValueError(f"scenario has no '{block},{key}' row")
        return mask, df.loc[mask, column].values[0]

    @staticmethod
    def _is_equal(value) -> bool:
        return isinstance(value, str) and value.strip() == 'equal'

    def preexisting_export_w(self, column: str) -> float:
        """The export power of the connection the depot has in the scenario template, W.

        grid,size_s2g_preexisting of the raw template ('equal' resolves to
        grid,size_g2s_preexisting, as REVOL-E-TION's init_equalizable_variables does). The raw
        template, never the stage-linked one: the cap is the connection before any stage."""
        _, s2g = self._cell(self.template, column, 'grid', 'size_s2g_preexisting')
        if self._is_equal(s2g):
            _, s2g = self._cell(self.template, column, 'grid', 'size_g2s_preexisting')
        if self._is_equal(s2g) or pd.isna(s2g) or str(s2g).strip() in ('', 'None'):
            raise ValueError("grid_export: the template's grid connection has no numeric pre-existing size")
        return float(s2g)

    def _apply_grid_export_cap(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """D73 (d) part (c): export power at most the pre-existing connection.

        Up to v2.1 the template couples both directions (invest_s2g 'equal'): every W of export
        could expand the connection, and since D61 (d) that expansion costs only the g2s price.
        With grid_export.s2g_max 'preexisting' the directions are decoupled without touching
        REVOL-E-TION: invest_s2g True with size_s2g_max equal to the template's connection, so the
        s2g expansion bound (size_s2g_max minus size_s2g_preexisting) is 0 and the g2s side
        still expands freely for import. s2g keeps its D61 (d) price (capex_spec_s2g 0).
        A stage-linked size_s2g_preexisting stays as linked (Invariant 2, no dismantling)."""
        if getattr(self.config, 'grid_export_s2g_max', None) is None:
            return df
        if not ((self.template['block'] == 'grid') & (self.template['key'] == 'size_s2g_preexisting')).any():
            return df  # the template models no export direction (test templates), nothing to cap
        cap = self.preexisting_export_w(column)
        mask_g2s_inv, invest_g2s = self._cell(df, column, 'grid', 'invest_g2s')
        mask_g2s_max, g2s_max = self._cell(df, column, 'grid', 'size_g2s_max')
        if self._is_equal(invest_g2s) or self._is_equal(g2s_max):
            raise ValueError("grid_export: the template sets grid,invest_g2s or grid,size_g2s_max to 'equal', "
                             "the export cap would then also cap the import. Not supported.")
        mask_inv, _ = self._cell(df, column, 'grid', 'invest_s2g')
        df.loc[mask_inv, column] = True
        mask_max, _ = self._cell(df, column, 'grid', 'size_s2g_max')
        df.loc[mask_max, column] = cap
        mask_pre, s2g_pre = self._cell(df, column, 'grid', 'size_s2g_preexisting')
        if self._is_equal(s2g_pre):
            _, g2s_pre = self._cell(df, column, 'grid', 'size_g2s_preexisting')
            df.loc[mask_pre, column] = min(float(g2s_pre), cap)
        return df

    def _update_pv_feedin_tariff(self, df: pd.DataFrame, stage_year: int, column: str) -> pd.DataFrame:
        """D73 (d) part (b): pv_feedin,opex_spec_s2g = -price / 1000 (EUR/Wh, revenue negative)
        from pv_feedin_tariff, one value per stage for all plant sizes. While the price is still
        TODO(param) the row is left as the template has it and the key is recorded in
        self.unsourced; tandem.plan.main refuses such a run (config_loader.unsourced_parameters)."""
        tariff = getattr(self.config, 'pv_feedin_tariff', None)
        if tariff is None:
            return df
        price = tariff.price_eur_per_kwh(stage_year)
        if isinstance(price, str):
            self.unsourced.add(f"pv_feedin_tariff ({stage_year})")
            return df
        mask = self._row_mask(df, 'pv_feedin', 'opex_spec_s2g', 'pv_feedin_tariff')
        df.loc[mask, column] = -float(price) / 1000.0
        print(f"  PV feed-in {stage_year}: {price:.5f} EUR/kWh")
        return df

    def _apply_pv_roof_limit(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """D73 (d) part (a): pv,size_block_max = pv_roof.size_block_max_kwp x 1000 (W, total
        including pre-existing PV, REVOL-E-TION's meaning of size_block_max). TODO(param) leaves
        the row untouched and is recorded in self.unsourced."""
        kwp = getattr(self.config, 'pv_roof_size_block_max_kwp', None)
        if kwp is None:
            return df
        if isinstance(kwp, str):
            self.unsourced.add("pv_roof.size_block_max_kwp")
            return df
        mask = self._row_mask(df, 'pv', 'size_block_max', 'pv_roof')
        df.loc[mask, column] = float(kwp) * 1000.0
        return df

    # D84: tolerance in W between the existing PV and the size carried by stage-linking. The carried
    # value is REVOL-E-TION's pv size_block_total of the previous stage, the existing plant plus an
    # expansion bounded to zero by the roof. 1 W is far above the solver's feasibility tolerance
    # (Gurobi default 1e-6 in model units, here W) and far below any real plant (233,000 W at Depot B).
    PV_PREEXISTING_TOL_W = 1.0

    def _pv_preexisting_w(self) -> Optional[float]:
        """D84: existing PV of the depot in W, None without one (or TODO(param), recorded)."""
        kwp = getattr(self.config, 'pv_preexisting_size_kwp', None)
        if kwp is None:
            return None
        if isinstance(kwp, str):
            self.unsourced.add("pv_preexisting.size_kwp")
            return None
        return float(kwp) * 1000.0

    def _apply_pv_preexisting(self, df: pd.DataFrame, column: str,
                              previous_stage_results: Optional[Dict]) -> pd.DataFrame:
        """D84: the PV already on the roof is pre-existing capacity without
        investment cost, chained like every pre-existing size.

        Stage 1 writes it into pv,size_block_preexisting (the template carries 0). From stage 2
        on, stage-linking has already written the previous stage's pv total there, which must be
        the existing plant itself. Every stage sets pv,capex_block_preexisting False, so
        REVOL-E-TION charges no capex for it (and, since its seventh adaptation, no residual
        credit either, src/revoletion/NOTICE). The flag is per block, so new PV carried in the same
        block would go uncharged as well: a carried size above the existing plant raises instead of
        silently dropping that cost. Maintenance (pv,mntex_spec) stays on the existing plant.

        No-op without pv_preexisting, the template rows stay as they are (Depot A)."""
        existing_w = self._pv_preexisting_w()
        if existing_w is None:
            return df
        size_mask = self._row_mask(df, 'pv', 'size_block_preexisting', 'pv_preexisting')
        flag_mask = self._row_mask(df, 'pv', 'capex_block_preexisting', 'pv_preexisting')
        if previous_stage_results is None:
            df.loc[size_mask, column] = existing_w
        else:
            carried = float(df.loc[size_mask, column].values[0])
            if carried > existing_w + self.PV_PREEXISTING_TOL_W:
                raise NotImplementedError(
                    f"D84: the carried PV of {carried:,.0f} W exceeds the existing plant of "
                    f"{existing_w:,.0f} W. New PV next to the existing plant would go uncharged with "
                    "pv,capex_block_preexisting False, splitting one block into charged and uncharged "
                    "capacity is not implemented.")
        df.loc[flag_mask, column] = False
        return df

    def _check_pv_preexisting(self, df: pd.DataFrame, column: str) -> None:
        """D84: the roof limit (pv,size_block_max, total incl. existing PV) must hold the existing
        plant, and no new PV may be bought next to it (roof at the plant or pv,invest_block False),
        see _apply_pv_preexisting. Called on the final stage scenario."""
        existing_w = self._pv_preexisting_w()
        if existing_w is None:
            return

        def value(key: str):
            return df.loc[self._row_mask(df, 'pv', key, 'pv_preexisting'), column].values[0]

        invest = value('invest_block')
        invest = invest if isinstance(invest, bool) else str(invest).strip().lower() == 'true'
        raw_max = value('size_block_max')
        roof_w = None if raw_max is None or str(raw_max).strip() in ('', 'None', 'nan') else float(raw_max)
        if roof_w is not None and roof_w < existing_w - self.PV_PREEXISTING_TOL_W:
            raise ValueError(
                f"D84: the PV roof limit of {roof_w:,.0f} W is below the existing plant of {existing_w:,.0f} W "
                "(pv_roof.size_block_max_kwp includes the existing PV). For 'no new PV' set "
                "pv,invest_block False instead of a smaller roof.")
        if invest and (roof_w is None or roof_w > existing_w + self.PV_PREEXISTING_TOL_W):
            raise NotImplementedError(
                f"D84: PV is investable up to {'no limit' if roof_w is None else f'{roof_w:,.0f} W'} next to "
                f"the existing plant of {existing_w:,.0f} W. With pv,capex_block_preexisting False the new "
                "PV would go uncharged from the next stage on, splitting the block is not implemented.")

    def effective_template(self, column: str) -> pd.DataFrame:
        """
        The template with config overrides applied, as a copy.

        The raw `self.template` is what the file on disk says. Anything that has
        to reason about the values the model will actually run with must use
        this instead, otherwise a sensitivity override silently misses it.

        That was a real defect: `_apply_scenario_overrides` runs when each stage
        scenario is written, but the C2 electrifiability screen was built from
        the raw template, so an override of battery capacity, charge power or
        the SOC window never reached the screen. The dispatch saw the swept
        value and the screen did not. See the internal project notes.

        Returns a copy, so the raw template stays untouched for everything that
        legitimately wants it.
        """
        df = self._apply_charging_infrastructure(self.template.copy(), column, quiet=True)
        df = self._apply_vehicle_maintenance(df, column)
        df = self._apply_bev_log_file(df, column)
        df = self._apply_scenario_overrides(df, column, quiet=True)
        # Stage-independent like the overrides, and it fails here, before any stage is
        # solved, when a chain lost its level overrides (D44 A5).
        return self._apply_charging_level(df, column)

    # D74 (b): the REVOL-E-TION row of the BET's cost per driven km (economics OPEX, end of year).
    BET_MAINTENANCE_KEY = 'opex_spec_dist'

    def _apply_vehicle_maintenance(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        D74 (b): with vehicle_maintenance.mode 'per_km' write vehicle_maintenance.bet_eur_per_km
        into bev,opex_spec_dist, so that diesel (tandem.plan.diesel_opex) and BET maintenance
        come from one block of configs/base.yaml. Raises when the value is still TODO(param)
        (VehicleMaintenanceConfig.bet_opex_spec_dist) or the row is missing. A scenario override
        of the same row is refused at config load (MultiStageConfig.validate).

        'lump_sum' (configs/sensitivity/maintenance_lump_sum.yaml, every config up to v2.1):
        no-op, the template's own bev,opex_spec_dist stays, as in v2.1.
        """
        vm = getattr(self.config, 'vehicle_maintenance', None)
        if vm is None or vm.mode == 'lump_sum':
            return df
        value = vm.bet_opex_spec_dist()
        mask = self._row_mask(df, self.BET_CAPEX_BLOCK, self.BET_MAINTENANCE_KEY, 'vehicle_maintenance.bet_eur_per_km')
        df.loc[mask, column] = value
        return df

    def _apply_bev_log_file(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        demand.bev_log_file (D37 sensitivity "public DC only at the motorway"): use another
        log of the same depot. Written into vehicles,filename before _apply_fleet_state
        builds the stage log from it, and into effective_template so that C2 reads the same
        file. A scenario_overrides entry cannot do this: overrides are applied after the
        stage log is built and would point REVOL-E-TION at the full log with the wrong
        vehicles. No-op when the key is not set.
        """
        filename = getattr(self.config, "demand_bev_log_file", None)
        if not filename:
            return df
        mask = (df['block'] == 'vehicles') & (df['key'] == 'filename')
        if not mask.any():
            raise ValueError("Scenario template has no 'vehicles,filename' row - cannot apply demand.bev_log_file")
        path = self.template_path.parent.parent / f"{filename}.csv"
        if not path.exists():
            raise FileNotFoundError(f"demand.bev_log_file {filename!r}: {path} not found")
        df.loc[mask, column] = filename
        return df

    # Rows the charging infrastructure writes, all on the SubFleet block 'bev'.
    INFRA_BLOCK = 'bev'
    INFRA_POWER_KEYS = ('pwr_chg_max', 'pwr_ext_ac_max', 'pwr_ext_dc_max')

    def _validate_infrastructure_rows(self, infra) -> None:
        keys = list(self.INFRA_POWER_KEYS) + [f"opex_spec_ext_{c}" for c in infra.external_channels]
        for key in keys:
            mask = (self.template['block'] == self.INFRA_BLOCK) & (self.template['key'] == key)
            if not mask.any():
                raise ValueError(
                    f"charging_infrastructure '{infra.name}': scenario template has no "
                    f"'{self.INFRA_BLOCK},{key}' row to write"
                )

    def _apply_charging_infrastructure(self, df: pd.DataFrame, column: str,
                                       quiet: bool = False) -> pd.DataFrame:
        """
        Write the charging infrastructure scenario into the bev SubFleet rows.

        No-op when config.charging_infrastructure is None, which is the legacy path:
        the template's own pwr_chg_max, pwr_ext_ac_max, pwr_ext_dc_max and
        opex_spec_ext_ac/dc then stay exactly as they are.

        When set: pwr_chg_max = depot_power_kw x 1000, pwr_ext_ac_max and
        pwr_ext_dc_max = the power of the locations on that channel (0 if no location
        uses it), and opex_spec_ext_<channel> = that channel's price converted from
        EUR/kWh to REVOL-E-TION's EUR/Wh, for used channels only. check_runnable() in
        __init__ guarantees no TODO(param) price reaches this point.

        Runs before the scenario overrides, so an explicit sensitivity override of one
        of these keys still has the last word, as everywhere else.
        """
        infra = getattr(self.config, 'charging_infrastructure', None)
        if infra is None:
            return df

        values = {
            'pwr_chg_max': infra.depot_power_w,
            'pwr_ext_ac_max': infra.channel_power_w('ac'),
            'pwr_ext_dc_max': infra.channel_power_w('dc'),
        }
        for channel in infra.external_channels:
            values[f'opex_spec_ext_{channel}'] = float(infra.channel_price(channel)) / 1000.0

        for key, value in values.items():
            mask = (df['block'] == self.INFRA_BLOCK) & (df['key'] == key)
            if not mask.any():
                raise ValueError(
                    f"charging_infrastructure '{infra.name}': scenario has no "
                    f"'{self.INFRA_BLOCK},{key}' row to write"
                )
            df.loc[mask, column] = value
        if not quiet:
            parts = [f"depot {infra.depot_power_kw:g} kW"]
            for channel in infra.external_channels:
                parts.append(f"ext {channel} {infra.channel_power_w(channel) / 1000:g} kW")
            print(f"  Charging infrastructure '{infra.name}': {', '.join(parts)}")
        return df

    def _apply_scenario_paths(self, df: pd.DataFrame, stage_year: int, column: str) -> pd.DataFrame:
        """D108 (2), (5): write every configured `scenario_paths` row with its value in
        `stage_year` (linear between the points of the path, an error outside it). A row that is
        not in the template raises, like an override, so a misspelt path never runs silently on
        the template value. No-op without the block."""
        paths = getattr(self.config, 'scenario_paths', None)
        if not paths:
            return df
        from .config_loader import interpolate_path
        for (block, key), path in paths.items():
            mask = (df['block'] == block) & (df['key'] == key)
            if not mask.any():
                raise ValueError(f"scenario_paths: '{block},{key}' is not a row of the scenario template "
                                 f"{self.template_path.name}")
            value = interpolate_path(path, stage_year, f"scenario_paths.{block},{key}")
            old = df.loc[mask, column].values[0]
            df.loc[mask, column] = value
            print(f"  {block}.{key}: {old} → {value:g} (D108 stage path)")
        return df

    def _apply_scenario_overrides(self, df: pd.DataFrame, column: str,
                                  quiet: bool = False) -> pd.DataFrame:
        """
        Apply scenario overrides from config (for sensitivity analysis).

        This allows config files to override specific scenario parameters like:
        - grid.co2_spec_g2s (CO2 emission factor)
        - pv.capex_spec (already handled by _update_costs, but can be overridden)
        - ess.capex_spec (already handled by _update_costs, but can be overridden)

        Parameters:
        -----------
        df : DataFrame
            Scenario template
        column : str
            Column to update

        Returns:
        --------
        DataFrame : Updated scenario
        """
        overrides = getattr(self.config, 'scenario_overrides', None)
        if not overrides:
            return df

        if not quiet:
            print("  - Applying config overrides:")
        for override in overrides:
            block = override.get('block')
            key = override.get('key')
            value = override.get('value')

            if not (block and key and value is not None):
                # Before 2026-10-27 an incomplete entry was skipped without a word.
                raise ValueError(f"scenario_overrides entry {override!r} needs block, key and a value")
            mask = (df['block'] == block) & (df['key'] == key)
            if not mask.any():
                # Before 2026-10-27 this only printed a warning (and nothing with quiet=True), so a
                # sensitivity with a misspelt row ran silently on the template value.
                raise ValueError(f"scenario_overrides: '{block},{key}' is not a row of the scenario "
                                 f"template {self.template_path.name}, the override would change nothing")
            old_val = df.loc[mask, column].values[0]
            df.loc[mask, column] = value
            if not quiet:
                print(f"    • {block}.{key}: {old_val} → {value}")

        return df

    def extract_scenario_column_names(self) -> list:
        """
        Get list of scenario column names from template.

        Returns:
        --------
        list : Column names (excluding 'block' and 'key')
        """
        return [col for col in self.template.columns if col not in ['block', 'key']]
