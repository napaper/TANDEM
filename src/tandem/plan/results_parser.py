"""
Results Parser for REVOL-E-TION multi-stage optimization.

Extracts metrics from REVOL-E-TION summary CSVs and prepares data
for feeding into next stage.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from .config_loader import MultiStageConfig


def _wh_to_kwh(value: Optional[float]) -> Optional[float]:
    """Convert a REVOL-E-TION per-Wh value (e.g. lcoe_total) to per-kWh, preserving None."""
    return value * 1000 if value is not None else None


@dataclass
class InvestmentResult:
    """Investment result for a single block."""
    block_name: str
    size_existing: float  # W or Wh
    size_invested: float  # W or Wh (new in this stage)
    total_size: float  # W or Wh (existing + invested)
    capex: Optional[float] = None
    opex: Optional[float] = None


@dataclass
class StageMetrics:
    """Economic and operational metrics for a stage."""
    stage_year: int
    status: str
    result_dir: str

    # Economics
    npv: Optional[float]
    capex_prj: Optional[float]
    opex_prj: Optional[float]
    lcoe_total: Optional[float]

    # Investments
    investments: List[InvestmentResult]

    # Energy flows (simulation period)
    grid_import_sim_kwh: Optional[float]
    grid_export_sim_kwh: Optional[float]
    pv_generation_sim_kwh: Optional[float]

    # CO2 emissions
    co2_sim_kg: Optional[float]
    co2_prj_kg: Optional[float]
    co2_extrapolation_factor: float

    # Discounting
    discount_factor: float
    npv_discounted: Optional[float]

    # Durations
    sim_duration_days: Optional[float]
    prj_duration_years: Optional[float]


class ResultsParser:
    """
    Parse REVOL-E-TION output files to extract investment decisions
    and economic metrics.

    Config-driven implementation - extracts investable blocks based on config.
    """

    def __init__(self, config: MultiStageConfig):
        """
        Parameters:
        -----------
        config : MultiStageConfig
            Configuration object defining blocks to extract
        """
        self.config = config

    def parse_stage_results(
        self,
        result_dir: Path,
        stage_year: int
    ) -> Dict:
        """
        Parse REVOL-E-TION results for a single stage.

        Parameters:
        -----------
        result_dir : Path
            Directory containing REVOL-E-TION results
        stage_year : int
            Year of this stage (e.g., 2025, 2030)

        Returns:
        --------
        dict : Stage results including capacities and economics
              (compatible with legacy code - returns dict not StageMetrics)
        """
        # Check scenario status FIRST
        status_file = result_dir / f"{result_dir.name}_status.csv"
        scenario_status = 'unknown'
        if status_file.exists():
            try:
                status_df = pd.read_csv(status_file)
                if not status_df.empty:
                    scenario_status = status_df.iloc[-1]['status']
            except Exception as e:
                print(f"  ⚠️  Warning: Could not read status file: {e}")

        # Handle infeasible/failed scenarios (no summary CSV generated)
        summary_files = list(result_dir.glob("*_summary.csv"))
        if not summary_files:
            if scenario_status in ['infeasible', 'failed']:
                print(f"  ⚠️  Scenario {scenario_status.upper()} - no summary generated")
                return self._create_infeasible_results(stage_year, result_dir, status=scenario_status)
            else:
                raise FileNotFoundError(f"No summary CSV found in {result_dir}")

        summary_file = summary_files[0]
        try:
            df = pd.read_csv(summary_file)
        except Exception as e:
            print(f"  ⚠️  Warning: Could not read summary file: {e}")
            return self._create_infeasible_results(stage_year, result_dir, status='failed')

        # Helper function to extract values
        def get_value(block: str, key: str) -> Optional[float]:
            mask = (df['block'] == block) & (df['key'] == key)
            if mask.any():
                # Get last column (the scenario we ran)
                val = df.loc[mask, df.columns[-1]].values[0]
                if val == '' or pd.isna(val):
                    return None
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return None
            return None

        # Extract results - GENERIC based on config
        results = {
            # Metadata
            'stage_year': stage_year,
            'status': scenario_status,
            'result_dir': str(result_dir),

            # Economics (project-level, already in 5-year stage context). No sign flip:
            # REVOL-E-TION's ValueAggregator (revoletion/economics/aggregators.py)
            # defines value = crev - totex, with totex/capex/opex as negative cash
            # flows, so for a scenario where every capex_..._preexisting flag is
            # correctly set (see the internal decision log D-T1), capex_prj/opex_prj/npc come
            # out positive (cost) and npv/value come out negative (no-revenue project) -
            # already the same convention TANDEM's docs, prints and the historical
            # earlier-fork reference use. An earlier version of this code negated these
            # values based on a run where every capex_..._preexisting flag was still
            # wrong (see the internal decision log D-T1): with that bug, REVOL-E-TION charged
            # the full replacement cost of already-installed capacity every stage,
            # which happened to invert the sign too. Fixing the flags fixed the sign;
            # negating on top of that flips already-correct values the wrong way.
            'npv': get_value('scenario', 'npv'),
            'npc': get_value('scenario', 'npc'),
            'capex_prj': get_value('scenario', 'capex_prj'),
            'opex_prj': get_value('scenario', 'opex_prj'),
            # REVOL-E-TION writes lcoe_total/lcoe_wocs in its native EUR/Wh unit (same
            # convention as every other per-Wh cost field), not EUR/kWh - converted here
            # so this is the only place that unit conversion has to happen. Also fixed a
            # sign bug in src/revoletion/scenario.py (the internal decision log D-T1):
            # calc_meta_results() divided totex.dis by energies["sinks"].dis, whose own
            # sign is NOT stable across a stage-linked run (positive with no preexisting
            # capacity, negative once there is some - independently confirmed by e_eta,
            # a genuinely separate metric, going negative the same way). Now taken as
            # abs() so lcoe_total/lcoe_wocs are always positive like npc/capex_prj/
            # opex_prj, regardless of that underlying instability. STILL OPEN: stage 2050
            # of depot_a_base shows an unrelated, unexplained magnitude anomaly in
            # energies["sinks"] (~50x smaller than neighboring stages), making its
            # lcoe_total/lcoe_wocs unreliable (~111/29 EUR/kWh) even after this fix - do
            # not use lcoe_total for that stage until root-caused, see the internal decision log.
            'lcoe_total': _wh_to_kwh(get_value('scenario', 'lcoe_total')),
        }

        # D-T1-CapexScope (the internal decision log): report the depot energy system
        # (pv+ess+grid, plus core/dem as that same system's ancillary cost) and the
        # vehicle fleet separately, alongside the existing whole-scenario 'capex_prj'.
        # 'vehicles' is REVOL-E-TION's own Fleet-block aggregate over all SubFleets
        # (here just 'bev'), so no manual per-vehicle summation is needed - verified
        # to equal the sum of the individual bevN blocks against the summary CSV.
        depot_blocks = ('pv', 'ess', 'grid', 'core', 'dem')
        depot_capex_values = [get_value(block, 'capex_prj') for block in depot_blocks]
        results['capex_prj_depot'] = sum(v for v in depot_capex_values if v is not None)
        results['capex_prj_fleet'] = get_value('vehicles', 'capex_prj')

        # Extract investable block capacities (GENERIC).
        # size.Size.result_summary() (revoletion/size.py) writes keys prefixed by the
        # POI's own size name, not a bare "size_total"/"size_additional": size_block_*
        # for PVSource/ControllableSource, size_storage_* for StationaryBattery, and
        # (below) size_g2s_*/size_s2g_* for GridConnection. BlockConfig.size_preexisting_key
        # (e.g. "size_block_preexisting") already encodes that POI name, so it is reused
        # here instead of hardcoding it a second time. There is also no "_additional" key;
        # the field is called "_expansion".
        for block_cfg in self.config.investable_blocks:
            poi_name = block_cfg.size_preexisting_key.removeprefix("size_").removesuffix("_preexisting")

            # Total capacity (existing + new)
            total_key = f"{block_cfg.name}_size_total"
            results[total_key] = get_value(block_cfg.name, f'size_{poi_name}_total')

            # New investments (this stage only)
            invest_key = f"{block_cfg.name}_size_invest"
            results[invest_key] = get_value(block_cfg.name, f'size_{poi_name}_expansion')

        # Special handling for grid (bidirectional: g2s and s2g)
        # This is SPECIFIC because grid block has multiple size parameters
        results['grid_size_g2s'] = get_value('grid', 'size_g2s_total')
        results['grid_size_s2g'] = get_value('grid', 'size_s2g_total')
        results['grid_size_g2s_invest'] = get_value('grid', 'size_g2s_expansion')

        # Energy metrics (simulation period). EnergyEvaluator.result_summary()
        # (revoletion/energy.py) writes "energy_{flow_name}_eval", not "e_{flow}_sim" -
        # there is no separate "_sim" energy key, only "_eval" (evaluation-period energy).
        # For grid, flow "out" is the physical grid-to-site import (g2s) and flow "in" is
        # site-to-grid export (s2g); see GridConnection.calc_results_energies() and the
        # CO2 constraint in src/revoletion (both treat "out" as the import side).
        # No silent 0 for a missing or unreadable key (review 2026-10-27): a summary without
        # the grid energies would otherwise report zero import and zero CO2. A pv block that
        # is not in the scenario at all generates nothing, that 0 is a fact, not a default.
        def required_energy_kwh(block: str, key: str) -> float:
            value = get_value(block, key)
            if value is None:
                raise ValueError(
                    f"stage {stage_year}: REVOL-E-TION summary {summary_file} has no readable "
                    f"'{block},{key}', the stage energy cannot be reported")
            return value / 1000

        results['grid_import_sim_kwh'] = required_energy_kwh('grid', 'energy_out_eval')
        results['grid_export_sim_kwh'] = required_energy_kwh('grid', 'energy_in_eval')
        pv_in_summary = bool(((df['block'] == 'pv')).any())
        results['pv_generation_sim_kwh'] = (required_energy_kwh('pv', 'energy_out_eval')
                                            if pv_in_summary else 0.0)

        # CO2 emissions (simulation period). REVOL-E-TION itself has no CO2 concept, so
        # there is no summary key to read: TANDEM computes it the same way the CO2 limit
        # constraint does (src/revoletion/optimization/constraints.py
        # _limit_co2_emissions), from the grid's own realized import energy and this
        # stage's co2_spec_g2s (read back from the stage's own generated scenario CSV,
        # since scenario_builder writes a falling trajectory value per stage there).
        co2_spec_g2s = self._read_co2_spec_g2s_from_scenario(result_dir, stage_year)
        # D75: the stage's grid factor is reported, public charging CO2 uses the same factor.
        results['co2_spec_g2s_kg_per_kwh'] = co2_spec_g2s
        results['co2_sim_kg'] = results['grid_import_sim_kwh'] * co2_spec_g2s

        # CO2 limit from scenario (for compliance checking)
        results['co2_limit_kg'] = get_value('scenario', 'co2_max')

        # Calculate project-level CO2 emissions (extrapolated from simulation).
        # prj_duration_years comes straight from TANDEM's own config rather than being
        # read back from the summary: the only project-duration-shaped key REVOL-E-TION
        # actually writes at scenario level is "prj_duration" (the scenario's own
        # top-level attribute, set from the CSV field scenario_builder writes from
        # config.stage_duration_years in the first place) - "prj_duration_yrs" only
        # exists nested inside eco_params, which never reaches the summary at all.
        # Reading the value straight from config avoids depending on that round trip.
        sim_duration_days = get_value('scenario', 'sim_duration')
        prj_duration_years = self.config.stage_duration_years

        # Fallback: read sim_duration from input stage scenario CSV
        # (REVOL-E-TION summary doesn't always include sim_duration)
        if not sim_duration_days:
            sim_duration_days = self._read_sim_duration_from_scenario(
                result_dir, stage_year
            )

        # Get compensate flag (boolean field)
        compensate_mask = (df['block'] == 'scenario') & (df['key'] == 'compensate_sim_prj')
        compensate = True  # Default to True
        if compensate_mask.any():
            compensate_val = df.loc[compensate_mask, df.columns[-1]].values[0]
            if compensate_val in ['True', 'true', True, 1, '1']:
                compensate = True
            elif compensate_val in ['False', 'false', False, 0, '0']:
                compensate = False

        # Extrapolation factor: project days / simulation days
        co2_extrapolation_factor = ((prj_duration_years * 365) / sim_duration_days
                                   if compensate else 1.0)

        results['sim_duration_days'] = sim_duration_days
        results['prj_duration_years'] = prj_duration_years
        results['co2_extrapolation_factor'] = co2_extrapolation_factor
        results['co2_prj_kg'] = results['co2_sim_kg'] * co2_extrapolation_factor

        # Discount NPV to present value (Invariant 4). The formula lives once, in
        # MultiStageConfig.get_discount_factor, which also owns the base year (the
        # first configured stage). Do not inline it again here: the internal project notes R1
        # records that this one formula had grown five separate copies.
        discount_factor = self.config.get_discount_factor(stage_year)
        results['discount_factor'] = discount_factor
        # npv 0 is a valid value and is discounted like any other (before 2026-10-27 it became
        # None). A successful stage without a readable npv is an error, not a gap.
        if results['npv'] is None and scenario_status == 'successful':
            raise ValueError(f"stage {stage_year}: successful stage but no readable 'scenario,npv' "
                             f"in {summary_file}")
        results['npv_discounted'] = (results['npv'] * discount_factor
                                    if results['npv'] is not None else None)

        return results

    def _read_sim_duration_from_scenario(
        self, result_dir: Path, stage_year: int
    ) -> float:
        """Read sim_duration from stage scenario CSV (fallback when summary lacks it).

        Searches for the scenario CSV in two locations:
        1. config.stage_scenarios_dir (set during optimization)
        2. result_dir/../../stages/ (standard run directory layout)
        """
        candidates = []
        scenario_name = f"scenario_stage_{stage_year}.csv"

        # Try config path first
        if hasattr(self.config, 'stage_scenarios_dir') and self.config.stage_scenarios_dir:
            candidates.append(Path(self.config.stage_scenarios_dir) / scenario_name)

        # Try standard layout: <run_dir>/stages/ (result_dir is inside revoletion/<timestamp>/)
        candidates.append(result_dir.parent.parent / "stages" / scenario_name)

        for path in candidates:
            if path.exists():
                val = self._read_scenario_value(path, 'scenario', 'sim_duration')
                if val is not None:
                    return val

        # No silent default: the period is the scenario's sim_duration (365 days after
        # D29, 180 before). Guessing it would scale CO2 by the wrong factor.
        raise ValueError(
            f"could not determine scenario sim_duration for stage {stage_year}: not in the "
            f"REVOL-E-TION summary and no readable {scenario_name} in {[str(c) for c in candidates]}"
        )

    def _read_co2_spec_g2s_from_scenario(
        self, result_dir: Path, stage_year: int
    ) -> Optional[float]:
        """Read the grid block's co2_spec_g2s for this stage from its generated scenario CSV.

        REVOL-E-TION's own summary carries no CO2 concept at all (see the CO2 limit
        constraint in src/revoletion), so the stage's realized emissions have to be
        computed here from the grid's emission factor for that stage, not read back
        from a result key that does not exist. Same candidate-path search as
        _read_sim_duration_from_scenario.
        """
        candidates = []
        scenario_name = f"scenario_stage_{stage_year}.csv"

        if hasattr(self.config, 'stage_scenarios_dir') and self.config.stage_scenarios_dir:
            candidates.append(Path(self.config.stage_scenarios_dir) / scenario_name)
        candidates.append(result_dir.parent.parent / "stages" / scenario_name)

        for path in candidates:
            if path.exists():
                val = self._read_scenario_value(path, 'grid', 'co2_spec_g2s')
                if val is not None:
                    return val

        # No silent CO2 = 0 (review 2026-10-27): without the stage's grid factor the stage CO2
        # is unknown, and a 0 would enter co2_project_t and the D75 headline unnoticed.
        raise ValueError(
            f"could not determine grid,co2_spec_g2s for stage {stage_year}: no {scenario_name} "
            f"with that row in {[str(c) for c in candidates]}, the stage CO2 cannot be computed")

    @staticmethod
    def _read_scenario_value(path: Path, block: str, key: str) -> Optional[float]:
        """One value of a generated stage scenario CSV, None when the row is absent. A file that
        cannot be read, or a value that is not a number, raises with the path (before 2026-10-27 a
        bare `except Exception: continue` skipped such a file silently)."""
        try:
            scenario_df = pd.read_csv(path)
        except Exception as exc:
            raise ValueError(f"stage scenario {path} could not be read: {exc}") from exc
        col = scenario_df.columns[0]  # 'block' or 'Block'
        key_col = scenario_df.columns[1]
        val_col = scenario_df.columns[-1]
        mask = (scenario_df[col] == block) & (scenario_df[key_col] == key)
        if not mask.any():
            return None
        raw = scenario_df.loc[mask, val_col].values[0]
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"stage scenario {path}: '{block},{key}' is {raw!r}, not a number") from exc

    def _create_infeasible_results(self, stage_year: int, result_dir: Path,
                                    status: str = 'infeasible') -> Dict:
        """Create results dict for infeasible/failed scenario (all None values)."""
        # Same single source as the successful path above (Invariant 4).
        discount_factor = self.config.get_discount_factor(stage_year)

        results = {
            'stage_year': stage_year,
            'status': status,
            'result_dir': str(result_dir),
            'npv': None,
            'npc': None,
            'capex_prj': None,
            'capex_prj_depot': None,
            'capex_prj_fleet': None,
            'opex_prj': None,
            'lcoe_total': None,
            'grid_import_sim_kwh': None,
            'grid_export_sim_kwh': None,
            'pv_generation_sim_kwh': None,
            'co2_sim_kg': None,
            'co2_spec_g2s_kg_per_kwh': None,
            'sim_duration_days': None,
            'prj_duration_years': None,
            'co2_extrapolation_factor': None,
            'co2_prj_kg': None,
            'discount_factor': discount_factor,
            'npv_discounted': None,
        }

        # Add None values for all investable blocks (GENERIC)
        for block_cfg in self.config.investable_blocks:
            results[f"{block_cfg.name}_size_total"] = None
            results[f"{block_cfg.name}_size_invest"] = None

        # Special handling for grid
        results['grid_size_g2s'] = None
        results['grid_size_s2g'] = None
        results['grid_size_g2s_invest'] = None

        return results

    def get_latest_result_dir(self, results_base_dir: Path) -> Path:
        """
        Find the most recently created REVOL-E-TION results directory.

        Parameters:
        -----------
        results_base_dir : Path
            Base directory containing result subdirectories

        Returns:
        --------
        Path : Most recent results directory
        """
        result_dirs = sorted(
            [p for p in results_base_dir.glob("*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if not result_dirs:
            raise FileNotFoundError(f"No result directories found in {results_base_dir}")

        return result_dirs[0]

    def aggregate_multi_stage_results(
        self,
        stage_results: Dict[int, Dict]
    ) -> Dict:
        """
        Aggregate results across all stages.

        Parameters:
        -----------
        stage_results : dict
            Dictionary mapping year → stage results

        Returns:
        --------
        dict : Aggregated multi-stage results
        """
        # Calculate total NPV (sum of discounted stage NPVs)
        total_npv = sum(
            r['npv_discounted']
            for r in stage_results.values()
            if r.get('npv_discounted') is not None
        )

        # Total CAPEX (sum across all stages)
        total_capex = sum(
            r['capex_prj']
            for r in stage_results.values()
            if r.get('capex_prj') is not None
        )

        # D-T1-CapexScope: depot-only and fleet-only totals, reported separately
        # (see the internal decision log). The manuscript's primary reported figure is
        # total_capex_depot, not total_capex.
        total_capex_depot = sum(
            r['capex_prj_depot']
            for r in stage_results.values()
            if r.get('capex_prj_depot') is not None
        )
        total_capex_fleet = sum(
            r['capex_prj_fleet']
            for r in stage_results.values()
            if r.get('capex_prj_fleet') is not None
        )

        # Build investment timeline DataFrame
        timeline_data = []
        for year, results in sorted(stage_results.items()):
            # Helper to safely convert W/Wh to kW/kWh (handle None)
            def to_kw(value):
                return (value / 1000) if value is not None else 0

            timeline_data.append({
                'year': year,
                'pv_total_kw': to_kw(results.get('pv_size_total')),
                'pv_new_kw': to_kw(results.get('pv_size_invest')),
                'ess_total_kwh': to_kw(results.get('ess_size_total')),
                'ess_new_kwh': to_kw(results.get('ess_size_invest')),
                'capex': results.get('capex_prj') or 0,
                'npv': results.get('npv') or 0,
                'npv_discounted': results.get('npv_discounted') or 0,
            })

        investment_timeline = pd.DataFrame(timeline_data)

        return {
            'total_npv': total_npv,
            'total_capex': total_capex,
            'total_capex_depot': total_capex_depot,
            'total_capex_fleet': total_capex_fleet,
            'investment_timeline': investment_timeline,
            'stage_results': stage_results,
        }
