"""
Sequential Multi-Stage Optimizer for TANDEM.

Orchestrates multi-stage optimization by:
1. Running REVOL-E-TION for each stage sequentially
2. Passing investment decisions forward (stage linking)
3. Aggregating multi-stage NPV
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .co2_accounting import Co2BudgetInfeasible
from .config_loader import MultiStageConfig
from .fleet_state import build_fleet_state, forced_electrification_target
from .revoletion_env import subprocess_env
from .scenario_builder import ScenarioBuilder
from .results_parser import ResultsParser
from .utils import get_unit
from .utils import shown_path as _shown

# D96 (V7): captured stdout and stderr of a stage run with revoletion.debugmode, next to the stage's
# REVOL-E-TION files. Deliberately not "*_log.log", which manifest._stage_logs reads as the stage log.
SOLVER_LOG_NAME = "solver_tee.log"

# v4.4: how often a stage whose REVOL-E-TION subprocess ended with status 'failed' is solved again. Not a
# model parameter, an operational guard. REVOL-E-TION writes 'failed' for a Python exception inside the
# scenario and 'infeasible' for the LP verdict (revoletion/run.py), so only a crash is repeated, an LP
# verdict never. Trigger: the hybrid ADP v4.3 reference chain, stage 2035, crashed in Pyomo's solution
# load with an object state ordinary Python cannot produce (tests/test_v44_revoletion_crash_retry.py),
# while the byte-identical stage solved in v4.0 and locally. A second crash keeps the stage 'failed'.
REVOLETION_CRASH_RETRIES = 1


def revoletion_scenario_status(result_dir: Path) -> tuple:
    """(status, exception) of the single scenario in a REVOL-E-TION result folder, from its
    <name>_status.csv. ('unknown', '') when the file is missing or unreadable, which is never retried."""
    status_file = Path(result_dir) / f"{Path(result_dir).name}_status.csv"
    try:
        df = pd.read_csv(status_file)
        row = df.iloc[-1]
    except Exception:
        return "unknown", ""
    exception = row.get("exception", "")
    return str(row.get("status", "unknown")), ("" if pd.isna(exception) else str(exception))


def find_stage_checkpoint(revoletion_output_dir: Path, year: int) -> Optional[Path]:
    """
    Look for an already-successful REVOL-E-TION result for stage `year` under
    `revoletion_output_dir` (checkpoint/resume support). A free function (not a
    method) so it can be unit-tested against a synthetic directory tree without
    constructing a full SequentialStageOptimizer (which needs a complete scenario
    template and bev_log for fleet_state.py).

    REVOL-E-TION names each result directory "<timestamp>_scenario_stage_<year>",
    each with its own "<name>_status.csv" and "<name>_summary.csv" - the same files
    results_parser.parse_stage_results() already reads for a fresh run.

    Returns
    -------
    Path to the checkpoint's result directory, or None if no successful checkpoint
    exists for this stage (missing entirely, or present but not status "successful").
    """
    candidates = sorted(
        revoletion_output_dir.glob(f"*_scenario_stage_{year}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        status_file = candidate / f"{candidate.name}_status.csv"
        summary_file = candidate / f"{candidate.name}_summary.csv"
        if not status_file.exists() or not summary_file.exists():
            continue
        try:
            status_df = pd.read_csv(status_file)
            if status_df.empty:
                continue
            last_status = status_df.iloc[-1]["status"]
        except Exception:
            continue
        if last_status == "successful":
            return candidate
    return None


class SequentialStageOptimizer:
    """
    Sequential multi-stage optimization wrapper for REVOL-E-TION.

    Runs optimization for each stage independently, feeding investment
    decisions forward as constraints for subsequent stages.

    Config-driven implementation - all parameters from MultiStageConfig.
    """

    def __init__(
        self,
        config: MultiStageConfig,
        template_scenario_path: Path,
        output_dir: Path,
        scenario_column: str = None,
        run_name: str = None,
        resume: bool = False,
        stage1_electrified_override=None,
    ):
        """
        Parameters:
        -----------
        config : MultiStageConfig
            Configuration object with all optimization parameters
        template_scenario_path : Path
            Base scenario CSV template
        output_dir : Path
            Directory for saving results
        scenario_column : str, optional
            Which column from template to use (default: first scenario column)
        run_name : str, optional
            Name of this run (for logging/display)
        resume : bool, optional
            If True, a stage whose REVOL-E-TION result directory already shows
            status "successful" (with a summary CSV) is parsed instead of re-solved.
            A stage is still generated fresh every time (cheap, deterministic - also
            advances the single-vehicle fleet state, see fleet_state.py), only the
            expensive solver subprocess is skipped. Off by default so a plain run
            always re-solves every stage. See the internal decision log and
            tests/test_modules/test_core_modules.py::TestCheckpointResume.
        """
        # project rule 3, D74: no run with a TODO(param) value it would use. Before any
        # folder is created.
        config.check_runnable()
        # The same rule for the scenario template, whose site rows are inputs too (Depot C).
        from .scenario_builder import template_unsourced

        unsourced_rows = template_unsourced(Path(template_scenario_path), scenario_column)
        if unsourced_rows:
            raise ValueError(
                f"Scenario template {template_scenario_path} still has TODO(param) rows, run "
                f"refused: {'; '.join(unsourced_rows)}. Source them in docs/parameters_matrix.csv first."
            )
        self.config = config
        self.template_scenario_path = template_scenario_path
        self.output_dir = Path(output_dir).resolve()
        self.scenario_column = scenario_column
        self.run_name = run_name or output_dir.name
        self.resume = resume
        # Exact stage-1 electrification set (building block A); None keeps greedy production.
        self._stage1_electrified_override = stage1_electrified_override

        # Override config paths - all outputs go inside the run directory
        self.config.stage_scenarios_dir = self.output_dir / "stages"
        self.config.summary_output_dir = self.output_dir

        # REVOL-E-TION outputs will go here (contained within run directory)
        self.revoletion_output_dir = self.output_dir / "revoletion"

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
        self.revoletion_output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize helper classes (config-driven)
        self.scenario_builder = ScenarioBuilder(template_scenario_path, config)
        self.results_parser = ResultsParser(config)

        # Resolve which template column to read (same default as
        # ScenarioBuilder.create_stage_scenario: the first non-block/key column)
        resolved_column = self.scenario_column or self.scenario_builder.extract_scenario_column_names()[0]

        # Single-vehicle powertrain replacement (since 2026-09-02): score every
        # real vehicle from its own stage-1 duty cycle, then track ICET/BET state
        # across stages. Fixed fleet size - see fleet_state.py and the internal decision log C2.
        # effective_template, not the raw template: the C2 screen has to see the
        # same values the dispatch will run with. Before 2026-09-12 this read the
        # raw template, so a sensitivity override of battery capacity, charge
        # power or the SOC window reached the dispatch but never the screen, and
        # a C2 sweep silently measured nothing. See the internal project notes.
        self.fleet_state = build_fleet_state(
            template=self.scenario_builder.effective_template(resolved_column),
            template_path=template_scenario_path,
            column=resolved_column,
            replacement_config=config.fleet_replacement,
            stage_duration_years=config.stage_duration_years,
            stage1_electrified_override=stage1_electrified_override,
            charging_infrastructure=config.charging_infrastructure,
            availability=config.demand_bev_log_availability,
            vehicle_start_age=config.vehicle_start_age,  # D25, D44 B6
        )
        start_ages = self.fleet_state.start_age_report()
        if start_ages is not None:
            # No braces in this line: order_check --dry-run parses its JSON plan from the first "{".
            per_stage = ", ".join(f"stage {s}: {n}" for s, n in start_ages.items())
            print(
                f"  Start ages (D25, D80 a, {config.vehicle_start_age.source}): trucks per first "
                f"diesel replacement {per_stage}"
            )

        # D10 step 1 in the sequential path: the diesel cost of the trucks still on ICET.
        # Before 2026-10-06 fleet_replacement.diesel_opex_in_objective was read only by
        # coupled_search, a run_variant series with the flag on silently carried no diesel
        # cost at all. See _diesel_opex_for_stage.
        self._annual_km = None
        if config.fleet_replacement.diesel_opex_in_objective:
            self._annual_km = self._annual_km_per_vehicle(resolved_column)

        # D25, D31: tolled share per truck, read only where a toll term is computed (the diesel
        # term above or the D55 order below). None = no toll (block absent or toll.enabled false).
        self._toll_shares = None
        needs_order = config.fleet_replacement.priority == "diesel_savings" and self.fleet_state.electrifiable_count > 0
        if self._toll_on() and (self._annual_km is not None or needs_order):
            self._toll_shares = self._load_toll_shares(resolved_column)

        # D122 (b): GHG quota revenue per BET, only for a depot whose template country is in the
        # quota's country_scope. Resolved before the D55 savings below, which carry it.
        from .fleet_state import _get_template_value as _tv

        self._ghg_quota_active = self._resolve_ghg_quota(
            _tv(self.scenario_builder.effective_template(resolved_column), resolved_column, "scenario", "country")
            if getattr(config, "ghg_quota", None) is not None and config.ghg_quota.enabled
            else None
        )

        # D123 (b): the Scope 1 plus 2 budget needs the simulated period for the tailpipe of each set.
        self._sim_duration_days = None
        if getattr(config, "emissions_scope", "depot_grid") == "ttw_grid":
            self._sim_duration_days = float(
                _tv(
                    self.scenario_builder.effective_template(resolved_column),
                    resolved_column,
                    "scenario",
                    "sim_duration",
                )
            )

        # D55 (a): with fleet_replacement.priority 'diesel_savings' the trucks of each stage are
        # taken by the diesel cost they save there. The km are read for the order whether or not
        # the diesel term is reported, _annual_km above keeps its D41 meaning (reporting gate).
        # D58: the km of the per-vehicle records, whichever path already read them (None if neither).
        self._vehicle_km = self._annual_km
        if needs_order:
            order_km = self._annual_km or self._annual_km_per_vehicle(resolved_column)
            self._vehicle_km = order_km
            self.fleet_state.set_diesel_savings(self._diesel_savings_by_stage(order_km))

        # D75 (a): the tailpipe CO2 needs the km of every truck on ICET, whichever path runs.
        if self._vehicle_km is None and config.diesel_tailpipe_co2 is not None:
            self._vehicle_km = self._annual_km_per_vehicle(resolved_column)

        # Storage for stage results (explicit tracking - no get_latest_result_dir)
        self.stage_results = {}

        # Validate setup before running
        self._validate_setup()

    def _bev_log_path(self, column: str) -> Path:
        """The stage-1 log the run uses (effective template, so demand.bev_log_file reaches it)."""
        from .fleet_state import _get_template_value

        template = self.scenario_builder.effective_template(column)
        filename = _get_template_value(template, column, "vehicles", "filename")
        return self.template_scenario_path.parent.parent / f"{filename}.csv"

    def _annual_km_per_vehicle(self, column: str) -> Dict[str, float]:
        """Annual km per real truck from the log the run uses (effective template, so
        demand.bev_log_file reaches it), in the depot's unit demand.bev_log_dist_unit, scaled
        with the configured sim_duration (Invariant 5)."""
        from .diesel_opex import annual_km_from_bev_log
        from .fleet_state import _get_template_value

        template = self.scenario_builder.effective_template(column)
        sim_days = float(_get_template_value(template, column, "scenario", "sim_duration"))
        return annual_km_from_bev_log(
            self._bev_log_path(column),
            num_vehicles=self.fleet_state.fleet_size,
            sim_duration_days=sim_days,
            dist_unit=self.config.demand_bev_log_dist_unit,
        )

    def _toll_on(self) -> bool:
        return self.config.toll is not None and self.config.toll.enabled

    def _load_toll_shares(self, column: str):
        """D31: tolled share per model truck through the vehicle map of the run's log
        (tandem.plan.toll.load_tolled_shares), recorded in toll_shares.json of the run folder
        (ids and shares per truck, no telematics)."""
        from .toll import load_tolled_shares

        ids = [f"bev{i}" for i in range(self.fleet_state.fleet_size)]
        shares = load_tolled_shares(self.config.toll, ids, self._bev_log_path(column))
        record = dict(
            shares.summary(),
            share_by_vehicle=shares.share_by_vehicle,
            source_by_vehicle=shares.source_by_vehicle,
            n_tracks_by_vehicle=shares.n_tracks_by_vehicle,
            rates=self.config.toll.to_manifest(),
        )
        with open(self.output_dir / "toll_shares.json", "w") as f:
            json.dump(record, f, indent=2, default=str)
        summary = shares.summary()
        fallback = f", depot mean for {summary['trucks_depot_mean']}" if summary["trucks_depot_mean"] else ""
        print(
            f"  Toll (D25, D31): {summary['trucks']} trucks, column {shares.column}, mean share "
            f"{summary['share_mean']:.3f} ({summary['share_min']:.3f} to {summary['share_max']:.3f}){fallback}"
        )
        return shares

    def _resolve_ghg_quota(self, country) -> bool:
        """D122 (b): True when the config's ghg_quota is on and `country` (the depot template's
        scenario,country) is in its country_scope. A quota that is on but out of scope is reported
        once and earns nothing (Depot C, GB)."""
        quota = getattr(self.config, "ghg_quota", None)
        if quota is None or not quota.enabled:
            return False
        applies = quota.applies_to(country)
        if applies:
            print(f"  GHG quota (D122): revenue per BET and year on, country {country}")
        else:
            print(
                f"  GHG quota (D122): enabled, but the depot country {country!r} is outside its scope "
                f"{quota.country_scope!r}, no revenue"
            )
        return applies

    def _ghg_quota_terms(self, stage_idx: int, year: int) -> Optional[Dict]:
        """D122 (b): stage terms of the GHG quota revenue (tandem.plan.ghg_quota), None when off or out
        of scope. Positive = revenue."""
        if not getattr(self, "_ghg_quota_active", False):
            return None
        from .ghg_quota import ghg_quota_stage_terms, ghg_quota_terms_by_vehicle
        from .residual import discount_factor

        rate = self.config.ghg_quota.rate(year)
        per_vehicle = ghg_quota_terms_by_vehicle(
            self.fleet_state.history[stage_idx],
            rate,
            float(self.config.stage_duration_years),
            self.config.wacc,
            discount_factor(year, min(self.config.stages), self.config.wacc),
        )
        return ghg_quota_stage_terms(per_vehicle, rate)

    def _co2_non_lp_sim_kg(self, stage_idx: int) -> Optional[float]:
        """D123 (b): with emissions.scope 'ttw_grid' the tailpipe of the stage's diesel trucks over the
        simulated period (co2_accounting.tailpipe_sim_kg), the part of the Scope 1 plus 2 limit the LP
        cannot change. None on 'depot_grid'."""
        if getattr(self.config, "emissions_scope", "depot_grid") != "ttw_grid":
            return None
        from .co2_accounting import tailpipe_sim_kg

        return tailpipe_sim_kg(
            self.fleet_state.history[stage_idx],
            self._vehicle_km,
            self.config.diesel_tailpipe_co2.kg_per_km_value(),
            self._sim_duration_days,
        )

    def _baseline_co2_kg(self, stage_result: Dict) -> float:
        """The stage-1 emissions auto_baseline calibrates the pathway on, kg per simulated period:
        depot grid (co2_sim_kg) on 'depot_grid', Scope 1 plus 2 on 'ttw_grid' (D123 b)."""
        if getattr(self.config, "emissions_scope", "depot_grid") == "ttw_grid":
            from .co2_accounting import ttw_grid_sim_kg

            return ttw_grid_sim_kg(stage_result)
        return stage_result.get("co2_sim_kg") or 0

    def _toll_rates(self, year: int):
        """(diesel, BET) toll EUR/km of a stage year. One source for terms, records and order."""
        return self.config.toll.diesel_rate(year), self.config.toll.bet_rate(year)

    def _toll_levies(self, year: int):
        """(diesel, BET) time-based charge EUR per truck and year of a stage year (UK HGV levy, 0
        without one). One source for terms, records and order, like _toll_rates."""
        return self.config.toll.diesel_levy(year), self.config.toll.bet_levy(year)

    def _toll_terms(self, stage_idx: int, year: int, plan_stage: Dict[str, str], annual_km: Dict[str, float]):
        """Per-truck toll of a stage (tandem.plan.toll.toll_terms_by_vehicle), None without toll."""
        if self._toll_shares is None:
            return None
        from .residual import discount_factor
        from .toll import toll_terms_by_vehicle

        diesel_rate, bet_rate = self._toll_rates(year)
        return toll_terms_by_vehicle(
            plan_stage,
            annual_km,
            self._toll_shares.share_by_vehicle,
            diesel_rate,
            bet_rate,
            float(self.config.stage_duration_years),
            self.config.wacc,
            discount_factor(year, min(self.config.stages), self.config.wacc),
            *self._toll_levies(year),
        )

    def _diesel_rate(self, year: int) -> float:
        """Diesel fuel EUR/km of a stage year: the D15 trajectory, else the flat rate. One source
        for the reported diesel term and the D55 order."""
        fr = self.config.fleet_replacement
        return (fr.diesel_opex_trajectory or {}).get(year, fr.diesel_opex_eur_per_km)

    def _diesel_savings_by_stage(self, annual_km: Dict[str, float]) -> Dict[int, Dict[str, float]]:
        """D55 (a): per stage index, what each truck saves in that stage as a BET instead of an
        ICET, in EUR of the base year, with exactly the accounting of _diesel_opex_for_stage
        (fuel and maintenance discounted inside the stage, D41 b, ICET capital, D54) and, with
        toll on, its toll difference (diesel minus BET toll, D25, tandem.plan.toll)."""
        from .diesel_opex import diesel_savings_by_vehicle
        from .residual import discount_factor

        ic = self.config.icet_costs
        base_year = min(self.config.stages)
        per_year, per_km = self._diesel_maintenance()
        out = {
            idx: diesel_savings_by_vehicle(
                annual_km,
                self._diesel_rate(year),
                float(self.config.stage_duration_years),
                self.config.wacc,
                discount_factor(year, base_year, self.config.wacc),
                per_year,
                ic.capex_for(year) if ic is not None else None,
                ic.ls_years if ic is not None else None,
                maintenance_eur_per_km=per_km,
            )
            for idx, year in enumerate(self.config.stages)
        }
        if self._toll_shares is not None:
            # D25: the toll a truck saves as a BET, diesel minus BET toll at the stage's rates.
            from .toll import toll_savings_by_vehicle

            for idx, year in enumerate(self.config.stages):
                diesel_rate, bet_rate = self._toll_rates(year)
                toll = toll_savings_by_vehicle(
                    annual_km,
                    self._toll_shares.share_by_vehicle,
                    diesel_rate,
                    bet_rate,
                    float(self.config.stage_duration_years),
                    self.config.wacc,
                    discount_factor(year, base_year, self.config.wacc),
                    *self._toll_levies(year),
                )
                out[idx] = {vid: value + toll[vid] for vid, value in out[idx].items()}
        if getattr(self, "_ghg_quota_active", False):
            # D122 (b): the quota revenue a truck earns as a BET, equal for every truck of a stage.
            from .ghg_quota import ghg_quota_savings_by_vehicle

            for idx, year in enumerate(self.config.stages):
                quota = ghg_quota_savings_by_vehicle(
                    list(annual_km),
                    self.config.ghg_quota.rate(year),
                    float(self.config.stage_duration_years),
                    self.config.wacc,
                    discount_factor(year, base_year, self.config.wacc),
                )
                out[idx] = {vid: value + quota[vid] for vid, value in out[idx].items()}
        return out

    def _diesel_maintenance(self):
        """(EUR per ICET and year, EUR per ICET km) of the configured maintenance mode (D74).
        'lump_sum': (fleet_replacement.diesel_maintenance_eur_per_year, 0), the v2.1 accounting.
        'per_km': (0, vehicle_maintenance.diesel_eur_per_km). One source for the reported diesel
        term, the per-vehicle records and the D55 order."""
        vm = self.config.vehicle_maintenance
        return vm.diesel_eur_per_year(self.config.fleet_replacement), vm.diesel_rate_eur_per_km()

    def _diesel_opex_for_stage(self, stage_idx: int, year: int, stage_result: Dict) -> Dict:
        """D10 step 1 with the D15 rising arm and the D26 maintenance, for one stage: fuel
        (annual km x EUR/km of the stage year) plus maintenance per year, for every truck on
        ICET in this stage, over the stage duration, discounted to the base year like the
        stage NPV. Reported next to the energy-system figures, never mixed into them:
        npv_discounted stays REVOL-E-TION's value, npv_discounted_incl_diesel is the sum.
        The term itself decides nothing. The count per stage is the rule (C3), which trucks
        follows fleet_replacement.priority, with 'diesel_savings' (D55 a) by the per-truck
        share of this very accounting (_diesel_savings_by_stage).

        D54 adds, reported only: the split into fuel and maintenance, the fleet's annual km
        (an aggregate over all trucks, no vehicle-level figure), and the capital of the trucks
        on ICET (icet_costs, charged per stage like REVOL-E-TION charges every BET), so that
        npv_discounted_tco books both powertrains alike. npv_discounted_incl_diesel keeps its
        D41 meaning (without ICET capital and without toll).

        D25 adds with toll on: toll_diesel_eur, toll_bet_eur (undiscounted), their discounted
        values, toll_discounted_eur and the two rates of the stage. npv_discounted_tco subtracts
        toll_discounted_eur, so the TCO of the base run and of the diesel-only counterfactual
        carry the toll alike (tandem.plan.toll)."""
        from .diesel_opex import (
            diesel_opex_for_stage,
            diesel_opex_split_present_value,
            icet_capex_for_stage,
            icet_capex_for_stage_present_value,
        )
        from .residual import discount_factor

        rate = self._diesel_rate(year)
        duration = float(self.config.stage_duration_years)
        per_year, per_km = self._diesel_maintenance()
        args = (self.fleet_state.history[stage_idx], self._annual_km, rate, duration)
        undiscounted = diesel_opex_for_stage(*args, per_year, maintenance_eur_per_km=per_km)
        # D41 (b): discounted year by year inside the stage like REVOL-E-TION, then to the base year.
        to_base = discount_factor(year, min(self.config.stages), self.config.wacc)
        fuel_pv, maintenance_pv = diesel_opex_split_present_value(
            *args, self.config.wacc, per_year, maintenance_eur_per_km=per_km
        )
        discounted = (fuel_pv + maintenance_pv) * to_base
        n_icet = sum(1 for p in self.fleet_state.history[stage_idx].values() if p == "ICET")
        out = {
            "diesel_opex_eur": undiscounted,
            "diesel_opex_discounted_eur": discounted,
            "diesel_fuel_discounted_eur": fuel_pv * to_base,
            "diesel_maintenance_discounted_eur": maintenance_pv * to_base,
            "diesel_opex_rate_eur_per_km": rate,
            "diesel_maintenance_mode": self.config.vehicle_maintenance.mode,
            "diesel_icet_count": n_icet,
            "fleet_annual_km": float(sum(self._annual_km.values())),
        }
        ic = self.config.icet_costs
        if ic is not None:
            out["icet_capex_eur"] = icet_capex_for_stage(n_icet, ic.capex_for(year), ic.ls_years, duration)
            out["icet_capex_discounted_eur"] = (
                icet_capex_for_stage_present_value(n_icet, ic.capex_for(year), ic.ls_years, duration, self.config.wacc)
                * to_base
            )
        # D25: toll of every truck, diesel and BET apart, from the same per-truck function as the
        # records and the D55 order. Not in npv_discounted_incl_diesel (D41 meaning kept).
        toll_terms = self._toll_terms(stage_idx, year, self.fleet_state.history[stage_idx], self._annual_km)
        if toll_terms is not None:
            from .toll import toll_stage_terms

            out.update(toll_stage_terms(toll_terms, *self._toll_rates(year), *self._toll_levies(year)))
        # D122 (b): GHG quota revenue of the stage's BET, a revenue, so added to the TCO (costs negative).
        quota = self._ghg_quota_terms(stage_idx, year)
        if quota is not None:
            out.update(quota)
        if stage_result.get("npv_discounted") is not None:
            out["npv_discounted_incl_diesel"] = stage_result["npv_discounted"] - discounted
            if ic is not None:
                out["npv_discounted_tco"] = out["npv_discounted_incl_diesel"] - out["icet_capex_discounted_eur"]
                if toll_terms is not None:
                    out["npv_discounted_tco"] -= out["toll_discounted_eur"]
                if quota is not None:
                    out["npv_discounted_tco"] += out["ghg_quota_revenue_discounted_eur"]
        return out

    def _vehicle_fields_for_stage(self, stage_idx: int, year: int, stage_result: Dict) -> Dict:
        """D58 (v2.0): the per-vehicle records of a stage (`vehicles`), their legend
        (`vehicles_meta`) and REVOL-E-TION's Fleet block discounted to the base year
        (`fleet_*_discounted_eur`), the totals the BET records sum to. ICET costs are each
        truck's share of the diesel terms of _diesel_opex_for_stage (same functions, same
        rate, WACC and discount factor), BET costs come from REVOL-E-TION's per-vehicle blocks.
        Nothing here is allocated. See tandem.plan/vehicle_records.py."""
        from .diesel_opex import diesel_terms_by_vehicle
        from .residual import discount_factor
        from .vehicle_records import (
            build_vehicle_records,
            find_summary_csv,
            fleet_totals,
            read_vehicle_blocks,
            records_meta,
        )

        diesel_terms = None
        if self._annual_km is not None:
            ic = self.config.icet_costs
            per_year, per_km = self._diesel_maintenance()
            diesel_terms = diesel_terms_by_vehicle(
                self.fleet_state.history[stage_idx],
                self._annual_km,
                self._diesel_rate(year),
                float(self.config.stage_duration_years),
                self.config.wacc,
                discount_factor(year, min(self.config.stages), self.config.wacc),
                per_year,
                ic.capex_for(year) if ic is not None else None,
                ic.ls_years if ic is not None else None,
                maintenance_eur_per_km=per_km,
            )

        summary = (
            find_summary_csv(stage_result.get("result_dir")) if stage_result.get("status") == "successful" else None
        )
        units, fleet = read_vehicle_blocks(summary) if summary is not None else (None, {})
        toll_terms = None
        if self._annual_km is not None:
            toll_terms = self._toll_terms(stage_idx, year, self.fleet_state.history[stage_idx], self._annual_km)
        df = stage_result.get("discount_factor")
        out = {
            "vehicles": build_vehicle_records(
                self.fleet_state,
                stage_idx,
                list(self.config.stages),
                discount_factor=df,
                annual_km=self._vehicle_km,
                diesel_terms=diesel_terms,
                bet_blocks=units,
                toll_terms=toll_terms,
            ),
            "vehicles_meta": records_meta(),
        }
        if summary is not None and df is not None:
            out.update(fleet_totals(fleet, float(df)))
        return out

    def _validate_setup(self):
        """Pre-run validation to catch configuration errors early."""
        # Check template exists
        if not self.template_scenario_path.exists():
            raise FileNotFoundError(f"Template scenario not found: {self.template_scenario_path}")

        # Config validation already done in MultiStageConfig.validate()
        # ScenarioBuilder._validate_template() checks required blocks exist

        print("✓ Setup validation passed")

    def _apply_vintage_correction(self) -> Dict:
        """D76 (a), D11: what the run would cost if carried-over PV, storage, grid, BET battery and
        charge points were charged at the price paid when they were bought instead of the current
        stage's price (tandem.plan.vintage). Prices and lifespans are read back from the stage
        scenarios this run wrote, the BET purchases from the fleet state. Writes per stage
        `vintage_correction_discounted_eur` (positive = the vintage basis costs more) and, where the
        stage has `npv_discounted_tco`, `npv_discounted_tco_vintage` = npv_discounted_tco minus that
        delta, and vintage_correction.json in the run folder. Reported only, the optimisation is
        unchanged. Raises when a price row is missing, no silent zero. The computation is
        tandem.plan.vintage_run.vintage_correction_for_run, which also recomputes finished runs."""
        from .vintage_run import vintage_correction_for_run

        years = list(self.config.stages)
        purchases = {year: len(self.fleet_state.bet_purchases.get(idx, [])) for idx, year in enumerate(years)}
        correction = vintage_correction_for_run(
            self.config, self.stage_results, purchases, self.config.stage_scenarios_dir
        )
        for year in years:
            stage = self.stage_results[year]
            delta = correction.by_stage[year]
            stage["vintage_correction_discounted_eur"] = delta
            if stage.get("npv_discounted_tco") is not None:
                stage["npv_discounted_tco_vintage"] = stage["npv_discounted_tco"] - delta
        out = correction.to_dict()
        out["bet_purchases_by_stage"] = {str(y): n for y, n in purchases.items()}
        with open(self.output_dir / "vintage_correction.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Vintage correction (D76, reported only): {correction.delta_discounted_eur:,.0f} EUR discounted")
        return out

    def _co2_terms_for_stage(self, stage_result: Dict) -> Dict:
        """D75 (a): depot grid, public charging and diesel tailpipe CO2 of the stage and their sum
        (tandem.plan.co2_accounting). The optimisation does not see these terms."""
        from .co2_accounting import stage_co2_terms

        tp = self.config.diesel_tailpipe_co2
        return stage_co2_terms(
            stage_result,
            stage_result.get("vehicles") or [],
            float(self.config.stage_duration_years),
            tp.kg_per_km_value() if tp is not None else None,
        )

    def optimize(self) -> Dict:
        """
        Run sequential optimization across all stages.

        Returns:
        --------
        dict : Aggregated multi-stage results
        """
        print(f"\n{'=' * 80}")
        print("TANDEM Sequential Multi-Stage Optimization")
        print(f"{'=' * 80}\n")

        total_start = time.time()

        # Run each stage sequentially
        for stage_idx, year in enumerate(self.config.stages):
            print(f"\n{'=' * 80}")
            print(f"STAGE {stage_idx + 1}/{len(self.config.stages)}: Year {year}")
            print(f"{'=' * 80}")

            try:
                stage_start = time.time()

                # 1. Build scenario for this stage
                stage_scenario_path = self._generate_stage_scenario(year=year, stage_idx=stage_idx)

                # 2. Run REVOL-E-TION optimization, unless a successful checkpoint
                # for this stage already exists and resume is enabled.
                checkpoint_dir = self._find_stage_checkpoint(year) if self.resume else None
                if checkpoint_dir is not None:
                    print(f"\n✓ Resuming from checkpoint: {checkpoint_dir.name} (status: successful, not re-solving)")
                    result_dir = checkpoint_dir
                else:
                    result_dir = self._run_revoletion(scenario_path=stage_scenario_path, year=year)

                # 3. Parse results
                stage_result = self.results_parser.parse_stage_results(result_dir=result_dir, stage_year=year)
                # D96 (V7): LP status of the stage with revoletion.debugmode, nothing otherwise.
                solver_stats = self._stage_solver_stats(resumed=checkpoint_dir is not None)
                if solver_stats is not None:
                    stage_result["solver_stats"] = solver_stats
                # v4.4: a crashed and repeated REVOL-E-TION run is on record, absent otherwise.
                if checkpoint_dir is None and getattr(self, "_last_revoletion_retries", None):
                    stage_result["revoletion_retries"] = list(self._last_revoletion_retries)
                # 3a. V6: closed energy balance of the stage from its full time series, before 3b
                # reduces or deletes the file (tandem.plan.invariant_checks). Checked in step 8.
                if stage_result.get("status") == "successful":
                    stage_result["energy_balance"] = self._stage_energy_balance(
                        result_dir, stage_scenario_path, year, resumed=checkpoint_dir is not None
                    )
                # 3b. D71 (7): reduced stage time series into <run>/results_timeseries/. Without
                # output.save_timeseries the full file, written for 3a only, is deleted.
                if getattr(self.config, "save_timeseries", False):
                    from .timeseries_export import export_stage

                    series = export_stage(result_dir, self.output_dir, year)
                    if series is not None:
                        stage_result["timeseries_file"] = series
                else:
                    for full in Path(result_dir).glob("*_results_ts.feather"):
                        full.unlink()

                # 4. Store results for next stage (explicit - no fragile detection).
                # fleet_size is the fixed real depot size; fleet_electrified is the
                # count of BET vehicles this stage (single-vehicle replacement).
                stage_result["fleet_size"] = self.config.calculate_fleet_size(year)
                stage_result["fleet_electrified"] = self.fleet_state.electrified_count()
                # D54: a stage without BET has no Fleet block (ScenarioBuilder._apply_fleet_state),
                # so the summary has no 'vehicles' row. Its fleet CAPEX is zero, not unknown.
                if (
                    stage_result["fleet_electrified"] == 0
                    and stage_result.get("capex_prj_fleet") is None
                    and stage_result.get("status") == "successful"
                ):
                    stage_result["capex_prj_fleet"] = 0.0
                # D37: trucks per electrification class, available and electrified, and the
                # share of driving days a class-3 truck would need an adapted tour on.
                # None when the classes are not computed (c2_backup other than 'strict').
                classes = self.fleet_state.class_report(stage_idx)
                if classes is not None:
                    stage_result["electrification_classes"] = classes
                if self._annual_km is not None:
                    stage_result.update(self._diesel_opex_for_stage(stage_idx, year, stage_result))
                elif getattr(self, "_ghg_quota_active", False):
                    # D122 (b): without the diesel term there is no TCO, the revenue is reported alone.
                    stage_result.update(self._ghg_quota_terms(stage_idx, year))
                # D58 (v2.0): one record per truck, so every result can be split by class later.
                stage_result.update(self._vehicle_fields_for_stage(stage_idx, year, stage_result))
                # D75 (a): CO2 headline Tank-to-Wheel plus grid, reported only.
                stage_result.update(self._co2_terms_for_stage(stage_result))
                # D71 (a): the stage's charging point park (tandem.plan.charging_points), also the
                # lower bound of the next stage's park (Invariant 2).
                park = getattr(self.scenario_builder, "last_charging_park", None)
                if park is not None:
                    stage_result["charging_park"] = park
                self.stage_results[year] = stage_result

                # 5. Print summary
                self._print_stage_summary(year, stage_result)

                # 5b. D123 (b): Scope 1 plus 2 budget, the LP cap and its check after the solve. Since
                # D126 (a) public charging is inside the LP limit, the check is a consistency check.
                budget = getattr(self.scenario_builder, "last_co2_budget", None)
                if budget is not None and stage_result.get("status") == "successful":
                    from .co2_accounting import check_ttw_grid_budget

                    stage_result.update(budget)
                    stage_result.update(check_ttw_grid_budget(stage_result, budget["co2_budget_limit_sim_kg"], year))
                    if stage_result["co2_budget_exceeded"]:
                        public_t = (stage_result["co2_budget_public_charging_sim_kg"] or 0.0) / 1000
                        detail = (
                            f"D126 CO2 budget consistency check failed in stage {year}: Scope 1 plus 2 "
                            f"{stage_result['co2_budget_ttw_grid_sim_kg'] / 1000:,.1f} t against the limit "
                            f"{budget['co2_budget_limit_sim_kg'] / 1000:,.1f} t per simulated period, although the "
                            f"LP constraint holds depot grid plus public charging ({public_t:,.1f} t) within "
                            f"{budget['co2_budget_lp_cap_sim_kg'] / 1000:,.1f} t. LP constraint and accounting "
                            "disagree (factor or energy of public charging), a defect. Run stopped."
                        )
                        print(f"\n\u274c {detail}")
                        self._print_trajectory_summary()
                        return {
                            "error": "co2_budget_inconsistent",
                            "error_detail": detail,
                            "infeasible_year": year,
                            "completed_stages": self.stage_results,
                            "total_stages": len(self.config.stages),
                        }

                # 6. Auto-baseline: use stage 1 actual CO2 as reference for pathway
                if self.config.emissions_auto_baseline and stage_idx == 0:
                    co2_actual = self._baseline_co2_kg(stage_result)
                    if co2_actual > 0:
                        self.config.emissions_base_limit_kg = co2_actual
                        print(f"  CO2 auto-baseline: {co2_actual / 1000:,.1f} t from stage 1")

                stage_elapsed = time.time() - stage_start
                stage_min, stage_sec = divmod(int(stage_elapsed), 60)
                print(f"  Stage {stage_idx + 1} completed in {stage_min}m {stage_sec}s")

                # 7. Stop on any stage that did not solve. A 'failed' stage carries no
                # sizes, so the next stage would silently restart from the template
                # and break Invariant 1 (inherited capacity).
                stage_status = stage_result.get("status")
                if stage_status != "successful":
                    total_elapsed = time.time() - total_start
                    total_hrs, remainder = divmod(int(total_elapsed), 3600)
                    total_min, total_sec = divmod(remainder, 60)
                    print(f"\nTotal runtime: {total_hrs}h {total_min}m {total_sec}s")
                    self._print_trajectory_summary()
                    self._print_infeasibility_diagnostic(year, stage_status)
                    return {
                        "error": "infeasible_stage" if stage_status == "infeasible" else "failed_stage",
                        "stage_status": stage_status,
                        "infeasible_year": year,
                        "completed_stages": self.stage_results,
                        "total_stages": len(self.config.stages),
                    }

                # 8. Hard chain checks (the internal project notes V6 and V2), only on a solved stage.
                # A violation raises an InvariantViolation, the run stops with the stage and values.
                self._check_stage_invariants(stage_idx, year, stage_result)

            except Co2BudgetInfeasible as e:
                # D123 (b): the fleet set's tailpipe alone exceeds the Scope 1 plus 2 limit, found
                # before the solve (expected for a diesel_only chain from 2030 on). Loud, not silent.
                print(f"\n\u274c {e}")
                self._print_trajectory_summary()
                return {
                    "error": "co2_budget_infeasible",
                    "error_detail": str(e),
                    "infeasible_year": year,
                    "completed_stages": self.stage_results,
                    "total_stages": len(self.config.stages),
                }
            except subprocess.TimeoutExpired as e:
                print(f"\n❌ ERROR: Stage {year} timed out after {e.timeout}s")
                raise
            except Exception as e:
                print(f"\n❌ ERROR in stage {year}: {e}")
                raise

        # D76 (a): vintage correction (D11) as a reported term, every stage solved by now.
        vintage = self._apply_vintage_correction()

        # Aggregate results across all stages
        aggregated = self.results_parser.aggregate_multi_stage_results(self.stage_results)
        aggregated["vintage_correction"] = vintage

        # Save final results
        self._save_results(aggregated)

        # Print trajectory and final summary
        total_elapsed = time.time() - total_start
        total_hrs, remainder = divmod(int(total_elapsed), 3600)
        total_min, total_sec = divmod(remainder, 60)
        print(f"\nTotal runtime: {total_hrs}h {total_min}m {total_sec}s")

        self._print_trajectory_summary()
        self._print_final_summary(aggregated)

        return aggregated

    def _generate_stage_scenario(self, year: int, stage_idx: int) -> Path:
        """
        Generate scenario CSV for a specific stage.

        Parameters:
        -----------
        year : int
            Stage year
        stage_idx : int
            Index in stages list (0-based)

        Returns:
        --------
        Path : Generated scenario file path
        """
        print("\nScenario setup:")

        # Get previous stage results (if not first stage)
        previous_results = None
        if stage_idx > 0:
            prev_year = self.config.stages[stage_idx - 1]
            previous_results = self.stage_results[prev_year]

        # Advance the single-vehicle fleet state: age every vehicle, apply
        # forced age-replacement, then electrify by priority up to this stage's target
        # on the configured pathway (only 'forced' - 100% by the final stage, C3 - is
        # implemented; see fleet_state.py and the internal decision log C2).
        pathway_type = self.config.fleet_replacement.pathway_type
        if pathway_type != "forced":
            raise NotImplementedError(
                f"fleet_replacement.pathway_type '{pathway_type}' is not implemented by this "
                "interim swap driver - only 'forced' (C3 baseline) is. 'economic' needs "
                "the endogenous decision of D8, 'policy' needs a sourced national "
                "mandate timeline. See the internal decision log C2."
            )
        target_electrified = forced_electrification_target(
            stage_index=stage_idx,
            num_stages=len(self.config.stages),
            reference_size=self.fleet_state.electrifiable_count,
        )
        self.fleet_state.advance_stage(stage_idx, target_electrified)
        electrified_vehicle_ids = self.fleet_state.electrified_vehicle_ids(stage_idx)
        print(
            f"  Fleet state: {len(electrified_vehicle_ids)}/{self.fleet_state.fleet_size} "
            f"BET (target {target_electrified})"
        )

        # Create stage scenario (stage_duration comes from config, not calculated)
        output_path = self.config.stage_scenarios_dir / f"scenario_stage_{year}.csv"
        self.scenario_builder.create_stage_scenario(
            stage_year=year,
            output_path=output_path,
            previous_stage_results=previous_results,
            scenario_column=self.scenario_column,
            electrified_vehicle_ids=electrified_vehicle_ids,
            co2_non_lp_sim_kg=self._co2_non_lp_sim_kg(stage_idx),  # D123 (b), None on 'depot_grid'
        )

        return output_path

    def _find_stage_checkpoint(self, year: int) -> Optional[Path]:
        """Only consulted when self.resume is True. See find_stage_checkpoint()."""
        return find_stage_checkpoint(self.revoletion_output_dir, year)

    def _run_revoletion(self, scenario_path: Path, year: int) -> Path:
        """
        Run REVOL-E-TION optimization.

        Parameters:
        -----------
        scenario_path : Path
            Scenario file for this stage
        year : int
            Stage year

        Returns:
        --------
        Path : Results directory (explicit - no guessing!)
        """
        print("\nRunning REVOL-E-TION...", end=" ", flush=True)

        # Build command for Upstream REVOL-E-TION (no --settings flag, that concept is
        # gone; --output/--input replace what settings.csv's path_output_data/
        # path_input_data used to redirect under an earlier REVOL-E-TION fork). --input points at
        # self.output_dir, not scenario_path.parent (the generated per-stage scenario
        # lives under <run>/stages/, but the timeseries/ files it references by
        # relative path are copied to <run>/timeseries/ by main.py).
        cmd = [
            sys.executable,  # Use current Python interpreter (from venv)
            "-m",
            "revoletion",
            "--scenario",
            str(scenario_path.absolute()),
            "--output",
            str(self.revoletion_output_dir.absolute()),
            "--input",
            str(self.output_dir.absolute()),
            # Skip the interactive HTML plot and its browser popup, and the detailed
            # per-timestep feather output: a sequential multi-stage run only reads
            # each stage's summary CSV, and popping up a browser window once per
            # stage is neither wanted nor appropriate for an unattended run.
            "--largescalemode",
            "True",
        ]
        # D96 (V7): with revoletion.debugmode the solver writes its log to stdout ('tee'), which is
        # the only place the LP status and tolerance appear. Debug mode also raises the log level
        # and writes an LP dump of the model before the solve, the model and the solve are the
        # same (tests/test_d96_revoletion_provenance_debugmode.py). Off by default, then the
        # command line is the one of every run before D96.
        debugmode = bool(getattr(self.config, "revoletion_debugmode", False))
        if debugmode:
            cmd += ["--debugmode", "True"]
        # D159: revoletion.solver, opt-in. Unset passes no flag, REVOL-E-TION keeps its default (Gurobi).
        solver = getattr(self.config, "revoletion_solver", None)
        if solver:
            cmd += ["--solver", solver]
        self._last_solver_stats = None

        # Working directory stays the repo root so that relative input paths inside
        # the generated scenario keep resolving the way REVOL-E-TION expects.
        # It is *not* what makes the revoletion import work: `python -m` prepends the
        # working directory to sys.path, and the repo root does not contain the
        # package. The install resolves it (src/revoletion/ is the package since D12),
        # and subprocess_env() additionally pins the child to the live src/ tree
        # (see revoletion_env.py).
        working_dir = Path.cwd()

        # v4.4: a crashed scenario (status 'failed') is solved again, up to REVOLETION_CRASH_RETRIES
        # times, with the same command in a fresh subprocess. The crashed folder stays for diagnosis
        # and is listed in _last_revoletion_retries. An LP verdict ('infeasible') is never repeated.
        self._last_revoletion_retries = []
        while True:
            result, result_dir = self._run_revoletion_once(cmd, working_dir, year)
            status, exception = revoletion_scenario_status(result_dir)
            if status != "failed" or len(self._last_revoletion_retries) >= REVOLETION_CRASH_RETRIES:
                break
            self._last_revoletion_retries.append({"result_dir": result_dir.name, "exception": exception})
            print(
                f"  ⚠️  REVOL-E-TION crashed in stage {year} ({exception[:200]}), folder {result_dir.name} "
                f"kept, solving the same stage again (retry {len(self._last_revoletion_retries)} of "
                f"{REVOLETION_CRASH_RETRIES})"
            )
            print("Running REVOL-E-TION...", end=" ", flush=True)

        if debugmode:
            self._last_solver_stats = self._record_solver_output(result_dir, result.stdout, result.stderr)

        return result_dir

    def _run_revoletion_once(self, cmd, working_dir: Path, year: int):
        """One REVOL-E-TION subprocess, (CompletedProcess, result folder). The folder is the one this
        call created; without exactly one new folder the newest one, as before v4.4."""
        before = {p.name for p in self.revoletion_output_dir.glob("*") if p.is_dir()}
        # Timeout: 60 minutes per stage (scaled fleets with 100+ vehicles take longer)
        result = subprocess.run(
            cmd,
            cwd=str(working_dir),
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
            env=self._revoletion_env(),
        )

        if result.returncode != 0:
            print("\n❌ REVOL-E-TION failed!")
            print(f"STDOUT:\n{result.stdout}")
            print(f"STDERR:\n{result.stderr}")
            raise RuntimeError(f"REVOL-E-TION optimization failed for year {year}")

        # Check stdout for debug messages (CO2 constraint, etc.)
        if "DEBUG" in result.stdout:
            print("\n  Debug output:")
            for line in result.stdout.split("\n"):
                if "DEBUG" in line or (line.strip().startswith("-") and "CO2" in line):
                    print(f"    {line}")

        print("✓")

        # Find results directory - now contained in our revoletion/ folder
        new = [p for p in self.revoletion_output_dir.glob("*") if p.is_dir() and p.name not in before]
        if len(new) == 1:
            return result, new[0]
        return result, self.results_parser.get_latest_result_dir(self.revoletion_output_dir)

    def _record_solver_output(self, result_dir: Path, stdout: Optional[str], stderr: Optional[str]) -> Dict:
        """D96 (V7): keep the captured solver output of a debug-mode stage as SOLVER_LOG_NAME in its
        result folder, parse problem class, tolerance and termination from it (solver_stats.py, the
        parser of the coupled search) and delete the LP dump unless revoletion.keep_lp_dump."""
        from .solver_stats import parse_solver_log

        text = (stdout or "") + "\n" + (stderr or "")
        Path(result_dir, SOLVER_LOG_NAME).write_text(text, encoding="utf-8")
        stats = parse_solver_log(text).to_dict()
        stats["solver_log"] = SOLVER_LOG_NAME
        dumps = sorted(Path(result_dir).glob("*_model.lp"))
        if not dumps:
            stats["lp_dump"] = "absent"
        elif getattr(self.config, "revoletion_keep_lp_dump", False):
            stats["lp_dump"] = "kept"
        else:
            for dump in dumps:
                dump.unlink()
            stats["lp_dump"] = "deleted"
        return stats

    def _stage_solver_stats(self, resumed: bool) -> Optional[Dict]:
        """D96 (V7): `solver_stats` of the stage just run, None without revoletion.debugmode (the
        stage JSON then stays as before). A stage taken from a checkpoint was not solved now and
        says so instead of carrying another stage's figures."""
        if not getattr(self.config, "revoletion_debugmode", False):
            return None
        if resumed:
            return {"captured": False, "note": "stage resumed from a checkpoint, not solved in this run"}
        return getattr(self, "_last_solver_stats", None)

    def _revoletion_env(self) -> Dict:
        """subprocess_env(), plus the sixth REVOL-E-TION adaptation's switch (D71 (7)). Set for
        every stage since v3.3: the V6 energy balance is computed from the full stage time series
        (_stage_energy_balance). Without output.save_timeseries the file is deleted right after."""
        from .timeseries_export import ENV_FLAG

        env = subprocess_env()
        env[ENV_FLAG] = "1"
        return env

    def _stage_energy_balance(self, result_dir: Path, scenario_path: Path, year: int, resumed: bool = False) -> Dict:
        """V6: closed energy balance of a solved stage from REVOL-E-TION's full result time series
        (tandem.plan.invariant_checks.stage_energy_balance), written into the stage JSON as
        `energy_balance`. A stage resumed from a checkpoint whose time series is already gone is
        marked unavailable, a fresh stage without the file is an error."""
        from .invariant_checks import EnergyBalanceError, read_result_timeseries, stage_energy_balance, top_level_blocks

        hits = sorted(Path(result_dir).glob("*_results_ts.feather"))
        if not hits:
            if resumed:
                return {
                    "status": "unavailable",
                    "reason": "stage resumed from a checkpoint whose time series was already removed",
                }
            raise EnergyBalanceError(
                f"V6: stage {year} wrote no *_results_ts.feather in {result_dir}, the energy balance "
                "cannot be computed (REVOLETION_SAVE_TIMESERIES not honoured?)"
            )
        balance = stage_energy_balance(read_result_timeseries(hits[-1]), top_level_blocks(scenario_path))
        print(f"  Energy balance (V6): relative residual {balance['residual_rel']:.1e}")
        return balance

    def _check_stage_invariants(self, stage_idx: int, year: int, stage_result: Dict) -> None:
        """V6 (energy balance of this stage) and V2 (no capacity below the previous stage),
        tandem.plan.invariant_checks. Raises an InvariantViolation on a violation."""
        from .invariant_checks import check_capacity_monotonic, check_energy_balance

        check_energy_balance(year, stage_result.get("energy_balance"))
        if stage_idx > 0:
            prev_year = self.config.stages[stage_idx - 1]
            check_capacity_monotonic(prev_year, self.stage_results[prev_year], year, stage_result)

    def _print_stage_summary(self, year: int, results: Dict):
        """Print compact summary of stage results."""
        print("\nResults:")

        # Handle infeasible scenarios
        if results.get("status") == "infeasible":
            print("  ❌ INFEASIBLE - no solution found!")
            return

        # Financials on one line
        npv_disc = results.get("npv_discounted") or 0
        capex = results.get("capex_prj") or 0
        opex = results.get("opex_prj") or 0
        print(f"  NPV (disc.): €{npv_disc:,.0f}  |  CAPEX: €{capex:,.0f}  |  OPEX: €{opex:,.0f}")

        # Investments - compact single line per tech with new capacity shown
        invest_parts = []
        for block_cfg in self.config.investable_blocks:
            # Grid uses special keys (bidirectional: g2s/s2g)
            if block_cfg.name == "grid":
                total = results.get("grid_size_g2s", 0) or 0
                new = results.get("grid_size_g2s_invest", 0) or 0
            else:
                total = results.get(f"{block_cfg.name}_size_total", 0) or 0
                new = results.get(f"{block_cfg.name}_size_invest", 0) or 0

            if total > 0:
                unit = get_unit(block_cfg.name)
                if unit in ["kW", "kWh", "kWp"]:
                    new_str = f" (+{new / 1000:.1f})" if new > 0 else ""
                    invest_parts.append(f"{block_cfg.name.upper()} {total / 1000:.1f} {unit}{new_str}")
                elif unit == "vehicles":
                    new_str = f" (+{int(new)})" if new > 0 else ""
                    invest_parts.append(f"{block_cfg.name} {int(total):,} {unit}{new_str}")
                else:
                    new_str = f" (+{new:.0f})" if new > 0 else ""
                    invest_parts.append(f"{block_cfg.name} {total:.0f} {unit}{new_str}")

        if invest_parts:
            print(f"  {' | '.join(invest_parts)}")

        # CO2
        co2 = results.get("co2_sim_kg") or 0
        if co2 > 0:
            print(f"  CO2: {co2 / 1000:,.1f} t")

        # Check for binding constraints
        self._print_binding_constraints(year, results)

    def _print_binding_constraints(self, year: int, results: Dict):
        """Print diagnostics for binding constraints."""
        binding = []

        # Check invest_max constraint
        capex = results.get("capex_prj") or 0
        invest_max = results.get("invest_max")
        if invest_max is None:
            # Try to get from scenario file
            invest_max = self._get_stage_invest_max(year)

        if invest_max and capex > 0:
            utilization = capex / invest_max
            if utilization >= 0.99:  # Within 1% of limit
                binding.append(f"invest_max: €{capex:,.0f} / €{invest_max:,.0f} (100% utilized)")
            elif utilization >= 0.90:
                binding.append(f"invest_max: €{capex:,.0f} / €{invest_max:,.0f} ({utilization * 100:.0f}% utilized)")

        # Check CO2 constraint
        co2_actual = results.get("co2_sim_kg") or 0
        co2_limit = results.get("co2_limit_kg")
        if co2_limit is None:
            co2_limit = self.config.calculate_co2_limit(year)

        if co2_limit and co2_limit < 999999999 and co2_actual > 0:
            co2_utilization = co2_actual / co2_limit
            if co2_utilization >= 0.99:  # Within 1% of limit
                binding.append(f"CO2 limit: {co2_actual / 1000:,.1f} / {co2_limit / 1000:,.1f} t (100% utilized)")
            elif co2_utilization >= 0.90:
                binding.append(
                    f"CO2 limit: {co2_actual / 1000:,.1f} / {co2_limit / 1000:,.1f} t "
                    f"({co2_utilization * 100:.0f}% utilized)"
                )

        # Print binding constraints
        if binding:
            print(f"  ⚠️  Binding: {' | '.join(binding)}")

    def _get_stage_invest_max(self, year: int) -> Optional[float]:
        """invest_max of the stage scenario file, None when there is no limit.

        Since D44 B4 (a) TANDEM sets no investment budget, the row passes through from the
        template and is normally empty (REVOL-E-TION reads that as no limit). Only a template
        with an explicit value still gets the binding report. Empty, 'None' and NaN all mean
        no limit, never a number.
        """
        import math

        stage_scenario_path = self.config.stage_scenarios_dir / f"scenario_stage_{year}.csv"
        if stage_scenario_path.exists():
            import pandas as pd

            df = pd.read_csv(stage_scenario_path, dtype=str, keep_default_na=False)
            mask = (df["block"] == "scenario") & (df["key"] == "invest_max")
            if mask.any():
                # Find the scenario column (not 'block', 'key', 'unit', 'info')
                scenario_cols = [c for c in df.columns if c not in ["block", "key", "unit", "info"]]
                if scenario_cols:
                    val = df.loc[mask, scenario_cols[0]].values[0]
                    try:
                        val = float(val)
                    except (ValueError, TypeError):
                        return None
                    return val if math.isfinite(val) else None
        return None

    @staticmethod
    def _fmt_compact(val, unit, width=10):
        """Format value compactly: use k/M suffixes for large numbers."""
        w = width - 1  # reserve 1 char for suffix (M/k)
        if unit == "€":
            if abs(val) >= 1_000_000:
                return f"{val / 1_000_000:>{w}.2f}M"
            elif abs(val) >= 1_000:
                return f"{val / 1_000:>{w}.1f}k"
            else:
                return f"{val:>{width},.0f}"
        elif unit in ["kW", "kWh", "kWp"]:
            return f"{val:>{width}.1f}"
        elif unit == "kg":  # CO2 in tons (pre-divided by 1000)
            return f"{val:>{width},.0f}"
        elif unit == "veh":
            return f"{int(val):>{width},}"
        else:
            return f"{val:>{width},.0f}"

    def _get_base_values(self) -> dict:
        """Extract initial config values from template scenario for Base column."""
        df = self.scenario_builder.template
        column = self.scenario_column or [c for c in df.columns if c not in ["block", "key"]][0]

        def get_val(block, key):
            mask = (df["block"] == block) & (df["key"] == key)
            if mask.any():
                v = df.loc[mask, column].values[0]
                try:
                    return float(v)
                except (ValueError, TypeError):
                    return 0
            return 0

        return {
            "fleet_size": get_val("bev", "num"),
            "pv_existing": get_val("pv", "size_existing") / 1000,  # kWp
            "ess_existing": get_val("ess", "size_existing") / 1000,  # kWh
            "grid_existing": get_val("grid", "size_g2s_existing") / 1000,  # kW
        }

    def _print_trajectory_summary(self):
        """Print compact trajectory of key metrics across all completed stages."""
        if len(self.stage_results) < 1:
            return

        years = sorted(self.stage_results.keys())
        col_w = 10  # column width
        base = self._get_base_values()

        # Build separator line: ─ for spaces, ┼ for │
        # Header pattern: {label:<15} │ {base:>col_w} │ {y1:>col_w} │ ...
        # Separator:       ───...───── ┼ ───...────── ┼ ───...──────
        sep = "─" * 15 + "─┼─" + "─" * col_w + ("─┼─" + "─" * col_w) * len(years)
        table_w = len(sep)

        print(f"\n{'─' * table_w}")
        if len(years) == 1:
            print(f"TRAJECTORY: {years[0]} (baseline)")
        else:
            print(f"TRAJECTORY: {years[0]} → {years[-1]}")
        print(f"{'─' * table_w}")

        # Header with Base column
        header = f"{'Metric':<15} │ {'Base':>{col_w}}"
        for year in years:
            header += f" │ {year:>{col_w}}"
        print(header)
        print(sep)

        # Infrastructure rows: total + (invested)
        infra_metrics = [
            ("fleet_size", "Fleet (veh)", "veh", 1, None, "fleet_size"),
            ("fleet_electrified", "Fleet BET (veh)", "veh", 1, None, None),
            ("pv_size_total", "PV total", "kWp", 1000, "pv_size_invest", "pv_existing"),
            ("ess_size_total", "ESS total", "kWh", 1000, "ess_size_invest", "ess_existing"),
            ("grid_size_g2s", "Grid total", "kW", 1000, "grid_size_g2s_invest", "grid_existing"),
        ]

        for key, label, unit, divisor, invest_key, base_key in infra_metrics:
            # Total row
            base_val = base.get(base_key, 0) or 0
            row = f"{label:<15} │ {self._fmt_compact(base_val, unit)}"
            for year in years:
                val = (self.stage_results[year].get(key, 0) or 0) / divisor
                row += f" │ {self._fmt_compact(val, unit)}"
            print(row)

            # Invested sub-row (if applicable)
            if invest_key:
                has_invest = any((self.stage_results[y].get(invest_key, 0) or 0) > 0 for y in years)
                if has_invest:
                    row = f"{'  (+invested)':<15} │ {'':>{col_w}}"
                    for year in years:
                        inv = (self.stage_results[year].get(invest_key, 0) or 0) / divisor
                        if inv > 0:
                            row += f" │ {self._fmt_compact(inv, unit)}"
                        else:
                            row += f" │ {'':>{col_w}}"
                    print(row)

        # Separator
        print(sep)

        # Financial/emissions metrics
        fin_metrics = [
            ("npv_discounted", "NPV disc (€)", "€", 1),
            ("capex_prj", "CAPEX (€)", "€", 1),
            ("opex_prj", "OPEX (€)", "€", 1),
            ("co2_sim_kg", "CO2 (t)", "kg", 1000),
        ]

        for key, label, unit, divisor in fin_metrics:
            if not any(self.stage_results[y].get(key) for y in years):
                continue
            row = f"{label:<15} │ {'':>{col_w}}"
            for year in years:
                val = (self.stage_results[year].get(key, 0) or 0) / divisor
                cell = self._fmt_compact(val, unit)
                row += f" │ {cell}"
            print(row)

        print(f"{'─' * table_w}\n")

    def _print_infeasibility_diagnostic(self, year: int, status: str = "infeasible"):
        """Print diagnostic information for a stage that did not solve."""
        print(f"\n{'=' * 80}")
        print(f"❌ MULTI-STAGE OPTIMIZATION STOPPED - STAGE STATUS {str(status).upper()}")
        print(f"{'=' * 80}")
        print(f"Stage {year} has status '{status}' - no usable solution.")
        print("\nNote: REVOL-E-TION reports Gurobi's INF_OR_UNBD as 'infeasible'. If only")
        print("cost parameters changed against a feasible run, the LP is most likely")
        print("UNBOUNDED (e.g. PV plus grid expansion for unlimited feed-in). Confirm by")
        print("re-solving the stage with Gurobi DualReductions=0.")
        print("\nPossible causes:")
        print("  • CO2 constraint too tight for available technologies")
        print("  • Insufficient capacity inherited from previous stage")
        print("  • Conflicting constraints (e.g., demand > max grid + PV + ESS)")
        print("\nSuggestions:")

        # Config-driven suggestions
        co2_limit = self.config.calculate_co2_limit(year)
        print(f"  • Increase CO2 limit (current: {co2_limit / 1000:.0f} t)")
        electrified = self.fleet_state.electrified_count()
        print(
            f"  • Reduce electrified fleet target (current: {electrified}/{self.fleet_state.fleet_size} BET at {year})"
        )
        print("  • Relax technology cost constraints")
        print("  • Check scenario constraints in template CSV")

        print(f"\nCompleted stages: {list(self.stage_results.keys())}")
        print(f"{'=' * 80}\n")

    def _print_final_summary(self, aggregated: Dict):
        """Print final multi-stage summary."""
        print(f"{'=' * 80}")
        print("MULTI-STAGE OPTIMIZATION COMPLETE")
        print(f"{'=' * 80}")
        print(f"Total NPV (discounted): €{aggregated['total_npv']:,.0f}")
        print(f"Total CAPEX: €{aggregated['total_capex']:,.0f}")
        print(f"  of which depot energy system (pv+ess+grid+core+dem): €{aggregated['total_capex_depot']:,.0f}")
        print(f"  of which vehicle fleet: €{aggregated['total_capex_fleet']:,.0f}")

        # Fleet electrification trajectory (fixed fleet size, BET share grows)
        years = sorted(self.stage_results.keys())
        fleet_size = self.config.calculate_fleet_size(years[0])
        base_electrified = self.stage_results[years[0]].get("fleet_electrified", 0)
        final_electrified = self.stage_results[years[-1]].get("fleet_electrified", 0)
        print(
            f"Fleet: {fleet_size} vehicles (fixed), BET {base_electrified} → "
            f"{final_electrified} ({years[0]}→{years[-1]})"
        )

        print(f"{'=' * 80}\n")

    def _save_results(self, aggregated: Dict):
        """Save aggregated results to JSON and CSV."""
        # Save full results as JSON
        json_path = self.output_dir / "multi_stage_results.json"
        with open(json_path, "w") as f:
            json.dump(aggregated["stage_results"], f, indent=2, default=str)
        print(f"\n✓ Results saved to: {_shown(json_path)}")

        # Save investment timeline as CSV
        csv_path = self.output_dir / "investment_timeline.csv"
        aggregated["investment_timeline"].to_csv(csv_path, index=False)
        print(f"✓ Timeline saved to: {_shown(csv_path)}")
