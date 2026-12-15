"""Global optimum (GO) prototype: one LP of the depot energy system over all stages, decision D1 (c).

Purpose and scope (prototype, the internal project notes)
---------------------------------------------------
One linear programme over all six stages (2025 to 2050) for the depot energy system only.
The fleet path (which truck is a BET in which stage) and every load profile are taken as fixed
from a finished myopic reference run, e.g. ``runs/depot_a_base``. The decision variables
shared across stages are the expansions of the investable sizes of the depot energy system
(PV, stationary storage, grid connection, AC/DC core). Charging infrastructure is one charge
point per BET at template power in REVOL-E-TION, so it is fixed by the fleet path and carries
no decision here (see the internal project notes).

Architecture
------------
REVOL-E-TION is not modified and not re-implemented. For every stage this module

1. regenerates the stage scenario of the reference run with the production ScenarioBuilder
   (``SequentialStageOptimizer._generate_stage_scenario`` fed with the reference results), and
   checks it against the scenario file the reference run wrote,
2. resets the stage-linked preexisting sizes to the first-stage values (the GO decides them),
3. builds REVOL-E-TION's own single-period oemof model for that stage (``Scenario`` plus
   ``OemofEnergySystemConstructor``, including REVOL-E-TION's custom constraints).

The six stage models become sub-blocks of one Pyomo model. Per investable size ``c`` and stage
``w`` a new variable ``new[c, w] >= 0`` is added and the stage model's own investment variable
is tied to the cumulative expansion, ``invest_w[c] = prior[c] + sum_{v <= w} new[c, v]``. That
is capacity monotonicity (invariant 2) and stage linking (invariant 1) in one equation.

Objective, all in EUR on the base year (invariant 4):

* operation of stage ``w``: the stage model's objective minus its investment term, times the
  discount factor of the stage year. REVOL-E-TION already scales operation to the five years of
  the stage and discounts it to the stage start (``compensate_sim_prj``), so the stage year
  factor is the only thing added, the same convention as ``npv_discounted`` of the chain.
* capex of ``new[c, v]``: REVOL-E-TION's own ``CapexEvaluator`` for the expansion, evaluated
  over the project from the stage year ``v`` to the horizon end instead of over one stage, i.e.
  with replacements every ``ls`` years and the linear residual value at the horizon
  (invariant 3), then discounted from ``v`` to the base year.
* maintenance of the cumulative expansion in stage ``w``: REVOL-E-TION's ``spec_ep`` of the
  ``MntexEvaluator`` of stage ``w`` (five years, discounted to the stage start) times the
  discount factor of ``w``.

With one stage and the horizon end at the stage end the objective is identical to the one
REVOL-E-TION optimises for that stage, which is what the consistency test checks. The myopic
chain is the same construction solved stage by stage, each with its own stage end as horizon
and the previous stages' expansions as a lower bound.

Entry point: ``python -m tandem.plan.global_optimum --help``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import pyomo.environ as po

from .residual import discount_factor

LOGGER = logging.getLogger(__name__)

# Result fields of multi_stage_results.json that carry the myopic expansion per stage, keyed
# like SizeKey below. s2g follows g2s through REVOL-E-TION's "equal" invest setting.
REFERENCE_EXPANSION_FIELDS = {
    ("pv", "block"): "pv_size_invest",
    ("ess", "storage"): "ess_size_invest",
    ("grid", "g2s"): "grid_size_g2s_invest",
}

SizeKey = Tuple[str, str]  # (block name, size name), e.g. ("pv", "block")


# ---------------------------------------------------------------------------------------------
# Inputs: regenerate the reference run's stage scenarios
# ---------------------------------------------------------------------------------------------


@dataclass
class ReferenceRun:
    """What a finished myopic run folder provides to the GO prototype."""

    folder: Path
    config_files: List[Path]
    template: Path
    template_sha256: Optional[str]
    results: Dict[str, dict]
    removed_hashes: Dict[str, str]
    run_id: Optional[str] = None  # the reference's own run ID, for the GO manifest

    @staticmethod
    def read_run_id(folder: Path, run_md: str) -> Optional[str]:
        """Run ID of the reference: its manifest.yaml if present, else the RUN.md title line
        that run_variant.py writes ("# <run id>"). None when neither names one."""
        manifest = folder / "manifest.yaml"
        if manifest.is_file():
            import yaml

            run_id = (yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}).get("run_id")
            if run_id:
                return str(run_id)
        m = re.match(r"#\s+(\S+)\s*$", run_md.splitlines()[0]) if run_md.strip() else None
        return m.group(1) if m else None

    @classmethod
    def load(cls, folder: Path, repo_root: Path) -> "ReferenceRun":
        """Load a finished myopic run folder into a ReferenceRun.

        Reads the config chain (config_<i>_*.yaml in chain order), the input template and its SHA-256 from RUN.md,
        multi_stage_results.json and, if present, the removed telematics hashes of REMOVED_TELEMATICS.md. Raises
        FileNotFoundError without a config chain and ValueError if RUN.md names no template with SHA-256.
        """
        folder = Path(folder).resolve()
        # main.py copies every config of the chain as config_<i>_<name>.yaml, in chain order.
        indexed = []
        for p in folder.glob("config_*_*.yaml"):
            m = re.match(r"config_(\d+)_", p.name)
            if m:
                indexed.append((int(m.group(1)), p))
        if not indexed:
            raise FileNotFoundError(f"No config_<i>_*.yaml chain in {folder}")
        config_files = [p for _, p in sorted(indexed)]

        run_md = (folder / "RUN.md").read_text(encoding="utf-8")
        template_match = re.search(r"- `(data/[^`]+\.csv)`\s*\n\s*- SHA-256 `([0-9a-f]{64})`", run_md)
        if template_match is None:
            raise ValueError(f"RUN.md of {folder} names no input template with SHA-256")
        template = (repo_root / template_match.group(1)).resolve()
        template_sha = template_match.group(2)

        results = json.loads((folder / "multi_stage_results.json").read_text(encoding="utf-8"))

        removed = {}
        removed_md = folder / "REMOVED_TELEMATICS.md"
        if removed_md.is_file():
            for name, digest in re.findall(
                r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", removed_md.read_text(encoding="utf-8")
            ):
                removed[name] = digest
        return cls(
            folder, config_files, template, template_sha, results, removed, run_id=cls.read_run_id(folder, run_md)
        )

    def reference_stage_csv(self, year: int) -> Path:
        """Return the scenario CSV the reference run wrote for stage ``year`` (the last match if several)."""
        hits = sorted(self.folder.glob(f"revoletion/*_scenario_stage_{year}/scenario_stage_{year}.csv"))
        if not hits:
            raise FileNotFoundError(f"Reference run has no scenario file for stage {year}")
        return hits[-1]

    def myopic_expansion(self, year: int) -> Dict[SizeKey, float]:
        """Expansion the myopic chain decided in ``year`` (W or Wh), from the result JSON."""
        stage = self.results[str(year)]
        out = {}
        for key, name in REFERENCE_EXPANSION_FIELDS.items():
            value = stage.get(name)
            if value is None:
                raise KeyError(f"Reference result {year} has no field {name}")
            out[key] = float(value)
        out[("grid", "s2g")] = out[("grid", "g2s")]
        return out


def _sha256_normalised(path: Path) -> str:
    """SHA-256 with CRLF folded to LF, so a log written on Windows hashes like one from the VM."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _normalised_scenario_lines(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    # The stage writer joins the log path with os.sep, so a Windows build writes a backslash.
    return [line.replace("\\", "/") for line in text.strip().split("\n")]


def regenerate_reference_stages(reference: ReferenceRun, workdir: Path, verify: bool = True) -> Dict[int, Path]:
    """Rebuild the reference run's stage scenarios and stage logs in ``workdir``.

    Uses the production path unchanged: the config chain of the run, its template, and
    ``SequentialStageOptimizer._generate_stage_scenario`` with the reference results as the
    previous stage results. With ``verify`` every stage scenario must equal the reference file
    and every stage log must hash like the record in REMOVED_TELEMATICS.md.
    """
    from .config_loader import MultiStageConfig
    from .sequential_optimizer import SequentialStageOptimizer

    if reference.template_sha256 is not None and verify:
        actual = hashlib.sha256(reference.template.read_bytes()).hexdigest()
        if actual != reference.template_sha256:
            raise ValueError(
                f"Template {reference.template} changed since the reference run "
                f"(SHA-256 {actual} != {reference.template_sha256})"
            )

    config = MultiStageConfig.from_yaml_chain([str(p) for p in reference.config_files])
    workdir.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        optimizer = SequentialStageOptimizer(
            config=config, template_scenario_path=reference.template, output_dir=workdir
        )
        stage_files: Dict[int, Path] = {}
        for idx, year in enumerate(config.stages):
            if idx > 0:
                prev = config.stages[idx - 1]
                optimizer.stage_results[prev] = reference.results[str(prev)]
            stage_files[year] = optimizer._generate_stage_scenario(year=year, stage_idx=idx)
    # The optimizer creates an empty revoletion/ output folder, the GO does not use it.
    with contextlib.suppress(OSError):
        (workdir / "revoletion").rmdir()

    if verify:
        for year, path in stage_files.items():
            if _normalised_scenario_lines(path) != _normalised_scenario_lines(reference.reference_stage_csv(year)):
                raise ValueError(f"Regenerated stage scenario {year} differs from the reference run")
            log = workdir / "stages" / f"bev_log_stage_{year}.csv"
            expected = reference.removed_hashes.get(f"bev_log_stage_{year}.csv")
            if expected is not None and _sha256_normalised(log) != expected:
                raise ValueError(f"Regenerated stage log {year} differs from the reference run's hash")

    _copy_referenced_timeseries(reference.template, stage_files.values(), workdir)
    return stage_files


def _copy_referenced_timeseries(template: Path, scenario_files: Iterable[Path], workdir: Path) -> None:
    """Copy the timeseries files the stage scenarios reference into ``workdir/timeseries``.

    Only the referenced ones, not the whole folder as main.py does (Depot B carries ~350 MB)."""
    src_dir = template.parent.parent / "timeseries"
    referenced = set()
    for path in scenario_files:
        for value in pd.read_csv(path, dtype=str, keep_default_na=False).iloc[:, 2]:
            value = value.replace("\\", "/")
            if value.startswith("timeseries/"):
                referenced.add(value.split("/", 1)[1])
    dst_dir = workdir / "timeseries"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(referenced):
        candidates = [src_dir / name, src_dir / f"{name}.csv"]
        src = next((c for c in candidates if c.is_file()), None)
        if src is None:
            raise FileNotFoundError(f"Referenced timeseries {name} not found in {src_dir}")
        shutil.copy2(src, dst_dir / src.name)


def write_go_stage_scenarios(
    stage_files: Dict[int, Path],
    out_dir: Path,
    sim_duration_days: Optional[float] = None,
) -> Dict[int, Path]:
    """GO variant of the stage scenarios: stage-linked sizes back to the first stage's values.

    Every ``size_*_preexisting`` row takes its first-stage value, so each stage model starts
    from the same existing capacity and the GO decides all expansion. Rows that do not change
    across stages (e.g. the vehicle battery) are unaffected. ``sim_duration_days`` shortens the
    representative period for test and timing runs only. Without it the configured value
    stays, as invariant 5 requires.
    """
    years = sorted(stage_files)
    first = pd.read_csv(stage_files[years[0]], keep_default_na=False, dtype=str)
    column = [c for c in first.columns if c not in ("block", "key")][0]
    pre_mask = first["key"].str.match(r"^size_.*_preexisting$")
    first_values = first.loc[pre_mask, ["block", "key", column]].set_index(["block", "key"])[column]

    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for year in years:
        df = pd.read_csv(stage_files[year], keep_default_na=False, dtype=str)
        for (block, key), value in first_values.items():
            row = (df["block"] == block) & (df["key"] == key)
            df.loc[row, column] = value
        if sim_duration_days is not None:
            row = (df["block"] == "scenario") & (df["key"] == "sim_duration")
            df.loc[row, column] = str(sim_duration_days)
        df[column] = df[column].str.replace("\\", "/", regex=False)
        path = out_dir / f"scenario_go_stage_{year}.csv"
        df.to_csv(path, index=False)
        written[year] = path
    return written


# ---------------------------------------------------------------------------------------------
# Stage models: REVOL-E-TION's own single-period oemof model per stage
# ---------------------------------------------------------------------------------------------


@dataclass
class LinkedSize:
    """One investable size of one stage model and the Pyomo variable behind it."""

    key: SizeKey
    var: object  # pyomo VarData of the stage model's invest variable
    ep_costs: float  # what REVOL-E-TION charges per unit in the stage objective
    capex: object  # revoletion CapexEvaluator of the size's POI
    mntex: Optional[object]  # revoletion MntexEvaluator, may be None
    upper: Optional[float]  # expansion limit of the stage model (None: unbounded)


@dataclass
class StageModel:
    """One stage of the GO problem: its scenario, the oemof model, the linked sizes and build statistics."""

    year: int
    scenario: object  # revoletion Scenario
    model: object  # oemof.solph.Model, REVOL-E-TION constraints applied
    context: object  # OemofEnergySystemContext
    sizes: Dict[SizeKey, LinkedSize]
    build_seconds: float
    n_timesteps: int

    @property
    def wacc(self) -> float:
        """Discount rate of the stage scenario."""
        return float(self.scenario.eco_params.discount_rate)

    @property
    def stage_duration(self) -> int:
        """Stage duration in years (project duration of the stage scenario)."""
        return int(self.scenario.eco_params.prj_duration_yrs)


def build_stage_model(
    year: int,
    scenario_csv: Path,
    input_dir: Path,
    output_dir: Path,
    cost_eps: Optional[float] = None,
    storage_reward_eps: Optional[float] = None,
) -> StageModel:
    """Build REVOL-E-TION's single-period oemof model for one stage, without solving it."""
    from revoletion import blocks, scenario as scn, simulation
    from revoletion.optimization.oemof_backend._oemof_energy_system_constructor import (
        OemofEnergySystemConstructor,
    )

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = scn.SimulationPaths.from_plain_paths(scenario=scenario_csv, input=input_dir, output=output_dir)
    scenario = scn.Scenario.create_from_file(paths, scn.ScenarioSettings(largescalemode=True))
    if scenario.strategy != "go" or scenario.nhorizons != 1:
        raise ValueError(f"Stage {year}: the GO prototype needs strategy 'go' with one horizon")

    horizon = simulation.PredictionHorizon(
        index=0, scenario=scenario, settings=simulation.SimulationSettings(), logger=scenario.logger
    ).ph
    context = OemofEnergySystemConstructor.create_oemof_energy_system(
        scenario,
        horizon,
        scenario.cost_eps if cost_eps is None else cost_eps,
        scenario.logger,
        scenario.storage_reward_eps if storage_reward_eps is None else storage_reward_eps,
    )
    model = context.build_oemof_model()
    sizes = _collect_linked_sizes(scenario, context, model, blocks)
    return StageModel(
        year=year,
        scenario=scenario,
        model=model,
        context=context,
        sizes=sizes,
        build_seconds=time.perf_counter() - t0,
        n_timesteps=len(horizon.dti),
    )


def _collect_linked_sizes(scenario, context, model, blocks) -> Dict[SizeKey, LinkedSize]:
    """Every investable size of the depot energy system, mapped like REVOL-E-TION's
    ``OemofOptimizationResult.get_expansion``. Fleet units are excluded: their battery is
    fixed by the fleet path and their blocks differ from stage to stage."""
    mapping: List[Tuple[object, str, Tuple[str, Optional[str]]]] = []
    for block in scenario.block_registry.get("TopLevelBlock", {}).values():
        if isinstance(block, blocks.SystemCore):
            mapping += [(block, "acdc", ("ac", "acdc")), (block, "dcac", ("dc", "dcac"))]
        elif isinstance(block, blocks.RenewableSource):
            mapping.append((block, "block", ("src", "bus")))
        elif isinstance(block, blocks.ControllableSource):
            mapping.append((block, "block", ("src", "bus-connected")))
        elif isinstance(block, blocks.GridConnection):
            mapping += [(block, "g2s", ("bus", "outflow")), (block, "s2g", ("inflow", "bus"))]
        elif isinstance(block, blocks.StationaryBattery):
            mapping.append((block, "storage", ("storage", None)))

    sizes: Dict[SizeKey, LinkedSize] = {}
    for block, size_name, (src_label, dst_label) in mapping:
        src = context.get_component(block, src_label)
        if dst_label is None:  # storage capacity
            investment = src.investment
            var = model.GenericInvestmentStorageBlock.invest[src, 0]
        else:
            dst = context.get_component(block, dst_label)
            investment = model.flows[src, dst].investment
            var = model.InvestmentFlowBlock.invest[src, dst, 0]
        poi = block.pois[size_name]
        upper = investment.maximum[0]
        sizes[(block.name, size_name)] = LinkedSize(
            key=(block.name, size_name),
            var=var,
            ep_costs=float(investment.ep_costs[0]),
            capex=poi.capex,
            mntex=poi.mntex,
            upper=None if upper is None or upper == float("inf") else float(upper),
        )
    return sizes


# ---------------------------------------------------------------------------------------------
# Cost coefficients, all with REVOL-E-TION's own evaluators
# ---------------------------------------------------------------------------------------------


def capex_coefficient(size: LinkedSize, eco_params, project_years: int) -> float:
    """Present value at the investment year of one unit of expansion held to the horizon.

    REVOL-E-TION's ``CapexEvaluator`` of the size, re-evaluated over ``project_years`` instead
    of the stage duration: replacements every ``ls`` years, linear residual at the end, cost
    change ratio ``ccr``, all as REVOL-E-TION does within one scenario."""
    from revoletion.economics.evaluators import CapexEvaluator

    if size.capex is None:
        return 0.0
    eco = dataclasses.replace(eco_params, prj_duration_yrs=int(project_years))
    cap = size.capex
    evaluator = CapexEvaluator(
        name=f"go_{cap.name}",
        eco=eco,
        spec=cap.spec,
        fix=0.0,
        consider_preexisting=cap.consider_preexisting,
        ls=cap.ls,
        age_preexisting=cap.age_preexisting,
        ccr=cap.ccr,
        residual_at_ls=cap.residual_at_ls,
    )
    return float(evaluator.spec_ep)


def mntex_coefficient(size: LinkedSize) -> float:
    """REVOL-E-TION's equivalent present maintenance per unit over one stage, at the stage start."""
    return 0.0 if size.mntex is None else float(size.mntex.spec_ep)


# ---------------------------------------------------------------------------------------------
# The coupled model
# ---------------------------------------------------------------------------------------------


@dataclass
class GoProblem:
    """Stage models coupled through shared expansion variables.

    ``horizon_end`` is the year the residual value is taken in, by default the last stage year
    plus its duration. ``prior`` is expansion above the stage files' preexisting sizes that is
    already in place before the first stage of this problem (used by the myopic chain).
    ``fixed_new`` fixes the expansion per stage, to evaluate a given path in GO accounting.
    """

    stages: List[StageModel]
    base_year: int
    horizon_end: Optional[int] = None
    prior: Dict[SizeKey, float] = field(default_factory=dict)
    fixed_new: Optional[Dict[int, Dict[SizeKey, float]]] = None
    model: Optional[po.ConcreteModel] = None
    coefficients: Dict[str, Dict] = field(default_factory=dict)
    _operation_by_stage: Dict[int, object] = field(default_factory=dict, repr=False)

    def build(self) -> po.ConcreteModel:
        """Build the coupled Pyomo model over all stages and return it.

        Adds the expansion variables ``new[size, stage]``, the linking constraint per size and stage, and the objective
        of discounted operation, capex and maintenance. All stages must share one WACC, else ValueError.
        """
        stages = sorted(self.stages, key=lambda s: s.year)
        self.stages = stages
        if self.horizon_end is None:
            self.horizon_end = stages[-1].year + stages[-1].stage_duration
        wacc = stages[0].wacc
        if any(abs(s.wacc - wacc) > 1e-12 for s in stages):
            raise ValueError("All stages must use the same WACC")
        keys = sorted(set.intersection(*(set(s.sizes) for s in stages)))

        m = po.ConcreteModel(name="tandem_global_optimum")
        m.STAGES = po.Set(initialize=[s.year for s in stages], ordered=True)
        m.SIZES = po.Set(initialize=keys, dimen=2, ordered=True)
        m.new = po.Var(m.SIZES, m.STAGES, within=po.NonNegativeReals)

        operation_terms = []
        capex_terms = []
        mntex_terms = []
        coef = {"discount": {}, "capex": {}, "mntex": {}}
        for stage in stages:
            block_name = f"stage_{stage.year}"
            m.add_component(block_name, stage.model)
            stage.model.objective.deactivate()
            df = discount_factor(stage.year, self.base_year, wacc)
            coef["discount"][stage.year] = df

            investment_in_stage = sum(sz.ep_costs * sz.var for sz in stage.sizes.values())
            operation = df * (stage.model.objective.expr - investment_in_stage)
            operation_terms.append(operation)
            self._operation_by_stage[stage.year] = operation

            project_years = self.horizon_end - stage.year
            for key in keys:
                sz = stage.sizes[key]
                k_capex = capex_coefficient(sz, stage.scenario.eco_params, project_years) * df
                k_mntex = mntex_coefficient(sz) * df
                coef["capex"][(key, stage.year)] = k_capex
                coef["mntex"][(key, stage.year)] = k_mntex
                capex_terms.append(k_capex * m.new[key, stage.year])
                mntex_terms.append(k_mntex * sz.var)

        # Stage linking and monotonicity in one equation per size and stage.
        def _link(_m, block, size, year):
            stage = next(s for s in stages if s.year == year)
            key = (block, size)
            cumulative = self.prior.get(key, 0.0) + sum(m.new[key, y] for y in m.STAGES if y <= year)
            return stage.sizes[key].var == cumulative

        m.link = po.Constraint(m.SIZES, m.STAGES, rule=_link)

        for key in keys:
            for stage in stages:
                upper = stage.sizes[key].upper
                if upper is not None and upper <= 0 and not self.prior.get(key):
                    m.new[key, stage.year].fix(0.0)
        if self.fixed_new is not None:
            for year, values in self.fixed_new.items():
                for key in keys:
                    m.new[key, year].fix(float(values.get(key, 0.0)))

        m.operation = po.Expression(expr=sum(operation_terms))
        m.capex = po.Expression(expr=sum(capex_terms))
        m.mntex = po.Expression(expr=sum(mntex_terms))
        m.objective = po.Objective(expr=m.operation + m.capex + m.mntex, sense=po.minimize)
        self.model = m
        self.coefficients = coef
        return m

    def solve(
        self, solver: str = "gurobi", options: Optional[Dict] = None, logfile: Optional[Path] = None, tee: bool = False
    ) -> Dict:
        """Solve the model (building it first if needed) and return status, wall time and, if optimal, the report.

        With a logfile the Gurobi size and time statistics parsed from it are added.
        """
        if self.model is None:
            self.build()
        opt = po.SolverFactory(solver, solver_io="lp")
        for k, v in (options or {}).items():
            opt.options[k] = v
        t0 = time.perf_counter()
        kwargs = {"tee": tee}
        if logfile is not None:
            kwargs["logfile"] = str(logfile)
        results = opt.solve(self.model, **kwargs)
        wall = time.perf_counter() - t0
        term = results.solver.termination_condition
        status = "optimal" if term == po.TerminationCondition.optimal else str(term)
        out = {"status": status, "wall_seconds_write_and_solve": wall}
        if logfile is not None and Path(logfile).is_file():
            out.update(parse_gurobi_log(Path(logfile).read_text(encoding="utf-8", errors="replace")))
        if status == "optimal":
            out.update(self.report())
        return out

    def report(self) -> Dict:
        """Sizes and cost lines of the solved model. Sizes in W or Wh like REVOL-E-TION."""
        m = self.model
        stages = []
        for stage in self.stages:
            sizes = {}
            for key in m.SIZES:
                sz = stage.sizes[key]
                sizes["/".join(key)] = {
                    "expansion_cumulative": po.value(sz.var),
                    "new": po.value(m.new[key, stage.year]),
                }
            stages.append(
                {
                    "year": stage.year,
                    "sizes": sizes,
                    "operation_discounted_eur": po.value(self._operation_by_stage[stage.year]),
                }
            )
        return {
            "objective_eur": po.value(m.objective),
            "operation_eur": po.value(m.operation),
            "capex_eur": po.value(m.capex),
            "mntex_eur": po.value(m.mntex),
            "horizon_end": self.horizon_end,
            "base_year": self.base_year,
            "stages": stages,
        }

    def size_statistics(self) -> Dict:
        """Return the number of Pyomo variables and constraints, time steps and build seconds per stage."""
        m = self.model
        return {
            "pyomo_variables": m.nvariables(),
            "pyomo_constraints": m.nconstraints(),
            "timesteps_per_stage": [s.n_timesteps for s in self.stages],
            "build_seconds_per_stage": [round(s.build_seconds, 2) for s in self.stages],
        }


def new_by_stage(report: Dict) -> Dict[int, Dict[SizeKey, float]]:
    """Expansion per stage from a ``GoProblem.report``, as input for ``fixed_new``."""
    out = {}
    for stage in report["stages"]:
        out[stage["year"]] = {tuple(k.split("/")): v["new"] for k, v in stage["sizes"].items()}
    return out


_GUROBI_SIZE = re.compile(r"Optimize a model with (\d+) rows, (\d+) columns and (\d+) nonzeros")
_GUROBI_PRESOLVED = re.compile(r"Presolved: (\d+) rows, (\d+) columns, (\d+) nonzeros")
_GUROBI_TIME = re.compile(r"(?:Solved|Optimal objective).*?in [\d.]+ iterations and ([\d.]+) seconds")
_GUROBI_TIME2 = re.compile(r"Solved in \d+ iterations and ([\d.]+) seconds")


def parse_gurobi_log(text: str) -> Dict:
    """Extract model size, presolved size and solve seconds from a Gurobi log text, as far as present."""
    out = {}
    m = _GUROBI_SIZE.search(text)
    if m:
        out.update(rows=int(m.group(1)), columns=int(m.group(2)), nonzeros=int(m.group(3)))
    m = _GUROBI_PRESOLVED.search(text)
    if m:
        out.update(
            presolved_rows=int(m.group(1)), presolved_columns=int(m.group(2)), presolved_nonzeros=int(m.group(3))
        )
    m = _GUROBI_TIME2.search(text) or _GUROBI_TIME.search(text)
    if m:
        out["gurobi_seconds"] = float(m.group(1))
    return out


# ---------------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------------


def build_stages(
    go_files: Dict[int, Path], input_dir: Path, scratch_dir: Path, years: Optional[Sequence[int]] = None
) -> List[StageModel]:
    """Build the stage models for the given years (default all stages of ``go_files``) in year order."""
    years = sorted(go_files) if years is None else sorted(years)
    return [build_stage_model(y, go_files[y], input_dir, scratch_dir / f"stage_{y}") for y in years]


def solve_go(
    go_files, input_dir, scratch_dir, base_year, solver, options, logdir, years=None, fixed_new=None, tag="go"
) -> Tuple[Dict, GoProblem]:
    """Build and solve one GO problem over the given stages and return (summary dict, GoProblem).

    ``fixed_new`` fixes the expansion per stage, ``tag`` names the scratch folder and the solver log file.
    """
    t0 = time.perf_counter()
    stages = build_stages(go_files, input_dir, scratch_dir / tag, years)
    problem = GoProblem(stages=stages, base_year=base_year, fixed_new=fixed_new)
    problem.build()
    build_seconds = time.perf_counter() - t0
    out = problem.solve(solver=solver, options=options, logfile=logdir / f"{tag}_solver.log")
    out["build_seconds_total"] = build_seconds
    out.update(problem.size_statistics())
    out["python_peak_memory_gb_so_far"] = peak_memory_gb()
    return out, problem


def solve_myopic_chain(go_files, input_dir, scratch_dir, base_year, solver, options, logdir, years=None) -> Dict:
    """The myopic chain inside the same construction: one stage at a time, horizon end at the
    stage end, earlier expansion as ``prior``. Equals REVOL-E-TION's stage decision by
    construction (consistency test), so it is the like-for-like reference on any input."""
    years = sorted(go_files) if years is None else sorted(years)
    prior: Dict[SizeKey, float] = {}
    per_stage = []
    new = {}
    for year in years:
        stage = build_stage_model(year, go_files[year], input_dir, scratch_dir / "myopic" / f"stage_{year}")
        problem = GoProblem(stages=[stage], base_year=base_year, prior=dict(prior))
        problem.build()
        res = problem.solve(solver=solver, options=options, logfile=logdir / f"myopic_{year}_solver.log")
        if res["status"] != "optimal":
            return {"status": f"stage {year}: {res['status']}", "stages": per_stage}
        stage_new = new_by_stage(res)[year]
        new[year] = stage_new
        for key, value in stage_new.items():
            prior[key] = prior.get(key, 0.0) + value
        per_stage.append(
            {
                k: res.get(k)
                for k in ("objective_eur", "gurobi_seconds", "rows", "columns", "wall_seconds_write_and_solve")
            }
            | {"year": year}
        )
        del problem, stage
    return {
        "status": "optimal",
        "new": {y: {"/".join(k): v for k, v in d.items()} for y, d in new.items()},
        "stages": per_stage,
    }


def strip_inputs(workdir: Path) -> List[Tuple[str, str, int]]:
    """Remove the regenerated stage logs and copied timeseries (project rule 2), keep hashes."""
    removed = []
    for p in sorted(workdir.glob("stages/bev_log_stage_*.csv")):
        removed.append((p.name, _sha256_normalised(p), p.stat().st_size))
        p.unlink()
    ts = workdir / "timeseries"
    if ts.is_dir():
        for p in sorted(ts.rglob("*")):
            if p.is_file():
                removed.append((f"timeseries/{p.name}", _sha256_normalised(p), p.stat().st_size))
        shutil.rmtree(ts)
    if removed:
        lines = [
            "# Removed input files",
            "",
            "Regenerated from the reference run and removed after the run, because raw telematics",
            "belong neither in a run folder nor in git. SHA-256 after converting CRLF to LF.",
            "",
            "| File | SHA-256 | Bytes |",
            "|---|---|---|",
        ]
        lines += [f"| `{n}` | `{h}` | {s} |" for n, h, s in removed]
        (workdir / "REMOVED_INPUTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return removed


def peak_memory_gb() -> Optional[float]:
    """Peak resident memory of this process so far (Python side only, the solver runs as its
    own process through the LP file interface). None where the platform offers no reading."""
    try:
        import resource  # POSIX

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2  # KiB on Linux
    except ImportError:
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 1024**3
    except Exception:  # noqa: BLE001
        return None


def _jsonable(obj):
    if isinstance(obj, dict):
        return {("/".join(k) if isinstance(k, tuple) else str(k)): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------------------------
# Manifest (docs/manifest.schema.json, project rule 1)
# ---------------------------------------------------------------------------------------------

GO_SOLVE_MODE = "global_optimum"  # schema enum value of solve_mode
_GO_RESULT_KEYS = ("go", "myopic_chain", "myopic_in_go_accounting", "reference_in_go_accounting")


def default_run_name(out: Path) -> str:
    """Run name from the output folder, lower case, everything but [a-z0-9_] as '_'."""
    return re.sub(r"[^a-z0-9_]+", "_", Path(out).name.lower()).strip("_") or "go"


def go_status(summary: Dict) -> str:
    """``done`` only when every mode ran to the end and each solved result is optimal."""
    from .manifest import STATUS_DONE, STATUS_FAILED

    if not summary.get("completed"):
        return STATUS_FAILED
    for key in _GO_RESULT_KEYS:
        if key in summary and summary[key].get("status") != "optimal":
            return STATUS_FAILED
    return STATUS_DONE


class GoManifest:
    """manifest.yaml of a GO run, built with the helpers of tandem.plan.manifest.

    Schema layer: run_id (<date>_<run name>_v<major>.<minor>, D52), model_version, git_sha
    (full SHA, with the .git_commit and .model_version fallback of the VM, the same
    resolve_run_provenance as run_variant.py), config_hash and config_path of the reference's own
    config chain (the GO reruns exactly that chain), depot, scenario, solver, solver_version,
    solve_mode, stages, started, runtime_s, status. No kpis: the GO objective is the cost of the
    depot energy system in GO accounting and none of the schema's KPI names means that, the
    numbers stay in go_results.json. Additional keys: reference_run_id, reference_folder,
    modes, prepare_only, results_file, git, environment, inputs.
    """

    def __init__(
        self,
        out: Path,
        reference: ReferenceRun,
        repo_root: Path,
        solver: str,
        run_name: Optional[str] = None,
        run_id: Optional[str] = None,
        provenance=None,
    ):
        """``provenance`` is the result of the start gate in ``main``. Without it the gate is
        applied here, strictly: a GO run, too, names a clean, tagged commit (D52)."""
        from datetime import datetime, timezone

        from .manifest import build_run_id, resolve_run_provenance

        self.path = Path(out) / "manifest.yaml"
        self.repo_root = Path(repo_root)
        self.reference = reference
        self.solver = solver
        self.started = datetime.now(timezone.utc)
        self._t0 = time.perf_counter()
        prov = provenance if provenance is not None else resolve_run_provenance(self.repo_root)
        self.git_sha = prov.git_sha
        self.model_version = prov.model_version
        self.run_name = run_name or default_run_name(out)
        self.run_id = run_id or build_run_id(
            self.run_name, self.model_version, self.started.astimezone().strftime("%Y-%m-%d"), git_sha=self.git_sha
        )

    def build(self, summary: Dict, status: str, reason: Optional[str] = None) -> Dict:
        """Assemble the manifest dict of the GO run for the given summary and status.

        ``reason`` is stored as status_reason when given.
        """
        from .manifest import (
            RUNTIME_MEASURED,
            _repo_relative,
            config_stack_hash,
            depot_from_path,
            get_git_info,
            get_gurobi_version,
            get_package_version,
            solver_version_for,
        )

        environment = {
            "python": sys.version.split()[0],
            "gurobi": get_gurobi_version(),
            "oemof_solph": get_package_version("oemof.solph"),
            "pyomo": get_package_version("pyomo"),
            "pandas": get_package_version("pandas"),
            "tandem": get_package_version("tandem"),
        }
        m: Dict = {"run_id": self.run_id}
        if self.model_version is not None:
            m["model_version"] = self.model_version
        if self.git_sha is not None:  # schema wants a string, a gap must stay visible
            m["git_sha"] = self.git_sha
        m["config_hash"] = config_stack_hash(self.reference.config_files)
        m["config_path"] = ", ".join(_repo_relative(p, self.repo_root) for p in self.reference.config_files)
        depot = depot_from_path(self.reference.template)
        if depot is not None:
            m["depot"] = depot
        m["scenario"] = self.run_name
        m["solver"] = self.solver
        version = solver_version_for(self.solver, environment)
        if version is not None:
            m["solver_version"] = version
        m["solve_mode"] = GO_SOLVE_MODE
        m["stages"] = [int(y) for y in summary.get("stages", [])]
        m["started"] = self.started.isoformat()
        m["runtime_s"] = float(time.perf_counter() - self._t0)
        m["runtime_source"] = RUNTIME_MEASURED
        m["status"] = status
        if reason:
            m["status_reason"] = reason
        m["reference_run_id"] = self.reference.run_id
        m["reference_folder"] = _repo_relative(self.reference.folder, self.repo_root)
        m["modes"] = summary.get("modes", [])
        m["prepare_only"] = bool(summary.get("prepare_only", False))
        m["results_file"] = "go_results.json"
        m["inputs"] = {
            "template": _repo_relative(self.reference.template, self.repo_root),
            "template_sha256": self.reference.template_sha256,
            "sim_days_override": summary.get("sim_days_override"),
        }
        m["git"] = get_git_info(self.repo_root)
        m["environment"] = environment
        return m

    def write(self, summary: Dict, status: str, reason: Optional[str] = None) -> Path:
        """Write manifest.yaml of the GO run into the output folder and return its path."""
        from .manifest import _dump

        _dump(self.build(summary, status, reason), self.path)
        return self.path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry of the GO prototype: check the start gate, load the reference run and run the modes.

    Writes manifest.yaml and go_results.json into --out. Returns the exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tandem.plan.global_optimum",
        description="GO prototype (D1 c): depot energy system over all stages as one LP, fleet "
        "path and load profiles fixed from a myopic reference run.",
    )
    parser.add_argument("--reference", required=True, help="Finished myopic run folder, e.g. runs/depot_a_base")
    parser.add_argument("--out", required=True, help="Output folder (created)")
    parser.add_argument(
        "--sim-days",
        type=float,
        default=None,
        help="Shorten every stage to this many days (timing and tests only). "
        "Default: the configured sim_duration (invariant 5).",
    )
    parser.add_argument("--stages", default="all", help="Comma separated stage years, default all")
    parser.add_argument(
        "--modes",
        default="go,myopic,reference",
        help="go: coupled optimum. myopic: chain in the same construction. "
        "reference: GO accounting of the reference run's own expansion path.",
    )
    parser.add_argument("--solver", default="gurobi")
    parser.add_argument(
        "--optimality-tol",
        type=float,
        default=1e-9,
        help="Same default as REVOL-E-TION (SimulationSettings.optimality_tol)",
    )
    parser.add_argument("--method", type=int, default=None, help="Gurobi Method, default: solver default")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true", help="Regenerate and verify inputs, do not solve")
    parser.add_argument(
        "--keep-inputs",
        action="store_true",
        help="Keep regenerated stage logs and timeseries (never for runs that leave the machine)",
    )
    parser.add_argument("--run-name", default=None, help="Run name for the run ID, default: the output folder name")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit run ID for the internal run register, default: <date>_<run name>_v<major>.<minor> (D52)",
    )
    parser.add_argument(
        "--allow-untagged",
        action="store_true",
        help="Local tests only: run without a clean, tagged commit. The run ID "
        "ends in _untagged_<sha7> and fails the manifest schema (D52)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    repo_root = Path.cwd()

    # D52 start gate, before anything is created: a clean tree with a version tag on HEAD
    # (on the VM the .git_commit and .model_version stamps of `make sync-up`).
    from .manifest import UntaggedRunError, resolve_run_provenance

    try:
        provenance = resolve_run_provenance(repo_root, allow_untagged=args.allow_untagged)
    except UntaggedRunError as exc:
        raise SystemExit(f"refusing to start a GO run:\n{exc}")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference = ReferenceRun.load(Path(args.reference), repo_root)

    # manifest.yaml from the start (status running), completed or marked failed at the end,
    # whatever happens in between (project rule 1, docs/manifest.schema.json).
    manifest = GoManifest(out, reference, repo_root, args.solver, args.run_name, args.run_id, provenance=provenance)
    summary: Dict = {
        "run_id": manifest.run_id,
        "reference": str(reference.folder),
        "reference_run_id": reference.run_id,
        "sim_days_override": args.sim_days,
        "prepare_only": bool(args.prepare_only),
        "modes": [] if args.prepare_only else [m.strip() for m in args.modes.split(",") if m.strip()],
    }
    from .manifest import STATUS_FAILED, STATUS_RUNNING

    manifest.write(summary, STATUS_RUNNING)

    results_path = out / "go_results.json"

    def _write_summary() -> None:
        results_path.write_text(json.dumps(_jsonable(summary), indent=2, default=str), encoding="utf-8")

    # Results are written after every mode, and the regenerated inputs are removed even when a
    # step fails, so an aborted run on the VM never leaves vehicle logs behind (project rule 2).
    failure: Optional[BaseException] = None
    try:
        t0 = time.perf_counter()
        stage_files = regenerate_reference_stages(reference, out, verify=True)
        go_files = write_go_stage_scenarios(stage_files, out / "go_stages", sim_duration_days=args.sim_days)
        prep_seconds = time.perf_counter() - t0
        years = sorted(go_files) if args.stages == "all" else sorted(int(y) for y in args.stages.split(","))
        base_year = min(go_files)
        summary.update(
            {
                "stages": years,
                "base_year": base_year,
                "prepare_seconds": prep_seconds,
                "inputs_verified_against_reference": True,
            }
        )
        options = {}
        if args.solver == "gurobi":
            if args.optimality_tol:
                options["OptimalityTol"] = args.optimality_tol
            if args.method is not None:
                options["Method"] = args.method
            if args.threads is not None:
                options["Threads"] = args.threads

        if not args.prepare_only:
            modes = summary["modes"]
            logdir = out / "solver_logs"
            logdir.mkdir(exist_ok=True)
            scratch = out / "revoletion_scratch"
            if "go" in modes:
                res, problem = solve_go(go_files, out, scratch, base_year, args.solver, options, logdir, years)
                summary["go"] = res
                del problem
                _write_summary()
            if "myopic" in modes:
                summary["myopic_chain"] = solve_myopic_chain(
                    go_files, out, scratch, base_year, args.solver, options, logdir, years
                )
                _write_summary()
                if summary["myopic_chain"]["status"] == "optimal":
                    fixed = {
                        int(y): {tuple(k.split("/")): v for k, v in d.items()}
                        for y, d in summary["myopic_chain"]["new"].items()
                    }
                    res, problem = solve_go(
                        go_files,
                        out,
                        scratch,
                        base_year,
                        args.solver,
                        options,
                        logdir,
                        years,
                        fixed_new=fixed,
                        tag="myopic_in_go_accounting",
                    )
                    summary["myopic_in_go_accounting"] = res
                    del problem
                    _write_summary()
            if "reference" in modes:
                fixed = {y: reference.myopic_expansion(y) for y in years}
                res, problem = solve_go(
                    go_files,
                    out,
                    scratch,
                    base_year,
                    args.solver,
                    options,
                    logdir,
                    years,
                    fixed_new=fixed,
                    tag="reference_in_go_accounting",
                )
                summary["reference_in_go_accounting"] = res
                del problem
            shutil.rmtree(scratch, ignore_errors=True)
        summary["completed"] = True
    except BaseException as exc:  # recorded in the manifest, then re-raised
        failure = exc
        raise
    finally:
        summary.setdefault("completed", False)
        _write_summary()
        if not args.keep_inputs:
            strip_inputs(out)
        if failure is not None:
            manifest.write(summary, STATUS_FAILED, f"{type(failure).__name__}: {failure}"[:500])
        else:
            manifest.write(summary, go_status(summary))
    print(f"GO prototype written to {results_path}, manifest {manifest.path} ({manifest.run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
