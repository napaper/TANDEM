"""Stage-cost evaluation for the timing DP (D66, D85, D87 (5) and (6)).

One stage LP for (stage year, set of BET trucks, inheritance) through exactly the production
machinery of SequentialStageOptimizer: the stage scenario from ScenarioBuilder, REVOL-E-TION as a
subprocess, ResultsParser, the V6 energy balance, and the diesel, ICET capital and toll terms of
_diesel_opex_for_stage. The stage cost is -npv_discounted_tco (D57, D85 (2), D87 (5) a), so a state
on the production path with the production inheritance gives the production stage figure. The same
pattern as order_check.StageOneEvaluator, generalised from stage 1 to every stage.

- inheritance_from_result: what a stage hands to the next one, exactly the fields the stage
  scenario reads (ScenarioBuilder._apply_stage_linking, _apply_pv_preexisting only whether there is
  a previous stage, _apply_charging_park the points of the park). Invariants 1 and 2.
- lp_key: the cache key, a hash of stage year, BET set, inheritance and config chain.
- CachedStageEvaluator: JSON cache per key, parallel evaluation. The pool is a thread pool on
  purpose: every LP runs in its own REVOL-E-TION subprocess (SequentialStageOptimizer._run_revoletion),
  so `workers` threads are `workers` solver processes. The Python part per LP (scenario building,
  charging park plan) shares the GIL, the solve does not. order_check.StageOneEvaluator uses the same
  construction on the VM.
- RevoletionStageSolver: the real solve, one deep copy of a base optimizer per LP. The depot's
  timeseries/ is linked into the input folder, never copied (link_timeseries).
- PathChainOptimizer and run_chain: the exact recomputation of a policy, the normal six-stage chain
  on a PathFleetState, and the production reference chain that gives the fixed inheritance.

Needs the solver and the depot data. Started by run-orchestrator, never from a test.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..fleet_state import BET, ICET, FleetState, _vehicle_number
from .groups import GroupSet, Truck

LINKED_EXTRA_KEYS = ("grid_size_g2s", "grid_size_s2g")
"""Stage-linked result fields next to '<block>_size_total' of every investable block
(ScenarioBuilder._apply_stage_linking, the bidirectional grid connection)."""

PARK_KEY = "charging_park"
COST_FIELD = "npv_discounted_tco"


class StageCrashError(RuntimeError):
    """D132 (a), v4.5: a stage LP whose REVOL-E-TION run still ended with status 'failed' (a Python
    exception, not the LP verdict 'infeasible') after the REVOLETION_CRASH_RETRIES retry. It stops the
    run instead of standing as an infeasible node (cost infinity) in the DP. Nothing of the crash is
    cached, so a resume solves exactly this LP again."""


# --- inheritance and cache key --------------------------------------------------------------


def linked_result_keys(config) -> Tuple[str, ...]:
    """Return the stage-linked result fields: '<block>_size_total' of every investable block plus the grid sizes."""
    return tuple(f"{b.name}_size_total" for b in config.investable_blocks) + LINKED_EXTRA_KEYS


def _plain(value):
    """JSON-stable plain value: numpy scalars to float/int, mappings with sorted string keys."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"inheritance value {value!r} is not a number")
    if math.isnan(f):
        return None
    return int(f) if isinstance(value, int) else f


def inheritance_from_result(result: Mapping, config) -> Dict:
    """What a solved stage hands to the next stage scenario. Fields that are missing in the result
    are None, which ScenarioBuilder skips exactly like an absent key. Of the charging park only the
    points per class are read (the lower bound of the next park, Invariant 2)."""
    out = {k: _plain(result.get(k)) for k in linked_result_keys(config)}
    park = result.get(PARK_KEY)
    out[PARK_KEY] = {"points": _plain(park["points"])} if park else None
    return out


def canonical_json(obj) -> str:
    """Serialize `obj` as compact JSON with sorted keys, so equal content gives equal text."""
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"))


def inheritance_digest(inheritance: Optional[Mapping]) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of an inheritance mapping (or None)."""
    return hashlib.sha256(canonical_json(inheritance).encode("utf-8")).hexdigest()


def lp_key(stage_year: int, bet_ids: Iterable[str], inheritance: Optional[Mapping], chain: str) -> str:
    """Cache key of one stage LP: stage year, BET set (order free), inheritance and config chain."""
    payload = {
        "year": int(stage_year),
        "bet": sorted(bet_ids, key=_vehicle_number),
        "inheritance": inheritance_digest(inheritance),
        "chain": str(chain),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def chain_digest(config_paths: Sequence[Path], scenario: Path, code_version: Optional[str]) -> str:
    """Identity of what a stage LP is built from apart from its request: the bytes of every config
    of the chain and of the scenario template, and the code version (git SHA, '-dirty' if so). A
    cache folder is never reused across another chain or another commit."""
    h = hashlib.sha256()
    for p in list(config_paths) + [scenario]:
        h.update(Path(p).name.encode("utf-8"))
        h.update(Path(p).read_bytes())
    h.update(str(code_version).encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class StageRequest:
    """One stage LP to solve: stage index and year, the BET set and the inheritance of the previous stage.

    The BET IDs are sorted by vehicle number. Stage 0 must have no inheritance, every later stage must have one.
    """

    stage_index: int
    stage_year: int
    bet_ids: Tuple[str, ...]
    inheritance: Optional[Mapping]

    def __post_init__(self):
        object.__setattr__(self, "bet_ids", tuple(sorted(self.bet_ids, key=_vehicle_number)))
        if self.stage_index == 0 and self.inheritance is not None:
            raise ValueError("stage 0 has no inheritance (no previous stage)")
        if self.stage_index > 0 and self.inheritance is None:
            raise ValueError(
                f"stage {self.stage_index} needs the inheritance of a previous stage "
                "(Invariant 1), None would restart from the template"
            )

    def key(self, chain: str) -> str:
        """Return the cache key of this request under the config chain digest `chain`."""
        return lp_key(self.stage_year, self.bet_ids, self.inheritance, chain)


# --- cached, parallel evaluation ------------------------------------------------------------


Solve = Callable[[StageRequest, str], Dict]
"""solve(request, key) -> {'status', 'npv_discounted_tco', 'result'}, `result` the parsed stage
result with the fields inheritance_from_result reads."""


class CachedStageEvaluator:
    """Solve stage requests with `solve` and cache each successful or infeasible record as JSON per key.

    Records are stored below `cache_dir/<chain>`. Several requests run in parallel when `workers` is above 1.
    """

    def __init__(self, solve: Solve, cache_dir: Path, *, chain: str, config, workers: int = 1):
        if int(workers) < 1:
            raise ValueError("workers must be >= 1")
        self.solve = solve
        self.cache_dir = Path(cache_dir) / chain
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.chain = chain
        self.config = config
        self.workers = int(workers)
        self.last_requests: List[StageRequest] = []
        self._lock = threading.Lock()

    def _record(self, req: StageRequest, key: str, out: Dict, wall: float) -> Dict:
        status = out.get("status")
        tco = out.get(COST_FIELD)
        ok = status == "successful" and tco is not None
        result = out.get("result") or {}
        return {
            "key": key,
            "stage_index": req.stage_index,
            "stage_year": req.stage_year,
            "bet_ids": list(req.bet_ids),
            "inheritance": _plain(req.inheritance),
            "status": status,
            "cost_eur": -float(tco) if ok else None,
            COST_FIELD: float(tco) if tco is not None else None,
            "outputs": inheritance_from_result(result, self.config) if ok else None,
            "wall_seconds": wall,
            "result": result,
        }

    def evaluate(self, req: StageRequest) -> Dict:
        """Return the record of one request, from the cache if present, otherwise solved and cached.

        A Python exception in `solve` returns an uncached 'error' record. A REVOL-E-TION status 'failed' raises
        StageCrashError. The record carries 'cost_eur' as a positive cost, the negated TCO field.
        """
        key = req.key(self.chain)
        cache = self.cache_dir / f"{key}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        started = time.time()
        try:
            out = self.solve(req, key)
        except Exception as exc:  # one crashed LP must not lose the others, and is not cached
            return {
                "key": key,
                "stage_index": req.stage_index,
                "stage_year": req.stage_year,
                "bet_ids": list(req.bet_ids),
                "inheritance": _plain(req.inheritance),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "cost_eur": None,
                COST_FIELD: None,
                "outputs": None,
                "wall_seconds": time.time() - started,
            }
        rec = self._record(req, key, out, time.time() - started)
        if rec["status"] == "failed":
            # v4.4: 'failed' is a crash of the REVOL-E-TION run (a Python exception), not the LP verdict
            # 'infeasible', and is never cached. v4.5, D132 (a): it stops the run, a resume solves it again.
            raise StageCrashError(
                f"stage LP crashed (REVOL-E-TION status 'failed' after {_crash_retries()} retry), run stopped "
                f"(D132 a): stage {req.stage_index} ({req.stage_year}), LP key {key}, "
                f"{len(req.bet_ids)} BET {list(req.bet_ids)}, status folder {out.get('status_dir')}. "
                "A resume solves this LP again (not cached)."
            )
        text = json.dumps(rec, indent=2, default=str)
        tmp = cache.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, cache)
        return json.loads(text)

    def evaluate_many(self, requests: Sequence[StageRequest], progress: bool = False) -> List[Dict]:
        """Records in request order. Requests with the same key are solved once."""
        self.last_requests = list(requests)
        keys = [r.key(self.chain) for r in requests]
        unique: Dict[str, StageRequest] = {}
        for k, r in zip(keys, requests):
            unique.setdefault(k, r)
        done: Dict[str, Dict] = {}
        if self.workers == 1:
            for i, (k, r) in enumerate(unique.items(), 1):
                done[k] = self.evaluate(r)
                if progress:
                    _progress(i, len(unique), done[k])
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = {pool.submit(self.evaluate, r): k for k, r in unique.items()}
                try:
                    for i, fut in enumerate(as_completed(futures), 1):
                        done[futures[fut]] = fut.result()
                        if progress:
                            _progress(i, len(unique), done[futures[fut]])
                except StageCrashError:
                    # D132 (a): no new LP starts, the running ones finish and are cached for the resume
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
        return [done[k] for k in keys]


def _crash_retries() -> int:
    from ..sequential_optimizer import REVOLETION_CRASH_RETRIES

    return REVOLETION_CRASH_RETRIES


def _progress(i: int, n: int, rec: Dict) -> None:
    cost = rec.get("cost_eur")
    shown = f"{cost:,.0f} EUR" if cost is not None else rec.get("error", "no cost")
    print(
        f"  [{i}/{n}] stage {rec['stage_year']} {len(rec['bet_ids'])} BET {rec['key']}: {shown}, "
        f"status {rec.get('status')}, {rec.get('wall_seconds', 0.0):.0f} s",
        flush=True,
    )


def group_batch_evaluator(
    groups: GroupSet, years: Sequence[int], evaluator: CachedStageEvaluator, progress: bool = False
):
    """dp.BatchEvaluator over count states: a state names the first n_g trucks of every group
    (oldest first, GroupSet.vehicles_for_counts). A stage that did not solve costs math.inf."""

    def batch(requests):
        reqs = [StageRequest(t, int(years[t]), tuple(groups.vehicles_for_counts(n)), inh) for t, n, inh in requests]
        recs = evaluator.evaluate_many(reqs, progress=progress)
        return [
            ((rec["cost_eur"] if rec.get("cost_eur") is not None else math.inf), rec.get("outputs")) for rec in recs
        ]

    return batch


# --- fleet ----------------------------------------------------------------------------------


def set_stage_snapshot(state: FleetState, stage_index: int, bet_ids: Iterable[str]) -> Dict[str, str]:
    """Put the fleet of one stage directly into `state`: the trucks in `bet_ids` are BET, every other
    truck ICET. Everything a stage LP and its diesel, ICET and toll terms read is this snapshot
    (ScenarioBuilder gets the BET ids, _diesel_opex_for_stage the history of the stage). Ages and
    purchases only enter the vintage variant, which the DP does not use (D87 (5) a)."""
    bet = set(bet_ids)
    unknown = sorted(bet - set(state.states), key=_vehicle_number)
    if unknown:
        raise ValueError(f"trucks not in the fleet: {unknown}")
    outside = sorted((v for v in bet if not state.in_scope(v)), key=_vehicle_number)
    if outside:
        raise ValueError(f"trucks out of the electrification scope cannot be BET: {outside}")
    for vid, st in state.states.items():
        st.powertrain = BET if vid in bet else ICET
    snapshot = {vid: st.powertrain for vid, st in state.states.items()}
    state.history[stage_index] = snapshot
    return snapshot


def trucks_from_optimizer(opt) -> List[Truck]:
    """The trucks of a SequentialStageOptimizer as the timing groups see them: D37 class and scope
    from its fleet state, annual km from its records (D58), start age from vehicle_start_age (D25,
    D44 B6) and the due stage from the fleet state (D80 a). Nothing is recomputed differently."""
    from ..fleet_state import assign_start_ages

    fs = opt.fleet_state
    if fs.first_replacement_stage is None:
        raise ValueError(
            "the timing decision needs start ages (fleet_replacement.start_age 'distribution', "
            "D25, D80 a), with 'zero' no truck has a due stage"
        )
    km = opt._vehicle_km
    if km is None:
        raise ValueError("no annual km per truck in the optimizer (D58), the bands need them")
    ids = sorted(fs.states, key=_vehicle_number)
    ages = assign_start_ages(ids, opt.config.vehicle_start_age)
    return [
        Truck(
            vehicle_id=v,
            electrification_class=fs.scores[v].electrification_class,
            in_scope=bool(fs.in_scope(v)),
            annual_km=float(km[v]),
            start_age_years=ages[v],
            due_stage=int(fs.first_replacement_stage[v]),
        )
        for v in ids
    ]


# --- the real solve -------------------------------------------------------------------------


THREADS_ENV = "REVOLETION_SOLVER_THREADS"
"""Solver threads per stage LP, read by the vendored REVOL-E-TION (eighth adaptation, src/revoletion/
NOTICE). Set in the environment of the timing CLI when several LPs run in parallel, inherited by every
REVOL-E-TION subprocess through subprocess_env. Unset is the solver's own default, as in production."""


def _is_link(path: Path) -> bool:
    """Symlink, or on Windows a directory junction (os.readlink reads both)."""
    if os.path.islink(path):
        return True
    try:
        os.readlink(path)
        return True
    except (OSError, ValueError, NotImplementedError):
        return False


def timeseries_source(scenario: Path) -> Path:
    """Return the timeseries/ folder next to the scenario folder, FileNotFoundError if it is missing."""
    source = Path(scenario).parent.parent / "timeseries"
    if not source.is_dir():
        raise FileNotFoundError(f"no timeseries/ next to the scenario folder: {source}")
    return source


def link_timeseries(scenario: Path, target: Path) -> Path:
    """Make <target>/timeseries a link to the depot's own timeseries/ (REVOL-E-TION resolves the
    template's 'timeseries/...' against its --input, which is <target>). A link, never a copy: no
    second copy of the telematics is created (project rule 2), and nothing here writes into it, the
    stage logs go to the stage folders. A symlink, on Windows without symlink rights a junction. An
    existing real folder (a copy of an older version) is refused, not overwritten."""
    source = timeseries_source(scenario).resolve()
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    link = target / "timeseries"
    if os.path.lexists(link):
        if not _is_link(link):
            raise FileExistsError(
                f"{link} is a real folder (a copy of the telematics?), remove it first, "
                "the timing DP only links the depot data"
            )
        if os.path.realpath(link) != os.path.realpath(source):
            raise FileExistsError(f"{link} points to {os.path.realpath(link)}, not to {source}")
        return link
    try:
        os.symlink(source, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(source), str(link))
    return link


def unlink_timeseries(target: Path) -> None:
    """Remove the link of link_timeseries, never the data behind it (no rmtree on a link)."""
    link = Path(target) / "timeseries"
    if not os.path.lexists(link):
        return
    if not _is_link(link):
        raise FileExistsError(f"{link} is a real folder, not the link of link_timeseries, left untouched")
    try:
        os.unlink(link)
    except OSError:
        os.rmdir(link)  # a Windows junction


def stage_dirs(workdir: Path, key: str) -> Tuple[Path, Path]:
    """(stage scenario folder, REVOL-E-TION output folder) of one LP. The stage folder must be a
    direct child of the input folder `workdir`: ScenarioBuilder writes the stage log path relative to
    stage_scenarios_dir.parent, which REVOL-E-TION resolves against --input (= workdir)."""
    return Path(workdir) / f"stages_{key}", Path(workdir) / "revoletion" / key


def _check_tco_chain(config) -> None:
    if not config.fleet_replacement.diesel_opex_in_objective or config.icet_costs is None:
        raise ValueError(
            "the timing DP minimises -npv_discounted_tco (D57, D85 (2)): the chain needs "
            "fleet_replacement.diesel_opex_in_objective true and icet_costs"
        )


class RevoletionStageSolver:
    """solve(request, key) through SequentialStageOptimizer's own methods. One base optimizer is built
    (C2 screen, km, toll shares) and deep-copied per LP. All LPs share one input directory (`workdir`
    with timeseries/ linked to the depot data), each writes its stage scenario to stages_<key>/ and its
    REVOL-E-TION result to revoletion/<key>/ (stage_dirs). The stage bev log is telematics and deleted after the solve,
    the full
    result time series as well (V6 is computed first, as in the chain)."""

    def __init__(self, config_paths: Sequence[Path], scenario: Path, workdir: Path, link_inputs: bool = True):
        from ..config_loader import MultiStageConfig
        from ..sequential_optimizer import SequentialStageOptimizer

        self.config_paths = [Path(p) for p in config_paths]
        self.scenario = Path(scenario)
        self.workdir = Path(workdir)
        config = MultiStageConfig.from_yaml_chain([str(p) for p in self.config_paths])
        _check_tco_chain(config)
        self.base = SequentialStageOptimizer(config, self.scenario, self.workdir, run_name="timing_dp")
        if link_inputs:
            link_timeseries(self.scenario, self.workdir)
        self.years = list(config.stages)

    @property
    def config(self):
        """The MultiStageConfig of the base optimizer."""
        return self.base.config

    def __call__(self, req: StageRequest, key: str) -> Dict:
        """Build and solve the stage LP of `req` in its own folders under `key`, return status, TCO and result.

        The stage bev log and the full result time series are deleted after the solve.
        """
        from ..invariant_checks import check_energy_balance

        if self.years[req.stage_index] != req.stage_year:
            raise ValueError(f"stage {req.stage_index} is {self.years[req.stage_index]}, not {req.stage_year}")
        cand = copy.deepcopy(self.base)
        cand.config.stage_scenarios_dir, cand.revoletion_output_dir = stage_dirs(self.workdir, key)
        cand.config.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
        cand.revoletion_output_dir.mkdir(parents=True, exist_ok=True)
        t, year = req.stage_index, req.stage_year
        set_stage_snapshot(cand.fleet_state, t, req.bet_ids)
        scenario_path = cand.config.stage_scenarios_dir / f"scenario_stage_{year}.csv"
        try:
            cand.scenario_builder.create_stage_scenario(
                stage_year=year,
                output_path=scenario_path,
                previous_stage_results=dict(req.inheritance) if req.inheritance is not None else None,
                scenario_column=cand.scenario_column,
                electrified_vehicle_ids=cand.fleet_state.electrified_vehicle_ids(t),
            )
            result_dir = cand._run_revoletion(scenario_path, year)
            result = cand.results_parser.parse_stage_results(result_dir=result_dir, stage_year=year)
            if getattr(cand, "_last_revoletion_retries", None):  # v4.4, absent without a crash
                result["revoletion_retries"] = list(cand._last_revoletion_retries)
            if result.get("status") == "successful":
                result["energy_balance"] = cand._stage_energy_balance(result_dir, scenario_path, year)
                check_energy_balance(year, result["energy_balance"])
            for full in Path(result_dir).glob("*_results_ts.feather"):
                full.unlink()
            result["fleet_size"] = cand.config.calculate_fleet_size(year)
            result["fleet_electrified"] = cand.fleet_state.electrified_count()
            if (
                result["fleet_electrified"] == 0
                and result.get("capex_prj_fleet") is None
                and result.get("status") == "successful"
            ):
                result["capex_prj_fleet"] = 0.0  # as SequentialStageOptimizer.optimize, D54
            result.update(cand._diesel_opex_for_stage(t, year, result))
            park = getattr(cand.scenario_builder, "last_charging_park", None)
            if park is not None:
                result[PARK_KEY] = park
        finally:
            for log in cand.config.stage_scenarios_dir.glob("bev_log_stage_*.csv"):
                log.unlink()
        return {
            "status": result.get("status"),
            COST_FIELD: result.get(COST_FIELD),
            "result": result,
            "status_dir": str(result_dir),
        }


# --- the six-stage chain on a given path ----------------------------------------------------


def _path_chain_class():
    from ..sequential_optimizer import SequentialStageOptimizer
    from .path_fleet import PathFleetState

    class PathChainOptimizer(SequentialStageOptimizer):
        """The production six-stage chain with the fleet following a given electrification stage per
        truck (PathFleetState) instead of the C3 ramp and the D55 order. Everything else, scenario,
        solve, parsing, V2 and V6, vintage correction, is the parent's."""

        def __init__(
            self,
            config,
            template_scenario_path,
            output_dir,
            *,
            electrification_stage: Dict[str, int],
            space: str,
            check_c3_target: bool,
            **kwargs,
        ):
            super().__init__(config, template_scenario_path, output_dir, **kwargs)
            self.fleet_state = PathFleetState.from_fleet_state(
                self.fleet_state,
                electrification_stage,
                space,
                num_stages=len(config.stages),
                check_c3_target=check_c3_target,
            )

    return PathChainOptimizer


def run_chain(
    config_paths: Sequence[Path],
    scenario: Path,
    folder: Path,
    *,
    label: str,
    electrification_stage: Optional[Dict[str, int]] = None,
    space: Optional[str] = None,
    check_c3_target: bool = True,
) -> Dict:
    """The full six-stage chain in `folder`. Without `electrification_stage` the production chain (C3
    ramp, D55 order), the source of the fixed inheritance (D87 (6) a) and the sequential yardstick in
    the same code version. With it the exact recomputation of a policy (D87 (6)). Cached in
    chain_summary.json. Per stage: -npv_discounted_tco, npv_discounted_tco_vintage (D76, D87 (5) a),
    the BET set and the inheritance it hands on."""
    from ..config_loader import MultiStageConfig
    from ..sequential_optimizer import SequentialStageOptimizer

    folder = Path(folder)
    cache = folder / "chain_summary.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    link_timeseries(scenario, folder)
    config = MultiStageConfig.from_yaml_chain([str(p) for p in config_paths])
    _check_tco_chain(config)
    if electrification_stage is None:
        opt = SequentialStageOptimizer(config, Path(scenario), folder, run_name=label)
    else:
        if space is None:
            raise ValueError("a path chain needs its space (A or B)")
        opt = _path_chain_class()(
            config,
            Path(scenario),
            folder,
            run_name=label,
            electrification_stage=electrification_stage,
            space=space,
            check_c3_target=check_c3_target,
        )
    try:
        aggregated = opt.optimize()
    finally:
        unlink_timeseries(folder)
        for log in folder.rglob("bev_log_stage_*.csv"):
            log.unlink()
    years = list(config.stages)
    if isinstance(aggregated, dict) and aggregated.get("error") == "failed_stage":
        # D132 (a), v4.5: a chain stage that crashed after the retry stops the run, nothing is cached
        year = aggregated.get("infeasible_year")
        idx = years.index(year) if year in years else None
        bet = opt.fleet_state.electrified_vehicle_ids(idx) if idx is not None else None
        raise StageCrashError(
            f"{label} chain: stage LP crashed (REVOL-E-TION status 'failed' after {_crash_retries()} retry), "
            f"run stopped (D132 a): stage {idx} ({year}), {len(bet) if bet is not None else '?'} BET {bet}, "
            f"status folder {opt.revoletion_output_dir}. A resume runs this chain again (not cached)."
        )
    stages = []
    for idx, year in enumerate(years):
        r = opt.stage_results.get(year)
        if r is None:
            break
        tco = r.get(COST_FIELD)
        stages.append(
            {
                "stage_index": idx,
                "year": year,
                "status": r.get("status"),
                "cost_eur": -float(tco) if tco is not None else None,
                COST_FIELD: tco,
                "npv_discounted_tco_vintage": r.get("npv_discounted_tco_vintage"),
                "bet_ids": opt.fleet_state.electrified_vehicle_ids(idx),
                "bet_purchases": list(opt.fleet_state.bet_purchases.get(idx, [])),
                "outputs": inheritance_from_result(r, config),
            }
        )
    complete = len(stages) == len(years) and all(s[COST_FIELD] is not None for s in stages)
    vint = [s["npv_discounted_tco_vintage"] for s in stages]
    out = {
        "label": label,
        "folder": str(folder),
        "complete": complete,
        "error": aggregated.get("error") if isinstance(aggregated, dict) else None,
        "stages": stages,
        "tco_eur": sum(s[COST_FIELD] for s in stages) if complete else None,
        "tco_vintage_eur": sum(vint) if complete and all(v is not None for v in vint) else None,
    }
    cache.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out
