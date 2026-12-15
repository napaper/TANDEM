"""Hybrid ADP of D97 (b) for one depot: CLI.

    python -m tandem.plan.timing.hybrid_run --depot depot_b --space B --bands quantile2 --workers 4 \
        [--out runs/<name>] [--vm <host>] [--resume] [--dry-run]

Steps of a full run, each cached in the run folder (LP cache and chain summaries as in run.py):

0. Start gate (D52) as tandem.plan.timing.run, run ID
   '<date>_<depot>_adp_hybrid[_stage][_group]_<space>[_c3]_<bands>_<version>' (_group: grid axes per group, D107).
1. Base optimizer, trucks, groups (D87 (1), (2)), the period grid (annual or stage, section 12), the due
   period of every truck on it (D80 a), space A or B over the periods, the depot grid per stage.
2. Reference chain: the production six-stage chain. Its stage outputs are the fixed inheritance of every
   grid LP (design point 4), its stage scenarios the source of the BET prices of the closed form.
3. One stage LP per grid node, D_k(node) = -npv_discounted_tco minus the closed-form vehicle cost of its
   trucks as the chain books it (stage_constant, D107). Validation LPs at cell centres and the error of the
   interpolation (design point 3). With group axes on a full grid every DP state is a node and its LP holds
   exactly the DP's trucks (plan.grid_exact_at_states), no value is interpolated (D107 (a)).
4. DP over the dense period grid: closed-form vehicle cost per period plus the weighted D_k (design
   point 1), exact for these costs.
5. Exact recomputation: the policy mapped to stages (stage_assignment) through the normal chain on a
   PathFleetState, TCO and TCO with vintage from the regular code, kpis of the manifest. The hybrid
   value of the policy with the chain's depot cost is reported next to the DP value, the gap split into the
   bet_years weighting and chain minus grid (hybrid.depot_gap_decomposition, D107 (ii)). The TCO against the
   exact five-year optimum is tandem.plan.timing.hybrid_compare.
6. Markov check of the grid LPs over the inheritance of the predecessor nodes (design point 4), sample
   settings of configs/checks/timing_dp.yaml (D90).

--depot-cost decoupled (D115 a) replaces steps 3, 4 and 6: the DP runs on the closed-form vehicle cost plus
the fleet view of the BET (hybrid.FleetViewParams) without D_k, no grid LP, no Markov check. Step 5 then sizes
the depot for exactly that fleet path and evaluates it with the exact chain. Run name with '_decoupled'.
The TCO decoupled against coupled is policy_chain.tco_eur of this run against the coupled run of the same tag.

--depot-cost decoupled_mix (D162, review M1) runs like decoupled, but every BET's energy is split into its own
public and depot share (--public-split reference, the default since D163 was revised, screen or screen_capped,
hybrid.PUBLIC_SPLIT_SOURCES) and the public share is priced at the stage's public charging price. Run name with
'_decoupled_mix_ref', '_decoupled_mix' (screen) or '_decoupled_mix_capped'. Coupled minus decoupled_mix isolates the
depot investment, decoupled_mix minus
decoupled the charging price information.

--grid-max-nodes different from the settings file adds '_n<k>' to the run name (D109 staffel, own folders).

--capital-booking vintage (D162, review M2, stage grid only) adds to every BET the vintage correction of its
battery (and charge point without charging park) as the chain's vintage KPI books it (hybrid.BetVintageParams), so
the fleet decision runs on purchase-price accounting of the vehicles. Run name with '_vintage'. Coupled and
decoupled alike.

--extra-config FILE (repeatable, D162 review M6) appends sensitivity files to the depot's base chain, in the order
given, exactly as scripts/run_variant.py stacks a sensitivity on BASE_RUN (e.g. the vehicle price scenarios
configs/sensitivity/d108_vehicle_prices_hoppe_*.yaml). The run name gets '_sens_<stem>' per file, so the folder
never collides with the base case.

--dry-run does step 1 only (no solver, no gate, no manifest) and prints the LP count of every step.
Solves are for run-orchestrator (project rule 4).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import yaml

from .run import (
    REPO,
    SETTINGS_FILE,
    band_rule,
    depot_chain,
    load_settings,
    markov_settings,
    run_variant_module,
    threads_per_lp,
)

HYBRID_SETTINGS_FILE = REPO / "configs" / "checks" / "timing_hybrid.yaml"
HYBRID_BLOCK = "timing_hybrid"


def load_hybrid_settings(path: Path = HYBRID_SETTINGS_FILE) -> Dict:
    """Read the timing_hybrid block of the settings file and return it checked.

    Raises ValueError if the block is missing.
    """
    from .hybrid import check_settings

    block = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get(HYBRID_BLOCK)
    if not block:
        raise ValueError(f"no '{HYBRID_BLOCK}' block in {path}")
    return check_settings(block)


def check_settings_overrides(hybrid: Mapping, overrides: Mapping) -> Dict:
    """The settings with every CLI override that is not None, checked again as a whole (a combination of
    file value and override can be invalid, e.g. resolution 'stage' with rate_mode 'linear_legal_toll')."""
    from .hybrid import check_settings

    out = dict(hybrid)
    out.update({k: v for k, v in overrides.items() if v is not None})
    return check_settings(out)


def hybrid_run_name(
    depot: str,
    space: str,
    bands: str,
    c3_floor_in_b: bool,
    resolution: str,
    grid_axes: str,
    *,
    depot_cost: str = "coupled",
    nodes_suffix: Optional[int] = None,
    public_split: Optional[str] = None,
    capital_booking: str = "stage_annuity",
) -> str:
    """'<depot>_adp_hybrid[_stage][_group][_decoupled|_decoupled_mix[_ref]][_n<k>]_<space>[_c3]_<bands>'. Class axes
    keep the name of the runs up to v3.9, group axes (D107) are marked, so the checks V1 (class) and V2 (group) on
    the stage grid never share a run folder. '_decoupled': D115 (a). '_decoupled_mix': D162 M1, '_ref' with the
    reference chain as the source of the public share, '_capped' with the capped screen, no mark for the screen.
    '_n<k>': a node count per axis other than the settings
    file's (D109 staffel), passed by main only then."""
    from .hybrid import DEPOT_COSTS, GRID_AXES, PUBLIC_SPLIT_SOURCES
    from .provenance import run_name

    if grid_axes not in GRID_AXES:
        raise ValueError(f"grid_axes must be one of {GRID_AXES}, got {grid_axes!r}")
    if depot_cost not in DEPOT_COSTS:
        raise ValueError(f"depot_cost must be one of {DEPOT_COSTS}, got {depot_cost!r}")
    if public_split is not None and (depot_cost != "decoupled_mix" or public_split not in PUBLIC_SPLIT_SOURCES):
        raise ValueError(
            f"public_split {public_split!r} needs depot_cost 'decoupled_mix' and one of {PUBLIC_SPLIT_SOURCES}"
        )
    label = "_adp_hybrid_" + ("" if resolution == "annual" else "stage_") + ("group_" if grid_axes == "group" else "")
    label += "decoupled_" if depot_cost == "decoupled" else ""
    label += "decoupled_mix_" if depot_cost == "decoupled_mix" else ""
    label += {"reference": "ref_", "screen_capped": "capped_"}.get(public_split or "", "")
    from .hybrid import CAPITAL_BOOKINGS

    if capital_booking not in CAPITAL_BOOKINGS:
        raise ValueError(f"capital_booking must be one of {CAPITAL_BOOKINGS}, got {capital_booking!r}")
    label += "vintage_" if capital_booking == "vintage" else ""
    label += f"n{int(nodes_suffix)}_" if nodes_suffix is not None else ""
    return run_name(depot, space, bands, c3_floor_in_b).replace("_adp_", label, 1)


def extra_configs(paths: Optional[Sequence[Path]]) -> list:
    """--extra-config files as absolute paths inside the repo, each must exist (D162 M6)."""
    out = []
    for p in paths or []:
        q = (REPO / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        if not q.is_file():
            raise FileNotFoundError(f"--extra-config {p}: no such file")
        try:
            q.relative_to(REPO)
        except ValueError:
            raise ValueError(f"--extra-config {p} must lie inside the repo (provenance of the config stack)") from None
        out.append(q)
    return out


def sens_suffix(extra: Sequence[Path]) -> str:
    """'_sens_<stem>' per extra config file, lower case, the characters of a run name only."""
    out = ""
    for p in extra:
        stem = Path(p).stem.lower()
        if not all(ch.isalnum() or ch == "_" for ch in stem):
            raise ValueError(f"config file name {Path(p).name!r} may contain only a-z, 0-9 and _ for the run name")
        out += f"_sens_{stem}"
    return out


def decoupled_plan(num_stages: int) -> Dict:
    """LP count of a decoupled run (D115 a): the reference chain and the policy chain, nothing else."""
    return {
        "grid_nodes_per_stage": [0] * num_stages,
        "lp_grid": 0,
        "lp_validation": 0,
        "lp_reference_chain": num_stages,
        "lp_recomputation": num_stages,
        "lp_markov_upper_bound": 0,
        "lp_total_upper_bound": 2 * num_stages,
    }


def build_model(
    trucks,
    groups_rule,
    settings: Mapping,
    hybrid: Mapping,
    years: Sequence[int],
    stage_duration: int,
    max_age_years: float,
    space_label: str,
    c3_in_b: bool,
    wacc: float,
):
    """Periods, groups on the period grid, period space, depot weights, axes and grid. No solver."""
    from .groups import build_groups
    from .hybrid import axes_of, build_depot_grid, build_period_space, build_periods, depot_weights, retime_trucks

    periods = build_periods(years, stage_duration, hybrid["resolution"])
    timed = retime_trucks(trucks, max_age_years, periods)
    groups = build_groups(timed, groups_rule, tie_break=settings["tie_break"])
    space = build_period_space(groups, periods, len(years), space_label, c3_floor_in_b=c3_in_b)
    weights = depot_weights(periods, hybrid["depot_fleet"], wacc)
    axes = axes_of(groups, hybrid["grid_axes"])
    grid = build_depot_grid(space, periods, len(years), axes, weights, hybrid["grid_max_nodes_per_axis"])
    return periods, groups, space, weights, axes, grid


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the hybrid ADP command."""
    ap = argparse.ArgumentParser(
        prog="python -m tandem.plan.timing.hybrid_run", description="Hybrid ADP of D97 (b) for one depot"
    )
    ap.add_argument("--depot", required=True)
    ap.add_argument("--space", required=True, choices=["A", "B"])
    ap.add_argument("--bands", required=True, help="single, per_truck or quantile<k> (D87 (1))")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scenario", type=Path, default=None)
    ap.add_argument(
        "--extra-config",
        type=Path,
        action="append",
        default=None,
        help="sensitivity file appended to the base chain (repeatable, D162 M6), run name '_sens_<stem>'",
    )
    ap.add_argument("--settings", type=Path, default=SETTINGS_FILE)
    ap.add_argument("--hybrid-settings", type=Path, default=HYBRID_SETTINGS_FILE)
    ap.add_argument("--resolution", choices=["annual", "stage"], default=None, help="override of the settings")
    ap.add_argument("--depot-fleet", choices=["bet_years", "stage_end"], default=None, help="override, point 1")
    ap.add_argument(
        "--grid-axes",
        choices=["class", "group"],
        default=None,
        help="override of the grid axes, point 3 (D107: group, class kept for the check V1)",
    )
    ap.add_argument("--grid-max-nodes", type=int, default=None, help="override, point 3")
    ap.add_argument(
        "--rate-mode",
        choices=["stage_constant", "linear", "linear_legal_toll"],
        default=None,
        help="override of the prices inside a stage (section 12, D99 question 1)",
    )
    ap.add_argument(
        "--depot-cost",
        choices=["coupled", "decoupled", "decoupled_mix"],
        default=None,
        help="override, D115 (a): decoupled = fleet decision without the depot cost term, "
        "decoupled_mix (D162 M1) = decoupled with each truck's public share at the public price",
    )
    ap.add_argument(
        "--capital-booking",
        choices=["stage_annuity", "vintage"],
        default=None,
        help="override, D162 M2: vintage = BET capital on purchase-price accounting (stage grid only)",
    )
    ap.add_argument(
        "--public-split",
        choices=["reference", "screen", "screen_capped"],
        default=None,
        help="decoupled_mix only: source of each truck's public share (default reference, D163 revised)",
    )
    ap.add_argument("--c3-floor-in-b", action="store_true")
    ap.add_argument("--no-markov", action="store_true")
    ap.add_argument("--markov-extra-states", type=int, default=None)
    ap.add_argument("--markov-max-predecessors", type=int, default=None)
    ap.add_argument("--markov-seed", type=int, default=None)
    ap.add_argument("--threads-per-lp", type=int, default=None)
    ap.add_argument("--vm", default="(local)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-untagged", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="count periods, states and LPs only, no solver")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry: run the hybrid ADP for one depot and write plan, manifest and results into the run folder.

    Returns 0 when the policy chain and the reference chain are complete, 1 otherwise, and 2 on invalid input.
    """
    args = build_parser().parse_args(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)

    from . import provenance as pv
    from .hybrid import DEFAULT_PUBLIC_SPLIT, grid_exact_at_states, lp_plan, require_decided

    settings = load_settings(args.settings)
    file_hybrid = load_hybrid_settings(args.hybrid_settings)
    hybrid = check_settings_overrides(
        file_hybrid,
        {
            "resolution": args.resolution,
            "depot_fleet": args.depot_fleet,
            "grid_axes": args.grid_axes,
            "grid_max_nodes_per_axis": args.grid_max_nodes,
            "rate_mode": args.rate_mode,
            "depot_cost": args.depot_cost,
            "capital_booking": args.capital_booking,
        },
    )
    decoupled = hybrid["depot_cost"] in ("decoupled", "decoupled_mix")
    if args.public_split is not None and hybrid["depot_cost"] != "decoupled_mix":
        print("--public-split needs --depot-cost decoupled_mix")
        return 2
    public_split = (args.public_split or DEFAULT_PUBLIC_SPLIT) if hybrid["depot_cost"] == "decoupled_mix" else None
    nodes_suffix = (
        hybrid["grid_max_nodes_per_axis"]
        if not decoupled and hybrid["grid_max_nodes_per_axis"] != file_hybrid["grid_max_nodes_per_axis"]
        else None
    )
    c3_in_b = bool(settings["c3_floor_in_b"]) or args.c3_floor_in_b
    markov = markov_settings(settings, args.markov_extra_states, args.markov_max_predecessors, args.markov_seed)
    threads = threads_per_lp(args.workers, args.threads_per_lp)
    configs, scenario, base_variant = depot_chain(args.depot)
    extra = extra_configs(args.extra_config)
    configs = configs + extra
    scenario = args.scenario.resolve() if args.scenario else scenario
    name = hybrid_run_name(
        args.depot,
        args.space,
        args.bands,
        c3_in_b,
        hybrid["resolution"],
        hybrid["grid_axes"],
        depot_cost=hybrid["depot_cost"],
        nodes_suffix=nodes_suffix,
        public_split=public_split if public_split != "screen" else None,
        capital_booking=hybrid["capital_booking"],
    )
    name += sens_suffix(extra)
    out = (args.out if args.out is not None else REPO / "runs" / name).resolve()
    if not scenario.is_file():
        print(f"scenario template not found: {scenario} (data/ is not in git, pass --scenario)")
        return 2

    prov = run_id = None
    if not args.dry_run:
        require_decided(hybrid)
        prov = pv.gate(REPO, allow_untagged=args.allow_untagged)
        run_id = pv.check_out_folder(out, args.resume, prov) or pv.build_timing_run_id(name, prov)
    out.mkdir(parents=True, exist_ok=True)
    command = "python -m tandem.plan.timing.hybrid_run " + " ".join(shlex.quote(a) for a in argv_list)

    from .stage_eval import RevoletionStageSolver, THREADS_ENV, trucks_from_optimizer, unlink_timeseries

    if threads is not None:
        os.environ[THREADS_ENV] = str(threads)
    solver = RevoletionStageSolver(configs, scenario, out / "work", link_inputs=not args.dry_run)
    config = solver.config
    years = [int(y) for y in config.stages]
    trucks = trucks_from_optimizer(solver.base)
    periods, groups, space, weights, axes, grid = build_model(
        trucks,
        band_rule(args.bands),
        settings,
        hybrid,
        years,
        int(config.stage_duration_years),
        float(config.fleet_replacement.icet_max_age_years),
        args.space,
        c3_in_b,
        float(config.wacc),
    )
    plan = (
        decoupled_plan(len(years))
        if decoupled
        else lp_plan(
            grid,
            hybrid["validation_points_per_stage"],
            markov["extra_states_per_stage"],
            markov["max_predecessors"],
            len(years),
        )
    )
    states = [space.count_states(t) for t in range(space.num_stages)]
    plan.update(
        periods=len(periods),
        states_per_period=states,
        states_total=sum(states),
        dense_grid=int(math.prod(h + 1 for h in space.upper())),
        grid_exact_at_states=grid_exact_at_states(space, periods, grid, weights),
    )
    head = {
        "run_id": run_id,
        "run_name": name,
        "depot": args.depot,
        "base_variant": base_variant,
        "space": args.space,
        "bands": args.bands,
        "c3_floor_in_b": c3_in_b if args.space == "B" else None,
        "tie_break": settings["tie_break"],
        "workers": args.workers,
        "threads_per_lp": threads,
        "markov": None if (args.no_markov or decoupled) else markov,
        "years": years,
        "periods": [[p.year, p.duration, p.stage_index] for p in periods],
        "configs": [str(c.relative_to(REPO)) for c in configs],
        "scenario": str(scenario),
        **({"extra_configs": [str(c.relative_to(REPO)) for c in extra]} if extra else {}),
        "code_version": prov.git_sha if prov else None,
        "model_version": prov.model_version if prov else None,
        "settings": settings,
        "hybrid": hybrid,
        "axes": [[list(groups.groups[gi].key) for gi in ax] for ax in axes],
        "grid_nodes": [[list(ax) for ax in st] for st in grid.nodes_by_stage],
        "groups": [
            {
                "key": list(g.key),
                "size": g.size,
                "members": list(g.members),
                "km_range": list(g.km_range),
                "due_periods": list(g.due_stages),
            }
            for g in groups.groups
        ],
        "out_of_scope": list(groups.out_of_scope),
        "plan": plan,
    }
    if public_split is not None:
        head["public_split"] = public_split  # decoupled_mix only, the other modes keep their head
    (out / "plan.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: head[k]
                for k in ("run_id", "depot", "space", "bands", "c3_floor_in_b", "hybrid", "grid_nodes", "plan")
            },
            indent=2,
        )
    )
    if args.dry_run:
        return 0

    rv = run_variant_module()
    manifest = pv.TimingManifest(out, REPO, run_id, prov, name, configs, scenario, command, head)
    manifest.write(pv.STATUS_RUNNING)
    pv.write_run_md(out, run_id, prov, "running", args.vm, head, configs, scenario, REPO, rv, command)
    result = None
    try:
        if decoupled:
            result = _solve_decoupled(
                args, out, solver, config, years, periods, groups, space, weights, configs, scenario, c3_in_b, head
            )
        else:
            result = _solve(
                args,
                out,
                solver,
                config,
                years,
                periods,
                groups,
                space,
                weights,
                grid,
                hybrid,
                configs,
                scenario,
                c3_in_b,
                markov,
                head,
                prov,
            )
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"[:500]
        manifest.write(pv.STATUS_FAILED, reason)
        pv.write_run_md(out, run_id, prov, f"FAILED ({reason})", args.vm, head, configs, scenario, REPO, rv, command)
        raise
    finally:
        unlink_timeseries(out / "work")
    ok = bool(result.get("policy_chain", {}).get("complete") and result.get("reference_chain", {}).get("complete"))
    status = pv.STATUS_DONE if ok else pv.STATUS_FAILED
    reason = None if ok else "reference or policy chain incomplete"
    manifest.write(status, reason, result)
    pv.write_run_md(
        out,
        run_id,
        prov,
        "done" if ok else f"FAILED ({reason})",
        args.vm,
        head,
        configs,
        scenario,
        REPO,
        rv,
        command,
        result,
    )
    print(f"[{run_id}] {'done' if ok else 'FAILED'}")
    return 0 if ok else 1


def scenario_reader(stage_dir: Path, column: Optional[str] = None):
    """value(year, key) of row bev,<key> in the stage scenarios a chain wrote (scenario_stage_<year>.csv).

    ScenarioBuilder writes block, key and the one scenario column it kept, named after the template
    column. `column` None (the optimizer's default scenario_column, ScenarioBuilder then took the
    template's first data column) means that sole column of the file. Run
    2026-11-08_depot_a_adp_hybrid_b_quantile2_v3.7 indexed the frame with None and died with KeyError None.
    Every miss (file, column, row, duplicate row, empty or non-numeric value) raises with the parameter,
    the stage year and the file. Nothing has a default."""
    import pandas as pd

    cache: Dict[int, tuple] = {}

    def frame(year: int, key: str):
        if year not in cache:
            path = Path(stage_dir) / f"scenario_stage_{year}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"parameter bev,{key} of stage {year}: stage scenario {path} does not exist")
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            data = [c for c in df.columns if c not in ("block", "key")]
            if column is None:
                if len(data) != 1:
                    raise ValueError(
                        f"parameter bev,{key} of stage {year}: {path} must hold exactly one scenario "
                        f"column next to block,key, found {data}"
                    )
                col = data[0]
            else:
                if column not in data:
                    raise ValueError(
                        f"parameter bev,{key} of stage {year}: no scenario column {column!r} in {path}, found {data}"
                    )
                col = column
            cache[year] = (path, df, col)
        return cache[year]

    def value(year: int, key: str, block: str = "bev") -> float:
        path, df, col = frame(year, key)
        rows = df[(df["block"] == block) & (df["key"] == key)]
        where = f"parameter {block},{key} of stage {year} in {path} (column {col!r})"
        if rows.empty:
            raise ValueError(f"{where}: row missing")
        if len(rows) > 1:
            raise ValueError(f"{where}: {len(rows)} rows, expected one")
        raw = str(rows[col].values[0]).strip()
        try:
            out = float(raw)
        except ValueError:
            raise ValueError(f"{where}: value {raw!r} is not a number") from None
        if not math.isfinite(out):
            raise ValueError(f"{where}: value {raw!r} is not finite")
        return out

    return value


def annual_km_of(base) -> Dict[str, float]:
    """Annual km per truck the optimizer read (SequentialStageOptimizer._annual_km). The hybrid vehicle
    cost needs them, the optimizer reads them only with fleet_replacement.diesel_opex_in_objective true."""
    km = getattr(base, "_annual_km", None)
    if km is None:
        raise ValueError(
            "the hybrid vehicle cost needs the annual km per truck, the optimizer has none "
            "(fleet_replacement.diesel_opex_in_objective is off in this config chain)"
        )
    return dict(km)


def _solve(
    args,
    out,
    solver,
    config,
    years,
    periods,
    groups,
    space,
    weights,
    grid,
    hybrid,
    configs,
    scenario,
    c3_in_b,
    markov,
    head,
    prov,
):
    from .dp import markov_check, markov_sample
    from .groups import vehicle_number
    from .hybrid import (
        aggregate,
        coarse_grid,
        dense_backward_dp,
        depot_cost_at_node,
        depot_gap_decomposition,
        interpolation_error,
        node_trucks,
        period_cost_arrays,
        stage_assignment,
        stage_counts,
        stage_vehicle_table,
        switch_periods,
        validation_points,
        vehicle_cost_params_from_chain,
        VehicleCostTable,
    )
    from .provenance import RESULT_FILE
    from .stage_eval import CachedStageEvaluator, StageRequest, chain_digest, run_chain

    started = time.time()
    chain = chain_digest(configs, scenario, prov.git_sha)
    evaluator = CachedStageEvaluator(solver, out / "lp_cache", chain=chain, config=config, workers=args.workers)

    # 2. reference chain, fixed inheritance (design point 4) and the BET prices of the stage scenarios
    ref = run_chain(configs, scenario, out / "reference_chain", label="reference")
    if not ref["complete"]:
        return {"reference_chain": {"complete": False, "error": ref.get("error")}, "policy_chain": {}}
    inheritance = [None] + [s["outputs"] for s in ref["stages"][:-1]]
    params = vehicle_cost_params_from_chain(
        config, scenario_reader(out / "reference_chain" / "stages", solver.base.scenario_column), hybrid["rate_mode"]
    )
    km = annual_km_of(solver.base)
    shares = solver.base._toll_shares.share_by_vehicle if solver.base._toll_shares is not None else None
    # the chain's own booking (stage_constant), whatever the rate mode of the period grid (D107 diagnosis 2)
    stage_table = stage_vehicle_table(params, groups, years, int(config.stage_duration_years), km, shares)
    vintage = vintage_terms(hybrid, config, solver, out / "reference_chain", params, periods)
    period_table = VehicleCostTable(
        params, groups, periods, km, shares, bet_extra_by_period=vintage[1] if vintage else None
    )

    def trucks_of(node):
        return tuple(sorted(node_trucks(groups, grid.axes, node)))

    def batch(requests):
        reqs = [StageRequest(t, int(years[t]), trucks_of(n), inh) for t, n, inh in requests]
        recs = evaluator.evaluate_many(reqs, progress=True)
        return [((r["cost_eur"] if r.get("cost_eur") is not None else math.inf), r.get("outputs")) for r in recs]

    # 3. grid LPs, depot cost per node, validation LPs
    requests = [(k, node, inheritance[k]) for k in range(len(years)) for node in grid.nodes(k)]
    val_points = {
        k: validation_points(grid, k, hybrid["validation_points_per_stage"], markov["seed"]) for k in range(len(years))
    }
    requests += [(k, pt, inheritance[k]) for k in range(len(years)) for pt in val_points[k]]
    results = batch(requests)
    lp_cost = [dict() for _ in years]
    outputs = [dict() for _ in years]
    depot = [dict() for _ in years]
    exact_val = [dict() for _ in years]
    for (k, node, _), (cost, outp) in zip(requests, results):
        d = depot_cost_at_node(cost, trucks_of(node), stage_table, k)
        if node in set(grid.nodes(k)):
            lp_cost[k][node], outputs[k][node], depot[k][node] = cost, outp, d
        else:
            exact_val[k][node] = d
    th = dict(threshold_eur=markov["threshold_eur"], threshold_pct=markov["threshold_pct"])
    interp_err = {str(years[k]): interpolation_error(grid, k, depot[k], exact_val[k], **th) for k in range(len(years))}
    coarse_err = {}
    for k in range(len(years)):
        longest = max(len(ax) for ax in grid.nodes_by_stage[k])
        for m in range(2, longest):
            cg = coarse_grid(grid, m)
            cnodes = set(cg.nodes(k))
            exact = {n: v for n, v in depot[k].items() if n not in cnodes}
            if exact and all(n in depot[k] for n in cnodes):
                coarse_err.setdefault(str(m), {})[str(years[k])] = interpolation_error(
                    cg, k, {n: depot[k][n] for n in cnodes}, exact, **th
                )

    # 4. DP over the dense period grid
    arrays = period_cost_arrays(space, period_table, grid, depot, weights)
    dp = dense_backward_dp(arrays)
    switch = switch_periods(groups, dp.path)
    stages_of = stage_assignment(switch, periods, weights)
    m_k = stage_counts(dp.path, periods, grid.axes, weights, len(years))

    # reference consistency: the reference stage's own depot cost against the interpolated D_k there
    consistency = []
    for s in ref["stages"]:
        k = s["stage_index"]
        bet = [v for v in s["bet_ids"] if v not in groups.out_of_scope]
        m = aggregate(groups.counts_for_vehicles(bet), grid.axes)
        d_ref = depot_cost_at_node(s["cost_eur"], bet, stage_table, k)
        try:
            d_int = float(grid.interpolate(k, depot[k], [m])[0])
        except ValueError:
            d_int = None
        consistency.append(
            {
                "year": s["year"],
                "axis_counts": list(m),
                "reference_depot_eur": d_ref,
                "interpolated_depot_eur": d_int,
                "difference_eur": (d_int - d_ref) if d_int is not None else None,
            }
        )

    # 5. exact recomputation through the stage chain
    rec = run_chain(
        configs,
        scenario,
        out / "policy_chain",
        label="policy",
        electrification_stage=stages_of,
        space=args.space,
        check_c3_target=(args.space == "A" or c3_in_b),
    )
    recomputation = {"dp_value": dp.value, "recomputed_value": None, "gap": None, "complete": rec["complete"]}
    if rec["complete"]:
        depot_chain = [
            depot_cost_at_node(
                s["cost_eur"], [v for v in s["bet_ids"] if v not in groups.out_of_scope], stage_table, s["stage_index"]
            )
            for s in rec["stages"]
        ]
        vehicle = [period_table.fleet_cost(p, n) for p, n in enumerate(dp.path)]
        total = float(sum(depot_chain) + sum(vehicle))
        depot_dp = [
            sum(
                weights[i]
                * float(
                    grid.interpolate(
                        periods[i].stage_index, depot[periods[i].stage_index], [aggregate(dp.path[i], grid.axes)]
                    )[0]
                )
                for i in range(len(periods))
                if periods[i].stage_index == k and weights[i] > 0
            )
            for k in range(len(years))
        ]
        recomputation.update(
            recomputed_value=total,
            gap=total - dp.value,
            gap_pct=100.0 * (total - dp.value) / abs(dp.value) if dp.value else None,
            depot_by_stage_chain_eur=depot_chain,
            depot_by_stage_dp_eur=depot_dp,
            vehicle_by_period_eur=vehicle,
            chain_cost_by_stage_eur=[s["cost_eur"] for s in rec["stages"]],
        )
        recomputation.update(depot_gap_decomposition(groups, grid, depot, stages_of, depot_dp, depot_chain))

    # 6. Markov check on the grid (design point 4)
    markov_report = None
    if not args.no_markov:
        policy_nodes = [
            min(grid.nodes(k), key=lambda n: (sum((a - b) ** 2 for a, b in zip(n, m_k[k])), n))
            for k in range(len(years))
        ]
        sample = markov_sample(grid, policy_nodes, markov["extra_states_per_stage"], markov["seed"])
        markov_report = markov_check(
            grid,
            lp_cost,
            outputs,
            sample,
            batch,
            policy=policy_nodes,
            max_predecessors=markov["max_predecessors"],
            seed=markov["seed"],
            **th,
        )

    result = dict(head)
    result.update(
        {
            "dp": dp.to_dict(),
            "policy_switch_year_by_truck": {
                v: periods[p].year
                for v, p in sorted(
                    ((v, p) for v, p in switch.items() if p is not None), key=lambda kv: (kv[1], vehicle_number(kv[0]))
                )
            },
            "policy_stage_by_truck": {
                v: years[k] for v, k in sorted(stages_of.items(), key=lambda kv: (kv[1], vehicle_number(kv[0])))
            },
            "policy_axis_counts_by_stage": {str(y): list(m) for y, m in zip(years, m_k)},
            "vehicle_cost_params": params.to_dict(),
            **(
                {"bet_vintage_params": vintage[0].to_dict(), "bet_vintage_term_by_period_eur": list(vintage[1])}
                if vintage
                else {}
            ),
            "depot_cost_by_node": {
                str(years[k]): {",".join(map(str, n)): v for n, v in depot[k].items()} for k in range(len(years))
            },
            "interpolation_error": interp_err,
            "coarse_grid_error": coarse_err,
            "recomputation": recomputation,
            "policy_chain": {k: rec.get(k) for k in ("complete", "tco_eur", "tco_vintage_eur", "error")},
            "reference_chain": {k: ref[k] for k in ("complete", "tco_eur", "tco_vintage_eur")},
            "reference_bet_by_stage": {str(s["year"]): s["bet_ids"] for s in ref["stages"]},
            "reference_consistency": consistency,
            "policy_minus_reference_tco_eur": (rec["tco_eur"] - ref["tco_eur"])
            if rec.get("tco_eur") is not None
            else None,
            "markov_check": markov_report,
            "wall_hours": (time.time() - started) / 3600.0,
        }
    )
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(
        f"DP value {dp.value:,.0f} EUR, recomputed {recomputation['recomputed_value']}, "
        f"reference TCO {ref['tco_eur']:,.0f} EUR, policy chain TCO {rec.get('tco_eur')}"
    )
    return result


def vintage_terms(hybrid: Mapping, config, solver, reference_folder: Path, params, periods):
    """capital_booking 'vintage' (D162 M2): (BetVintageParams, per-period BET term) from the reference chain's stage
    scenarios and the optimizer's renewal rule, None with 'stage_annuity' (the table is then unchanged)."""
    if hybrid["capital_booking"] != "vintage":
        return None
    from .hybrid import bet_vintage_params_from_chain, bet_vintage_period_terms

    park = getattr(config, "charging_park", None)
    read = scenario_reader(Path(reference_folder) / "stages", solver.base.scenario_column)
    vp = bet_vintage_params_from_chain(
        config, read, int(solver.base.fleet_state.bet_max_age_stages), park=bool(park is not None and park.enabled)
    )
    return vp, bet_vintage_period_terms(params, vp, periods)


def _template_of(base):
    """(effective template, resolved column) of the optimizer, as SequentialStageOptimizer resolves them."""
    col = base.scenario_column or base.scenario_builder.extract_scenario_column_names()[0]
    return base.scenario_builder.effective_template(col), col


def annual_kwh_of(base) -> Dict[str, float]:
    """Annual consumption per truck from the log the optimizer runs (its _bev_log_path and the configured
    scenario,sim_duration, Invariant 5)."""
    from ..fleet_state import _get_template_value
    from .hybrid import annual_consumption_kwh_from_bev_log

    template, col = _template_of(base)
    sim_days = float(_get_template_value(template, col, "scenario", "sim_duration"))
    return annual_consumption_kwh_from_bev_log(base._bev_log_path(col), base.fleet_state.fleet_size, sim_days)


def screen_public_shares(base, config, trucks, capped: bool = False) -> Dict:
    """Screen source of decoupled_mix (hybrid.public_cell_shares) on the log the optimizer runs, in its own view
    (effective template, scenario timestep and window). Every truck None when the chain has no usable charging
    park block (min_window_h), the reference chain is then the source (hybrid.resolve_public_shares)."""
    from ..charging_points import ChargePhysics
    from ..fleet_state import OptimizerVehiclePhysics, load_log_in_optimizer_view
    from .hybrid import public_cell_shares

    park = getattr(config, "charging_park", None)
    if park is None or not park.enabled or isinstance(park.min_window_h, str):
        return {v: None for v in trucks}
    template, col = _template_of(base)
    physics = OptimizerVehiclePhysics.from_template(template, col)
    log = load_log_in_optimizer_view(base._bev_log_path(col), physics)
    cap = None
    if capped:
        levels = getattr(config, "depot_charging_levels", None) or {}
        if not levels:
            raise ValueError("screen_capped needs depot_charging_levels for the refill cap")
        cap = float(max(float(k) for k in levels))
    return public_cell_shares(
        log, list(trucks), ChargePhysics.from_optimizer(physics), float(park.min_window_h), depot_cap_kw=cap
    )


def reference_stage_vehicles(chain_folder: Path) -> Dict[int, list]:
    """{stage year: vehicle records} of a finished chain (multi_stage_results.json of SequentialStageOptimizer)."""
    path = Path(chain_folder) / "multi_stage_results.json"
    if not path.is_file():
        raise FileNotFoundError(f"decoupled_mix needs the reference chain's vehicle records, {path} is missing")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(y): list(stage.get("vehicles") or []) for y, stage in data.items()}


def _solve_decoupled(
    args, out, solver, config, years, periods, groups, space, weights, configs, scenario, c3_in_b, head
):
    """D115 (a): reference chain, DP without D_k on the fleet-view vehicle cost, then the exact chain for the
    policy (it sizes the depot of exactly that fleet path). No grid LP, no Markov check. With depot_cost
    'decoupled_mix' (D162 M1) the fleet view prices each truck's public share at the public price."""
    from ..fleet_state import _get_template_value
    from .groups import vehicle_number
    from .hybrid import (
        VehicleCostTable,
        dense_backward_dp,
        fleet_only_cost_arrays,
        fleet_view_params_from_chain,
        stage_assignment,
        switch_periods,
        vehicle_cost_params_from_chain,
    )
    from .provenance import RESULT_FILE
    from .stage_eval import run_chain

    started = time.time()
    ref = run_chain(configs, scenario, out / "reference_chain", label="reference")
    if not ref["complete"]:
        return {"reference_chain": {"complete": False, "error": ref.get("error")}, "policy_chain": {}}
    read = scenario_reader(out / "reference_chain" / "stages", solver.base.scenario_column)
    params = vehicle_cost_params_from_chain(config, read, head["hybrid"]["rate_mode"])
    template, col = _template_of(solver.base)
    system = str(_get_template_value(template, col, "vehicles", "system")).strip()
    fleet_view = fleet_view_params_from_chain(
        config, read, system, bool(getattr(solver.base, "_ghg_quota_active", False))
    )
    km = annual_km_of(solver.base)
    kwh = annual_kwh_of(solver.base)
    shares = solver.base._toll_shares.share_by_vehicle if solver.base._toll_shares is not None else None
    mix = head["hybrid"]["depot_cost"] == "decoupled_mix"
    public_params = public_shares = share_origin = None
    if mix:
        from .hybrid import public_charging_params_from_chain, reference_cell_shares, resolve_public_shares

        public_params = public_charging_params_from_chain(config, read)
        scope = [v for g in groups.groups for v in g.members]
        screen = screen_public_shares(solver.base, config, scope, capped=head["public_split"] == "screen_capped")
        reference = reference_cell_shares(reference_stage_vehicles(out / "reference_chain"), kwh, public_params)
        public_shares, share_origin = resolve_public_shares(scope, years, head["public_split"], screen, reference)
    vintage = vintage_terms(head["hybrid"], config, solver, out / "reference_chain", params, periods)
    table = VehicleCostTable(
        params,
        groups,
        periods,
        km,
        shares,
        fleet_view=fleet_view,
        annual_kwh=kwh,
        public_charging=public_params,
        public_shares=public_shares,
        bet_extra_by_period=vintage[1] if vintage else None,
    )
    dp = dense_backward_dp(fleet_only_cost_arrays(space, table))
    switch = switch_periods(groups, dp.path)
    stages_of = stage_assignment(switch, periods, weights)

    rec = run_chain(
        configs,
        scenario,
        out / "policy_chain",
        label="policy",
        electrification_stage=stages_of,
        space=args.space,
        check_c3_target=(args.space == "A" or c3_in_b),
    )
    result = dict(head)
    result.update(
        {
            "depot_cost": head["hybrid"]["depot_cost"],
            "dp": dp.to_dict(),
            "policy_switch_year_by_truck": {
                v: periods[p].year
                for v, p in sorted(
                    ((v, p) for v, p in switch.items() if p is not None), key=lambda kv: (kv[1], vehicle_number(kv[0]))
                )
            },
            "policy_stage_by_truck": {
                v: years[k] for v, k in sorted(stages_of.items(), key=lambda kv: (kv[1], vehicle_number(kv[0])))
            },
            "vehicle_cost_params": params.to_dict(),
            "fleet_view_params": fleet_view.to_dict(),
            **(
                {"bet_vintage_params": vintage[0].to_dict(), "bet_vintage_term_by_period_eur": list(vintage[1])}
                if vintage
                else {}
            ),
            "annual_kwh_by_truck": {v: kwh[v] for v in sorted(kwh, key=vehicle_number)},
            **(
                {
                    "public_charging_params": public_params.to_dict(),
                    "public_share_by_truck": {
                        v: {str(y): list(sh) for y, sh in public_shares[v].items()}
                        for v in sorted(public_shares, key=vehicle_number)
                    },
                    "public_share_source_by_truck": {
                        v: share_origin[v] for v in sorted(share_origin, key=vehicle_number)
                    },
                }
                if mix
                else {}
            ),
            "recomputation": {
                "dp_value": dp.value,
                "complete": rec["complete"],
                "chain_cost_by_stage_eur": [s["cost_eur"] for s in rec.get("stages", [])],
            },
            "policy_chain": {k: rec.get(k) for k in ("complete", "tco_eur", "tco_vintage_eur", "error")},
            "reference_chain": {k: ref[k] for k in ("complete", "tco_eur", "tco_vintage_eur")},
            "reference_bet_by_stage": {str(s["year"]): s["bet_ids"] for s in ref["stages"]},
            "policy_minus_reference_tco_eur": (rec["tco_eur"] - ref["tco_eur"])
            if rec.get("tco_eur") is not None
            else None,
            "markov_check": None,
            "wall_hours": (time.time() - started) / 3600.0,
        }
    )
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(
        f"[{head['hybrid']['depot_cost']}] DP value {dp.value:,.0f} EUR (fleet view, no depot), reference TCO "
        f"{ref['tco_eur']:,.0f} EUR, "
        f"policy chain TCO {rec.get('tco_eur')}"
    )
    return result


if __name__ == "__main__":
    sys.exit(main())
