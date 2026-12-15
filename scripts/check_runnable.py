#!/usr/bin/env python3
"""check_runnable.py: would a variant run, and if not, what blocks it. Starts nothing.

    python scripts/check_runnable.py --variant uk_depot_c_base
    python scripts/check_runnable.py --variant uk_depot_c_base \\
        --extra configs/sensitivity/uk_hgv_levy_bet_from_2031.yaml

Checks, without a solver and without writing a run folder, the same gates a run passes first:
1. MultiStageConfig.unsourced_parameters of the variant's chain (project rule 3, every wired key
   still TODO(param), including scenario_overrides),
2. scenario_builder.template_unsourced of the scenario template (TODO(param) rows, refused by
   SequentialStageOptimizer),
3. the input files the template names (vehicle log with its vehicle map, PV series, timeframe mapper,
   load profile file if any) exist next to the template,
4. bev,num of the template equals demand.base_num_vehicles of the chain.
Exit code 0 = nothing blocks, 1 = blocked (list printed). The version tag gate of run_variant.py is
not part of this check.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tandem.plan.config_loader import MultiStageConfig  # noqa: E402
from tandem.plan.scenario_builder import template_unsourced  # noqa: E402


def _run_variant():
    spec = importlib.util.spec_from_file_location("run_variant", ROOT / "scripts" / "run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _value(template: pd.DataFrame, column: str, block: str, key: str):
    rows = template[(template["block"] == block) & (template["key"] == key)]
    return None if rows.empty else str(rows[column].iloc[0]).strip()


def blockers(configs, scenario: Path) -> list:
    """Every reason the chain `configs` with the template `scenario` would not run."""
    out = []
    config = MultiStageConfig.from_yaml_chain([str(ROOT / c) for c in configs])
    out += [f"config: {k}" for k in config.unsourced_parameters()]
    if not scenario.is_file():
        return out + [f"scenario template missing: {scenario}"]
    template = pd.read_csv(scenario, dtype=str, keep_default_na=False)
    column = [c for c in template.columns if c not in ("block", "key")][0]
    out += [f"template: {row}" for row in template_unsourced(scenario, column)]
    input_dir = scenario.parent.parent
    log = _value(template, column, "vehicles", "filename")
    if log and not log.startswith("TODO"):
        log_csv = input_dir / f"{log}.csv"
        if not log_csv.is_file():
            out.append(f"file: vehicle log {log_csv.relative_to(ROOT)} missing")
        if not log_csv.with_name(log_csv.stem + "_vehicle_map.csv").is_file():
            out.append(f"file: vehicle map of {log_csv.name} missing")
    mapper = _value(template, column, "vehicles", "filename_mapper")
    if mapper and mapper != "None" and not (input_dir / f"{mapper}.py").is_file():
        out.append(f"file: timeframe mapper {mapper}.py missing")
    pv_file = _value(template, column, "pv", "filename")
    if (
        (_value(template, column, "pv", "data_source") or "").endswith("file")
        and pv_file
        and not (input_dir / pv_file).is_file()
    ):
        out.append(f"file: PV series {pv_file} missing")
    load = _value(template, column, "dem", "load_profile") or ""
    # the standard load profile ids of REVOL-E-TION's FixedDemand (blocks.FixedDemand._SLP_IDS)
    slp_ids = {"h0", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "l0", "l1", "l2", "h25", "g25", "l25", "s25", "p25"}
    if load and not load.startswith("TODO") and load.lower() not in {"const", "constant"} | slp_ids:
        if not (input_dir / (load if load.endswith(".csv") else f"{load}.csv")).is_file():
            out.append(f"file: load profile {load} missing")
    num = _value(template, column, "bev", "num")
    if num is not None and int(float(num)) != int(config.demand_base_num_vehicles):
        out.append(
            f"fleet: bev,num {num} of the template differs from demand.base_num_vehicles "
            f"{config.demand_base_num_vehicles}"
        )
    return out


def main(argv=None) -> int:
    """Command-line entry: print what blocks a variant from running.

    Returns exit code 0 when nothing blocks and 1 when at least one blocker is found.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="configs appended to the variant's chain")
    args = ap.parse_args(argv)
    variants = _run_variant().VARIANTS
    if args.variant not in variants:
        raise SystemExit(f"unknown variant {args.variant!r}")
    spec = variants[args.variant]
    configs = list(spec["configs"]) + list(args.extra)
    scenario = ROOT / spec.get("scenario", "data/processed/inputs/depot_a/scenarios/base_180d.csv")
    found = blockers(configs, scenario)
    print(f"{args.variant}: {' -> '.join(configs)}")
    print(f"template {scenario.relative_to(ROOT).as_posix()}")
    if not found:
        print("runnable: nothing blocks (version tag gate of run_variant.py not checked)")
        return 0
    print(f"BLOCKED, {len(found)} item(s):")
    for item in found:
        print(f"  - {item}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
