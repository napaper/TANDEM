"""
Write the scenario template of Depot C (UK) from the block ``scenario_template`` of
configs/preprocessing/uk_depot_c.yaml. data/ is not in git, this script makes the template
reproducible.

    python -m tandem.prepare.uk_depot_c.create_uk_depot_c_scenario

Start is the Depot A template (reference truck of D24, every technical row of the single-period depot energy system
study). Only the
configured rows change, each must already exist in the source (no row is invented). ``bev,num`` is
the vehicle count of the log the template points to, read from its vehicle map, so template and log
cannot disagree. The REVOL-E-TION run files listed under ``copy_from_source_dir`` are copied next to
the scenarios folder. A row value TODO(param) is written as such: the template loads, a run refuses it
(tandem.plan.scenario_builder.template_unsourced).

No network. Writes only under data/processed (not in git). Prints row counts, never telematics.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
VEHICLE_MAP_SUFFIX = "_vehicle_map.csv"


def _path(value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _guard(path: Path) -> None:
    parts = [p.lower() for p in path.resolve().parts]
    if not any(parts[i] == "data" and parts[i + 1] == "processed" for i in range(len(parts) - 1)):
        raise SystemExit(f"refusing to write outside data/processed (not in git): {path}")


def _format(value) -> str:
    """Scenario cell text. YAML numbers keep their written form (0 stays 0, xx.xx stays xx.xx)."""
    return str(value)


def build_template(source: pd.DataFrame, column: str, rows: dict, num_vehicles: int) -> pd.DataFrame:
    """The source template with its single scenario column renamed to `column`, the configured
    rows replaced and bev,num set. Raises on a row the source does not have."""
    value_cols = [c for c in source.columns if c not in ("block", "key")]
    if len(value_cols) != 1:
        raise ValueError(f"source template must have exactly one scenario column, has {value_cols}")
    out = source.rename(columns={value_cols[0]: column}).copy()
    changes = dict(rows)
    changes["bev,num"] = int(num_vehicles)
    for row, value in changes.items():
        block, key = [x.strip() for x in str(row).split(",", 1)]
        mask = (out["block"] == block) & (out["key"] == key)
        if mask.sum() != 1:
            raise ValueError(
                f"row {block},{key} occurs {int(mask.sum())} times in the source template, no row is added"
            )
        out.loc[mask, column] = _format(value)
    return out


def vehicles_of_log(log_csv: Path) -> int:
    """Return the number of vehicles in the vehicle map next to the log CSV, SystemExit if the map is missing."""
    vmap = log_csv.with_name(log_csv.stem + VEHICLE_MAP_SUFFIX)
    if not vmap.is_file():
        raise SystemExit(
            f"no vehicle map {vmap}: build the log first (python -m tandem.prepare.uk_depot_c.create_uk_depot_c_log)"
        )
    return int(len(pd.read_csv(vmap)))


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point: build the Depot C scenario template from the config and write it, return 0.

    With --dry-run only the summary is printed and nothing is written.
    """
    ap = argparse.ArgumentParser(description="Depot C scenario template from the config (no network).")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "preprocessing" / "uk_depot_c.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tcfg = cfg["scenario_template"]
    source_path = _path(tcfg["source"])
    out_path = _path(tcfg["output"])
    _guard(out_path)

    source = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    rows = tcfg["rows"]
    log_rel = rows["vehicles,filename"]
    log_csv = out_path.parent.parent / f"{log_rel}.csv"
    n = vehicles_of_log(log_csv)
    template = build_template(source, tcfg["column"], rows, n)

    todo = [
        f"{b},{k}"
        for b, k, v in template[["block", "key", tcfg["column"]]].itertuples(index=False)
        if str(v).startswith("TODO")
    ]
    print(
        f"template {out_path.relative_to(ROOT).as_posix() if out_path.is_relative_to(ROOT) else out_path}: "
        f"{len(template)} rows, {len(rows) + 1} set, bev,num {n}, TODO(param) rows {todo}"
    )
    if args.dry_run:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(out_path, index=False, lineterminator="\n")
    for name in tcfg.get("copy_from_source_dir") or []:
        src = source_path.parent.parent / name
        shutil.copyfile(src, out_path.parent.parent / name)
        print(f"copied {name}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
