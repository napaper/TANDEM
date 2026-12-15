#!/usr/bin/env python3
"""results_by_class.py: split any per-vehicle result of a run by D37 electrification class (D58, v2.0).

Since model version v2.0 every stage of multi_stage_results.json carries `vehicles`, one record per
truck (src/tandem/plan/vehicle_records.py). This module reads them and returns a table
stage_year x class for any per-vehicle field, or the number of trucks. The dashboard and
analysis/tco_comparison.py (--by-class) use it.

Classes: 1 depot charging only, 2 public charging on exception days, 3 needs an adapted tour (D37).
A truck without a class (c2_backup not 'strict') goes to the column 'unclassified'.

What cannot be split. Costs REVOL-E-TION books outside the vehicle blocks (depot PV, storage, grid
connection, grid energy, depot maintenance) are depot-level. tco_by_class reports them as one
column 'depot_not_allocated' and never spreads them over the classes (D59 open).

v1.0 runs carry only class counts (electrification_classes) and are refused with VehicleRecordsError.

Usage:
    python analysis/results_by_class.py depot_a_base --series v4.0 --kpi diesel_opex_discounted_eur
    python analysis/results_by_class.py depot_a_base --series v4.0 --kpi count --powertrain bet
    python analysis/results_by_class.py runs/depot_a_base --series any --tco     (a path is an unchecked override)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lookup as rl  # noqa: E402

CLASSES = (1, 2, 3)
UNCLASSIFIED = "unclassified"
DEPOT = "depot_not_allocated"
# Per-vehicle cost terms that make up a truck's TCO share in a stage (EUR, base year, positive = cost).
VEHICLE_TCO_FIELDS = (
    "bet_capex_discounted_eur",
    "bet_mntex_discounted_eur",
    "bet_opex_discounted_eur",
    "diesel_fuel_discounted_eur",
    "diesel_maintenance_discounted_eur",
    "icet_capex_discounted_eur",
)
TOLL_TCO_FIELDS = ("toll_diesel_discounted_eur", "toll_bet_discounted_eur")
"""D25: per-vehicle toll, part of the vehicle TCO in runs with toll (stage field toll_discounted_eur)."""
FLEET_TOTAL_FIELDS = ("fleet_capex_discounted_eur", "fleet_mntex_discounted_eur", "fleet_opex_discounted_eur")
NON_KPI_FIELDS = ("id", "class", "in_scope", "powertrain", "stage_block", "stage_year")


class VehicleRecordsError(ValueError):
    """The run has no per-vehicle records, or the field asked for is not one."""


RunLike = Union[str, Path, Dict[int, Dict]]


def load_results(run: RunLike) -> Dict[int, Dict]:
    """Stages of a run folder (or an already loaded {year: stage} dict), keyed by int year."""
    if isinstance(run, dict):
        return {int(k): v for k, v in run.items()}
    path = Path(run)
    if path.is_dir():
        path = path / "multi_stage_results.json"
    if not path.is_file():
        raise VehicleRecordsError(f"{path}: multi_stage_results.json not found")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def has_vehicle_records(run: RunLike) -> bool:
    """Return True if the run has stages and every stage carries a 'vehicles' list (model v2.0 or later)."""
    stages = load_results(run)
    return bool(stages) and all(isinstance(s.get("vehicles"), list) for s in stages.values())


def load_vehicle_records(run: RunLike) -> pd.DataFrame:
    """All records of all stages as one table with a column stage_year. Clear error for v1.0 runs."""
    stages = load_results(run)
    missing = sorted(y for y, s in stages.items() if not isinstance(s.get("vehicles"), list))
    if missing:
        raise VehicleRecordsError(
            f"{run if not isinstance(run, dict) else 'run'}: stages {missing} carry no per-vehicle records "
            "('vehicles'). They are written from model version v2.0 on (D58). A v1.0 run only has the class "
            "counts in 'electrification_classes'. Re-run the case on v2.0 to split results by class."
        )
    rows = []
    for year in sorted(stages):
        for rec in stages[year]["vehicles"]:
            rows.append({"stage_year": year, **rec})
    return pd.DataFrame(rows)


def _class_label(value) -> Union[int, str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return UNCLASSIFIED
    return int(value)


def split_by_class(
    run: Union[RunLike, pd.DataFrame], kpi: str, *, powertrain: Optional[str] = None, in_scope: Optional[bool] = None
) -> pd.DataFrame:
    """Table stage_year x class of the per-vehicle field `kpi` summed over trucks, or of the number
    of trucks for kpi 'count'. `powertrain` 'bet' or 'icet' and `in_scope` filter first. Columns
    1, 2, 3 always, 'unclassified' only if a truck has no class. A field that is None for a truck
    (term not computed in the run) makes the cell NaN, never zero."""
    df = run if isinstance(run, pd.DataFrame) else load_vehicle_records(run)
    if kpi != "count":
        if kpi in NON_KPI_FIELDS or kpi not in df.columns:
            fields = sorted(c for c in df.columns if c not in NON_KPI_FIELDS)
            raise VehicleRecordsError(
                f"{kpi!r} is not a per-vehicle field. Per-vehicle fields: {fields}. Depot-level stage KPIs "
                "are not split by class (D59), see tco_by_class for the unallocated depot part."
            )
    years = sorted(df["stage_year"].unique())
    if powertrain is not None:
        if powertrain not in ("bet", "icet"):
            raise ValueError(f"powertrain must be 'bet' or 'icet', got {powertrain!r}")
        df = df[df["powertrain"] == powertrain]
    if in_scope is not None:
        df = df[df["in_scope"] == in_scope]
    df = df.assign(_cls=[_class_label(v) for v in df["class"]])
    columns = list(CLASSES) + ([UNCLASSIFIED] if (df["_cls"] == UNCLASSIFIED).any() else [])
    out = pd.DataFrame(0.0, index=pd.Index(years, name="stage_year"), columns=columns)
    for (year, cls), group in df.groupby(["stage_year", "_cls"]):
        if kpi == "count":
            out.loc[year, cls] = float(len(group))
        else:
            values = pd.to_numeric(group[kpi], errors="coerce")
            out.loc[year, cls] = float("nan") if values.isna().any() else float(values.sum())
    if kpi == "count":
        out = out.astype(int)
    return out


def tco_by_class(run: RunLike) -> pd.DataFrame:
    """Per stage the vehicle TCO share of each class (VEHICLE_TCO_FIELDS) and the depot part that is
    not allocated, so that the row sums to -npv_discounted_tco. The depot part is
    -npv_discounted minus REVOL-E-TION's Fleet block. NaN where the run lacks a term. With toll
    (D25, every stage carries toll_discounted_eur) the per-vehicle toll counts as vehicle TCO."""
    stages = load_results(run)
    df = load_vehicle_records(stages)
    fields = VEHICLE_TCO_FIELDS
    if stages and all(s.get("toll_discounted_eur") is not None for s in stages.values()):
        fields = fields + TOLL_TCO_FIELDS
    table = sum(split_by_class(df, f) for f in fields)
    depot = []
    for year in table.index:
        s = stages[int(year)]
        if s.get("npv_discounted") is None or any(s.get(f) is None for f in FLEET_TOTAL_FIELDS):
            depot.append(float("nan"))
        else:
            depot.append(-float(s["npv_discounted"]) - sum(float(s[f]) for f in FLEET_TOTAL_FIELDS))
    table[DEPOT] = depot
    return table


def main(argv=None) -> int:
    """Command line entry point: print the class split of a per-vehicle KPI (--kpi) or the TCO by class (--tco)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "run", help="run folder with multi_stage_results.json (a path) or a variant name resolved in --series"
    )
    ap.add_argument("--runs-dir", default=None, help="default runs/")
    rl.add_argument_series(ap)
    ap.add_argument("--kpi", help="per-vehicle field, or 'count'")
    ap.add_argument("--powertrain", choices=("bet", "icet"))
    ap.add_argument("--tco", action="store_true", help="vehicle TCO per class plus the unallocated depot part")
    a = ap.parse_args(argv)
    folder = rl.resolve_folder(a.run, rl.series_or_none(a.series), a.runs_dir)
    if a.tco:
        print(tco_by_class(folder).to_string())
    elif a.kpi:
        print(split_by_class(folder, a.kpi, powertrain=a.powertrain).to_string())
    else:
        ap.error("give --kpi or --tco")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
