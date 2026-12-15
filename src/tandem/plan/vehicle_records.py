"""
Per-vehicle records per stage (D58, model version v2.0).

Why. Up to v1.0 a stage in multi_stage_results.json carried only counts per D37
electrification class (`electrification_classes`). To show any result split by class
(dashboard, analysis/results_by_class.py, analysis/tco_comparison.py --by-class) without
re-running, every stage now also stores one record per real truck under `vehicles`.

What a record holds. Identity and state (`id`, `class`, `in_scope`, `powertrain`,
`electrified_in_stage`), the truck's annual km, the C2 indicators FleetState already
computed once from the stage-1 log (D35, D37, D42), and the cost terms of the stage that
belong to this truck:

- ICET: its own share of the diesel terms of the series (fuel and maintenance after D41 b,
  ICET capital after D54), from diesel_opex.diesel_terms_by_vehicle. Each stage total is a
  sum over trucks, so the shares add up to it exactly, no allocation rule.
- Toll (D25): its own toll as ICET or BET (tandem.plan.toll), both drivetrains, summing to
  the stage toll fields.
- BET: REVOL-E-TION's own per-vehicle values. The summary CSV of a stage carries one
  ElectricVehicle block per BET (stage-local names bev0..bevN-1, in the order of
  FleetState.electrified_vehicle_ids, see fleet_state.select_and_rename_vehicles) with
  capex, mntex and opex. Their sum is REVOL-E-TION's Fleet block 'vehicles' (checked), so no
  allocation rule either. The opex of a BET contains its distance cost and the price of the
  public charging it drew (opex_spec_ext_ac/dc).

What a record does not hold. Costs REVOL-E-TION books outside the vehicle blocks (depot PV,
storage, grid connection, grid energy, depot maintenance) are depot-level and stay
unallocated here. Whether and how to split them by class is an open decision (D59).

Telematics rule. Aggregates per vehicle only (annual km, day counts, shares, energy per
year), never a time series.

Monetary values: EUR real, positive = cost. `*_discounted_eur` is discounted to the base
year like npv_discounted (Invariant 4). `bet_capex_prj_eur` is undiscounted, the quantity of
the stage field capex_prj_fleet. The term of the other powertrain is 0.0, a term the run did
not compute (diesel off, no icet_costs, stage infeasible) is None.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .fleet_state import BET, FleetState

__all__ = [
    "RECORDS_SCHEMA",
    "VEHICLE_BLOCK_CLASS",
    "FLEET_BLOCK",
    "find_summary_csv",
    "read_vehicle_blocks",
    "fleet_totals",
    "build_vehicle_records",
    "records_meta",
]

RECORDS_SCHEMA = 1
VEHICLE_BLOCK_CLASS = "ElectricVehicle"
FLEET_BLOCK = "vehicles"
_BLOCK_KEYS = ("capex_prj", "capex_dis", "mntex_dis", "opex_dis", "energy_ext_ac_yrl", "energy_ext_dc_yrl")
DIESEL_FIELDS = (
    "diesel_fuel_discounted_eur",
    "diesel_maintenance_discounted_eur",
    "diesel_opex_discounted_eur",
    "diesel_opex_eur",
    "icet_capex_discounted_eur",
    "icet_capex_eur",
)
TOLL_FIELDS = (
    "tolled_share",
    "toll_diesel_eur",
    "toll_diesel_discounted_eur",
    "toll_bet_eur",
    "toll_bet_discounted_eur",
)
"""D25: own toll of the truck in the stage (tandem.plan.toll.toll_terms_by_vehicle), both drivetrains.
None when the run has no toll (toll off, block absent, diesel term off)."""
BET_FIELDS = ("bet_capex_prj_eur", "bet_capex_discounted_eur", "bet_mntex_discounted_eur", "bet_opex_discounted_eur")


def _finite(value) -> Optional[float]:
    """JSON-safe float: NaN and infinities become None (the dashboard parses strict JSON)."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def find_summary_csv(result_dir) -> Optional[Path]:
    """The stage's REVOL-E-TION summary CSV, None if the stage wrote none (infeasible)."""
    if result_dir is None:
        return None
    files = sorted(Path(result_dir).glob("*_summary.csv"))
    return files[0] if files else None


def read_vehicle_blocks(summary_csv: Path) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Per ElectricVehicle block of a stage summary (stage-local name -> values) and the Fleet
    block totals, for the keys in _BLOCK_KEYS. A stage without BET has neither."""
    df = pd.read_csv(summary_csv)
    col = df.columns[-1]
    classes = {str(b): str(v) for b, k, v in zip(df["block"], df["key"], df[col]) if k == "classname"}
    units: Dict[str, Dict[str, float]] = {}
    fleet: Dict[str, float] = {}
    for block, key, value in zip(df["block"], df["key"], df[col]):
        block = str(block)
        if key not in _BLOCK_KEYS:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if classes.get(block) == VEHICLE_BLOCK_CLASS:
            units.setdefault(block, {})[key] = number
        elif block == FLEET_BLOCK:
            fleet[key] = number
    return units, fleet


def fleet_totals(fleet_block: Dict[str, float], discount_factor: float) -> Dict[str, Optional[float]]:
    """REVOL-E-TION's Fleet block as stage fields, discounted to the base year. These are the
    totals the BET records sum to. 0.0 for a stage without BET (no Fleet block, D54)."""

    def pick(key):
        return fleet_block.get(key, 0.0) * discount_factor

    return {
        "fleet_capex_discounted_eur": pick("capex_dis"),
        "fleet_mntex_discounted_eur": pick("mntex_dis"),
        "fleet_opex_discounted_eur": pick("opex_dis"),
    }


def _electrified_in(fleet_state: FleetState, vehicle_id: str, stage_index: int, stage_years: List[int]):
    for idx in range(stage_index + 1):
        if fleet_state.history[idx][vehicle_id] == BET:
            return int(stage_years[idx])
    return None


def build_vehicle_records(
    fleet_state: FleetState,
    stage_index: int,
    stage_years: List[int],
    *,
    discount_factor: Optional[float],
    annual_km: Optional[Dict[str, float]],
    diesel_terms: Optional[Dict[str, Dict[str, Optional[float]]]],
    bet_blocks: Optional[Dict[str, Dict[str, float]]],
    toll_terms: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict]:
    """One record per real truck for an already advanced stage.

    `diesel_terms`: diesel_opex.diesel_terms_by_vehicle of this stage, None when the run does
    not report the diesel term. `bet_blocks`: read_vehicle_blocks of the stage summary, None
    when the stage has no summary (infeasible). `discount_factor`: the stage's
    discount_factor (stage start to base year), as for npv_discounted. `toll_terms`:
    toll.toll_terms_by_vehicle of this stage (D25), None without toll.
    """
    snapshot = fleet_state.history.get(stage_index)
    if snapshot is None:
        raise KeyError(f"Stage {stage_index} has not been advanced yet")
    bet_ids = fleet_state.electrified_vehicle_ids(stage_index)
    local_of = {vid: f"bev{i}" for i, vid in enumerate(bet_ids)}
    if bet_blocks is not None and set(bet_blocks) != set(local_of.values()):
        raise ValueError(
            f"Stage {stage_years[stage_index]}: the summary has vehicle blocks {sorted(bet_blocks)}, the fleet "
            f"state has {len(bet_ids)} BET. The stage-local names cannot be mapped to real trucks."
        )

    records: List[Dict] = []
    for vid in sorted(snapshot, key=lambda v: int(v[len("bev") :])):
        score = fleet_state.scores[vid]
        is_bet = snapshot[vid] == BET
        backup_known = score.backup_failed_days is not None
        rec: Dict = {
            "id": vid,
            "class": score.electrification_class,
            "in_scope": bool(fleet_state.in_scope(vid)),
            "powertrain": "bet" if is_bet else "icet",
            "electrified_in_stage": _electrified_in(fleet_state, vid, stage_index, stage_years),
            "annual_km": _finite(annual_km[vid]) if annual_km is not None and vid in annual_km else None,
            "c2_margin": _finite(score.priority_margin),
            "c2_exception_day_frac": _finite(score.infeasible_day_frac),
            "c2_adaptation_day_frac": _finite(score.adaptation_day_frac),
            "c2_driving_days": score.driving_days,
            "c2_depot_failed_days": score.depot_failed_days,
            "c2_external_failed_days": score.backup_failed_days,
            "c2_needs_external_charging": (
                bool(score.depot_failed_days) if backup_known and score.depot_failed_days is not None else None
            ),
        }
        # Diesel side
        if is_bet:
            rec.update({f: 0.0 for f in DIESEL_FIELDS})
        elif diesel_terms is not None:
            terms = diesel_terms[vid]
            rec.update({f: _finite(terms.get(f)) for f in DIESEL_FIELDS})
        else:
            rec.update({f: None for f in DIESEL_FIELDS})
        # Toll (D25), both drivetrains, the truck's own term, sums to the stage toll fields
        if toll_terms is not None:
            rec.update({f: _finite(toll_terms[vid][f]) for f in TOLL_FIELDS})
        else:
            rec.update({f: None for f in TOLL_FIELDS})
        # BET side, REVOL-E-TION's own per-vehicle block
        if not is_bet:
            rec.update({f: 0.0 for f in BET_FIELDS})
            rec.update(
                {
                    "stage_block": None,
                    "uses_external_charging": None,
                    "ext_ac_kwh_per_year": None,
                    "ext_dc_kwh_per_year": None,
                }
            )
        elif bet_blocks is None or discount_factor is None:
            rec.update({f: None for f in BET_FIELDS})
            rec.update(
                {
                    "stage_block": local_of[vid],
                    "uses_external_charging": None,
                    "ext_ac_kwh_per_year": None,
                    "ext_dc_kwh_per_year": None,
                }
            )
        else:
            block = bet_blocks[local_of[vid]]
            ac = block.get("energy_ext_ac_yrl", 0.0) / 1000.0
            dc = block.get("energy_ext_dc_yrl", 0.0) / 1000.0
            rec.update(
                {
                    "bet_capex_prj_eur": _finite(block.get("capex_prj", 0.0)),
                    "bet_capex_discounted_eur": _finite(block.get("capex_dis", 0.0) * discount_factor),
                    "bet_mntex_discounted_eur": _finite(block.get("mntex_dis", 0.0) * discount_factor),
                    "bet_opex_discounted_eur": _finite(block.get("opex_dis", 0.0) * discount_factor),
                    "stage_block": local_of[vid],
                    "uses_external_charging": bool(ac > 0.0 or dc > 0.0),
                    "ext_ac_kwh_per_year": _finite(ac),
                    "ext_dc_kwh_per_year": _finite(dc),
                }
            )
        records.append(rec)
    return records


def records_meta() -> Dict:
    """Stage field `vehicles_meta`: what the records mean, so a reader needs no code."""
    return {
        "schema": RECORDS_SCHEMA,
        "class": "D37 electrification class from the C2 screen (1 depot, 2 public charging on exception "
        "days, 3 needs an adapted tour), null if c2_backup is not 'strict'. in_scope false = never "
        "electrified under fleet_replacement.electrification_scope (class 3 under 'public', "
        "every truck under 'none').",
        "uses_external_charging": "BET only: REVOL-E-TION dispatch drew public AC or DC energy in this stage. "
        "c2_needs_external_charging is the C2 screen instead: depot-only charging "
        "fails on at least one driving day.",
        "icet_costs": "own share of the stage diesel terms (D41 b, D54), sums to the stage totals, no allocation",
        "bet_costs": "REVOL-E-TION per-vehicle ElectricVehicle block, sums to the Fleet block "
        "(fleet_*_discounted_eur, capex_prj_fleet), no allocation",
        "toll": "D25: own toll of the truck, annual km x tolled share x rate of its drivetrain in the stage "
        "year, sums to the stage fields toll_diesel_* and toll_bet_*, no allocation. Not in "
        "bet_opex_discounted_eur (the toll is not in the LP). null = run without toll",
        "not_allocated": "depot PV, storage, grid connection, grid energy and depot maintenance stay "
        "depot-level (D59 open)",
        "units": "EUR real, positive = cost, *_discounted_eur to the base year, kWh per year",
    }
