"""
Hard checks of the chain after every stage (the internal project notes V2 and V6).

V2, capacity monotonicity (Invariant 2, the model invariants). Installed capacity only grows over the
stages: PV, stationary storage, grid import (g2s) and export (s2g), the BET fleet and the charge
points (per power class of the D71 park, or one per BET without the park). A stage whose total is
below the previous stage's beyond the tolerance stops the run (CapacityMonotonicityError).

Tolerance. Sizes are REVOL-E-TION's size_<poi>_total in W or Wh: the previous total written as
size_preexisting plus a non-negative expansion variable. The only way below the previous total is
solver noise on that variable, bounded by Gurobi's feasibility tolerance (default 1e-6, in model
units, here W or Wh) and by float rounding of the summary CSV (relative 1e-16). 1 W or 1 Wh is six
orders above both and at least five orders below every real component (smallest at Depot B and
Depot A: 630 kW grid, PV and storage in the 10 kW/kWh range or zero). Counts (BET, charge points)
are integers and have no tolerance.

V6, closed energy balance per stage (D56: relative residual below 1e-6). Computed from the full
REVOL-E-TION result time series of the stage before tandem.plan.timeseries_export reduces or
deletes it. Every top-level block of the stage scenario (scenario,blocks) contributes its net flow
into the AC bus, out minus in, per time step. That covers generation (PV out), grid import (grid
out), consumption (demand in, depot charging into the fleet), export (grid in) and the storage
term (storage in minus out, which is its losses plus its change of energy content). The grid's
markets (public, pv_feedin) mirror the grid flows and are not top-level blocks, the per-vehicle
units (bevN) are inside the fleet block, public charging away from the depot (ext_ac, ext_dc) is
not on the depot bus. The core's deficit sources (energy the system could not cover) enter as
supply and are reported. AC/DC conversion through the core is not part of this balance, a stage
with core conversion flows stops the check with an explicit message instead of a wrong residual.

Residual = sum over steps of |sum over blocks of net flow|, relative to the total supply. The
absolute value per step keeps opposite errors from cancelling.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

CAPACITY_TOL = 1.0
"""W or Wh, see the module docstring."""

ENERGY_BALANCE_REL_TOL = 1e-6
"""D56: relative residual of the closed balance per stage."""

CORE_CONVERSION_FLOWS = ("acdc", "dcac")
CORE_DEFICIT_FLOWS = ("deficit_ac", "deficit_dc")


class InvariantViolation(RuntimeError):
    """A hard chain check failed. The run stops, the message names stage, quantity and values."""


class CapacityMonotonicityError(InvariantViolation):
    """V2: installed capacity fell from one stage to the next."""


class EnergyBalanceError(InvariantViolation):
    """V6: the stage's energy balance does not close within the tolerance."""


# --- V2 ----------------------------------------------------------------------------------------

CONTINUOUS_SIZES = {
    "pv_size_total": ("PV", "W"),
    "ess_size_total": ("stationary storage", "Wh"),
    "grid_size_g2s": ("grid import g2s", "W"),
    "grid_size_s2g": ("grid export s2g", "W"),
}


def installed_capacity(stage: Mapping) -> Dict[str, float]:
    """The installed quantities of one stage result that Invariant 2 covers.

    Continuous sizes as REVOL-E-TION reports them (None when the stage has no such block). BET
    count is `fleet_electrified`. Charge points per class from the D71 park (`charge_points_<kW>kw`)
    when the stage has one, else one point per BET (`charge_points`, the setup without the park).
    """
    out: Dict[str, float] = {}
    for key in CONTINUOUS_SIZES:
        value = stage.get(key)
        out[key] = None if value is None else float(value)
    bet = stage.get("fleet_electrified")
    out["fleet_electrified"] = None if bet is None else int(bet)
    park = stage.get("charging_park")
    if park:
        for kw, n in (park.get("points") or {}).items():
            out[f"charge_points_{int(round(float(kw)))}kw"] = int(n)
    elif bet is not None:
        out["charge_points"] = int(bet)
    return out


def capacity_drops(prev: Mapping, cur: Mapping, tol: float = CAPACITY_TOL) -> List[Tuple[str, float, float]]:
    """(quantity, previous, current) for every quantity that fell. A quantity present before and
    missing now counts as a drop to 0. Park classes compare class by class, a class that appears
    or disappears counts from or to 0. Without a park in one of the two stages the BET-based
    `charge_points` compares against the park total."""
    a, b = installed_capacity(prev), installed_capacity(cur)
    drops: List[Tuple[str, float, float]] = []
    for key in list(CONTINUOUS_SIZES) + ["fleet_electrified"]:
        before, after = a.get(key), b.get(key)
        if before is None:
            continue
        after = 0.0 if after is None else after
        limit = tol if key in CONTINUOUS_SIZES else 0
        if after < before - limit:
            drops.append((key, before, after))
    point_keys_a = {k for k in a if k.startswith("charge_points")}
    point_keys_b = {k for k in b if k.startswith("charge_points")}
    if ("charge_points" in point_keys_a) != ("charge_points" in point_keys_b):
        total_a = sum(a[k] for k in point_keys_a)
        total_b = sum(b[k] for k in point_keys_b)
        if total_b < total_a:
            drops.append(("charge_points_total", total_a, total_b))
    else:
        for key in sorted(point_keys_a | point_keys_b):
            before, after = a.get(key, 0), b.get(key, 0)
            if after < before:
                drops.append((key, before, after))
    return drops


def check_capacity_monotonic(prev_year: int, prev: Mapping, year: int, cur: Mapping, tol: float = CAPACITY_TOL) -> None:
    """V2: raise CapacityMonotonicityError if any installed quantity fell from prev_year to year."""
    drops = capacity_drops(prev, cur, tol)
    if drops:
        lines = [f"  {key}: {before:,.3f} in {prev_year} -> {after:,.3f} in {year}" for key, before, after in drops]
        raise CapacityMonotonicityError(
            f"V2 / Invariant 2 violated: installed capacity fell from stage {prev_year} to {year} "
            f"(tolerance {tol} W or Wh, counts exact). No dismantling is allowed within the horizon.\n"
            + "\n".join(lines)
        )


# --- V6 ----------------------------------------------------------------------------------------


def read_result_timeseries(feather_path: Path) -> pd.DataFrame:
    """REVOL-E-TION's <name>_results_ts.feather as a frame with (block, key) columns and the time
    index, the layout tandem.plan.timeseries_export also reads."""
    raw = pd.read_feather(feather_path)
    raw = raw.set_index(raw.columns[0])
    tuples = [
        tuple(c.split("/", 1))
        if isinstance(c, str) and "/" in c
        else tuple(c)
        if isinstance(c, tuple)
        else (str(c), "")
        for c in raw.columns
    ]
    raw.columns = pd.MultiIndex.from_tuples(tuples, names=["block", "key"])
    return raw


def top_level_blocks(stage_scenario: Path) -> List[str]:
    """Block names of scenario,blocks in a stage scenario CSV."""
    df = pd.read_csv(stage_scenario, dtype=str, keep_default_na=False)
    column = [c for c in df.columns if c not in ("block", "key")][0]
    row = df[(df["block"] == "scenario") & (df["key"] == "blocks")]
    if row.empty:
        raise ValueError(f"V6: {stage_scenario} has no 'scenario,blocks' row")
    blocks = ast.literal_eval(row[column].values[0])
    return list(blocks)


def _series(df: pd.DataFrame, block: str, key: str) -> Optional[pd.Series]:
    if (block, key) not in df.columns:
        return None
    return pd.to_numeric(df[(block, key)], errors="coerce").fillna(0.0)


def _step_hours(index: Iterable) -> float:
    times = pd.to_datetime(pd.Index(index), utc=True)
    if len(times) < 2:
        raise ValueError("V6: the stage time series has fewer than two steps")
    return float(pd.Series(times).diff().dropna().median() / pd.Timedelta(hours=1))


def stage_energy_balance(timeseries: pd.DataFrame, blocks: Iterable[str]) -> Dict:
    """Closed energy balance of one stage from its result time series, see the module docstring.

    Returns the terms in Wh over the simulated period and the residual. Raises ValueError when a
    top-level block has neither in nor out flows, or when the core converts between AC and DC."""
    dt_h = _step_hours(timeseries.index)
    net = pd.Series(0.0, index=timeseries.index)
    supply = pd.Series(0.0, index=timeseries.index)
    terms: Dict[str, Dict[str, float]] = {}
    for block in blocks:
        out, inn = _series(timeseries, block, "out"), _series(timeseries, block, "in")
        if out is None and inn is None:
            raise ValueError(f"V6: block '{block}' has no 'in' or 'out' series in the stage time series")
        out = out if out is not None else pd.Series(0.0, index=timeseries.index)
        inn = inn if inn is not None else pd.Series(0.0, index=timeseries.index)
        net = net + out - inn
        supply = supply + out
        terms[block] = {"out_wh": float(out.sum() * dt_h), "in_wh": float(inn.sum() * dt_h)}
    conversion = {k: _series(timeseries, "core", k) for k in CORE_CONVERSION_FLOWS}
    converted = {k: float(s.abs().sum() * dt_h) for k, s in conversion.items() if s is not None}
    if any(v > 0 for v in converted.values()):
        raise ValueError(
            f"V6: the core converts between AC and DC ({converted} Wh), the balance of a "
            "two-bus system needs the converter efficiencies and is not implemented"
        )
    deficit_wh = 0.0
    for key in CORE_DEFICIT_FLOWS:
        s = _series(timeseries, "core", key)
        if s is not None:
            net = net + s
            supply = supply + s
            deficit_wh += float(s.sum() * dt_h)
    residual_abs_wh = float(net.abs().sum() * dt_h)
    supply_wh = float(supply.sum() * dt_h)
    rel = residual_abs_wh / supply_wh if supply_wh > 0 else (0.0 if residual_abs_wh == 0 else float("inf"))
    return {
        "definition": "sum over steps of |sum over top-level blocks of (out - in)| relative to the total "
        "supply, simulated period, AC bus (V6, D56)",
        "blocks": terms,
        "deficit_wh": deficit_wh,
        "supply_wh": supply_wh,
        "residual_abs_wh": residual_abs_wh,
        "residual_net_wh": float(net.sum() * dt_h),
        "residual_max_step_w": float(net.abs().max()),
        "residual_rel": rel,
        "tolerance_rel": ENERGY_BALANCE_REL_TOL,
        "steps": int(len(net)),
        "step_hours": dt_h,
        "status": "computed",
    }


def check_energy_balance(year: int, balance: Optional[Mapping], tol: float = ENERGY_BALANCE_REL_TOL) -> None:
    """V6: raise EnergyBalanceError if the stage's relative residual exceeds tol. A balance marked
    unavailable (a resumed stage whose time series was already removed) passes and stays visible
    in the stage JSON, a missing balance on a fresh stage is an error."""
    if balance is None:
        raise EnergyBalanceError(f"V6: stage {year} has no energy balance")
    if balance.get("status") == "unavailable":
        return
    rel = balance["residual_rel"]
    if not np.isfinite(rel) or rel > tol:
        raise EnergyBalanceError(
            f"V6 violated in stage {year}: relative energy balance residual {rel:.3e} above {tol:.0e} "
            f"(|residual| {balance['residual_abs_wh']:,.1f} Wh of supply {balance['supply_wh']:,.1f} Wh, "
            f"largest step {balance['residual_max_step_w']:,.3f} W)"
        )
