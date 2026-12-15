#!/usr/bin/env python3
"""tco_comparison.py: TCO of a depot's electrification strategy against its diesel-only
counterfactual (D54).

Reads two run folders, <depot>_base and <depot>_diesel_only, and answers "If the fleet had stayed
pure diesel, total cost would have been X. With the electrification strategy it is Y. The saving
is Z percent." Both runs come from the same model version and commit, the counterfactual is the
base chain plus configs/scenarios/diesel_only.yaml and nothing else (provenance rule 1). Anything
else is refused with ProvenanceError.

The TCO per stage, discounted to the base year, positive = cost:
    REVOL-E-TION stage cost  -npv_discounted   depot (PV, storage, grid, metering), BET (glider,
                                               battery, charge point, km maintenance, public
                                               charging), energy, fixed maintenance
  + diesel_opex_discounted_eur                 fuel and maintenance of the trucks on ICET (D41)
  + icet_capex_discounted_eur                  capital of the trucks on ICET, booked like a BET
  + toll_diesel_discounted_eur                 toll of the trucks on ICET (D25, runs with toll)
  + toll_bet_discounted_eur                    toll of the BET (D25, runs with toll)
  = -npv_discounted_tco
The REVOL-E-TION part is split from the stage summaries (capex_dis, opex_dis, mntex_dis per block)
and checked against npv_discounted. A run without toll (toll_off.yaml, up to v2.1) reports the toll
as missing (NaN), never as zero. Both runs must agree on toll on or off.

Usage:
    python analysis/tco_comparison.py --depot depot_a --series v4.0      (resolves depot_a_base, depot_a_diesel_only)
    python analysis/tco_comparison.py --base runs/depot_a_base --counterfactual runs/depot_a_diesel_only
    python analysis/tco_comparison.py --depot depot_b --out analysis/tco_comparison/depot_b_v1.1
    python analysis/tco_comparison.py --depot depot_a --by-class

--by-class (D58, runs from v2.0 on) adds the same comparison per D37 electrification class from the
per-vehicle records (analysis/results_by_class.py). The vehicle costs are split by class, the depot
part (PV, storage, grid, energy, depot maintenance) stays one unallocated line (D59 open).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lookup as rl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIESEL_ONLY_FILE = "configs/scenarios/diesel_only.yaml"
DEPOT_BLOCKS = ("pv", "ess", "grid", "core", "dem")
FLEET_BLOCK = "vehicles"
# Fields every stage of both runs must carry (written by SequentialStageOptimizer since D54).
REQUIRED_STAGE_FIELDS = (
    "npv_discounted",
    "discount_factor",
    "fleet_size",
    "fleet_electrified",
    "diesel_opex_discounted_eur",
    "diesel_fuel_discounted_eur",
    "diesel_maintenance_discounted_eur",
    "icet_capex_discounted_eur",
    "npv_discounted_incl_diesel",
    "npv_discounted_tco",
)
ITEMS = (
    "bet_capex_eur",
    "icet_capex_eur",
    "depot_capex_eur",
    "energy_opex_eur",
    "bet_operating_eur",
    "maintenance_fixed_eur",
    "diesel_fuel_eur",
    "diesel_maintenance_eur",
)
REL_TOL = 1e-6


class ProvenanceError(ValueError):
    """The two runs cannot be compared under provenance rule 1 or lack the D54 fields."""


@dataclass
class Run:
    """One run folder with its manifest and its per-stage results keyed by stage year."""

    folder: Path
    manifest: Dict
    stages: Dict[int, Dict]

    @property
    def run_id(self) -> str:
        """Run ID from the manifest, as a string."""
        return str(self.manifest.get("run_id"))


@dataclass
class RunTotals:
    """Horizon totals of one run, discounted to the base year, in EUR real, positive = cost.

    The per-kilometer fields are None when the run lacks annual kilometers, WACC or stage duration.
    """

    run_id: str
    label: str
    tco_total: float
    incl_diesel_total: float
    revoletion_total: float
    diesel_total: float
    icet_total: float
    fleet_size: int
    tco_per_truck: float
    km_discounted: Optional[float]
    km_total: Optional[float]
    tco_per_km: Optional[float]


@dataclass
class Comparison:
    """Result of comparing a base run with its diesel-only counterfactual for one depot."""

    depot: str
    model_version: str
    git_sha: str
    base: RunTotals
    counterfactual: RunTotals
    table: pd.DataFrame
    saving_eur: float
    saving_pct: float
    break_even_stage: Optional[int]


# --- reading ------------------------------------------------------------------------------------


def load_run(folder: Path) -> Run:
    """Read manifest.yaml and multi_stage_results.json of a run folder into a Run.

    Raises ProvenanceError when either file is missing.
    """
    folder = Path(folder)
    manifest_path = folder / "manifest.yaml"
    results_path = folder / "multi_stage_results.json"
    if not manifest_path.is_file() or not results_path.is_file():
        raise ProvenanceError(f"{folder}: manifest.yaml or multi_stage_results.json missing")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    raw = json.loads(results_path.read_text(encoding="utf-8"))
    stages = {int(k): v for k, v in raw.items()}
    return Run(folder=folder, manifest=manifest, stages=stages)


def _chain(manifest: Dict) -> List[str]:
    """The config chain of a run, each path cut to its repo-relative part from 'configs/' on, so
    a VM path and a local path compare equal."""
    raw = manifest.get("config_path") or ""
    out = []
    for part in str(raw).split(","):
        part = part.strip().replace("\\", "/")
        idx = part.rfind("configs/")
        if part:
            out.append(part[idx:] if idx >= 0 else part)
    return out


def check_provenance(base: Run, cf: Run) -> None:
    """Check that the base run and the counterfactual may be compared, raise ProvenanceError if not.

    Both runs must be finished and tagged with the same model version, commit and depot, the counterfactual chain must
    be the base chain plus the diesel-only config, every stage must have succeeded and carry the required fields, the
    counterfactual must electrify no truck and the base run at least one.
    """
    for run in (base, cf):
        m = run.manifest
        if not m.get("model_version"):
            raise ProvenanceError(f"{run.folder}: no model_version, not a tagged run (D52)")
        sha = str(m.get("git_sha") or "")
        if not sha or sha.endswith("-dirty") or sha == "None":
            raise ProvenanceError(f"{run.folder}: git_sha {sha!r} is missing or dirty")
        if m.get("status") != "done":
            raise ProvenanceError(f"{run.folder}: manifest status {m.get('status')!r}, not 'done'")
    if base.manifest["model_version"] != cf.manifest["model_version"]:
        raise ProvenanceError(
            f"model_version differs: {base.manifest['model_version']} against {cf.manifest['model_version']}"
        )
    if base.manifest["git_sha"] != cf.manifest["git_sha"]:
        raise ProvenanceError(f"git_sha differs: {base.manifest['git_sha']} against {cf.manifest['git_sha']}")
    if base.manifest.get("depot") != cf.manifest.get("depot") or not base.manifest.get("depot"):
        raise ProvenanceError(f"depot differs: {base.manifest.get('depot')} against {cf.manifest.get('depot')}")
    base_chain, cf_chain = _chain(base.manifest), _chain(cf.manifest)
    if not base_chain or cf_chain != base_chain + [DIESEL_ONLY_FILE]:
        raise ProvenanceError(
            f"the counterfactual chain must be the base chain plus {DIESEL_ONLY_FILE}, "
            f"got base {base_chain} and counterfactual {cf_chain}"
        )
    if sorted(base.stages) != sorted(cf.stages):
        raise ProvenanceError(f"stages differ: {sorted(base.stages)} against {sorted(cf.stages)}")
    for run in (base, cf):
        for year, s in run.stages.items():
            if s.get("status") != "successful":
                raise ProvenanceError(f"{run.folder}: stage {year} status {s.get('status')!r}")
            missing = [f for f in REQUIRED_STAGE_FIELDS if s.get(f) is None]
            if missing:
                raise ProvenanceError(
                    f"{run.folder}: stage {year} lacks {missing}, the run predates D54 or ran without the diesel term"
                )
    if any(s["fleet_electrified"] != 0 for s in cf.stages.values()):
        raise ProvenanceError(f"{cf.folder}: the counterfactual electrified trucks, it is not diesel only")
    if all(s["fleet_electrified"] == 0 for s in base.stages.values()):
        raise ProvenanceError(f"{base.folder}: the base run electrified no truck, nothing to compare")


def _summary_path(run: Run, year: int) -> Path:
    candidates = sorted((run.folder / "revoletion").glob(f"*_scenario_stage_{year}"))
    wanted = Path(str(run.stages[year].get("result_dir", "")).replace("\\", "/")).name
    chosen = [c for c in candidates if c.name == wanted] or candidates[-1:]
    if not chosen:
        raise FileNotFoundError(f"{run.folder}: no REVOL-E-TION result folder for stage {year}")
    files = sorted(chosen[0].glob("*_summary.csv"))
    if not files:
        raise FileNotFoundError(f"{chosen[0]}: no summary CSV")
    return files[0]


def _summary_values(path: Path) -> Dict[Tuple[str, str], float]:
    df = pd.read_csv(path)
    col = df.columns[-1]
    out = {}
    for block, key, value in zip(df["block"], df["key"], df[col]):
        try:
            out[(str(block), str(key))] = float(value)
        except (TypeError, ValueError):
            continue
    return out


# --- per stage ----------------------------------------------------------------------------------


def stage_breakdown(run: Run, year: int, label: str) -> Dict:
    """Split the discounted TCO of one stage of a run into cost items, one dict per stage.

    Reads the stage's REVOL-E-TION summary CSV and the stage results. Raises ValueError when the items do not add up to
    -npv_discounted or the total does not match -npv_discounted_tco.
    """
    s = run.stages[year]
    df = float(s["discount_factor"])
    v = _summary_values(_summary_path(run, year))

    def get(block, key, required=False):
        if (block, key) in v:
            return v[(block, key)]
        if required:
            raise ValueError(f"{run.folder}: stage {year} summary has no {block},{key}")
        return 0.0

    has_fleet = (FLEET_BLOCK, "capex_dis") in v
    if not has_fleet and s["fleet_electrified"] > 0:
        raise ValueError(f"{run.folder}: stage {year} has {s['fleet_electrified']} BET but no '{FLEET_BLOCK}' row")
    row = {
        "run": label,
        "run_id": run.run_id,
        "stage_year": year,
        "fleet_size": s["fleet_size"],
        "bet_count": s["fleet_electrified"],
        "icet_count": s.get("diesel_icet_count"),
        "bet_capex_eur": get(FLEET_BLOCK, "capex_dis") * df,
        "icet_capex_eur": float(s["icet_capex_discounted_eur"]),
        "depot_capex_eur": sum(get(b, "capex_dis") for b in DEPOT_BLOCKS) * df,
        "energy_opex_eur": get("grid", "opex_dis") * df,
        "bet_operating_eur": get(FLEET_BLOCK, "opex_dis") * df,
        "maintenance_fixed_eur": get("scenario", "mntex_dis", required=True) * df,
        "diesel_fuel_eur": float(s["diesel_fuel_discounted_eur"]),
        "diesel_maintenance_eur": float(s["diesel_maintenance_discounted_eur"]),
    }
    has_toll = s.get("toll_discounted_eur") is not None
    # D25: toll of both drivetrains, NaN in a run without toll (never zero)
    row["toll_diesel_eur"] = float(s["toll_diesel_discounted_eur"]) if has_toll else math.nan
    row["toll_bet_eur"] = float(s["toll_bet_discounted_eur"]) if has_toll else math.nan
    row["toll_eur"] = float(s["toll_discounted_eur"]) if has_toll else math.nan
    revoletion = (
        row["bet_capex_eur"]
        + row["depot_capex_eur"]
        + row["energy_opex_eur"]
        + row["bet_operating_eur"]
        + row["maintenance_fixed_eur"]
    )
    expected = -float(s["npv_discounted"])
    if abs(revoletion - expected) > REL_TOL * max(1.0, abs(expected)):
        raise ValueError(
            f"{run.folder}: stage {year} cost items {revoletion:.2f} do not add up to "
            f"-npv_discounted {expected:.2f}, a cost type is not mapped"
        )
    # GHG quota (D122 b, from v4.0): revenue is booked by the model against the TCO, so a negative cost here
    row["ghg_quota_eur"] = -float(s.get("ghg_quota_revenue_discounted_eur") or 0.0)
    row["tco_eur"] = sum(row[i] for i in ITEMS) + (row["toll_eur"] if has_toll else 0.0) + row["ghg_quota_eur"]
    if abs(row["tco_eur"] + float(s["npv_discounted_tco"])) > REL_TOL * max(1.0, abs(row["tco_eur"])):
        raise ValueError(
            f"{run.folder}: stage {year} TCO {row['tco_eur']:.2f} differs from "
            f"-npv_discounted_tco {-float(s['npv_discounted_tco']):.2f}"
        )
    row["fleet_annual_km"] = s.get("fleet_annual_km")
    return row


def _acc_end(years: int, wacc: float) -> float:
    """Present value at stage start of 1 per year at the end of each year, as REVOL-E-TION's
    acc_discount with OccursAt.END, the timing of fuel cost and therefore of the km driven.
    Delegates to the one annuity, tandem.plan.diesel_opex.acc_discount_factor (review 2026-10-27)."""
    from tandem.plan.diesel_opex import acc_discount_factor

    return acc_discount_factor(years, wacc, occurs_at_begin=False)


def _totals(run: Run, rows: pd.DataFrame, label: str) -> RunTotals:
    params = run.manifest.get("parameters") or {}
    wacc = params.get("wacc")
    years = params.get("stage_duration_years")
    tco = float(rows["tco_eur"].sum())
    sizes = set(rows["fleet_size"])
    size = sizes.pop() if len(sizes) == 1 else None
    km_dis = km_tot = per_km = None
    if rows["fleet_annual_km"].notna().all() and wacc is not None and years:
        km_dis = float(
            sum(
                r.fleet_annual_km * _acc_end(int(years), float(wacc)) * run.stages[r.stage_year]["discount_factor"]
                for r in rows.itertuples()
            )
        )
        km_tot = float(rows["fleet_annual_km"].sum() * years)
        per_km = tco / km_dis if km_dis else None
    return RunTotals(
        run_id=run.run_id,
        label=label,
        tco_total=tco,
        incl_diesel_total=-sum(float(s["npv_discounted_incl_diesel"]) for s in run.stages.values()),
        revoletion_total=-sum(float(s["npv_discounted"]) for s in run.stages.values()),
        diesel_total=sum(float(s["diesel_opex_discounted_eur"]) for s in run.stages.values()),
        icet_total=sum(float(s["icet_capex_discounted_eur"]) for s in run.stages.values()),
        fleet_size=size,
        tco_per_truck=tco / size if size else math.nan,
        km_discounted=km_dis,
        km_total=km_tot,
        tco_per_km=per_km,
    )


def compare(base_folder: Path, cf_folder: Path) -> Comparison:
    """Compare a base run folder with its diesel-only counterfactual folder.

    Returns a Comparison with the per-stage table of both runs, the horizon totals, the saving in EUR and percent of the
    diesel cost, and the first stage in which the cumulative cost of the base run is not above that of the diesel run.
    """
    base, cf = load_run(base_folder), load_run(cf_folder)
    check_provenance(base, cf)
    years = sorted(base.stages)
    rows = [stage_breakdown(base, y, "base") for y in years] + [stage_breakdown(cf, y, "diesel_only") for y in years]
    table = pd.DataFrame(rows)
    with_toll = {
        label: bool(table.loc[table["run"] == label, "toll_eur"].notna().all()) for label in ("base", "diesel_only")
    }
    if with_toll["base"] != with_toll["diesel_only"]:
        raise ProvenanceError(f"toll on in one run only {with_toll}, the TCO would not be booked alike (D25)")
    b = _totals(base, table[table["run"] == "base"], "base")
    c = _totals(cf, table[table["run"] == "diesel_only"], "diesel_only")
    saving = c.tco_total - b.tco_total
    cum_b = table[table["run"] == "base"].set_index("stage_year")["tco_eur"].cumsum()
    cum_c = table[table["run"] == "diesel_only"].set_index("stage_year")["tco_eur"].cumsum()
    table["tco_cumulative_eur"] = list(cum_b.values) + list(cum_c.values)
    break_even = next((y for y in years if cum_b[y] <= cum_c[y]), None)
    return Comparison(
        depot=base.manifest["depot"],
        model_version=base.manifest["model_version"],
        git_sha=base.manifest["git_sha"],
        base=b,
        counterfactual=c,
        table=table,
        saving_eur=saving,
        saving_pct=100.0 * saving / c.tco_total if c.tco_total else math.nan,
        break_even_stage=break_even,
    )


# --- per class (D58) -----------------------------------------------------------------------------


def _results_by_class():
    import importlib.util

    spec = importlib.util.spec_from_file_location("results_by_class", Path(__file__).with_name("results_by_class.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare_by_class(base_folder: Path, cf_folder: Path) -> pd.DataFrame:
    """Horizon TCO per D37 class for both runs, from the per-vehicle records, plus the unallocated
    depot part. One row per class, columns base, diesel_only, saving_eur, saving_pct. Each run's
    column sums to its TCO total. A run without records (v1.0) raises ProvenanceError."""
    rbc = _results_by_class()
    out = {}
    for label, folder in (("base", base_folder), ("diesel_only", cf_folder)):
        try:
            table = rbc.tco_by_class(folder)
        except rbc.VehicleRecordsError as exc:
            raise ProvenanceError(f"--by-class needs per-vehicle records: {exc}") from exc
        out[label] = table.sum(axis=0)
    df = pd.DataFrame(out)
    df.index.name = "class"
    df["saving_eur"] = df["diesel_only"] - df["base"]
    df["saving_pct"] = [100.0 * s / d if d else math.nan for s, d in zip(df["saving_eur"], df["diesel_only"])]
    return df


def write_by_class(comp: Comparison, by_class: pd.DataFrame, out_dir: Path) -> Path:
    """Write the per-class comparison table as CSV with a comment header into out_dir and return its path."""
    path = Path(out_dir) / f"tco_comparison_{comp.depot}_by_class.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# TCO comparison D54 per D37 class (D58), depot {comp.depot}, model {comp.model_version}, commit "
        f"{comp.git_sha}",
        f"# runs: base {comp.base.run_id}, counterfactual {comp.counterfactual.run_id}",
        "# unit: EUR real, discounted to the base year, summed over the horizon, positive = cost. "
        "depot_not_allocated = PV, storage, grid, energy and depot maintenance, not split by class (D59).",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        by_class.to_csv(fh)
    return path


# --- output -------------------------------------------------------------------------------------


def _eur(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "not modelled"
    return f"{x:,.0f} EUR"


def _num(x: Optional[float], digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "not available"
    return f"{x:.{digits}f}"


def write_outputs(comp: Comparison, out_dir: Path) -> Tuple[Path, Path]:
    """Write the per-stage table as CSV and the readable summary as Markdown into out_dir.

    Returns the paths of the CSV and the Markdown file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"tco_comparison_{comp.depot}.csv"
    md_path = out_dir / f"tco_comparison_{comp.depot}.md"

    header = [
        f"# TCO comparison D54, depot {comp.depot}, model {comp.model_version}, commit {comp.git_sha}",
        f"# runs: base {comp.base.run_id}, counterfactual {comp.counterfactual.run_id}",
        "# unit: EUR real, discounted to the base year of the first stage (Invariant 4), positive = cost. "
        "toll_eur empty = run without toll (toll_off.yaml or before v3.0, D25).",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        comp.table.to_csv(fh, index=False)

    b, c = comp.base, comp.counterfactual
    toll_on = bool(comp.table["toll_eur"].notna().all())
    toll_b = float(comp.table.loc[comp.table["run"] == "base", "toll_eur"].sum()) if toll_on else None
    toll_c = float(comp.table.loc[comp.table["run"] == "diesel_only", "toll_eur"].sum()) if toll_on else None
    be = (
        f"From stage {comp.break_even_stage} on, the cumulative cost of the electrification path lies below "
        "that of the diesel fleet (resolution of the stages, five years)."
        if comp.break_even_stage is not None
        else "Within the horizon, the cumulative cost of the electrification path lies below that of the "
        "diesel fleet in no stage."
    )
    verb = "saves" if comp.saving_eur >= 0 else "costs an additional"
    lines = [
        f"# TCO comparison {comp.depot}: electrification path against a diesel-only fleet (D54)",
        "",
        f"Model version {comp.model_version}, commit `{comp.git_sha}`.",
        f"Base run `{b.run_id}`, counterfactual `{c.run_id}`.",
        "",
        "## Finding",
        "",
        f"A diesel-only fleet would have a total cost of {_eur(c.tco_total)}. The electrification path "
        f"costs {_eur(b.tco_total)}. The path {verb} {_eur(abs(comp.saving_eur))}, which is "
        f"{_num(abs(comp.saving_pct), 1)} percent of the cost of the diesel fleet. "
        + ("Toll included for diesel and BET (D25)." if toll_on else "Computed without toll, see below."),
        "",
        be,
        "",
        "## Totals over the horizon, discounted to the base year",
        "",
        "| Item | Electrification path | Diesel fleet |",
        "|---|---|---|",
        f"| Total TCO | {_eur(b.tco_total)} | {_eur(c.tco_total)} |",
        f"| of which REVOL-E-TION (depot, BET, energy, maintenance) | {_eur(b.revoletion_total)} | "
        f"{_eur(c.revoletion_total)} |",
        f"| of which diesel operation (fuel and maintenance) | {_eur(b.diesel_total)} | {_eur(c.diesel_total)} |",
        f"| of which diesel truck purchase | {_eur(b.icet_total)} | {_eur(c.icet_total)} |",
        f"| of which toll for diesel and BET (D25) | {_eur(toll_b)} | {_eur(toll_c)} |",
        f"| for reference: NPV incl. diesel after D41, without diesel purchase | {_eur(b.incl_diesel_total)} | "
        f"{_eur(c.incl_diesel_total)} |",
        f"| per truck | {_eur(b.tco_per_truck)} | {_eur(c.tco_per_truck)} |",
        f"| per vehicle kilometer, EUR/km | {_num(b.tco_per_km)} | {_num(c.tco_per_km)} |",
        "",
        "Per vehicle kilometer means discounted cost divided by discounted kilometers, the kilometers discounted "
        "at the end of the year like the fuel. Both runs drive the same kilometers.",
        "",
        "## Per stage",
        "",
        "| Stage | BET | TCO path | TCO diesel | cumulative path | cumulative diesel |",
        "|---|---|---|---|---|---|",
    ]
    t = comp.table
    for year in sorted(t["stage_year"].unique()):
        rb = t[(t["run"] == "base") & (t["stage_year"] == year)].iloc[0]
        rc = t[(t["run"] == "diesel_only") & (t["stage_year"] == year)].iloc[0]
        lines.append(
            f"| {year} | {int(rb['bet_count'])} of {int(rb['fleet_size'])} | {_eur(rb['tco_eur'])} | "
            f"{_eur(rc['tco_eur'])} | {_eur(rb['tco_cumulative_eur'])} | {_eur(rc['tco_cumulative_eur'])} |"
        )
    lines += [
        "",
        f"The split by cost item is in `{csv_path.name}`.",
        "",
        "## What both runs book alike and what is missing",
        "",
        "- Both runs use the same model version and the same parameters, the counterfactual is the base run "
        "plus `configs/scenarios/diesel_only.yaml`.",
        "- Every truck pays in every stage the part of its purchase price used up in that stage, the BET in "
        "REVOL-E-TION, the diesel truck with the same formula (`icet_costs`, lifetime 8 years like `bev,ls`).",
        "- REVOL-E-TION optimizes the depot energy system (PV, storage, grid) in both runs, in the "
        "counterfactual for the building load only.",
        (
            "- Toll booked alike in both runs (D25): annual kilometers times the tolled share per truck from the "
            "GPS traces (D31) times the rate of the drivetrain, diesel 0.348 EUR/km, BET free until mid 2031, "
            "0.168 EUR/km afterwards."
            if toll_on
            else "- **Toll is missing in both runs** (run without toll, D25). In Germany diesel pays 0.348 EUR/km, "
            "BET nothing until mid 2031 and less afterwards. The saving is therefore a lower bound."
        ),
        "- Vehicle tax and insurance are not modelled either, for both drivetrains.",
        "- The break-even point has the resolution of the stages. Investments fall at the start of a stage, "
        "residual values at its end.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main(argv=None) -> int:
    """Command line entry point: compare two runs, write the outputs and return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--depot", help="depot_a, depot_b or uk_depot_c, resolves <depot>_base and <depot>_diesel_only in --series"
    )
    ap.add_argument("--base", help="run folder (path) or variant name in --series, overrides the --depot default")
    ap.add_argument("--counterfactual", help="run folder (path) or variant name in --series")
    ap.add_argument("--runs-dir", default=None, help="default runs/")
    rl.add_argument_series(ap)
    ap.add_argument("--out", type=Path, help="output folder, default analysis/tco_comparison/<depot>_<version>")
    ap.add_argument(
        "--by-class",
        action="store_true",
        help="also the comparison per D37 class from the per-vehicle records (v2.0 runs, D58)",
    )
    a = ap.parse_args(argv)
    series = rl.series_or_none(a.series)
    if a.depot or (a.base and a.counterfactual):
        base = rl.resolve_folder(a.base or f"{a.depot}_base", series, a.runs_dir)
        cf = rl.resolve_folder(a.counterfactual or f"{a.depot}_diesel_only", series, a.runs_dir)
    else:
        ap.error("give --depot or both --base and --counterfactual")
    comp = compare(base, cf)
    out = a.out or ROOT / "analysis" / "tco_comparison" / f"{comp.depot}_{comp.model_version}"
    csv_path, md_path = write_outputs(comp, out)
    print(
        f"{comp.depot}: diesel {comp.counterfactual.tco_total:,.0f} EUR, strategy {comp.base.tco_total:,.0f} EUR, "
        f"saving {comp.saving_eur:,.0f} EUR ({comp.saving_pct:.1f} %)"
    )
    print(f"  {csv_path}\n  {md_path}")
    if a.by_class:
        by_class = compare_by_class(base, cf)
        print(by_class.to_string())
        print(f"  {write_by_class(comp, by_class, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
