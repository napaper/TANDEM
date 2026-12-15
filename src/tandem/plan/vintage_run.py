"""Vintage correction (D76 a, D11) of a whole run, and its recomputation for a finished run.

`vintage_correction_for_run` is the one place that builds the vintages of a run from its stage
scenarios, stage results and BET purchases and prices them (tandem.plan.vintage). The stage chain
calls it at the end of a run (SequentialStageOptimizer._apply_vintage_correction), and
`recompute_run` calls it on a finished run folder without solving, for example after D154 (2)
changed the stage share from the undiscounted capex_prj share to the discounted capex_dis share.

recompute_run reads only. It writes its output to a separate folder and never touches the run:

    python -m tandem.plan.vintage_run runs/depot_a_base --out <folder>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Mapping, Optional

from .vintage import (
    VintageCorrection,
    build_bet_vintages,
    build_capacity_vintages,
    build_park_vintages,
    compute_vintage_correction,
    park_component,
)

# D76 (a): (component, scenario block, price key) of the vintage correction.
VINTAGE_PRICE_ROWS = (
    ("pv", "pv", "capex_spec"),
    ("ess", "ess", "capex_spec"),
    ("grid", "grid", "capex_spec"),
    ("bev_battery", "bev", "capex_spec"),
    ("bev_charger", "bev", "capex_fix_charger"),
)


def vintage_correction_for_run(
    config, stage_results: Mapping[int, dict], purchases_by_year: Mapping[int, int], stage_scenarios_dir: Path
) -> VintageCorrection:
    """Vintage correction of a run. `config`: the run's MultiStageConfig (stages, wacc, stage
    duration, D71 charge point levels and cost trajectory). `stage_results`: {stage year: stage
    result} with *_size_invest and charging_park. `purchases_by_year`: BET bought per stage year
    (FleetState.bet_purchases). Prices and lifespans are read from the stage scenarios in
    `stage_scenarios_dir` (the prices REVOL-E-TION was given). Raises when a price row is missing."""
    from .results_parser import ResultsParser

    years = [int(y) for y in config.stages]
    prices: Dict[int, Dict[str, float]] = {}
    lifespans: Dict[str, float] = {}
    battery_wh = None
    for year in years:
        path = Path(stage_scenarios_dir) / f"scenario_stage_{year}.csv"

        def value(block: str, key: str) -> float:
            v = ResultsParser._read_scenario_value(path, block, key)
            if v is None:
                raise ValueError(f"D76 vintage correction: {path} has no '{block},{key}'")
            return v

        prices[year] = {comp: value(block, key) for comp, block, key in VINTAGE_PRICE_ROWS}
        for comp, block in (("pv", "pv"), ("ess", "ess"), ("grid", "grid"), ("bev", "bev")):
            lifespans.setdefault(comp, value(block, "ls"))
        if battery_wh is None:
            battery_wh = value("bev", "size_storage_preexisting")

    results = {int(y): stage_results[y] for y in stage_results}
    vintages = build_capacity_vintages(results, prices, lifespans, retire_after_lifespan=True)
    purchases = {int(y): int(purchases_by_year.get(y, 0)) for y in years}
    bet_vintages = build_bet_vintages(purchases, prices, battery_wh, lifespans["bev"])
    parks = {year: results[year].get("charging_park") for year in years}
    if any(parks.values()):
        # D71 (a): the charge points are the park's, not one per BET. Battery vintages stay per
        # BET, the charger vintages come from the points the park adds per class and stage,
        # priced at level cost x the stage's cost factor (the basis the stage scenario charges).
        levels = config.depot_charging_levels
        traj = getattr(config, "charger_cost_trajectory", None)

        def class_price(year: int, kw: float) -> float:
            return float(levels[int(round(kw))]["capex_eur"]) * (traj.factor(year) if traj is not None else 1.0)

        vintages += [v for v in bet_vintages if v.component != "bev_charger"]
        vintages += build_park_vintages(parks, lifespans["bev"], class_price)
        for year in years:
            for kw in {float(k) for p in parks.values() if p for k in p.get("points", {})}:
                prices[year][park_component(kw)] = class_price(year, kw)
    else:
        vintages += bet_vintages
    return compute_vintage_correction(
        vintages,
        years,
        prices,
        base_year=min(years),
        wacc=config.wacc,
        stage_duration_years=float(config.stage_duration_years),
    )


def _run_config(run_dir: Path):
    from .config_loader import MultiStageConfig

    files = sorted(run_dir.glob("config_*.yaml"), key=lambda p: int(re.match(r"config_(\d+)", p.name).group(1)))
    if not files:
        raise FileNotFoundError(f"{run_dir}: no config_*.yaml, cannot rebuild the run's config")
    return MultiStageConfig.from_yaml_chain([str(p) for p in files])


def recompute_run(run_dir: Path, out_dir: Optional[Path] = None) -> Dict:
    """Vintage correction and vintage TCO of a finished run with the current vintage code, no solve.

    Reads the run's config snapshot (config_*.yaml), multi_stage_results.json, stages/ and the BET
    purchases recorded in vintage_correction.json (bet_purchases_by_stage). Returns, and writes to
    `out_dir/<run name>_vintage.json` when given, the new correction (vintage_correction.json format)
    plus old and new per stage and totals of vintage_correction_discounted_eur and
    npv_discounted_tco_vintage (= npv_discounted_tco minus the correction, as in the chain and the
    manifest KPI npv_total_discounted_tco_vintage_eur). Nothing in `run_dir` is written."""
    run_dir = Path(run_dir).resolve()
    config = _run_config(run_dir)
    results_raw = json.loads((run_dir / "multi_stage_results.json").read_text(encoding="utf-8"))
    stage_results = {int(y): results_raw[str(y)] for y in config.stages}
    old = json.loads((run_dir / "vintage_correction.json").read_text(encoding="utf-8"))
    if "bet_purchases_by_stage" not in old:
        raise ValueError(f"{run_dir}/vintage_correction.json has no bet_purchases_by_stage")
    purchases = {int(y): int(n) for y, n in old["bet_purchases_by_stage"].items()}
    if abs(float(old["wacc"]) - float(config.wacc)) > 1e-12:
        raise ValueError(f"{run_dir}: WACC of the config snapshot {config.wacc} differs from the run's {old['wacc']}")

    corr = vintage_correction_for_run(config, stage_results, purchases, run_dir / "stages")
    by_stage = []
    for y in config.stages:
        s = stage_results[int(y)]
        tco = s.get("npv_discounted_tco")
        new_delta = corr.by_stage[int(y)]
        by_stage.append(
            {
                "year": int(y),
                "npv_discounted_tco": tco,
                "vintage_correction_discounted_eur_old": s.get("vintage_correction_discounted_eur"),
                "vintage_correction_discounted_eur_new": new_delta,
                "npv_discounted_tco_vintage_old": s.get("npv_discounted_tco_vintage"),
                "npv_discounted_tco_vintage_new": None if tco is None else tco - new_delta,
            }
        )

    def total(key: str) -> Optional[float]:
        vals = [r[key] for r in by_stage]
        return None if any(v is None for v in vals) else float(sum(vals))

    out = {
        "run_dir": str(run_dir),
        "basis": "D154 (2): stage share of the capex_dis basis, 1 - (L - tau)/L (1 + wacc)^-tau",
        "npv_total_discounted_tco_eur": total("npv_discounted_tco"),
        "vintage_correction_total_discounted_eur_old": total("vintage_correction_discounted_eur_old"),
        "vintage_correction_total_discounted_eur_new": total("vintage_correction_discounted_eur_new"),
        "npv_total_discounted_tco_vintage_eur_old": total("npv_discounted_tco_vintage_old"),
        "npv_total_discounted_tco_vintage_eur_new": total("npv_discounted_tco_vintage_new"),
        "by_stage": by_stage,
        "vintage_correction": {**corr.to_dict(), "bet_purchases_by_stage": {str(y): n for y, n in purchases.items()}},
    }
    if out_dir is not None:
        out_dir = Path(out_dir).resolve()
        if out_dir == run_dir or run_dir in out_dir.parents:
            raise ValueError("recompute_run never writes into the run folder, choose another --out")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{run_dir.name}_vintage.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv=None) -> int:
    """Recompute the vintage correction of the given run folders and print old and new totals per run."""
    ap = argparse.ArgumentParser(description="Recompute the vintage correction of finished runs, no solve.")
    ap.add_argument("runs", nargs="+", type=Path, help="run folders (runs/<variant>)")
    ap.add_argument("--out", type=Path, required=True, help="output folder outside the run folders")
    args = ap.parse_args(argv)
    for run in args.runs:
        out = recompute_run(run, args.out)
        print(
            f"{run.name}: vintage TCO old {out['npv_total_discounted_tco_vintage_eur_old']:,.0f} "
            f"new {out['npv_total_discounted_tco_vintage_eur_new']:,.0f} EUR, correction old "
            f"{out['vintage_correction_total_discounted_eur_old']:,.0f} new "
            f"{out['vintage_correction_total_discounted_eur_new']:,.0f} EUR"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
