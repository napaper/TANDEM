#!/usr/bin/env python3
"""Run one named variant into a self-contained, droppable run folder.

A run folder is the unit that moves between this machine and a VM. It carries
everything needed to read the result without the repo, except the inputs
themselves, which are referenced by path and SHA-256 rather than copied, so that
no raw telematics ever lands in a run folder or in git.

Layout produced under runs/<variant>/:
    RUN.md                  run id, model version, full git commit, date, variant,
                            parameter snapshot, status, VM name, and every flagged
                            assumption
    config_snapshot/        the configs exactly as driven
    stages/                 per-stage summary, written by the optimizer
    multi_stage_results.json
    solver_stats.csv

Usage:
    python scripts/run_variant.py --variant depot_a_base
    python scripts/run_variant.py --variant depot_a_base --no-open
    python scripts/run_variant.py --variant depot_a_sens_c2_charge_22kw --prepare-only
    python scripts/run_variant.py --variant depot_a_base --allow-untagged   # local test only
    python scripts/run_variant.py --check-provenance
    python scripts/run_variant.py --list
    python scripts/run_variant.py --variant example_base      # synthetic example depot (D159)

D52: a run starts only from a clean tree whose HEAD carries a version tag v<major>.<minor>
(on the VM: the .git_commit and .model_version stamps of `make sync-up`). The run ID is
<date>_<variant>_v<major>.<minor>. --allow-untagged lifts the gate for local tests, the ID
then ends in _untagged_<sha7> and the manifest fails the schema on purpose.

D159: a variant marked "illustrative" (the synthetic example depot of the quickstart) starts
without the tag gate, from any tree. Its run ID is <date>_<variant>_illustrative_<sha7>, which the
manifest schema rejects whatever the tree, and RUN.md says that it is not citable. Nothing of a
paper variant changes.

After a successful run the dashboard is built and, on a local interactive
session, opened once. On a VM, over SSH, in CI or with output piped, only the
path is printed. Override either way with --open / --no-open.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# tandem.plan.manifest holds the one git-SHA and run-ID logic, shared with the
# manifest the optimizer writes, so RUN.md and manifest.yaml cannot disagree.
sys.path.insert(0, str(ROOT / "src"))
from tandem.plan.manifest import (  # noqa: E402
    STATUS_FAILED,
    UntaggedRunError,
    build_run_id,
    resolve_git_sha,
    resolve_run_provenance,
    set_status,
)
from tandem.console import utf8_console, utf8_env  # noqa: E402

RUNS = ROOT / "runs"
# Files that mark a run folder as holding a run, which prepare() must never overwrite.
RESULT_FILES = ("multi_stage_results.json", "manifest.yaml")
# Status line of RUN.md. A failure reads "FAILED (<reason>)".
STATUS_PLANNED = "planned"
STATUS_OK = "done"
STATUS_ERROR = "FAILED"
# Default scenario. A variant for another depot names its own under "scenario".
SCENARIO = "data/processed/inputs/depot_a/scenarios/base_180d.csv"

# Every variant is a named stack of configs. Adding one here is the only thing
# needed to make it runnable and preparable.
#
# Names follow D52 (2026-10-19): <depot>_<case>, the case spelled out in English, no
# "_run_" infix. Groups: the base run (<depot>_base), scenarios without a prefix
# (costs_frozen_2025, charger_<kW>kw, public_dc_motorway_only, diesel_only), sensitivities with sens_,
# method checks with check_. The run ID is <date>_<name>_v<major>.<minor>. Runs from
# before D52 keep their old names, the internal run register maps old to new.
VARIANTS = {
    # D48 (a), 2026-10-17: the base chains run WITH the cost paths of configs/base.yaml (PV
    # stage path, ESS decline, charge point path, electricity price path, and the battery path
    # of D46). configs/no_tech_learning.yaml is no longer part of a base chain, frozen
    # technology costs are the variant <depot>_costs_frozen_2025 below.
    "depot_a_base": {
        "configs": [
            "configs/base.yaml",
            "configs/depots/depot_a.yaml",
            "configs/sensitivity/co2_pathway_none.yaml",
            "configs/sensitivity/diesel_opex_ets2.yaml",
        ],
        "description": "Depot A base run with the cost paths of D48 (a), no CO2 pathway, "
        "Diesel cost in the objective, depot charging at the template's 50 kW.",
    },
}
# Second depot. Same stack as depot_a_base, so the two stay comparable.
VARIANTS["depot_b_base"] = {
    "configs": [
        "configs/base.yaml",
        "configs/depots/depot_b_180d.yaml",
        "configs/sensitivity/co2_pathway_none.yaml",
        "configs/sensitivity/diesel_opex_ets2.yaml",
    ],
    "scenario": "data/processed/inputs/depot_b/scenarios/base_180d.csv",
    "description": "Depot B at the template's 150 kW depot charging, same stack as depot_a_base. "
    "A variant since D69 (a), the Depot B base run is depot_b_charger_50kw.",
}

# Depot C (UK), base run after D97 (lean), D94 (a) and D102 (a). Same stack as the DE base runs with
# the country layer configs/countries/uk.yaml between base and depot. diesel_opex_ets2.yaml only
# switches the diesel cost into the objective, the UK fuel path of uk.yaml stays (no CO2 surcharge).
# Not runnable yet: the scenario template carries TODO(param) rows and pv_roof is TODO(param), the
# run is refused before any folder is written (python scripts/check_runnable.py --variant uk_depot_c_base).
VARIANTS["uk_depot_c_base"] = {
    "configs": [
        "configs/base.yaml",
        "configs/countries/uk.yaml",
        "configs/depots/uk_depot_c.yaml",
        "configs/sensitivity/co2_pathway_none.yaml",
        "configs/sensitivity/diesel_opex_ets2.yaml",
    ],
    "scenario": "data/processed/inputs/uk_depot_c/scenarios/base.csv",
    "description": "Depot C (UK) base run: site with one building, charging load only, UK country "
    "layer, same stack as the DE base runs.",
}
# Depot C diesel counterpart (D54), the same stack with the fleet kept diesel, as <depot>_diesel_only in DE.
VARIANTS["uk_depot_c_diesel_only"] = {
    "configs": VARIANTS["uk_depot_c_base"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "scenario": VARIANTS["uk_depot_c_base"]["scenario"],
    "description": "Depot C (UK) with the diesel fleet kept, counterpart of uk_depot_c_base (D54).",
}

# D115 (b), Anna 2026-11-13: Depot A (depot_a) under the UK frame of Depot C, on the cost state of v4.2 (tag v4.6).
# Same depot file, telematics, roof, connection and fleet as depot_a_base. Country layer configs/countries/uk.yaml:
# electricity path and capacity charge NGED (D119 a), Ofgem feed-in, UK grid CO2 path, HGV Levy in
# place of the distance toll with BET exempt (D118), no German GHG quota. Diesel path of Hoppe et al. without ETS2
# (D127 b), public DC (MCS) price (D125, D128). Order as uk_depot_c_base: depot file after base, country layer,
# then the sensitivities. The last-but-two file keeps the German template rows that uk.yaml's scenario_overrides
# list would otherwise replace (country and connection cost of the Depot C site).
DEPOT_A_UK_FRAME = [
    "configs/base.yaml",
    "configs/depots/depot_a.yaml",
    "configs/countries/uk.yaml",
    "configs/sensitivity/d125_uk_public_charging_hoppe.yaml",
    "configs/sensitivity/d127_uk_diesel_hoppe_without_co2.yaml",
    "configs/sensitivity/d115b_uk_frame_scenario_keep_de.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]
VARIANTS["depot_a_uk_frame"] = {
    "configs": DEPOT_A_UK_FRAME,
    "description": "Depot A (depot_a) under the UK frame of Depot C (D115 b): UK electricity and capacity charge, "
    "UK feed-in and grid CO2, HGV Levy with BET exempt, Hoppe UK diesel without ETS2, UK MCS price, "
    "no GHG quota. Telematics, roof, connection and fleet as depot_a_base.",
}
# Diesel counterpart of depot_a_uk_frame (D54): same UK parameters, the fleet kept diesel, ICET renewed at the
# replacement age as in depot_a_diesel_only.
VARIANTS["depot_a_uk_frame_diesel_only"] = {
    "configs": DEPOT_A_UK_FRAME + ["configs/scenarios/diesel_only.yaml"],
    "description": "Counterpart of depot_a_uk_frame with the diesel fleet kept (D54), same UK parameters as "
    "depot_a_uk_frame, ICET renewed at its replacement age.",
}

# D23 recommendation 1: the depot charging power as a discrete outer search over
# {50, 150, 350} kW. Each depot's base run already carries its template level
# (Depot A 50 kW, Depot B 150 kW), the two other levels are variants on the same stack.
# Since D51 (a) the former depot_a_run_c2charge_high is this depot_a_charger_150kw.
# D69 (a), Anna 2026-10-25: the Depot B base run is depot_b_charger_50kw, depot_b_base (150 kW,
# template) is a variant. The names stay as decided, BASE_RUN below points the derived runs at it.
for _depot, _kws in (("depot_a", (150, 350)), ("depot_b", (50, 350))):
    _base = VARIANTS[f"{_depot}_base"]
    for _kw in _kws:
        VARIANTS[f"{_depot}_charger_{_kw}kw"] = {
            "configs": _base["configs"] + [f"configs/charging_levels/depot_{_kw}kw.yaml"],
            **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
            "description": f"As {_depot}_base with depot charging at {_kw} kW and the charge "
            "point cost of that level (D23).",
        }


# D159 (Anna 2026-11-17): the synthetic example depot of the quickstart (run_quickstart.sh / .bat). Same
# stack as the DE base runs with the example depot in place of a real one, plus configs/solver/highs.yaml so
# no solver licence is needed. "illustrative": no tag gate, run ID ..._illustrative_<sha7>, never citable.
# Inputs in git under examples/example_depot/ (examples/make_example_depot.py, examples/README.md).
VARIANTS["example_base"] = {
    "configs": [
        "configs/base.yaml",
        "configs/examples/example_depot.yaml",
        "configs/sensitivity/co2_pathway_none.yaml",
        "configs/sensitivity/diesel_opex_ets2.yaml",
        "configs/solver/highs.yaml",
    ],
    "scenario": "examples/example_depot/scenarios/base.csv",
    "illustrative": True,
    "description": "Synthetic example depot (six invented tractor-trailers, four weeks), the DE base stack "
    "solved with HiGHS. Illustration of the method, not a result (D159).",
}
VARIANTS["example_diesel_only"] = {
    "configs": VARIANTS["example_base"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "scenario": VARIANTS["example_base"]["scenario"],
    "illustrative": True,
    "description": "Counterpart of example_base with the diesel fleet kept (D54), synthetic example depot, "
    "illustration only (D159).",
}

# D69 (a) and D71 note (5): the base run of each depot, the chain every derived scenario, check and
# counterfactual builds on. Depot A: depot_a_base (template 50 kW). Depot B: depot_b_charger_50kw,
# because the D69 base run screens C2 at 50 kW and the D71 charging park starts from that level
# (D77 b: M2 Depot B on v3.0 with 50 kW). depot_b_base keeps its name and the template's 150 kW.
BASE_RUN = {"depot_a": "depot_a_base", "depot_b": "depot_b_charger_50kw"}

# V7 (D96 a): the base run of each depot in --debugmode, logs the LP status per stage. Must
# reproduce the base run (v3.1 Depot A, v3.3 Depot B).
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    VARIANTS[f"{_depot}_check_debugmode"] = {
        "configs": _base["configs"] + ["configs/checks/debugmode.yaml"],
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "description": f"Check V7: {BASE_RUN[_depot]} with REVOL-E-TION in --debugmode per stage (D96 a).",
    }

# D48 (a): frozen technology costs as a sensitivity. The base stack of each depot with
# configs/no_tech_learning.yaml at the place it held in the base chain before D48, so the
# stack is exactly the pre-D48 base stack. Freezes PV, ESS, charge point and battery cost;
# the electricity price path and the grid CO2 path stay on (no_tech_learning.yaml).
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    _cfgs = list(_base["configs"])
    _cfgs.insert(_cfgs.index("configs/sensitivity/diesel_opex_ets2.yaml"), "configs/no_tech_learning.yaml")
    VARIANTS[f"{_depot}_costs_frozen_2025"] = {
        "configs": _cfgs,
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "description": f"As {BASE_RUN[_depot]} with PV, storage, charge point and battery cost frozen "
        "at 2025, electricity price and grid CO2 paths on (the base run before D48).",
    }

# D37 sensitivity: public DC only at the motorway, on each depot's base stack and template power.
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    VARIANTS[f"{_depot}_public_dc_motorway_only"] = {
        "configs": _base["configs"] + ["configs/sensitivity/public_dc_motorway.yaml"],
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "description": f"As {BASE_RUN[_depot]} with public DC charging only at motorway sites (D37).",
    }

# Review 2 M6 (2026-11-23): Depot C with public DC only at motorway sites. The telematics data has no stop flags,
# the log is built with OSM service and rest areas (tandem.prepare.uk_depot_c.stop_locations,
# configs/sensitivity/public_dc_motorway_uk.yaml).
VARIANTS["uk_depot_c_public_dc_motorway_only"] = {
    "configs": VARIANTS["uk_depot_c_base"]["configs"] + ["configs/sensitivity/public_dc_motorway_uk.yaml"],
    "scenario": VARIANTS["uk_depot_c_base"]["scenario"],
    "description": (
        "As uk_depot_c_base with public DC charging only at OSM motorway service and rest areas (review 2 M6)."
    ),
}

# D54: the diesel-only counterfactual of each depot, the base chain plus the one file that keeps
# every truck on diesel (fleet_replacement.electrification_scope none). Same model, same
# accounting, so analysis/tco_comparison.py can set its TCO against <depot>_base.
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    VARIANTS[f"{_depot}_diesel_only"] = {
        "configs": _base["configs"] + ["configs/scenarios/diesel_only.yaml"],
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "description": f"Counterfactual to {BASE_RUN[_depot]}: the whole fleet stays diesel, ICET renewed "
        "at its replacement age, no BET and no charge point, depot energy system "
        "optimised as in the base run (D54).",
    }

# v3.8 (2026-11-08): diesel counterpart of each frozen-cost run. <depot>_costs_frozen_2025 is saved against
# <depot>_diesel_only on today's costs, so the frozen saving needs the diesel run on the same frozen costs
# (Fig. 6, like-for-like). The frozen chain plus the same one file as D54, nothing else.
for _depot in ("depot_a", "depot_b"):
    _frozen = VARIANTS[f"{_depot}_costs_frozen_2025"]
    VARIANTS[f"{_depot}_diesel_only_costs_frozen_2025"] = {
        "configs": _frozen["configs"] + ["configs/scenarios/diesel_only.yaml"],
        **({"scenario": _frozen["scenario"]} if "scenario" in _frozen else {}),
        "description": f"Counterfactual to {_depot}_costs_frozen_2025: the diesel-only run of D54 with PV, "
        "storage, charge point and battery cost frozen at 2025 (configs/no_tech_learning.yaml), "
        "electricity price and grid CO2 paths on, so the frozen saving is like-for-like.",
    }

# D39 remaining limit: the same Depot A stack with REVOL-E-TION on the 15-min grid of the log,
# a counter-check against depot_a_base, not a paper default.
VARIANTS["depot_a_check_timestep_15min"] = {
    "configs": VARIANTS["depot_a_base"]["configs"] + ["configs/resolution/timestep_15min.yaml"],
    "description": "Method check: depot_a_base with the optimiser on a 15-min time step (D39).",
}
# Counter-check N1 of the Depot B validation, the Depot B counterpart of depot_a_check_timestep_15min. The
# base is the Depot B base stack, and the 50 kW level is written into the combined resolution file, because
# a second scenario_overrides list in the chain would replace the level's overrides (see that file).
VARIANTS["depot_b_check_timestep_15min"] = {
    "configs": VARIANTS["depot_b_base"]["configs"] + ["configs/resolution/timestep_15min_depot_b_charger_50kw.yaml"],
    "scenario": VARIANTS["depot_b_base"]["scenario"],
    "description": "Method check: depot_b_charger_50kw (BASE_RUN of depot_b) with the optimiser on a 15-min "
    "time step (D39, validation N1).",
}

# D55 (a), check M2 of the internal project notes: the stage-1 vehicle sets the rules allow, solved
# on the exact base chain of the depot, ranked against the set of the configured order. Not a
# six-stage run: entry tandem.plan.order_check, result order_check_summary.json instead of
# multi_stage_results.json, no manifest. Depot A enumerates the space, Depot B samples it (the
# space has about 2e7 sets), settings in configs/checks/vehicle_order_check.yaml.
for _depot, _mode in (("depot_a", "enumeration"), ("depot_b", "sampled")):
    _base = VARIANTS[BASE_RUN[_depot]]
    VARIANTS[f"{_depot}_check_vehicle_order_{_mode}"] = {
        "configs": _base["configs"] + ["configs/checks/vehicle_order_check.yaml"],
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "entry": "tandem.plan.order_check",
        "description": f"Method check M2 (D55): stage-1 vehicle sets of {BASE_RUN[_depot]} ({_mode}) solved "
        "and ranked against the set of the diesel-savings order, plus the six-stage runs "
        "of the production set and the cheapest other set.",
    }

# D49 (a), decided 2026-10-19: the C2 variants and the parameter sweeps sit on the exact
# depot_a_base chain plus their one sensitivity file, appended last so it wins the merge.
# Each of them changes exactly one thing against the base run (tests/test_d49_sweep_base.py).
# The C2 charge variant at 150 kW is gone since D51 (a), it was depot_a_charger_150kw.
_C2 = {
    "depot_a_sens_c2_charge_22kw": (
        "configs/sensitivity/c2_charge_low.yaml",
        "depot charging power 22 kW instead of 50 kW.",
    ),
    "depot_a_sens_c2_tolerance_10pct": (
        "configs/sensitivity/c2_tolerance_high.yaml",
        "tolerated share of unservable days 0.10 instead of 0.05.",
    ),
}
for _name, (_file, _text) in _C2.items():
    VARIANTS[_name] = {
        "configs": VARIANTS["depot_a_base"]["configs"] + [_file],
        "description": f"C2 sensitivity on depot_a_base (D49 a), {_text}",
    }

# Parameter sweeps. The variant name says what is swept, the file name keeps its historical
# stem (ess_capex is the stationary storage, grid_tariff the electricity price path, D48 b).
_SWEEPS = {
    "pv_capex": ("pv_capex", "PV capex"),
    "storage_capex": ("ess_capex", "stationary storage capex"),
    "wacc": ("wacc", "WACC"),
    "electricity_price": ("grid_tariff", "electricity price path scaled (D48 b)"),
}
# v3.0: the same sweeps for Depot B on its D69 base run (validation plan U1), none of the sweep
# files carries scenario_overrides, so the 50 kW level overrides of the base chain stay.
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    for _case, (_stem, _what) in _SWEEPS.items():
        for _s in ("low", "high"):
            VARIANTS[f"{_depot}_sens_{_case}_{_s}"] = {
                "configs": _base["configs"] + [f"configs/sensitivity/{_stem}_{_s}.yaml"],
                **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
                "description": f"Sweep on {BASE_RUN[_depot]} (D49 a), {_what}, {_s} bound.",
            }

# Anna 2026-10-28: reference cases with the depot energy system at its status quo (no new PV,
# no storage, grid only where the load needs it), electrified and pure diesel, against which the
# optimised base run and diesel_only are read. One file on the base run, the Depot B files repeat
# the 50 kW level overrides of its chain (deep_merge replaces lists).
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    _suffix = "_level50" if _depot == "depot_b" else ""
    for _name, _stem, _what in (
        ("energy_status_quo", "energy_status_quo", "electrified fleet"),
        ("diesel_energy_status_quo", "diesel_energy_status_quo", "pure diesel fleet"),
    ):
        VARIANTS[f"{_depot}_{_name}"] = {
            "configs": _base["configs"] + [f"configs/scenarios/{_stem}{_suffix}.yaml"],
            **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
            "description": f"As {BASE_RUN[_depot]}, {_what}, depot energy system at its status quo "
            "(no new PV, no storage).",
        }

# v3.0 bands of the decisions of 2026-10-27, one file on each depot's base run:
# toll off (comparable to v2.1) and the 90 % interval of the tolled-km share (D25, D31),
# the chapter-4 lump-sum maintenance (D74), and the charging park move limit K = 1 and 3 (D71).
_V30_BANDS = {
    "toll_off": ("toll_off", "no toll, comparable to v2.1 (D25)"),
    "toll_share_low": ("toll_share_low", "tolled-km share at the p05 of the database sample (D31)"),
    "toll_share_high": ("toll_share_high", "tolled-km share at the p95 of the database sample (D31)"),
    "maintenance_lump_sum": ("maintenance_lump_sum", "diesel maintenance 18,350 EUR/a as in chapter 4 (D74)"),
    "charging_park_k1": ("d71_charging_park_k1", "charging park with K = 1 (D71)"),
    "charging_park_k3": ("d71_charging_park_k3", "charging park with K = 3 (D71)"),
}
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    for _case, (_stem, _what) in _V30_BANDS.items():
        VARIANTS[f"{_depot}_sens_{_case}"] = {
            "configs": _base["configs"] + [f"configs/sensitivity/{_stem}.yaml"],
            **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
            "description": f"Band on {BASE_RUN[_depot]}, {_what}.",
        }

# D121 (b) and D122 (b), Anna 2026-11-11: vehicle price scenarios, each as a pair with its own diesel-only
# counterpart, because the files change the diesel truck price as well (like-for-like TCO comparison).
# Hoppe et al. 2026 LC_HTM and HC_LTM (D108 2, docs/parameters_matrix.csv) go into the main text,
# the stage-2025 ICCT interpolation (NOTES 8.5) is a sensitivity. One file on each depot's base run.
_VEHICLE_PRICE_CASES = {
    "vehicle_prices_hoppe_lc_htm": (
        "d108_vehicle_prices_hoppe_lc_htm",
        "vehicle prices Hoppe et al. 2026 LC_HTM from 2030 (D121 b)",
    ),
    "vehicle_prices_hoppe_hc_ltm": (
        "d108_vehicle_prices_hoppe_hc_ltm",
        "vehicle prices Hoppe et al. 2026 HC_LTM from 2030 (D121 b)",
    ),
    "stage2025_icct_interpolated": (
        "d122_stage2025_icct_interpolated",
        "stage-2025 vehicle prices interpolated between ICCT MY 2023 and MY 2030 (D122 b)",
    ),
}
for _depot, _base_name in (
    ("depot_a", BASE_RUN["depot_a"]),
    ("depot_b", BASE_RUN["depot_b"]),
    ("uk_depot_c", "uk_depot_c_base"),
):
    _base = VARIANTS[_base_name]
    for _case, (_stem, _what) in _VEHICLE_PRICE_CASES.items():
        _cfgs = _base["configs"] + [f"configs/sensitivity/{_stem}.yaml"]
        _scn = {"scenario": _base["scenario"]} if "scenario" in _base else {}
        VARIANTS[f"{_depot}_sens_{_case}"] = {
            "configs": _cfgs,
            **_scn,
            "description": f"{_base_name} with {_what}.",
        }
        VARIANTS[f"{_depot}_diesel_only_sens_{_case}"] = {
            "configs": _cfgs + ["configs/scenarios/diesel_only.yaml"],
            **_scn,
            "description": f"Diesel-only counterpart (D54) of {_depot}_sens_{_case}.",
        }

# D125, Anna 2026-11-11: the base case takes the diesel path and the public (MCS) charging price of Hoppe et al. 2026
# (BAU). The former base values are sensitivities, one file on each depot's base run. A case that changes the diesel
# price gets its diesel-only counterpart (like-for-like TCO, as _VEHICLE_PRICE_CASES). A public charging case does not:
# the diesel-only run has no BET and draws no public charging, its twin would equal <depot>_diesel_only bit for bit.
# The UBA diesel file is per depot (the depot consumption is in the rate). Depot C (D127 open, configs/countries/uk.yaml
# unchanged): the two Hoppe diesel paths with and without the ETS2 component and the Hoppe MCS price for UK.
# docs/parameters_matrix.csv.
_D125_CASES = {
    # case: ({depot: file stem}, diesel-only twin, what)
    "diesel_uba_prognos": (
        {"depot_a": "d125_diesel_uba_prognos_depot_a", "depot_b": "d125_diesel_uba_prognos_depot_b"},
        True,
        "the former base diesel path UBA/Prognos 2026 Tab. 11 at the depot consumption (D125)",
    ),
    "public_charging_flat_050": (
        {"depot_a": "d125_public_charging_flat_050", "depot_b": "d125_public_charging_flat_050"},
        False,
        "public DC charging at the former flat 0.50 EUR/kWh in every stage (D125)",
    ),
    # D127 (b), Anna 2026-11-11: the Depot C base case is the Hoppe UK path without ETS2 and the Hoppe UK MCS price,
    # the sensitivities are the path with ETS2, the former Green Book path and the former flat 0.50 EUR/kWh.
    "diesel_hoppe_with_co2": (
        {"uk_depot_c": "d127_uk_diesel_hoppe_with_co2"},
        True,
        "the Hoppe et al. 2026 UK diesel path incl. its ETS2 component (D127 a)",
    ),
    "diesel_green_book": (
        {"uk_depot_c": "d127_uk_diesel_green_book"},
        True,
        "the former Green Book diesel path without CO2 surcharge (before D127)",
    ),
    "public_charging_flat_050_uk": (
        {"uk_depot_c": "d125_public_charging_flat_050"},
        False,
        "public DC charging at the former flat 0.50 EUR/kWh in every stage (D125)",
    ),
    # D115 (c), Anna 2026-11-10: probe point between the Hoppe UK MCS path and the flat 0.50, where the sign tips at C
    "public_charging_flat_040_uk": (
        {"uk_depot_c": "d115c_public_charging_flat_040"},
        False,
        "public DC charging at a flat 0.40 EUR/kWh in every stage (D115 c)",
    ),
}

# D124 (a), Anna 2026-11-11: the GHG quota revenue is on in the DE base case, off and at the legal penalty 600 EUR/t
# as sensitivities. No diesel-only twin, a run without BET earns no quota (identical to <depot>_diesel_only).
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    for _case, _what in (
        ("ghg_quota_off", "no GHG quota revenue (D124)"),
        ("ghg_quota_cap600", "GHG quota revenue at the legal penalty 600 EUR/t (D124)"),
    ):
        VARIANTS[f"{_depot}_sens_{_case}"] = {
            "configs": _base["configs"] + [f"configs/sensitivity/d124_{_case}.yaml"],
            **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
            "description": f"{BASE_RUN[_depot]} with {_what}.",
        }
_D125_BASE = {"depot_a": BASE_RUN["depot_a"], "depot_b": BASE_RUN["depot_b"], "uk_depot_c": "uk_depot_c_base"}
for _case, (_stems, _twin, _what) in _D125_CASES.items():
    for _depot, _stem in _stems.items():
        _base_name = _D125_BASE[_depot]
        _base = VARIANTS[_base_name]
        _cfgs = _base["configs"] + [f"configs/sensitivity/{_stem}.yaml"]
        _scn = {"scenario": _base["scenario"]} if "scenario" in _base else {}
        VARIANTS[f"{_depot}_sens_{_case}"] = {
            "configs": _cfgs,
            **_scn,
            "description": f"{_base_name} with {_what}.",
        }
        if _twin:
            VARIANTS[f"{_depot}_diesel_only_sens_{_case}"] = {
                "configs": _cfgs + ["configs/scenarios/diesel_only.yaml"],
                **_scn,
                "description": f"Diesel-only counterpart (D54) of {_depot}_sens_{_case}.",
            }

# D123 (b), Anna 2026-11-11: CO2 budget on Scope 1 plus 2 (emissions.scope ttw_grid, SBTi ACA 4.2 %/yr,
# Near-Term Criteria V5.3 C15) as a scenario on each German depot's base run. The file comes last, so it
# overrides co2_pathway_none.yaml. No diesel-only counterpart: under this budget the diesel fleet is
# refused from stage 2030 on (Co2BudgetInfeasible, its tailpipe exceeds 79 % of its own stage-1
# emissions). Depot C is left out until its base run is runnable.
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    VARIANTS[f"{_depot}_co2_budget_ttw_sbti15"] = {
        "configs": _base["configs"] + ["configs/sensitivity/d123_co2_budget_ttw_sbti15.yaml"],
        **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
        "description": f"As {BASE_RUN[_depot]} with a CO2 budget on Scope 1 plus 2 (depot grid, diesel "
        "tailpipe, public charging), SBTi ACA 4.2 %/yr from the stage-1 emissions (D123 b).",
    }


# D162 (Applied Energy review, Anna 2026-11-18). Runs that make the review's sensitivities computable as a TCO
# difference against diesel. Each one file (or a fixed stack of the existing files) on the depot's base run.
#
# M6 GHG quota price 100 and 150 EUR2025/t, Depot A and B (Depot C earns no German quota). No diesel-only twin, a run
# without BET earns no quota (identical to <depot>_diesel_only), as for D124.
for _depot in ("depot_a", "depot_b"):
    _base = VARIANTS[BASE_RUN[_depot]]
    for _price in (100, 150):
        VARIANTS[f"{_depot}_sens_ghg_quota_{_price}"] = {
            "configs": _base["configs"] + [f"configs/sensitivity/d162_ghg_quota_{_price}.yaml"],
            **({"scenario": _base["scenario"]} if "scenario" in _base else {}),
            "description": f"{BASE_RUN[_depot]} with the GHG quota revenue at {_price} EUR2025/t (D162 M6).",
        }

# M6 frozen technology costs at Depot C (review minor 11), the same construction as the German frozen runs above:
# configs/no_tech_learning.yaml before diesel_opex_ets2.yaml, plus its diesel-only twin.
_cfgs = list(VARIANTS["uk_depot_c_base"]["configs"])
_cfgs.insert(_cfgs.index("configs/sensitivity/diesel_opex_ets2.yaml"), "configs/no_tech_learning.yaml")
VARIANTS["uk_depot_c_costs_frozen_2025"] = {
    "configs": _cfgs,
    "scenario": VARIANTS["uk_depot_c_base"]["scenario"],
    "description": "As uk_depot_c_base with PV, storage, charge point, battery, glider and diesel truck cost frozen "
    "at 2025, electricity price and grid CO2 paths on (D162 M6, review minor 11).",
}
VARIANTS["uk_depot_c_diesel_only_costs_frozen_2025"] = {
    "configs": _cfgs + ["configs/scenarios/diesel_only.yaml"],
    "scenario": VARIANTS["uk_depot_c_base"]["scenario"],
    "description": "Counterfactual to uk_depot_c_costs_frozen_2025: the diesel-only run of D54 on the frozen costs.",
}

# M6 (and internal review item 5): diesel-only twins of the WACC and electricity price sweeps. The WACC discounts the
# diesel terms and the electricity price prices the site load of the diesel-only depot, so the TCO difference of these
# sweeps needs a twin on the same file. Depot A and B, Depot C has no such sweep.
for _depot in ("depot_a", "depot_b"):
    for _case, _stem in (("wacc", "wacc"), ("electricity_price", "grid_tariff")):
        for _s in ("low", "high"):
            _bet = VARIANTS[f"{_depot}_sens_{_case}_{_s}"]
            VARIANTS[f"{_depot}_diesel_only_sens_{_case}_{_s}"] = {
                "configs": _bet["configs"] + ["configs/scenarios/diesel_only.yaml"],
                **({"scenario": _bet["scenario"]} if "scenario" in _bet else {}),
                "description": f"Diesel-only counterpart (D54) of {_depot}_sens_{_case}_{_s} (D162 M6).",
            }

# M6 small factorial at Depot A, reference chain only: WACC (low, base, high) x vehicle prices (Hoppe HC_LTM, base
# MC_MTM, LC_HTM) x diesel path (Hoppe BAU base, UBA/Prognos). The existing files in this order: WACC, vehicle prices,
# diesel path. Only the cells with at least two factors off base are new, the others are existing variants
# (FACTORIAL_A_EXISTING). Every cell has its diesel-only twin, because all three factors change the diesel cost.
FACTORIAL_A_LEVELS = {
    "wacc": {"low": "configs/sensitivity/wacc_low.yaml", "base": None, "high": "configs/sensitivity/wacc_high.yaml"},
    "vp": {
        "hc_ltm": "configs/sensitivity/d108_vehicle_prices_hoppe_hc_ltm.yaml",
        "base": None,
        "lc_htm": "configs/sensitivity/d108_vehicle_prices_hoppe_lc_htm.yaml",
    },
    "diesel": {"hoppe": None, "uba": "configs/sensitivity/d125_diesel_uba_prognos_depot_a.yaml"},
}
FACTORIAL_A_EXISTING = {
    ("base", "base", "hoppe"): "depot_a_base",
    ("low", "base", "hoppe"): "depot_a_sens_wacc_low",
    ("high", "base", "hoppe"): "depot_a_sens_wacc_high",
    ("base", "hc_ltm", "hoppe"): "depot_a_sens_vehicle_prices_hoppe_hc_ltm",
    ("base", "lc_htm", "hoppe"): "depot_a_sens_vehicle_prices_hoppe_lc_htm",
    ("base", "base", "uba"): "depot_a_sens_diesel_uba_prognos",
}
"""Factorial cells that are existing variants, with the name of the BET run. Their diesel-only twins are
depot_a_diesel_only, depot_a_diesel_only_sens_wacc_<s>, depot_a_diesel_only_sens_vehicle_prices_hoppe_<v> and
depot_a_diesel_only_sens_diesel_uba_prognos."""


def factorial_a_name(wacc: str, vp: str, diesel: str, diesel_only: bool = False) -> str:
    """Return the variant name of one factorial cell at Depot A for the given WACC, vehicle price and diesel levels."""
    return f"depot_a{'_diesel_only' if diesel_only else ''}_sens_fact_wacc_{wacc}_vp_{vp}_diesel_{diesel}"


for _w, _wf in FACTORIAL_A_LEVELS["wacc"].items():
    for _v, _vf in FACTORIAL_A_LEVELS["vp"].items():
        for _d, _df in FACTORIAL_A_LEVELS["diesel"].items():
            if (_w, _v, _d) in FACTORIAL_A_EXISTING:
                continue
            _cfgs = VARIANTS["depot_a_base"]["configs"] + [f for f in (_wf, _vf, _df) if f]
            VARIANTS[factorial_a_name(_w, _v, _d)] = {
                "configs": _cfgs,
                "description": (
                    f"Factorial cell at Depot A (D162 M6): WACC {_w}, vehicle prices {_v}, diesel path {_d}."
                ),
            }
            VARIANTS[factorial_a_name(_w, _v, _d, True)] = {
                "configs": _cfgs + ["configs/scenarios/diesel_only.yaml"],
                "description": f"Diesel-only counterpart (D54) of {factorial_a_name(_w, _v, _d)}.",
            }

# M7: Depot A and B re-optimised on the 15-min grid with the demand charge billed on the 15-minute peak
# (grid,peak_period_measurement 15min instead of the template's 1h), BET base and diesel-only twin on the same
# 15-min site load. Stacks as depot_a_check_timestep_15min and depot_b_check_timestep_15min, the Depot B file carries
# the 50 kW level overrides of its base run.
VARIANTS["depot_a_check_timestep_15min_peak15"] = {
    "configs": VARIANTS["depot_a_base"]["configs"] + ["configs/resolution/timestep_15min_peak15.yaml"],
    "description": "depot_a_base on a 15-min time step with the demand charge on the 15-minute peak (D162 M7).",
}
VARIANTS["depot_a_diesel_only_check_timestep_15min_peak15"] = {
    "configs": VARIANTS["depot_a_check_timestep_15min_peak15"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "description": "Diesel-only counterpart (D54) of depot_a_check_timestep_15min_peak15, same 15-min site load.",
}
VARIANTS["depot_b_check_timestep_15min_peak15"] = {
    "configs": VARIANTS["depot_b_base"]["configs"]
    + ["configs/resolution/timestep_15min_peak15_depot_b_charger_50kw.yaml"],
    "scenario": VARIANTS["depot_b_base"]["scenario"],
    "description": "depot_b_charger_50kw on a 15-min time step with the demand charge on the 15-minute peak (D162 M7).",
}
VARIANTS["depot_b_diesel_only_check_timestep_15min_peak15"] = {
    "configs": VARIANTS["depot_b_check_timestep_15min_peak15"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "scenario": VARIANTS["depot_b_base"]["scenario"],
    "description": "Diesel-only counterpart (D54) of depot_b_check_timestep_15min_peak15, same 15-min site load.",
}
# Code check of the M7 runs (2026-11-18): the 15-min step and the 15-min billing period must separate. Diesel-only
# twins of the 15-min runs with the template's hourly billing complete the steps 1h/1h -> 15min/1h -> 15min/15min,
# each as BET minus its own diesel twin. The site load is hourly data on the 15-min grid in all of them.
VARIANTS["depot_a_diesel_only_check_timestep_15min"] = {
    "configs": VARIANTS["depot_a_check_timestep_15min"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "description": "Diesel-only counterpart (D54) of depot_a_check_timestep_15min, 15-min step, hourly billing "
    "(D162 M7).",
}
VARIANTS["depot_b_diesel_only_check_timestep_15min"] = {
    "configs": VARIANTS["depot_b_check_timestep_15min"]["configs"] + ["configs/scenarios/diesel_only.yaml"],
    "scenario": VARIANTS["depot_b_base"]["scenario"],
    "description": "Diesel-only counterpart (D54) of depot_b_check_timestep_15min, 15-min step, hourly billing "
    "(D162 M7).",
}


def git_commit():
    """Full HEAD SHA, marked `-dirty` when tracked files differ from it.

    Without the marker a run started from an uncommitted working tree records a
    commit that does not contain the code and parameters it actually ran with,
    which is exactly the provenance claim project rule 1 relies on.

    No git here means a VM, which receives the code by transfer, not by checkout;
    the local commit then travels with it in .git_commit, written by `make sync-up`.
    Both cases live in tandem.plan.manifest.resolve_git_sha. A run recorded as
    "unknown" cannot be traced back, so that stays the visible fallback.
    """
    return resolve_git_sha(ROOT, full=True) or "unknown"


def provenance(allow_untagged=False):
    """Commit and model version of this tree, or SystemExit with instructions (D52).

    The gate before every run: a clean tree with a version tag on HEAD, on the VM the
    stamps of `make sync-up`. See tandem.plan.manifest.resolve_run_provenance. An
    illustrative variant (D159) passes allow_untagged=True, see prepare().
    """
    try:
        return resolve_run_provenance(ROOT, allow_untagged=allow_untagged)
    except UntaggedRunError as exc:
        raise SystemExit(f"refusing to start a run:\n{exc}")


ILLUSTRATIVE_MARK = "illustrative"
"""Infix of the run ID of an illustrative variant (D159), in place of the model version."""


def is_illustrative(variant):
    """True for a variant that only illustrates the method on synthetic data (D159)."""
    return bool(VARIANTS[variant].get("illustrative"))


def run_id_for(variant, prov, date):
    """Run ID of a variant. Paper variants: the D52 ID of tandem.plan.manifest.build_run_id.
    Illustrative variants (D159): <date>_<variant>_illustrative_<sha7>, with -dirty kept, on any
    tree, tagged or not. It has no _v<major>.<minor> ending, so docs/manifest.schema.json
    rejects it and /collect can never take an example run for a paper run."""
    if not is_illustrative(variant):
        return build_run_id(variant, prov.model_version, date, git_sha=prov.git_sha)
    sha = prov.git_sha or "unknown"
    dirty = sha.endswith("-dirty")
    short = sha[: -len("-dirty")][:7] + "-dirty" if dirty else sha[:7]
    return f"{date}_{variant}_{ILLUSTRATIVE_MARK}_{short}"


def shown(path):
    """Path as printed: relative to the repository when inside it."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def sha256(path, limit_mb=200):
    """Hash an input file so a run folder can prove which data it used without
    carrying the data. Large files are hashed in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parameter_snapshot():
    """Every master row that is not fully sourced, so RUN.md carries the caveats
    with the result instead of in a document the result gets separated from."""
    rows = list(csv.DictReader(open(ROOT / "docs/parameters_matrix.csv", encoding="utf-8")))
    flagged = [r for r in rows if r["status"].strip() not in ("BELEGT", "GESETZT", "GEKLAERT", "ABGELEITET")]
    return rows, flagged


# Status words of the parameter matrix (a German working table) as RUN.md prints them.
STATUS_EN = {
    "ANNAHME": "assumption",
    "OFFEN": "open",
    "BELEGT": "sourced",
    "ABGELEITET": "derived",
    "GESETZT": "set by decision",
    "GEKLAERT": "clarified",
}
UNIT_EN = {
    "Uhr (lokal)": "h (local time)",
    "Uhr": "h",
    "Jahre": "years",
    "Jahr": "year",
    "Tage": "days",
    "EUR/Jahr": "EUR/year",
    "EUR/a": "EUR/year",
}


def snapshot_table_lines(flagged):
    """The parameter snapshot of RUN.md in English: config key, value with unit, status. The source text of a row
    stays in docs/parameters_matrix.csv, which the line points to (public repo test 2026-12-03, finding 11)."""
    if not flagged:
        return ["No open items."]
    lines = ["| Config key | Value | Status | Source |", "|---|---|---|---|"]
    for r in flagged:
        key = (r.get("key_code") or "").strip() or "-"
        unit = (r.get("einheit") or "").strip()
        unit = UNIT_EN.get(unit, unit)
        value = f"{r['wert']} {unit}" if unit and unit != "-" else f"{r['wert']}"
        status = STATUS_EN.get(r["status"].strip(), r["status"].strip().lower())
        lines.append(f"| `{key}` | {value} | {status} | `docs/parameters_matrix.csv`, row `{key}` |")
    return lines


def charging_infrastructure_name(configs):
    """Name of the charging infrastructure scenario in a config stack, or None.

    Later configs override earlier ones, as in MultiStageConfig.from_yaml_chain.
    None (no block anywhere, or an explicit null) is the legacy case, and RUN.md
    then stays exactly as before. See decision D21.
    """
    import yaml

    name = None
    for c in configs:
        path = ROOT / c
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "charging_infrastructure" in data:
            block = data["charging_infrastructure"]
            name = block.get("name") if isinstance(block, dict) else None
    return name


def vehicle_start_age_summary(configs):
    """(start_age mode, start age source) of a config stack (D25, D44 B6).

    Later configs override earlier ones, as in MultiStageConfig.from_yaml_chain. The mode
    defaults to 'zero' like FleetReplacementConfig.start_age, the source is None then,
    because the block vehicle_start_age is not read in that case.
    """
    import yaml

    mode, source = "zero", None
    for c in configs:
        path = ROOT / c
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        fr = data.get("fleet_replacement") or {}
        if isinstance(fr, dict) and "start_age" in fr:
            mode = fr["start_age"]
        block = data.get("vehicle_start_age")
        if isinstance(block, dict) and "source" in block:
            source = block["source"]
    return mode, (source if mode == "distribution" else None)


def write_run_md(variant, folder, spec, status, vm, run_id, prov):
    """Write RUN.md into the run folder: variant, status, model version, commit, configs and parameter snapshot."""
    rows, flagged = parameter_snapshot()
    scen = ROOT / spec.get("scenario", SCENARIO)
    if spec.get("illustrative"):
        version = "illustrative example on synthetic data (D159), not citable, no paper run" + (
            f", code at `{prov.model_version}`" if prov.model_version else ""
        )
    else:
        version = (
            f"`{prov.model_version}`"
            if prov.model_version
            else "no version tag (`--allow-untagged`), local test only, no paper run"
        )
    lines = [
        f"# {run_id}",
        "",
        f"- **Variant:** `{variant}`",
        f"- **Status:** {status}",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Model version:** {version}",
        f"- **Git commit:** `{prov.git_sha or 'unknown'}`",
        f"- **VM:** {vm}",
        "",
        f"{spec['description']}",
        "",
        "## Configs as run",
        "",
        "Copies are in `config_snapshot/`.",
        "",
    ]
    lines += [f"- `{c}`" for c in spec["configs"]]
    infra = charging_infrastructure_name(spec["configs"])
    if infra is not None:
        lines += ["", f"- **Charging infrastructure (D21):** `{infra}`"]
    start_mode, start_source = vehicle_start_age_summary(spec["configs"])
    lines += [
        "",
        f"- **Start age of the diesel fleet (D25):** `{start_mode}`"
        + (f", source `{start_source}`" if start_source else ", every truck starts at age 0"),
    ]
    lines += [
        "",
        "## Inputs",
        "",
        "Referenced by path and hash, **not** copied: raw telematics belong",
        "neither in a run folder nor in git.",
        "",
        f"- `{spec.get('scenario', SCENARIO)}`",
        f"  - SHA-256 `{sha256(scen)}`",
        "",
        "## Parameter snapshot: every value that is not fully sourced",
        "",
    ]
    lines += snapshot_table_lines(flagged)
    lines += [
        "",
        "## Not in the model",
        "",
        "The total cost of ownership of this run leaves out:",
        "",
        "- insurance,",
        "- vehicle taxes other than the British HGV Levy,",
        "- the payload lost to the battery mass,",
        "- battery degradation.",
        "",
        "Public charging happens only during recorded stops and adds no driver time.",
        "",
    ]
    (folder / "RUN.md").write_text("\n".join(lines), encoding="utf-8")


def prepare(variant, vm="(not set)", allow_untagged=False):
    """Create runs/<variant>/ with RUN.md and the config snapshot, return (folder, run_id).

    Refuses (SystemExit) before touching anything when the tree is not clean and tagged,
    unless allow_untagged (D52). An illustrative variant (D159) needs no tag, its run ID says so.
    """
    spec = VARIANTS[variant]
    prov = provenance(allow_untagged or is_illustrative(variant))
    folder = RUNS / variant
    # Never write over a finished run. Since D52 a variant folder can have the name of an
    # older run folder (the golden baseline of 2026-09-02 moved to runs/_test/depot_a_golden_2026-09-02, see
    # decision D53), and prepare() would replace its RUN.md, execute() its results.
    occupied = [n for n in RESULT_FILES if (folder / n).exists()]
    if occupied:
        raise SystemExit(
            f"refusing to start a run: {shown(folder)} already holds a "
            f"run ({', '.join(occupied)}). Move it away first, nothing was changed."
        )
    (folder / "config_snapshot").mkdir(parents=True, exist_ok=True)
    (folder / "stages").mkdir(exist_ok=True)
    for c in spec["configs"]:
        src = ROOT / c
        if not src.exists():
            raise SystemExit(f"config missing: {c}")
        shutil.copy2(src, folder / "config_snapshot" / Path(c).name)
    run_id = run_id_for(variant, prov, datetime.now().strftime("%Y-%m-%d"))
    write_run_md(variant, folder, spec, STATUS_PLANNED, vm, run_id, prov)
    return folder, run_id, prov


def strip_telematics(folder):
    """Remove vehicle-level duty-cycle data from a finished run folder.

    The optimizer copies a per-stage `bev_log_stage_*.csv` and the whole
    `timeseries/` directory into its output. Those carry per-vehicle `atbase`,
    `dsoc`, `consumption` and `dist` at timestep resolution, which is exactly the
    raw telematics that must not travel in a run folder (project rule 2). They
    are fully regenerable from the referenced input plus the configs, so they are
    deleted here and replaced by a hash record. Roughly 35 MB per run.

    `scenario_stage_*.csv` is kept: it is parameters, not telematics.
    """
    removed = []
    # A check folder (D55, tandem.plan.order_check) holds stages_<set>/ per solved set and
    # chains/<label>/ with their own stages/ and timeseries/, so the search is recursive.
    # Names of a normal run's files are listed as before (file name, timeseries/<file name>).
    for p in sorted(folder.rglob("bev_log_stage_*.csv")):
        name = p.name if p.parent == folder / "stages" else p.relative_to(folder).as_posix()
        removed.append((name, sha256(p), p.stat().st_size))
        p.unlink()
    for ts in sorted((d for d in folder.rglob("timeseries") if d.is_dir()), key=lambda d: len(d.parts)):
        if not ts.exists():
            continue
        prefix = "timeseries" if ts == folder / "timeseries" else ts.relative_to(folder).as_posix()
        for p in sorted(ts.rglob("*")):
            if p.is_file():
                removed.append((f"{prefix}/{p.name}", sha256(p), p.stat().st_size))
        shutil.rmtree(ts)
    if removed:
        lines = [
            "# Removed telematics files",
            "",
            "Removed from this run folder because raw telematics belong neither in a",
            "run folder nor in git. The files can be regenerated from the referenced",
            "input file and the configs. Their hashes are listed here, so the record",
            "of what was computed stays complete.",
            "",
            "| File | SHA-256 | Bytes |",
            "|---|---|---|",
        ]
        lines += [f"| `{n}` | `{h}` | {s} |" for n, h, s in removed]
        (folder / "REMOVED_TELEMATICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return removed


def _manifest_run_id(folder):
    """run_id written by tandem.plan.main into <folder>/manifest.yaml, or None."""
    try:
        import yaml

        return str((yaml.safe_load((folder / "manifest.yaml").read_text(encoding="utf-8")) or {}).get("run_id"))
    except Exception:
        return None


def _find_output_dir(variant, started_after, run_id=None):
    """Locate a sibling folder the optimizer wrote into instead of the prepared one.

    execute() passes --output <prepared folder> --into-prepared, so tandem.plan.main writes
    straight into runs/<variant>/ and this finds nothing. It stays as a guard: without
    --into-prepared, tandem.plan.main never overwrites an existing run folder and writes to
    `<name>_<HHMMSS>` instead, and such a sibling is moved into the prepared folder.

    The glob `<variant>_*` also matches the folders of longer variant names that
    start with this one (uk_depot_c_diesel_only_* matches
    uk_depot_c_diesel_only_sens_diesel_green_book_<HHMMSS>). Two such variants
    started in the same second swapped their outputs on 2026-11-17. With run_id
    given, only a folder whose manifest carries exactly this run_id qualifies.
    """
    candidates = [
        d
        for d in RUNS.glob(f"{variant}_*")
        if d.is_dir() and (d / "multi_stage_results.json").exists() and d.stat().st_mtime >= started_after - 5
    ]
    if run_id is not None:
        candidates = [d for d in candidates if _manifest_run_id(d) == str(run_id)]
    return max(candidates, key=lambda d: d.stat().st_mtime) if candidates else None


def execute(variant, vm, open_flag=None, allow_untagged=False):
    """Run one variant with the optimizer into its prepared folder, write RUN.md and the stage files.

    Returns the optimizer exit code on success, otherwise 1. A successful run also builds its dashboard.
    """
    import time

    spec = VARIANTS[variant]
    if spec.get("entry"):
        return execute_check(variant, vm, allow_untagged)
    folder, run_id, prov = prepare(variant, vm, allow_untagged)
    # The optimizer writes into the prepared folder itself (--into-prepared), so every path it
    # prints is the final one. It refuses when the folder already holds a run.
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "tandem.plan.main",
        "-c",
        *[str(ROOT / c) for c in spec["configs"]],
        "-s",
        str(ROOT / spec.get("scenario", SCENARIO)),
        "--name",
        variant,
        "--run-id",
        run_id,
        "--output",
        str(folder),
        "--into-prepared",
    ]
    print(f"[{run_id}] starting, run folder {shown(folder)}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env=utf8_env()).returncode

    # Guard: anything the optimizer wrote into a sibling folder is moved into the prepared
    # one, so the folder really is the droppable unit it claims to be.
    produced = _find_output_dir(variant, t0, run_id)
    if produced is not None:
        for item in produced.iterdir():
            target = folder / item.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            shutil.move(str(item), str(target))
        produced.rmdir()

    strip_telematics(folder)

    results = folder / "multi_stage_results.json"
    if rc != 0:
        status = f"{STATUS_ERROR} (exit {rc})"
    elif not results.exists():
        # Never report success without a result file: that was how an earlier
        # version of this script marked two empty folders as finished.
        status = f"{STATUS_ERROR} (no multi_stage_results.json)"
    else:
        data = json.loads(results.read_text(encoding="utf-8"))
        for year, stage in data.items():
            (folder / "stages" / f"stage_{year}.json").write_text(
                json.dumps(stage, indent=2, default=str), encoding="utf-8"
            )
        bad = [y for y, s in data.items() if s.get("status") != "successful"]
        status = STATUS_OK if not bad else f"{STATUS_ERROR} (stages not successful: {bad})"

    write_run_md(variant, folder, spec, status, vm, run_id, prov)
    print(f"[{run_id}] {status}")

    # The optimizer sets the manifest status from its own result. A crash leaves it
    # at "running", and the checks above can find a failure it did not report, so
    # the manifest follows RUN.md whenever this run is not done.
    manifest_path = folder / "manifest.yaml"
    if manifest_path.exists() and status != STATUS_OK:
        set_status(manifest_path, STATUS_FAILED, status)

    # Post-success hook: one dashboard per run, opened only when a human is
    # actually here. On a VM, over SSH or with output piped, the path is printed
    # instead. See src/tandem/reporting/autoopen.py for the guard.
    if status == STATUS_OK:
        sys.path.insert(0, str(ROOT / "src"))
        try:
            from tandem.reporting.autoopen import build_and_maybe_open

            build_and_maybe_open(folder, open_flag)
        except Exception as exc:
            print(f"  Dashboard step skipped: {exc}")

    return rc if status == STATUS_OK else 1


CHECK_RESULT = {"tandem.plan.order_check": "order_check_summary.json"}
"""Result file of each check entry, the counterpart of multi_stage_results.json."""


def execute_check(variant, vm, allow_untagged=False):
    """A check_ variant with its own entry point (D55, tandem.plan.order_check). Same gate,
    same folder, same RUN.md and the same telematics strip as a run, but the entry writes
    straight into the prepared folder and its result file is the check's summary. No
    manifest.yaml and no dashboard, a check is not a six-stage run."""
    spec = VARIANTS[variant]
    entry = spec["entry"]
    folder, run_id, prov = prepare(variant, vm, allow_untagged)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        entry,
        "-c",
        *[str(ROOT / c) for c in spec["configs"]],
        "-s",
        str(ROOT / spec.get("scenario", SCENARIO)),
        "--output",
        str(folder),
        "--run-id",
        run_id,
    ]
    print(f"[{run_id}] starting check {entry}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env=utf8_env()).returncode
    strip_telematics(folder)
    result = folder / CHECK_RESULT[entry]
    if not result.exists():
        status = f"{STATUS_ERROR} (exit {rc}, no {result.name})"
    elif rc != 0:
        status = f"{STATUS_ERROR} (exit {rc}, {result.name} incomplete, see failed)"
    else:
        status = STATUS_OK
    write_run_md(variant, folder, spec, status, vm, run_id, prov)
    print(f"[{run_id}] {status}")
    return 0 if status == STATUS_OK else 1


def list_text():
    """Text of --list: the runnable example variants first, then the paper variants.

    Only the illustrative variants (D159) run on a fresh clone, every other variant reads the
    confidential depot data under data/, which is not in the repository.
    """
    examples = [v for v in VARIANTS if is_illustrative(v)]
    paper = [v for v in VARIANTS if not is_illustrative(v)]
    width = 36  # longer names push their description to the right
    lines = ["Example variants (synthetic example depot, run on a fresh clone):", ""]
    lines += [f"  {v:<{width}} {VARIANTS[v]['description']}" for v in examples]
    lines += ["", "Paper variants (need the confidential depot data under data/):", ""]
    lines += [f"  {v:<{width}} {VARIANTS[v]['description']}" for v in paper]
    return "\n".join(lines)


def main():
    """Command line entry point: list variants, check provenance, prepare a run folder or execute a variant."""
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", help="name of the variant to run, see --list")
    ap.add_argument("--vm", default="(local)", help="host name recorded in RUN.md")
    ap.add_argument(
        "--prepare-only", action="store_true", help="only write the run folder with RUN.md and the config snapshot"
    )
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--open",
        dest="open_flag",
        action="store_true",
        default=None,
        help="open the dashboard after a successful run, even if the environment looks like a batch job",
    )
    grp.add_argument("--no-open", dest="open_flag", action="store_false", help="build the dashboard but do not open it")
    ap.add_argument("--list", action="store_true", help="list the variants, the runnable examples first")
    ap.add_argument(
        "--allow-untagged",
        action="store_true",
        help="Local tests only: run without a clean, tagged commit. The run ID ends "
        "in _untagged_<sha7> and fails the manifest schema (D52)",
    )
    ap.add_argument(
        "--check-provenance",
        action="store_true",
        help="Only check that this tree may start a run (clean, version tag on "
        "HEAD or the sync-up stamps), print the version, exit 1 otherwise",
    )
    a = ap.parse_args()
    if a.list:
        print(list_text())
        return
    if a.check_provenance:
        prov = provenance(a.allow_untagged)
        print(f"model version {prov.model_version or 'untagged'}, commit {prov.git_sha}")
        return
    if not a.variant:
        raise SystemExit("--variant required (or --list)")
    if a.variant not in VARIANTS:
        raise SystemExit(f"unknown variant {a.variant!r}; --list shows them")
    if a.prepare_only:
        folder, run_id, _ = prepare(a.variant, a.vm, a.allow_untagged)
        print(f"prepared {shown(folder)} as {run_id} (status {STATUS_PLANNED})")
        return
    sys.exit(execute(a.variant, a.vm, a.open_flag, a.allow_untagged))


if __name__ == "__main__":
    main()
