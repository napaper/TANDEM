#!/usr/bin/env python3
"""Stage 6 Scale: national scale-up of the depot results for Germany (DE) and the United Kingdom (UK).

Local calculation only. It reads the depot results of the series v4.0 (Depots A and B) and v4.9 (Depot C) from
analysis/validation/v4.0_C-v4.9_series/ and the public statistics from
the sources named in docs/parameters_matrix.csv, and writes to analysis/scaling/out/. No solver, no run directory,
nothing in src/, configs/ or paper/ is touched.

Method (D97, D116 lean scaling, docs/parameters_matrix.csv):
  1. Normalisation. Every depot result of a stage is divided by the mileage of the electrifiable trucks of the depot
     (the trucks that are BET at the end of the horizon, D37 classes 1 and 2). The diesel only counterfactual runs the
     same kilometres, so the difference BET path minus diesel only belongs entirely to these trucks (class 3 costs are
     identical in both runs).
  2. Archetypes. All three modelled fleets are 44 t tractor-trailer fleets (class K5). No depot result exists for
     solo trucks (K2 to K4). K1 is named but not scaled (D45 point 4 b).
  3. Population. Only haulage traffic (DE: share of commercial vehicle km from VD 3.1, UK: public haulage share from
     RFS0116) and only the depot-chargeable share p (NOTES section 7, scalar with low, base, high per class).
  4. Weighting. By mileage: national eligible km = class km x haulage share x p. Not by number of vehicles.
  5. Multiplication along the time path. Stage by stage (2025 to 2050, five years each), with the stage values of the
     archetype depots, which carry the cost-optimal switching ramp of the model.
  6. Scenarios. Three uncertainty sources, kept apart and never combined:
       sens   envelope over the sensitivity pairs of the series (tipping point pairs), at base statistics
       fid    fidelity band, symmetric multiplicative factor 0.27 to 1.73 (D134 revised, IEEE Access companion paper)
       stat   statistics: sampling error of the mileage, haulage share, depot-chargeable share p
     The distance axis d* is reported separately from the band (D45 point 3 c).

Units: money in EUR real, base year 2025, NPV discounted to the base year unless stated. CO2 in t (co2_ttw_grid,
sum of the five years of a stage, undiscounted). Positive gap = BET path dearer than diesel only.
All text that leaves this script goes through anonymise.write_public (Depots A, B, C only).

Usage:
    tandem scale                     # from the series and run folders
    tandem scale --write-inputs      # also write results/scaling_inputs/
    tandem scale --inputs results/scaling_inputs --out <folder>
Without the series folder (public repository) the script reads results/scaling_inputs/ on its own. Without the
*_depot_c files there (D183, until the CSRF release D86) it scales Germany only.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]  # repository root (src/tandem/scale/national.py)
HERE = ROOT / "analysis" / "scaling"  # paper outputs stay where the figure scripts and macros read them
sys.path.insert(0, str(ROOT / "analysis"))
from anonymise import leaked_names, write_public  # noqa: E402
import run_lookup as rl  # noqa: E402

SERIES = ROOT / "analysis" / "validation" / "v4.0_C-v4.9_series"
SRC = ROOT / "params" / "scaling" / "sources"
OUT = HERE / "out"
# Aggregated inputs of the scale-up, so it runs without run folders, series and statistics files (M10, D182, D183).
INPUTS = ROOT / "results" / "scaling_inputs"

STAGES = [2025, 2030, 2035, 2040, 2045, 2050]
STAGE_YEARS = 5
N_YEARS = STAGE_YEARS * len(STAGES)

# Depot-chargeable share p per class group (docs/parameters_matrix.csv, D44 D2, D45 point 2 b, D117 C9).
# K5 base 0.34 is equal in DE and UK. Solo K1 to K4 share one scalar.
P_SOLO = {"low": 0.50, "base": 0.67, "high": 0.90}
P_K5 = {"low": 0.10, "base": 0.34, "high": 0.45}

# Fidelity of the depot data: the companion paper (Paper et al., submitted to IEEE Access, version 2026-11-01) finds
# that optimal component sizes from interview-based and recorded mobility data differ by 20.1 to 73.0 percent on
# average at the well-recorded depot, and by up to 447.4 percent at a depot whose record thins out, a case the paper
# itself calls not generalizable. Reading (D134 revised): a symmetric multiplicative factor of
# 1 - 0.73 to 1 + 0.73 on the depot-derived quantities, the direction of the deviation being unknown.
FIDELITY_DEV_LOW = 0.73
FIDELITY_DEV_HIGH = 0.73

# Mixed normalization (D138). The BET of the depots run about 29,000 km per year, the national
# tractor-trailer about 67,000 (DE) and 82,000 km (UK). Items that scale with the number of trucks scale per truck
# and multiply the number of eligible trucks (eligible km over national km per truck), all other items scale per km.
# Per truck times trucks equals per km times km times r, r = (depot km per BET) / (national km per truck).
TRUCK_ITEMS = ("bet_vehicle_capex", "bet_residual", "icet_capex", "bet_charger_capex", "maint_bet_fixed", "ghg_quota")
TRUCK_CAP_COLS = ("cap_vehicle_net_npv_eur", "cap_charger_npv_eur")
TRUCK_RUN_COLS = ("d_charger_kw", "d_charger_pts")
FID_FACTOR_LOW = 1.0 - FIDELITY_DEV_LOW
FID_FACTOR_HIGH = 1.0 + FIDELITY_DEV_HIGH

D_STAR_GRID = (100, 150, 200, 300)  # km, NOTES section 7.2
D_STAR_ANCHOR = 150

DEPOT_OF_PAIR_COUNTRY = {"DE": ("Depot A", "Depot B"), "UK": ("Depot C",)}
BASE_PAIR_LABEL = {"Depot A": "Depot A", "Depot B": "Depot B 50 kW", "Depot C": "Depot C"}
CAPITAL_ITEMS = {
    "vehicle_net": ("bet_vehicle_capex", "bet_residual", "icet_capex"),
    "charger": ("bet_charger_capex",),
    "pv": ("pv_capex",),
    "storage": ("ess_capex",),
    "grid_connection": ("grid_capex",),
    "depot_residual": ("depot_residual",),
}


# ----------------------------------------------------------------------------------------------------------------
# reading the series
# ----------------------------------------------------------------------------------------------------------------
def read_commented(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a CSV with leading '#' lines, return the frame and the run_ids header line."""
    run_ids = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# run_ids:"):
            run_ids = line[len("# run_ids:") :].strip()
            break
    return pd.read_csv(path, comment="#"), run_ids


def load_series() -> dict:
    """Read the series tables (normalised results, cost decomposition, abatement cost, tipping points, Depot C energy).

    Returns a dict of DataFrames plus the run IDs read from the comment headers. 'norm' is indexed by slug.
    """
    norm, norm_ids = read_commented(SERIES / "normalised.csv")
    cost, _ = read_commented(SERIES / "cost_decomposition.csv")
    abat, _ = read_commented(SERIES / "abatement_cost.csv")
    tip, _ = read_commented(SERIES / "tipping_point_table.csv")
    energy_c, energy_ids = read_commented(SERIES / "public_energy_share_depot_c.csv")
    norm = norm.set_index("slug")
    return {
        "norm": norm,
        "cost": cost,
        "abat": abat,
        "tip": tip,
        "energy_c": energy_c,
        "energy_ids": energy_ids,
        "norm_ids": norm_ids,
    }


def pair_stage_table(ser: dict) -> pd.DataFrame:
    """One row per pair and stage: gap, avoided CO2, discount weight, capital items.

    Checks the sums against the series."""
    norm, cost, abat = ser["norm"], ser["cost"], ser["abat"]
    rows = []
    checks = []
    abat_stage = abat[abat["stage"] != "total"].copy()
    abat_stage["stage"] = abat_stage["stage"].astype(int)
    for slug, r in norm.iterrows():
        pair = r["pair"]
        c = cost[cost["pair"] == pair]
        a = abat_stage[abat_stage["depot"] == pair].set_index("stage")
        if c.empty or a.empty:
            raise RuntimeError(f"pair {pair!r} missing in cost_decomposition or abatement_cost")
        for s in STAGES:
            cs = c[c["stage"] == s].set_index("item")
            row = {
                "slug": slug,
                "pair": pair,
                "depot": r["depot"],
                "kind": r["kind"],
                "case": r["case"],
                "stage": s,
                "bet_run_id": r["bet_run_id"],
                "diesel_run_id": r["diesel_run_id"],
                "gap_npv_eur": float(cs.loc["stage_tco_model", "diff_eur"]),
                "co2_avoided_t": float(a.loc[s, "t_avoided"]),
                "co2_diesel_t": float(a.loc[s, "t_diesel_only"]),
                "weight": float(a.loc[s, "weight"]),
            }
            items = cs.drop(index="stage_tco_model")
            row["items_sum_diff_eur"] = float(items["diff_eur"].sum())
            row["truck_items_npv_eur"] = float(sum(cs.loc[n, "diff_eur"] for n in TRUCK_ITEMS if n in cs.index))
            for comp, names in CAPITAL_ITEMS.items():
                row[f"cap_{comp}_npv_eur"] = float(sum(cs.loc[n, "diff_eur"] for n in names))
            rows.append(row)
        gap_sum = sum(x["gap_npv_eur"] for x in rows if x["slug"] == slug)
        co2_sum = sum(x["co2_avoided_t"] for x in rows if x["slug"] == slug)
        checks.append(
            {
                "slug": slug,
                "gap_sum_vs_series_eur": gap_sum - r["gap_eur"],
                "co2_sum_vs_series_t": co2_sum - r["co2_avoided_t_undiscounted"],
            }
        )
    t = pd.DataFrame(rows)
    chk = pd.DataFrame(checks)
    if chk["gap_sum_vs_series_eur"].abs().max() > 1.0 or chk["co2_sum_vs_series_t"].abs().max() > 0.01:
        raise RuntimeError("stage sums do not match the series totals:\n" + chk.to_string())
    ser["checks"] = chk
    return t


RUN_COLS = [
    "el_depot_kwh",
    "el_public_kwh",
    "d_pvself_kwh",
    "d_import_kwh",
    "d_pv_kwp",
    "d_ess_kwh",
    "d_grid_kw",
    "d_charger_kw",
    "d_charger_pts",
    "d_peak_kw",
]


def extract_run(run_id: str) -> tuple[pd.DataFrame, float, dict]:
    """Read one run folder (read only, manifest run ID verified by run_lookup).

    Returns per stage: depot and public BET energy, PV generation, export, import, capacities, observed grid peak,
    and the annual km of the trucks that are BET at the last stage (eligible km), plus a small info dict.
    """
    ref = rl.resolve_by_run_id(run_id)
    res = json.loads((ref.folder / "multi_stage_results.json").read_text(encoding="utf-8"))
    rows = []
    for y in STAGES:
        st = res[str(y)]
        days = float(st["sim_duration_days"])
        k = 365.0 / days
        vehicles = st.get("vehicles") or []
        park_file = ref.folder / "stages" / f"charging_park_{y}.json"
        park = (
            json.loads(park_file.read_text(encoding="utf-8"))
            if park_file.is_file()
            else {"points_total": 0, "installed_kw": 0.0}
        )
        ts = pd.read_csv(
            ref.folder / "results_timeseries" / f"stage_{y}.csv.gz", header=[0, 1], index_col=0, low_memory=False
        )
        imp_kw = pd.to_numeric(ts[("grid", "out")], errors="coerce").fillna(0.0) / 1e3
        curt = (
            (pd.to_numeric(ts[("pv", "curt")], errors="coerce").fillna(0.0).sum() / 1e3 * k)
            if ("pv", "curt") in ts.columns
            else 0.0
        )
        gen = float(st["pv_generation_sim_kwh"]) * k
        exp = float(st["grid_export_sim_kwh"]) * k
        rows.append(
            {
                "stage": y,
                "bet_count": int(st.get("fleet_electrified") or 0),
                "el_depot_kwh": float(st["energy_balance"]["blocks"].get("vehicles", {}).get("in_wh", 0.0))
                / 1000.0
                * k,
                "el_public_kwh": sum(
                    float(v.get("ext_dc_kwh_per_year") or 0.0) + float(v.get("ext_ac_kwh_per_year") or 0.0)
                    for v in vehicles
                ),
                "pv_gen_kwh": gen,
                "pv_export_kwh": exp,
                "pv_curt_kwh": curt,
                "pv_self_kwh": gen - exp - curt,
                "import_kwh": float(st["grid_import_sim_kwh"]) * k,
                "pv_kwp": float(st["pv_size_total"]) / 1e3,
                "ess_kwh": float(st["ess_size_total"]) / 1e3,
                "grid_kw": float(st["grid_size_g2s"]) / 1e3,
                "grid_invest_kw": float(st.get("grid_size_g2s_invest") or 0.0) / 1e3,
                "charger_kw": float(park.get("installed_kw") or 0.0),
                "charger_pts": float(park.get("points_total") or 0),
                "peak_kw": float(imp_kw.max()),
            }
        )
    last = res[str(STAGES[-1])]
    veh = pd.DataFrame(last["vehicles"])
    is_bet = veh["powertrain"] == "bet"
    elig_km = float(veh[is_bet]["annual_km"].sum())
    info = {
        "run_id": ref.run_id,
        "in_index": ref.in_index,
        "n_bet_last": int(is_bet.sum()),
        "n_fleet": len(veh),
        "elig_km": elig_km,
        "fleet_km": float(veh["annual_km"].sum()),
        "classes_bet": sorted(set(veh[is_bet]["class"].astype(int))),
        "mean_km_bet": elig_km / max(1, int(is_bet.sum())),
        "mean_km_icet": float(veh[~is_bet]["annual_km"].mean()) if (~is_bet).any() else float("nan"),
    }
    return pd.DataFrame(rows).set_index("stage"), elig_km, info


def load_run_data(ser: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """Run columns per slug and stage (BET run, difference to the diesel only run), eligible km per slug, info table."""
    cache: dict = {}

    def get(rid):
        if rid not in cache:
            cache[rid] = extract_run(rid)
        return cache[rid]

    rows, elig, info, depot_rows = [], {}, [], []
    for slug, r in ser["norm"].iterrows():
        try:
            b, ekm, ib = get(r["bet_run_id"])
            d, _, idl = get(r["diesel_run_id"])
        except Exception as exc:  # run folder missing locally: keep the series part, leave the run columns empty
            info.append({"slug": slug, "status": f"not read: {type(exc).__name__}: {exc}"})
            continue
        elig[slug] = ekm
        info.append(
            {
                "slug": slug,
                "status": "ok",
                "bet_run": ib["run_id"],
                "diesel_run": idl["run_id"],
                "n_bet_last": ib["n_bet_last"],
                "n_fleet": ib["n_fleet"],
                "elig_km_per_year": ekm,
                "fleet_km_per_year": ib["fleet_km"],
                "mean_km_per_bet_truck": ib["mean_km_bet"],
                "mean_km_per_diesel_truck_last_stage": ib["mean_km_icet"],
                "mean_km_fleet": ib["fleet_km"] / ib["n_fleet"],
                "classes_bet": ",".join(map(str, ib["classes_bet"])),
                "in_index": bool(ib["in_index"] and idl["in_index"]),
            }
        )
        for y in STAGES:
            rows.append(
                {
                    "slug": slug,
                    "stage": y,
                    "el_depot_kwh": b.loc[y, "el_depot_kwh"],
                    "el_public_kwh": b.loc[y, "el_public_kwh"],
                    "d_pvself_kwh": b.loc[y, "pv_self_kwh"] - d.loc[y, "pv_self_kwh"],
                    "d_import_kwh": b.loc[y, "import_kwh"] - d.loc[y, "import_kwh"],
                    "d_pv_kwp": b.loc[y, "pv_kwp"] - d.loc[y, "pv_kwp"],
                    "d_ess_kwh": b.loc[y, "ess_kwh"] - d.loc[y, "ess_kwh"],
                    "d_grid_kw": b.loc[y, "grid_kw"] - d.loc[y, "grid_kw"],
                    "d_charger_kw": b.loc[y, "charger_kw"] - d.loc[y, "charger_kw"],
                    "d_charger_pts": b.loc[y, "charger_pts"] - d.loc[y, "charger_pts"],
                    "d_peak_kw": b.loc[y, "peak_kw"] - d.loc[y, "peak_kw"],
                }
            )
            if slug in ("depot_a_base", "depot_b50_base", "depot_c_base"):
                for tag, t in (("bet_path", b), ("diesel_only", d)):
                    depot_rows.append(
                        {"depot": r["depot"], "path": tag, "stage": y, **{k: t.loc[y, k] for k in t.columns}}
                    )
    return pd.DataFrame(rows), elig, pd.DataFrame(info), pd.DataFrame(depot_rows)


def depot_fleet(ser: dict, elig_km: dict) -> pd.DataFrame:
    """Per slug: fleet size, electrifiable trucks, annual fleet km, electrifiable annual km.

    Eligible km = annual km of the trucks that are BET at the end of the horizon, from the vehicle records of the run
    (this replaces and checks assumption A2, equal km per truck). The equal-km value stays as a column for comparison.
    """
    n = ser["norm"].copy()
    n["annual_km_fleet"] = n["km_total_undiscounted"] / N_YEARS
    n["elig_share_count"] = n["bet_count_end_of_horizon"] / n["fleet_size"]
    n["annual_km_elig_equal_km"] = n["annual_km_fleet"] * n["elig_share_count"]
    n["annual_km_elig"] = [elig_km.get(sl, np.nan) for sl in n.index]
    n["annual_km_elig"] = n["annual_km_elig"].fillna(n["annual_km_elig_equal_km"])
    n["elig_share"] = n["annual_km_elig"] / n["annual_km_fleet"]
    return n[
        [
            "pair",
            "depot",
            "kind",
            "case",
            "fleet_size",
            "bet_count_end_of_horizon",
            "annual_km_fleet",
            "elig_share_count",
            "elig_share",
            "annual_km_elig",
            "annual_km_elig_equal_km",
        ]
    ]


# ----------------------------------------------------------------------------------------------------------------
# archetype mapping from results_by_class
# ----------------------------------------------------------------------------------------------------------------
RBC_FILES = {
    "Depot A": (
        "depot_a_base",
        "depot_a_diesel_only",
        "2026-11-11_depot_a_base_v4.0",
        "2026-11-11_depot_a_diesel_only_v4.0",
    ),
    "Depot B": (
        "depot_b_charger_50kw",
        "depot_b_diesel_only",
        "2026-11-11_depot_b_charger_50kw_v4.0",
        "2026-11-11_depot_b_diesel_only_v4.0",
    ),
    "Depot C": (
        "uk_depot_c_base",
        "uk_depot_c_diesel_only",
        "2026-11-17_uk_depot_c_base_v4.9",
        "2026-11-17_uk_depot_c_diesel_only_v4.9",
    ),
}


def parse_by_class(path: Path) -> pd.DataFrame:
    """Parse a *_tco_by_class.txt file into a table indexed by stage year.

    Columns are the classes '1', '2', '3' and 'depot_not_allocated'. Only lines that start with a
    four-digit year are read.
    """
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(\d{4})\s+(.*)$", line.strip())
        if m:
            rows[int(m.group(1))] = [float(x) for x in m.group(2).split()]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["1", "2", "3", "depot_not_allocated"])


def archetype_mapping(fleet: pd.DataFrame) -> pd.DataFrame:
    """Return one row per depot and D37 class with its vehicle TCO in the BET and diesel-only runs and its role.

    A class counts as electrifiable when its TCO differs by more than 1 EUR between the two runs in any stage.
    """
    out = []
    for depot, (bet, die, bet_id, die_id) in RBC_FILES.items():
        b = parse_by_class(SERIES / "results_by_class" / f"{bet}_tco_by_class.txt")
        d = parse_by_class(SERIES / "results_by_class" / f"{die}_tco_by_class.txt")
        slug = {"Depot A": "depot_a_base", "Depot B": "depot_b50_base", "Depot C": "depot_c_base"}[depot]
        f = fleet.loc[slug]
        for cls in ("1", "2", "3"):
            sb, sd = float(b[cls].sum()), float(d[cls].sum())
            present = max(sb, sd) > 0
            electrified = present and bool((b[cls] - d[cls]).abs().max() > 1.0)
            out.append(
                {
                    "depot": depot,
                    "d37_class": int(cls),
                    "d37_meaning": {
                        "1": "depot charging only",
                        "2": "public charging on exception days",
                        "3": "needs an adapted tour",
                    }[cls],
                    "class_present": present,
                    "vehicle_tco_bet_path_eur": sb,
                    "vehicle_tco_diesel_only_eur": sd,
                    "differs_between_runs": electrified,
                    "role_in_scaling": (
                        "electrifiable (counted in the normalisation denominator)"
                        if electrified
                        else (
                            "stays diesel in both runs, no gap, not in the denominator"
                            if present
                            else "no truck in this class"
                        )
                    ),
                    "national_class": "K5 (44 t tractor-trailer, model vehicle)",
                    "fleet_size": int(f["fleet_size"]),
                    "bet_count_end": int(f["bet_count_end_of_horizon"]),
                    "run_ids": f"{bet_id}; {die_id}",
                }
            )
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------
# public statistics
# ----------------------------------------------------------------------------------------------------------------
def load_statistics() -> dict:
    """Read the national statistics of DE and UK and return them as a dict.

    Holds the annual mileage per class in million km, haulage shares, vehicle stock, the UK class data and
    the distance factors k_c(d*) relative to the anchor distance.
    """
    vk = pd.read_csv(SRC / "DE_VK_2025_Tab1-1_Auszug.csv")
    vk_km = vk[vk["Groesse"].str.startswith("Jahresfahrleistung")].set_index("Fahrzeugart")["2025"] / 1000.0  # Mio km
    km_de = {
        "K1": float(vk_km["Lastkraftwagen 3.501 bis 7.500 kg zulässige Gesamtmasse"]),
        "K2-K4": float(vk_km["Lastkraftwagen über 7.500 kg zulässige Gesamtmasse"]),
        "K5": float(vk_km["Sattelzugmaschinen"]),
    }
    vd = pd.read_csv(SRC / "DE_VD3_2025_Fahrzeugart_Verkehrsart.csv")

    def vd_share(kind: str) -> float:
        g = float(vd[(vd["Verkehrsart"] == "gewerblich") & (vd["Fahrzeugart"] == kind)]["Fahrzeugkm_Mio"].iloc[0])
        w = float(vd[(vd["Verkehrsart"] == "Werkverkehr") & (vd["Fahrzeugart"] == kind)]["Fahrzeugkm_Mio"].iloc[0])
        return g / (g + w)

    share_de_main = {
        "K1": vd_share("Solo (Lkw ohne Anhaenger)"),
        "K2-K4": vd_share("Solo (Lkw ohne Anhaenger)"),
        "K5": vd_share("Sattelzug (Sattelzugmaschine mit Auflieger)"),
    }
    halter = pd.read_csv(SRC / "DE_FZ23-18_2026_Klassen_K1-K4_je_Halter.csv").set_index("Haltergruppe")
    tot, vl = halter.loc["Insgesamt"], halter.loc["Verkehr und Lagerei"]
    sat = pd.read_csv(SRC / "DE_FZ23-20-3_2026-01-01_Sattelzug_Auszug.csv").set_index("Haltergruppe")[
        "Sattelzugmaschinen_1.1.2026"
    ]
    stock_de = {
        "K1": int(tot["K1 3501-7500"]),
        "K2": int(tot["K2 7501-16000"]),
        "K3": int(tot["K3 16001-24000"]),
        "K4": int(tot["K4 ab 24001"]),
        "K5": int(sat["Insgesamt"]),
    }
    k24 = ["K2 7501-16000", "K3 16001-24000", "K4 ab 24001"]
    share_de_low = {
        "K1": float(vl["K1 3501-7500"] / tot["K1 3501-7500"]),
        "K2-K4": float(vl[k24].sum() / tot[k24].sum()),
        "K5": float(sat["Verkehr und Lagerei"] / sat["Insgesamt"]),
    }
    vk_pop = vk[vk["Groesse"] == "Grundgesamtheit"].set_index("Fahrzeugart")["2025"]
    avg = vk[vk["Groesse"].str.startswith("Durchschnittliche")].set_index("Fahrzeugart")["2025"]
    km_per_veh_de = {
        "K5": float(avg["Sattelzugmaschinen"]),
        "K2-K4": float(avg["Lastkraftwagen über 7.500 kg zulässige Gesamtmasse"]),
    }

    rfs = pd.read_csv(SRC / "UK_RFS_2025_Kernwerte.csv").set_index("Klasse")
    uk_rows = {
        "K1": "Solo >3,5 bis 7,5 t",
        "K2": "Solo >7,5 bis 17 t",
        "K3": "Solo >17 bis 25 t",
        "K4": "Solo >25 t",
        "K5": "Sattelzug alle",
    }
    uk = {}
    for k, name in uk_rows.items():
        r = rfs.loc[name]
        uk[k] = {
            "km": float(r["Fahrzeugkm_Mio_RFS0110"]),
            "share": float(r["Anteil_public_haulage_an_Fahrzeugkm"]),
            "err": float(r["Stichprobenfehler_Fahrzeugkm_pm_Prozent"]) / 100.0,
            "km_per_veh": float(r["km_je_Fzg_tsd_gesamt_RFS0112"]) * 1000.0,
        }
    # distance profile for k_c(d*)
    prof = pd.read_csv(SRC / "UK_RFS0113_tkm_Anteile_im_Raster_2025.csv")
    names = {
        "K1": "Over 3.5t to 7.5t",
        "K2": "Over 7.5t to 17t",
        "K3": "Over 17t to 25t",
        "K4": "Over 25t",
        "K5": "All Artics",
    }
    kfac = {}
    for k, nm in names.items():
        r = prof[prof["Klasse"] == nm].iloc[0]
        a = {
            100: r["bis50"] + r["50-100"],
            150: r["Anteil_bis150"],
            200: r["Anteil_bis150"] + r["150-200"],
            300: r["Anteil_bis300"],
        }
        kfac[k] = {d: float(a[d] / a[D_STAR_ANCHOR]) for d in D_STAR_GRID}
    wk = {c: uk[c]["km"] for c in ("K2", "K3", "K4")}
    kfac["K2-K4"] = {d: sum(kfac[c][d] * wk[c] for c in wk) / sum(wk.values()) for d in D_STAR_GRID}
    return {
        "km_de": km_de,
        "share_de_main": share_de_main,
        "share_de_low": share_de_low,
        "stock_de": stock_de,
        "uk": uk,
        "kfac": kfac,
        "km_per_veh_de": km_per_veh_de,
        "vk_pop_k5": float(vk_pop["Sattelzugmaschinen"]),
    }


def eligible_km(country: str, scope: str, st: dict, d_star: int | None = None) -> dict:
    """Eligible national km per year (Mio km) for a scope: low, base, high of the statistics band.

    scope 'K5': the measured archetype class. scope 'K2-K4': solo trucks, transfer of the K5 archetype metrics
    (ASSUMPTION).
    d_star: if given, p = min(1, p_base x k_c(d*)) at base statistics only (distance axis, kept apart from the band).
    """
    parts = []  # (class key, km, sampling error, share low, share base, share high)
    if country == "DE":
        k = "K5" if scope == "K5" else "K2-K4"
        parts.append((k, st["km_de"][k], 0.0, st["share_de_low"][k], st["share_de_main"][k], st["share_de_main"][k]))
    else:
        for c in ["K5"] if scope == "K5" else ["K2", "K3", "K4"]:
            u = st["uk"][c]
            parts.append((c, u["km"], u["err"], u["share"], u["share"], u["share"]))
    res = {"low": 0.0, "base": 0.0, "high": 0.0}
    for key, km, err, sh_low, sh_base, sh_high in parts:
        p = P_K5 if key == "K5" else P_SOLO
        if d_star is not None:
            res["base"] += km * sh_base * min(1.0, p["base"] * st["kfac"][key][d_star])
        else:
            res["base"] += km * sh_base * p["base"]
            res["low"] += km * (1 - err) * sh_low * p["low"]
            res["high"] += km * (1 + err) * sh_high * p["high"]
    if d_star is not None:
        res["low"] = res["high"] = float("nan")
    return res


# ----------------------------------------------------------------------------------------------------------------
# normalised metrics per scenario and stage
# ----------------------------------------------------------------------------------------------------------------
def nat_km_per_truck(country: str, scope: str, st: dict) -> float:
    """National annual km per truck of the scope (KBA VK average for DE, RFS0112 for UK, km-weighted over K2 to K4)."""
    if country == "DE":
        return st["km_per_veh_de"]["K5" if scope == "K5" else "K2-K4"]
    classes = ["K5"] if scope == "K5" else ["K2", "K3", "K4"]
    km = sum(st["uk"][c]["km"] for c in classes)
    return km / sum(st["uk"][c]["km"] / st["uk"][c]["km_per_veh"] for c in classes)


def scenario_metrics(
    pst: pd.DataFrame,
    fleet: pd.DataFrame,
    depots: tuple[str, ...],
    case: str,
    base_label: dict,
    norm_mode: str = "elig",
    nat_kpt: float | None = None,
) -> pd.DataFrame | None:
    """Pooled metrics per eligible km (EUR or t per km, stage totals over five years) of a scenario case.

    Pooling over depots by eligible mileage: sum of stage values over sum of eligible km of the five years.
    norm_mode 'elig' divides by the eligible km (BET trucks of the vehicle records), 'fleet' by the full fleet km.
    nat_kpt (national km per truck): if given, the truck-driven items (TRUCK_ITEMS, TRUCK_CAP_COLS, TRUCK_RUN_COLS)
    are rescaled by r = depot km per BET / nat_kpt, so that km5 times the value equals per truck times trucks (D138).
    """
    sel = []
    for dep in depots:
        if case == "base":
            slug = {"Depot A": "depot_a_base", "Depot B": "depot_b50_base", "Depot C": "depot_c_base"}[dep]
        else:
            slug = {"Depot A": "depot_a_sens_", "Depot B": "depot_b_sens_", "Depot C": "depot_c_sens_"}[dep] + case
        if slug not in fleet.index:
            return None
        sel.append(slug)
    sub = pst[pst["slug"].isin(sel)]
    den_col = {"elig": "annual_km_elig", "fleet": "annual_km_fleet", "equal": "annual_km_elig_equal_km"}[norm_mode]
    ekm5 = sum(float(fleet.loc[s, den_col]) * STAGE_YEARS for s in sel)
    cols = ["gap_npv_eur", "co2_avoided_t", "co2_diesel_t", "truck_items_npv_eur"] + [
        c for c in pst.columns if c.startswith("cap_")
    ]
    run_cols = [c for c in RUN_COLS if c in pst.columns]
    g = sub.groupby("stage")[cols + run_cols].sum()
    for c in run_cols:  # a case without run folder must not look like zero
        if sub[c].isna().any() or len(sub) < len(sel) * len(STAGES):
            g[c] = np.nan
    out = g / ekm5
    out["weight"] = sub.groupby("stage")["weight"].mean()
    out["ekm5_depot"] = ekm5
    r = 1.0
    if nat_kpt:
        km_per_bet = sum(float(fleet.loc[s, "annual_km_elig"]) for s in sel) / sum(
            float(fleet.loc[s, "bet_count_end_of_horizon"]) for s in sel
        )
        r = km_per_bet / nat_kpt
        truck = out["truck_items_npv_eur"].copy()
        out["gap_npv_eur"] = out["gap_npv_eur"] - truck + truck * r
        out["truck_items_npv_eur"] = truck * r
        for c in TRUCK_CAP_COLS + TRUCK_RUN_COLS:
            if c in out.columns:
                out[c] = out[c] * r
    out["r_truck"] = r
    return out


def case_list(pst: pd.DataFrame, depots: tuple[str, ...]) -> list[str]:
    """Return 'base' followed by the sorted sensitivity cases present for every one of the given depots."""
    sets = []
    for dep in depots:
        cases = set(pst[(pst["depot"] == dep) & (pst["kind"] == "sens")]["case"].unique())
        sets.append(cases)
    common = set.intersection(*sets)
    return ["base"] + sorted(common)


# ----------------------------------------------------------------------------------------------------------------
# main calculation
# ----------------------------------------------------------------------------------------------------------------
def band(
    base: np.ndarray,
    sens: list[np.ndarray] | None,
    fid: tuple[float, float] | None,
    stat: tuple[float, float] | None,
    ratio_spread: list[np.ndarray] | None = None,
) -> dict:
    """Columns base, sens_low, sens_high, fid_low, fid_high, stat_low, stat_high for a vector of stage values."""
    nan = np.full_like(base, np.nan, dtype=float)
    out = {"base": base}
    if sens:
        arr = np.vstack(sens + [base])
        out["sens_low"], out["sens_high"] = arr.min(axis=0), arr.max(axis=0)
    else:
        out["sens_low"], out["sens_high"] = nan, nan
    if fid is None:
        out["fid_low"], out["fid_high"] = base.copy(), base.copy()
    else:
        both = np.vstack([base * fid[0], base * fid[1]])
        out["fid_low"], out["fid_high"] = both.min(axis=0), both.max(axis=0)
    if ratio_spread is not None:
        arr = np.vstack(ratio_spread + [base])
        out["stat_low"], out["stat_high"] = arr.min(axis=0), arr.max(axis=0)
    elif stat is None:
        out["stat_low"], out["stat_high"] = base.copy(), base.copy()
    else:
        both = np.vstack([base * stat[0], base * stat[1]])
        out["stat_low"], out["stat_high"] = both.min(axis=0), both.max(axis=0)
    return out


# ----------------------------------------------------------------------------------------------------------------
# aggregated inputs (public run without run folders)
# ----------------------------------------------------------------------------------------------------------------
# Tables written to and read from INPUTS. Index column where the frame is indexed by slug.
_INPUT_TABLES = {
    "ser_norm": "slug",
    "ser_cost": None,
    "ser_abat": None,
    "ser_tip": None,
    "ser_checks": None,
    "ser_energy_c": None,
    "pst": None,
    "rundata": None,
    "run_info": None,
    "depot_cap": None,
    "fleet": "slug",
    "amap": None,
}


def _depot_c_mask(df: pd.DataFrame) -> pd.Series:
    """Rows of Depot C (D183: held back from the public export until the CSRF release, D86)."""
    m = pd.Series(False, index=df.index)
    if df.index.name == "slug":
        m |= df.index.to_series().astype(str).str.startswith("depot_c")
    for col, rx in (("slug", r"^depot_c"), ("depot", r"^Depot C"), ("pair", r"^Depot C")):
        if col in df.columns:
            m |= df[col].astype(str).str.contains(rx, regex=True)
    return m


def write_inputs(
    folder: Path,
    ser: dict,
    pst: pd.DataFrame,
    rundata: pd.DataFrame,
    elig_km: dict,
    run_info: pd.DataFrame,
    depot_cap: pd.DataFrame,
    fleet: pd.DataFrame,
    st: dict,
    amap: pd.DataFrame,
) -> None:
    """Write every input of the scaling step as CSV and JSON, Depot C rows in *_depot_c files."""
    folder.mkdir(parents=True, exist_ok=True)
    # D182: the existing plant of Depot B appears only rounded to whole kWp. depot_cap is reported, not used further.
    depot_cap = depot_cap.copy()
    b = depot_cap["depot"] == "Depot B"
    depot_cap.loc[b, "pv_kwp"] = depot_cap.loc[b, "pv_kwp"].round(0)
    frames = {
        "ser_norm": ser["norm"],
        "ser_cost": ser["cost"],
        "ser_abat": ser["abat"],
        "ser_tip": ser["tip"],
        "ser_checks": ser["checks"],
        "pst": pst,
        "rundata": rundata,
        "run_info": run_info,
        "depot_cap": depot_cap,
        "fleet": fleet,
        "amap": amap,
    }
    for name, df in frames.items():
        idx = _INPUT_TABLES[name] is not None
        c = _depot_c_mask(df)
        df = df.assign(row_order=range(len(df)))  # restores the row order when both parts are read back
        write_public(folder / f"{name}.csv", df[~c].to_csv(index=idx, float_format="%.17g"))
        if c.any():
            write_public(folder / f"{name}_depot_c.csv", df[c].to_csv(index=idx, float_format="%.17g"))
    write_public(folder / "ser_energy_c_depot_c.csv", ser["energy_c"].to_csv(index=False, float_format="%.17g"))
    elig_de = {k: v for k, v in elig_km.items() if not k.startswith("depot_c")}
    elig_c = {k: v for k, v in elig_km.items() if k.startswith("depot_c")}
    write_public(folder / "elig_km.json", json.dumps(elig_de, indent=1))
    write_public(folder / "elig_km_depot_c.json", json.dumps(elig_c, indent=1))
    write_public(folder / "statistics.json", json.dumps(st, indent=1))
    write_public(
        folder / "series_meta.json",
        json.dumps({"norm_ids": ser.get("norm_ids", ""), "energy_ids": ser.get("energy_ids", "")}, indent=1),
    )


def read_inputs(folder: Path) -> tuple:
    """Read the inputs written by write_inputs. Without the *_depot_c files the scale-up covers Germany only."""

    def frame(name: str) -> pd.DataFrame:
        idx = _INPUT_TABLES[name]
        parts = [
            pd.read_csv(p, dtype={"classes_bet": str}, float_precision="round_trip")
            for p in (folder / f"{name}.csv", folder / f"{name}_depot_c.csv")
            if p.is_file()
        ]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if "row_order" in df.columns:
            df = df.sort_values("row_order", kind="stable").drop(columns="row_order").reset_index(drop=True)
        return df.set_index(idx) if idx else df

    with_c = (folder / "ser_norm_depot_c.csv").is_file()
    meta = json.loads((folder / "series_meta.json").read_text(encoding="utf-8"))
    ser = {
        "norm": frame("ser_norm"),
        "cost": frame("ser_cost"),
        "abat": frame("ser_abat"),
        "tip": frame("ser_tip"),
        "checks": frame("ser_checks"),
        "norm_ids": meta["norm_ids"],
        "energy_ids": meta["energy_ids"],
        "energy_c": (
            pd.read_csv(folder / "ser_energy_c_depot_c.csv", float_precision="round_trip")
            if with_c
            else pd.DataFrame(columns=["stage"])
        ),
    }
    elig = json.loads((folder / "elig_km.json").read_text(encoding="utf-8"))
    if with_c:
        elig.update(json.loads((folder / "elig_km_depot_c.json").read_text(encoding="utf-8")))
    # JSON keys are strings, the statistics use integer keys (distance classes in km)
    st = json.loads(
        (folder / "statistics.json").read_text(encoding="utf-8"),
        object_hook=lambda d: {int(k) if re.fullmatch(r"-?\d+", k) else k: v for k, v in d.items()},
    )
    return (
        ser,
        frame("pst"),
        frame("rundata"),
        elig,
        frame("run_info"),
        frame("depot_cap"),
        frame("fleet"),
        st,
        frame("amap"),
        with_c,
    )


def build_parser(ap=None):
    """Add the scale options (--inputs, --write-inputs, --out) to `ap`, or to a new parser, and return it."""
    import argparse

    ap = ap or argparse.ArgumentParser(description="National scale-up for Germany and the United Kingdom")
    ap.add_argument(
        "--inputs",
        type=Path,
        default=None,
        help="read the aggregated inputs from this folder (results/scaling_inputs) instead of the run "
        "folders, the series and the statistics files",
    )
    ap.add_argument(
        "--write-inputs",
        type=Path,
        nargs="?",
        const=INPUTS,
        default=None,
        help="also write the aggregated inputs (default results/scaling_inputs)",
    )
    ap.add_argument("--out", type=Path, default=None, help="output folder (default analysis/scaling/out)")
    return ap


def main(argv: list[str] | None = None, args=None) -> None:
    """Run the national scale-up for DE and UK and write the tables and figures to the output folder.

    Reads the aggregated inputs folder when given (or when the series are absent), otherwise the series,
    run folders and statistics. Without the Depot C inputs only Germany is scaled.
    """
    global OUT
    if args is None:
        args = build_parser().parse_args(argv)
    if args.inputs is None and not SERIES.is_dir() and INPUTS.is_dir():
        args.inputs = INPUTS  # public repository: no series and run folders, the aggregated inputs ship instead
    if args.out is not None:
        OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    if args.inputs is not None:
        ser, pst, rundata, elig_km, run_info, depot_cap, fleet, st, amap, with_c = read_inputs(args.inputs)
    else:
        ser = load_series()
        pst = pair_stage_table(ser)
        rundata, elig_km, run_info, depot_cap = load_run_data(ser)
        fleet = depot_fleet(ser, elig_km)
        st = load_statistics()
        amap = archetype_mapping(fleet)
        with_c = True
        if args.write_inputs is not None:
            write_inputs(args.write_inputs, ser, pst, rundata, elig_km, run_info, depot_cap, fleet, st, amap)
    # D183: without the Depot C inputs only Germany is scaled
    active = {c: d for c, d in DEPOT_OF_PAIR_COUNTRY.items() if with_c or "Depot C" not in d}
    pst = pst.merge(rundata, on=["slug", "stage"], how="left")

    # weights must be equal across pairs (stage factor of the model)
    w = pst.groupby("stage")["weight"].agg(["min", "max"])
    assert (w["max"] - w["min"]).abs().max() < 1e-9, "discount weights differ between pairs"
    weight = w["min"].to_numpy()

    energy_c = ser["energy_c"]
    energy_c = energy_c[energy_c["stage"].astype(str).str.fullmatch(r"\d{4}")].copy()
    energy_c["stage"] = energy_c["stage"].astype(int)
    energy_c = energy_c.set_index("stage")

    run_ids_by_country = {}
    for country, depots in active.items():
        ids = pst[pst["depot"].isin(depots)][["bet_run_id", "diesel_run_id"]]
        run_ids_by_country[country] = sorted(set(ids["bet_run_id"]) | set(ids["diesel_run_id"]))

    records = []  # long table of national paths
    summary = []  # headline numbers
    rows_unc = []  # uncertainty rows, one source at a time

    def add(country, scope, output, unit, stage_vals, bnd, note="", stage_labels=None, run_ids=""):
        labels = stage_labels or STAGES
        for i, lab in enumerate(labels):
            rec = {"country": country, "scope": scope, "output": output, "unit": unit, "stage": lab}
            for k, v in bnd.items():
                rec[k] = float(v[i]) if v is not None and not np.isnan(v[i]) else np.nan
            rec["note"] = note
            rec["run_ids"] = run_ids
            records.append(rec)

    perkm_rows: list[dict] = []
    for country, depots in active.items():
        cases = case_list(pst, depots)
        ids_text = "; ".join(run_ids_by_country[country])

        for scope in ("K5", "K2-K4"):
            kpt = nat_km_per_truck(country, scope, st)
            metrics = {c: scenario_metrics(pst, fleet, depots, c, BASE_PAIR_LABEL, nat_kpt=kpt) for c in cases}
            metrics = {c: m for c, m in metrics.items() if m is not None}
            base_m = metrics["base"]
            if scope == "K5":  # D155: the same national gap normalised purely per km (r = 1), robustness of the sign
                km5_k5 = eligible_km(country, scope, st)["base"] * 1e6 * STAGE_YEARS
                for c in cases:
                    mk = scenario_metrics(pst, fleet, depots, c, BASE_PAIR_LABEL, nat_kpt=None)
                    if mk is None or c not in metrics:
                        continue
                    perkm_rows.append(
                        {
                            "country": country,
                            "case": c,
                            "gap_bn_mixed_d138": float(metrics[c]["gap_npv_eur"].sum() * km5_k5 / 1e9),
                            "gap_bn_per_km": float(mk["gap_npv_eur"].sum() * km5_k5 / 1e9),
                            "r_truck": float(metrics[c]["r_truck"].iloc[0]),
                        }
                    )
            ekm = eligible_km(country, scope, st)
            km_year = ekm["base"] * 1e6  # eligible km per year, base
            m_stat = (ekm["low"] / ekm["base"], ekm["high"] / ekm["base"])
            sc_label = "K5 archetype (basis)" if scope == "K5" else "K2 to K4 transfer (ASSUMPTION, not in the basis)"
            km5 = km_year * STAGE_YEARS  # km of the five years of a stage
            fid = (FID_FACTOR_LOW, FID_FACTOR_HIGH)
            # review 2 round 2 M8: the fidelity divergence measures component sizes, it does not scale cost items, which
            # vehicles, energy and toll dominate, so cost outputs carry fid_low = fid_high = base
            fid_cost = (1.0, 1.0)

            def nat(metric_col: str, m: pd.DataFrame) -> np.ndarray:
                return m[metric_col].to_numpy() * km5

            # --- gap (NPV per stage) and cumulative
            gap_base = nat("gap_npv_eur", base_m) / 1e6
            gap_sens = [nat("gap_npv_eur", metrics[c]) / 1e6 for c in cases if c != "base"]
            bnd = band(gap_base, gap_sens, fid_cost, m_stat)
            add(
                country,
                sc_label,
                "gap_npv_meur",
                "MEUR real 2025, NPV discounted, per stage, BET path minus diesel only, positive = BET dearer",
                gap_base,
                bnd,
                run_ids=ids_text,
            )
            cum_base = np.cumsum(gap_base)
            cum_sens = [np.cumsum(x) for x in gap_sens]
            bnd_c = band(cum_base, cum_sens, fid_cost, m_stat)
            add(
                country,
                sc_label,
                "gap_npv_cumulative_meur",
                "MEUR real 2025, NPV discounted, cumulative from 2025",
                cum_base,
                bnd_c,
                run_ids=ids_text,
            )
            ann_base = gap_base / (STAGE_YEARS * weight)
            ann_sens = [x / (STAGE_YEARS * weight) for x in gap_sens]
            add(
                country,
                sc_label,
                "gap_annual_real_meur_per_year",
                "MEUR per year, real 2025 EUR, not discounted, mean of the stage years",
                ann_base,
                band(ann_base, ann_sens, fid_cost, m_stat),
                note="indicative: stage NPV divided by five years and the stage discount weight of the series, "
                "capital items are booked at the stage start in the series",
                run_ids=ids_text,
            )

            # --- CO2
            co_base = nat("co2_avoided_t", base_m) / 1e3
            co_sens = [nat("co2_avoided_t", metrics[c]) / 1e3 for c in cases if c != "base"]
            add(
                country,
                sc_label,
                "co2_avoided_kt",
                "kt CO2 (co2_ttw_grid), sum of the five stage years, undiscounted",
                co_base,
                band(co_base, co_sens, fid, m_stat),
                run_ids=ids_text,
            )
            co_cum = np.cumsum(co_base)
            add(
                country,
                sc_label,
                "co2_avoided_cumulative_kt",
                "kt CO2, cumulative from 2025, undiscounted",
                co_cum,
                band(co_cum, [np.cumsum(x) for x in co_sens], fid, m_stat),
                run_ids=ids_text,
            )
            co_year = co_base / STAGE_YEARS
            add(
                country,
                sc_label,
                "co2_avoided_kt_per_year",
                "kt CO2 per year, mean of the stage years",
                co_year,
                band(co_year, [x / STAGE_YEARS for x in co_sens], fid, m_stat),
                run_ids=ids_text,
            )

            # --- abatement cost per stage, real 2025 EUR per t (gap NPV over discounted tonnes of the stage)
            def abat(m):
                return (m["gap_npv_eur"] / (m["co2_avoided_t"] * m["weight"])).to_numpy()

            ab_base = abat(base_m)
            ab_sens = [abat(metrics[c]) for c in cases if c != "base"]
            spread = []
            if country == "DE":
                for dep in depots:
                    m1 = scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL, nat_kpt=kpt)
                    spread.append(abat(m1))
            add(
                country,
                sc_label,
                "abatement_cost_eur_per_t",
                "EUR real 2025 per t CO2, stage gap NPV over stage tonnes discounted like the costs",
                ab_base,
                band(ab_base, ab_sens, None, None, ratio_spread=spread or None),
                note="ratio, national factors cancel: fid = base, "
                "stat = spread of the archetype depots A to B (DE) or none (UK, one depot)",
                run_ids=ids_text,
            )

            # --- cumulative abatement, two denominators (series convention)
            def cum_ratio(m):
                g = (m["gap_npv_eur"] * 1.0).sum()
                t_u = m["co2_avoided_t"].sum()
                t_d = (m["co2_avoided_t"] * m["weight"]).sum()
                return g / t_u, g / t_d

            cr_base = cum_ratio(base_m)
            cr_sens = [cum_ratio(metrics[c]) for c in cases if c != "base"]
            cr_spread = (
                [
                    cum_ratio(scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL, nat_kpt=kpt))
                    for dep in depots
                ]
                if country == "DE"
                else []
            )

            # --- capital-related net costs, per component (consumed share, NOT cash outlay)
            for comp in CAPITAL_ITEMS:
                col = f"cap_{comp}_npv_eur"
                b = nat(col, base_m) / 1e6
                sv = [nat(col, metrics[c]) / 1e6 for c in cases if c != "base"]
                add(
                    country,
                    sc_label,
                    f"capital_net_{comp}_npv_meur",
                    "MEUR real 2025, NPV discounted, per stage, BET path minus diesel only, consumed share (purchase "
                    "less residual value), not a cash outlay",
                    b,
                    band(b, sv, fid_cost, m_stat),
                    run_ids=ids_text,
                )
            tot_b = sum(nat(f"cap_{c}_npv_eur", base_m) for c in CAPITAL_ITEMS) / 1e6
            tot_s = [
                sum(nat(f"cap_{c}_npv_eur", metrics[k]) for c in CAPITAL_ITEMS) / 1e6 for k in cases if k != "base"
            ]
            add(
                country,
                sc_label,
                "capital_net_total_npv_meur",
                "MEUR real 2025, NPV discounted, per stage, sum of the capital items, consumed share, not a cash "
                "outlay",
                tot_b,
                band(tot_b, tot_s, fid_cost, m_stat),
                run_ids=ids_text,
            )

            add(
                country,
                sc_label,
                "capital_net_total_npv_cumulative_meur",
                "MEUR real 2025, NPV discounted, cumulative from 2025, consumed share, not a cash outlay",
                np.cumsum(tot_b),
                band(np.cumsum(tot_b), [np.cumsum(x) for x in tot_s], fid_cost, m_stat),
                run_ids=ids_text,
            )

            # --- eligible mileage path and archetype ramp (information)
            add(
                country,
                sc_label,
                "eligible_km_mio_per_year",
                "Mio km per year, constant in the path (ASSUMPTION: no stock or mileage growth)",
                np.full(len(STAGES), ekm["base"]),
                band(np.full(len(STAGES), ekm["base"]), None, None, m_stat),
                run_ids="",
            )

            # ------- summary rows and uncertainty rows (K5 scope and transfer scope)
            def srow(key, unit, base, sl, sh, fl, fh, tl, th, note=""):
                summary.append(
                    {
                        "country": country,
                        "scope": sc_label,
                        "key": key,
                        "unit": unit,
                        "base": base,
                        "sens_low": sl,
                        "sens_high": sh,
                        "fid_low": fl,
                        "fid_high": fh,
                        "stat_low": tl,
                        "stat_high": th,
                        "note": note,
                        "run_ids": ids_text,
                    }
                )

            def mm(v, f):  # min and max of v times two factors
                a, b = v * f[0], v * f[1]
                return min(a, b), max(a, b)

            tot_gap = gap_base.sum()
            sens_tot = [x.sum() for x in gap_sens] + [tot_gap]
            fl, fh = mm(tot_gap, fid_cost)
            tl, th = mm(tot_gap, m_stat)
            srow(
                "gap_npv_total_2025_2050_meur",
                "MEUR real 2025, NPV, sum of the stages",
                tot_gap,
                min(sens_tot),
                max(sens_tot),
                fl,
                fh,
                tl,
                th,
            )
            tot_co = co_base.sum()
            sens_co = [x.sum() for x in co_sens] + [tot_co]
            fl, fh = mm(tot_co, fid)
            tl, th = mm(tot_co, m_stat)
            srow(
                "co2_avoided_total_2025_2050_mt",
                "Mt CO2, sum of the stages, undiscounted",
                tot_co / 1e3,
                min(sens_co) / 1e3,
                max(sens_co) / 1e3,
                fl / 1e3,
                fh / 1e3,
                tl / 1e3,
                th / 1e3,
            )
            srow(
                "abatement_cost_total_eur_per_t_undiscounted_tonnes",
                "EUR real 2025 per t CO2, total gap NPV over undiscounted tonnes",
                cr_base[0],
                min([c[0] for c in cr_sens] + [cr_base[0]]),
                max([c[0] for c in cr_sens] + [cr_base[0]]),
                cr_base[0],
                cr_base[0],
                min([c[0] for c in cr_spread] + [cr_base[0]]) if cr_spread else cr_base[0],
                max([c[0] for c in cr_spread] + [cr_base[0]]) if cr_spread else cr_base[0],
                "ratio: fid and national statistics cancel",
            )
            srow(
                "abatement_cost_total_eur_per_t_discounted_tonnes",
                "EUR2025 per t CO2 discounted, gap NPV over tonnes discounted like the costs",
                cr_base[1],
                min([c[1] for c in cr_sens] + [cr_base[1]]),
                max([c[1] for c in cr_sens] + [cr_base[1]]),
                cr_base[1],
                cr_base[1],
                min([c[1] for c in cr_spread] + [cr_base[1]]) if cr_spread else cr_base[1],
                max([c[1] for c in cr_spread] + [cr_base[1]]) if cr_spread else cr_base[1],
                "ratio: fid and national statistics cancel",
            )
            srow(
                "gap_2050_annual_real_meur_per_year",
                "MEUR per year, real 2025 EUR, stage 2045 to 2050 mean",
                ann_base[-1],
                min([x[-1] for x in ann_sens] + [ann_base[-1]]),
                max([x[-1] for x in ann_sens] + [ann_base[-1]]),
                *mm(ann_base[-1], fid_cost),
                *mm(ann_base[-1], m_stat),
            )
            srow(
                "co2_avoided_2050_kt_per_year",
                "kt CO2 per year, stage 2050",
                co_year[-1],
                min([x[-1] / STAGE_YEARS for x in co_sens] + [co_year[-1]]),
                max([x[-1] / STAGE_YEARS for x in co_sens] + [co_year[-1]]),
                *mm(co_year[-1], fid),
                *mm(co_year[-1], m_stat),
            )
            capt = tot_b.sum()
            srow(
                "capital_net_total_npv_meur",
                "MEUR real 2025, NPV, consumed share, not a cash outlay",
                capt,
                min([x.sum() for x in tot_s] + [capt]),
                max([x.sum() for x in tot_s] + [capt]),
                *mm(capt, fid_cost),
                *mm(capt, m_stat),
            )
            srow(
                "eligible_km_mio_per_year",
                "Mio km per year",
                ekm["base"],
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                ekm["low"],
                ekm["high"],
                "stat band = sampling error x haulage share x p, all low or all high",
            )
            srow(
                "trucks_eligible_equivalent",
                "trucks, eligible km per year over national km per truck (D138)",
                ekm["base"] * 1e6 / kpt,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                ekm["low"] * 1e6 / kpt,
                ekm["high"] * 1e6 / kpt,
                f"national km per truck {kpt:,.0f}",
            )
            srow(
                "truck_scale_factor_r",
                "1, depot km per BET over national km per truck (D138)",
                float(base_m["r_truck"].iloc[0]),
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                "truck-driven items scale with r, km-driven items with 1",
            )

            # --- energy, capacities, PV self-supply from the run folders (stage results, vehicle records, time series)
            def valid(arrs):
                return [x for x in arrs if not np.isnan(x).any()]

            def stage_arr(m, col):
                if col == "el_total":
                    return (m["el_depot_kwh"] + m["el_public_kwh"]).to_numpy()
                return m[col].to_numpy()

            flow_defs = [
                (
                    "bet_electricity_total_twh_per_year",
                    "TWh per year, mean of the stage years",
                    "el_total",
                    1e-9,
                    False,
                    "all BET energy, depot AC bus into the vehicle block plus public AC and DC",
                ),
                (
                    "bet_electricity_depot_twh_per_year",
                    "TWh per year, mean of the stage years",
                    "el_depot_kwh",
                    1e-9,
                    False,
                    "depot AC bus into the vehicle block, the part the depot supplies from grid, PV and storage",
                ),
                (
                    "bet_electricity_public_twh_per_year",
                    "TWh per year, mean of the stage years",
                    "el_public_kwh",
                    1e-9,
                    False,
                    "public AC and DC charging outside the depot",
                ),
                (
                    "pv_selfconsumption_additional_twh_per_year",
                    "TWh per year, BET path minus diesel only",
                    "d_pvself_kwh",
                    1e-9,
                    False,
                    "PV generation less feed-in less curtailment, difference to the diesel only run of the depot",
                ),
                (
                    "grid_import_additional_twh_per_year",
                    "TWh per year, BET path minus diesel only",
                    "d_import_kwh",
                    1e-9,
                    False,
                    "depot grid import, difference to the diesel only run",
                ),
                (
                    "pv_capacity_additional_gwp",
                    "GWp installed at the stage, BET path minus diesel only",
                    "d_pv_kwp",
                    1e-6,
                    True,
                    "PV size total of the stage",
                ),
                (
                    "storage_capacity_additional_gwh",
                    "GWh installed at the stage, BET path minus diesel only",
                    "d_ess_kwh",
                    1e-6,
                    True,
                    "storage size total of the stage",
                ),
                (
                    "charger_installed_additional_gw",
                    "GW installed at the stage (sum of charge point power), BET path minus diesel only",
                    "d_charger_kw",
                    1e-6,
                    True,
                    "installed_kw of the charging park, diesel only runs have none",
                ),
                (
                    "charge_points_additional",
                    "number of charge points at the stage, BET path minus diesel only",
                    "d_charger_pts",
                    1.0,
                    True,
                    "points_total of the charging park",
                ),
                (
                    "grid_connection_additional_gw_sum_no_simultaneity",
                    "GW, sum of the depot grid connections, NO simultaneity factor",
                    "d_grid_kw",
                    1e-6,
                    True,
                    "grid_size_g2s, BET path minus diesel only, plain sum over depots",
                ),
                (
                    "grid_peak_observed_additional_gw_sum_no_simultaneity",
                    "GW, sum of the observed depot import peaks, NO simultaneity factor",
                    "d_peak_kw",
                    1e-6,
                    True,
                    "maximum of the hourly grid import in the simulated year, BET path minus diesel only, plain sum "
                    "over depots, peaks of different depots do not coincide",
                ),
            ]
            for name, unit, col, scale, is_stock, txt in flow_defs:
                bv = stage_arr(base_m, col)
                if np.isnan(bv).any():
                    continue
                bv = bv * km5 * scale / 1.0
                sv = valid([stage_arr(metrics[c], col) * km5 * scale for c in cases if c != "base"])
                add(country, sc_label, name, unit, bv, band(bv, sv, fid, m_stat), note=txt, run_ids=ids_text)
                srow(
                    name + "_2050",
                    unit + ", stage 2050",
                    bv[-1],
                    min([x[-1] for x in sv] + [bv[-1]]),
                    max([x[-1] for x in sv] + [bv[-1]]),
                    *mm(bv[-1], fid),
                    *mm(bv[-1], m_stat),
                    note=txt,
                )
                if is_stock:
                    inc = np.diff(bv, prepend=0.0)
                    isv = [np.diff(x, prepend=0.0) for x in sv]
                    add(
                        country,
                        sc_label,
                        name.replace("_additional", "_increment_per_stage"),
                        unit.replace("installed at the stage", "added in the stage"),
                        inc,
                        band(inc, isv, fid, m_stat),
                        note="increment against the previous stage, negative values are replacements of smaller stock",
                        run_ids=ids_text,
                    )
            for name, num, txt in (
                (
                    "pv_share_of_bet_depot_energy",
                    "d_pvself_kwh",
                    "PV self-consumption added by the BET path over the depot energy into the vehicle block",
                ),
                (
                    "grid_share_of_bet_depot_energy",
                    "d_import_kwh",
                    "depot grid import added by the BET path over the depot energy into the vehicle block",
                ),
            ):
                if np.isnan(base_m[num].to_numpy()).any():
                    continue

                def ratio(m, num=num):
                    return (m[num] / m["el_depot_kwh"]).to_numpy()

                rb = ratio(base_m)
                rs = valid([ratio(metrics[c]) for c in cases if c != "base"])
                sp = []
                if country == "DE":
                    sp = [
                        ratio(scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL, nat_kpt=kpt))
                        for dep in depots
                    ]
                add(
                    country,
                    sc_label,
                    name,
                    "1, ratio of two depot flows (national factors cancel)",
                    rb,
                    band(rb, rs, None, None, ratio_spread=sp or None),
                    note=txt + ". fid = base, stat = spread of the archetype depots (DE)",
                    run_ids=ids_text,
                )

            # distance axis d*, base statistics, kept apart from the band (D45 point 3 c)
            for d in D_STAR_GRID:
                ed = eligible_km(country, scope, st, d_star=d)["base"]
                f = ed / ekm["base"]
                srow(
                    f"dstar_{d}km_eligible_km_mio_per_year",
                    "Mio km per year at p = min(1, p_base x k_c(d*))",
                    ed,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    f"d* axis, factor {f:.3f} against the anchor 150 km. Not combined with the band",
                )
                srow(
                    f"dstar_{d}km_gap_npv_total_meur",
                    "MEUR real 2025, NPV, sum of the stages",
                    tot_gap * f,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    "d* axis, base statistics, base scenario",
                )
                srow(
                    f"dstar_{d}km_co2_avoided_total_mt",
                    "Mt CO2",
                    tot_co * f / 1e3,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    "d* axis, base statistics, base scenario",
                )

            # one-at-a-time uncertainty rows
            def urow(source, group, low_factor, high_factor, note):
                rows_unc.append(
                    {
                        "country": country,
                        "scope": sc_label,
                        "source": source,
                        "group": group,
                        "factor_low": low_factor,
                        "factor_high": high_factor,
                        "gap_total_meur_low": min(tot_gap * low_factor, tot_gap * high_factor),
                        "gap_total_meur_high": max(tot_gap * low_factor, tot_gap * high_factor),
                        "co2_total_mt_low": min(tot_co * low_factor, tot_co * high_factor) / 1e3,
                        "co2_total_mt_high": max(tot_co * low_factor, tot_co * high_factor) / 1e3,
                        "note": note,
                    }
                )

            # statistics components
            if country == "DE":
                parts = [("K5" if scope == "K5" else "K2-K4")]
                sh_l = st["share_de_low"][parts[0]] / st["share_de_main"][parts[0]]
                urow(
                    "haulage share, holder share instead of VD commercial share",
                    "stat",
                    sh_l,
                    1.0,
                    "DE: VD 3.1 commercial share is the main value, holder share Verkehr und Lagerei the lower bound, "
                    "no upper bound",
                )
                # KBA VK is a register statistic without a published sampling error, so DE gets no mileage row.
            else:
                classes = ["K5"] if scope == "K5" else ["K2", "K3", "K4"]
                num_l = sum(st["uk"][c]["km"] * (1 - st["uk"][c]["err"]) * st["uk"][c]["share"] for c in classes)
                num_h = sum(st["uk"][c]["km"] * (1 + st["uk"][c]["err"]) * st["uk"][c]["share"] for c in classes)
                den = sum(st["uk"][c]["km"] * st["uk"][c]["share"] for c in classes)
                urow(
                    "mileage sampling error RFS0110 (95 percent)",
                    "stat",
                    num_l / den,
                    num_h / den,
                    "UK only, sampling error of vehicle km per class",
                )
            pb = P_K5 if scope == "K5" else P_SOLO
            urow(
                "depot-chargeable share p, low to high",
                "stat",
                pb["low"] / pb["base"],
                pb["high"] / pb["base"],
                "NOTES section 7.1, d* held at 150 km",
            )
            urow("all statistics components together", "stat", m_stat[0], m_stat[1], "all low or all high at once")
            urow(
                "fidelity divergence up to 73 percent (IEEE Access companion paper)",
                "fid",
                FID_FACTOR_LOW,
                FID_FACTOR_HIGH,
                "symmetric multiplicative factor 0.27 to 1.73, D134 revised, applied to emissions and sizes, not to "
                "costs (review 2 round 2 M8)",
            )
            rows_unc[-1]["gap_total_meur_low"] = rows_unc[-1]["gap_total_meur_high"] = tot_gap
            lo = min(sens_tot)
            hi = max(sens_tot)
            rows_unc.append(
                {
                    "country": country,
                    "scope": sc_label,
                    "source": "sensitivity pairs of the series, envelope of the total",
                    "group": "sens",
                    "factor_low": min(lo / tot_gap, hi / tot_gap),
                    "factor_high": max(lo / tot_gap, hi / tot_gap),
                    "gap_total_meur_low": lo,
                    "gap_total_meur_high": hi,
                    "co2_total_mt_low": min(sens_co) / 1e3,
                    "co2_total_mt_high": max(sens_co) / 1e3,
                    "note": "pairs: " + ", ".join(c for c in cases if c != "base"),
                }
            )
            # assumption rows (not part of the three bands)
            fm = scenario_metrics(pst, fleet, depots, "base", BASE_PAIR_LABEL, norm_mode="fleet")
            gap_fleet_tot = (fm["gap_npv_eur"].to_numpy() * km5).sum() / 1e6
            urow(
                "ASSUMPTION normalisation per fleet km instead of per electrifiable km (no dilution correction)",
                "assumption",
                gap_fleet_tot / tot_gap,
                1.0,
                "lower bound, depot fleets include trucks that stay diesel",
            )
            em = scenario_metrics(pst, fleet, depots, "base", BASE_PAIR_LABEL, norm_mode="equal")
            gap_equal_tot = (em["gap_npv_eur"].to_numpy() * km5).sum() / 1e6
            urow(
                "A2 CHECKED: equal km per truck instead of the vehicle records (replaced by data in this version)",
                "assumption",
                gap_equal_tot / tot_gap,
                gap_equal_tot / tot_gap,
                "the basis now divides by the km of the BET trucks of the vehicle records",
            )
            if country == "DE":
                for dep in depots:
                    m1 = scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL, nat_kpt=kpt)
                    g1 = (m1["gap_npv_eur"].to_numpy() * km5).sum() / 1e6
                    c1 = (m1["co2_avoided_t"].to_numpy() * km5).sum() / 1e6
                    rows_unc.append(
                        {
                            "country": country,
                            "scope": sc_label,
                            "source": f"ASSUMPTION archetype spread, {dep} alone carries the national class",
                            "group": "assumption",
                            "factor_low": g1 / tot_gap,
                            "factor_high": g1 / tot_gap,
                            "gap_total_meur_low": g1,
                            "gap_total_meur_high": g1,
                            "co2_total_mt_low": c1,
                            "co2_total_mt_high": c1,
                            "note": "n = 2 archetypes, pooling weight by eligible km (Depot B carries most)",
                        }
                    )
            else:
                rows_unc.append(
                    {
                        "country": country,
                        "scope": sc_label,
                        "source": "ASSUMPTION one archetype only (Depot C), no spread measurable",
                        "group": "assumption",
                        "factor_low": 1.0,
                        "factor_high": 1.0,
                        "gap_total_meur_low": tot_gap,
                        "gap_total_meur_high": tot_gap,
                        "co2_total_mt_low": tot_co / 1e3,
                        "co2_total_mt_high": tot_co / 1e3,
                        "note": "n = 1",
                    }
                )

    # ------------------------------------------------------------------------------------------------------
    # assemble outputs
    # ------------------------------------------------------------------------------------------------------
    rec = pd.DataFrame(records)
    cols = [
        "country",
        "scope",
        "output",
        "unit",
        "stage",
        "base",
        "sens_low",
        "sens_high",
        "fid_low",
        "fid_high",
        "stat_low",
        "stat_high",
        "note",
        "run_ids",
    ]
    rec = rec[cols]
    # K5 plus transfer as the third scope (sum of the two scopes, band edges added, which assumes the two move together)
    add_rows = []
    for (c, out_), g in rec.groupby(["country", "output"]):
        if out_ in ("abatement_cost_eur_per_t",):
            continue
        k5 = g[g["scope"].str.startswith("K5")].set_index("stage")
        tr = g[g["scope"].str.startswith("K2")].set_index("stage")
        if k5.empty or tr.empty:
            continue
        s = (
            k5[["base", "sens_low", "sens_high", "fid_low", "fid_high", "stat_low", "stat_high"]]
            + tr[["base", "sens_low", "sens_high", "fid_low", "fid_high", "stat_low", "stat_high"]]
        )
        s = s.reset_index()
        s["country"], s["output"], s["unit"] = c, out_, k5["unit"].iloc[0]
        s["scope"] = "K5 plus K2 to K4 transfer (ASSUMPTION)"
        s["note"] = "sum of both scopes, band edges added (assumes the scopes move together)"
        s["run_ids"] = k5["run_ids"].iloc[0]
        add_rows.append(s[cols])
    rec = pd.concat([rec] + add_rows, ignore_index=True)

    comb = rec[rec["scope"].str.startswith("K5 plus")]
    for country in active:
        ids_text = "; ".join(run_ids_by_country[country])
        for out_, key, div, unit in (
            ("gap_npv_cumulative_meur", "gap_npv_total_2025_2050_meur", 1.0, "MEUR real 2025, NPV, sum of the stages"),
            (
                "co2_avoided_cumulative_kt",
                "co2_avoided_total_2025_2050_mt",
                1e3,
                "Mt CO2, sum of the stages, undiscounted",
            ),
            (
                "capital_net_total_npv_cumulative_meur",
                "capital_net_total_npv_meur",
                1.0,
                "MEUR real 2025, NPV, consumed share, not a cash outlay",
            ),
        ):
            r = comb[(comb["country"] == country) & (comb["output"] == out_) & (comb["stage"] == 2050)].iloc[0]
            summary.append(
                {
                    "country": country,
                    "scope": r["scope"],
                    "key": key,
                    "unit": unit,
                    **{
                        c: r[c] / div
                        for c in ("base", "sens_low", "sens_high", "fid_low", "fid_high", "stat_low", "stat_high")
                    },
                    "note": "scenario-consistent cumulative envelope, scopes added. "
                    "Abatement cost of the combined scope equals the K5 value (same archetype metrics)",
                    "run_ids": ids_text,
                }
            )

    unavailable = pd.DataFrame(
        [
            (
                "DE and UK",
                "investment_cash_outlay_meur",
                "MEUR",
                "investment_timeline.csv and the stage results do not carry a cash outlay per stage. The column capex "
                "and capex_prj are project values of the stage "
                "that re-book the installed stock (Depot A 2040 shows capex without any new PV or storage), and the "
                "decomposition items are the consumed share. "
                "The physical increments are in the outputs *_increment_per_stage (PV, storage, charge points, charger "
                "kW). Pricing them needs unit costs per stage "
                "from params/, which is not done here. The capital_net_* table is the NPV share, not an outlay. "
                "TODO(param)",
            ),
            (
                "DE and UK",
                "grid_connection_total_gw",
                "GW",
                "only the additional connection against the diesel only run is scaled. The installed connections of "
                "the depots are sized by the building load, "
                "not by the number of trucks, so their sum is not scalable by kilometres. The observed import peak is "
                "given as an additional sum without simultaneity factor.",
            ),
            (
                "DE and UK",
                "simultaneity_factor_of_depot_peaks",
                "1",
                "no factor in the sources. All GW values of connection and peak are plain sums over depots and are "
                "named so. TODO(param)",
            ),
            (
                "DE and UK",
                "grid_tariff_dependence",
                "MEUR",
                "paper plan stage 6 point 6: needs a tariff variation per depot. The series has "
                "public_charging_flat_050 only. Not computed here.",
            ),
        ],
        columns=["country", "output", "unit", "reason"],
    )

    # --------------------------------------------------------------------------------------------------
    # write
    # --------------------------------------------------------------------------------------------------
    def write_csv(path: Path, df: pd.DataFrame, unit: str, run_ids: str, note: str = "") -> None:
        head = (
            f"# unit: {unit}\n# run_ids: {run_ids}\n# series v4.0 (Depots A and B), v4.9 (Depot C), "
            f"tandem.scale.national, positive gap = BET path dearer than diesel only. {note}\n"
        )
        write_public(path, head + df.to_csv(index=False, float_format="%.6g"))

    for country in active:
        d = rec[rec["country"] == country]
        write_csv(
            OUT / f"national_{country.lower()}.csv",
            d,
            "per row in column unit; bands: sens = sensitivity pairs of the series, fid = fidelity factor 0.27 to "
            "1.73 (D134 revised), stat = statistics (kept apart, not combined)",
            "; ".join(run_ids_by_country[country]),
        )
    summ = pd.DataFrame(summary)
    all_ids = "; ".join(sorted(set().union(*(run_ids_by_country[c] for c in active))))
    write_csv(
        OUT / "national_summary.csv",
        summ,
        "per row in column unit; bands as in national_de.csv",
        all_ids,
        "Rows dstar_* are the distance axis, kept apart from the band (D45 point 3 c).",
    )
    write_csv(
        OUT / "national_uncertainty_rows.csv",
        pd.DataFrame(rows_unc),
        "factors dimensionless against the base total; gap in MEUR real 2025 NPV, CO2 in Mt",
        all_ids,
        "One source at a time. Group sens, fid, stat are the three bands, group assumption lists assumptions with "
        "their own row.",
    )
    write_csv(
        OUT / "national_per_km_check.csv",
        pd.DataFrame(perkm_rows),
        "billion EUR real 2025, NPV discounted, sum of the stages, K5, BET path minus diesel only, positive = BET "
        "dearer",
        all_ids,
        "D155: mixed normalisation of D138 (truck items per truck, r = depot km per BET / national km per truck) "
        "against a pure per-km normalisation (r = 1), no fidelity or statistics band.",
    )
    write_csv(
        OUT / "national_not_available.csv",
        unavailable,
        "text",
        all_ids,
        "Outputs the series does not carry. Nothing is estimated.",
    )
    write_csv(
        OUT / "archetype_mapping.csv",
        amap,
        "EUR real 2025, NPV discounted, vehicle TCO of the D37 classes summed over the stages",
        "; ".join(sorted(set(amap["run_ids"].str.split("; ").explode()))),
        "",
    )

    # normalised stage table (interface of stage 4 to stage 5, per electrifiable km)
    nm = []
    for country, depots in active.items():
        for dep in depots:
            m = scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL)
            f = scenario_metrics(pst, fleet, (dep,), "base", BASE_PAIR_LABEL, norm_mode="fleet")
            for s in STAGES:
                nm.append(
                    {
                        "depot": dep,
                        "stage": s,
                        "gap_npv_eur_per_elig_km": m.loc[s, "gap_npv_eur"],
                        "gap_npv_eur_per_fleet_km": f.loc[s, "gap_npv_eur"],
                        "co2_avoided_kg_per_elig_km": m.loc[s, "co2_avoided_t"] * 1000.0,
                        "co2_avoided_kg_per_fleet_km": f.loc[s, "co2_avoided_t"] * 1000.0,
                        "capital_net_total_npv_eur_per_elig_km": sum(
                            m.loc[s, f"cap_{c}_npv_eur"] for c in CAPITAL_ITEMS
                        ),
                        "annual_km_fleet": fleet.loc[
                            {"Depot A": "depot_a_base", "Depot B": "depot_b50_base", "Depot C": "depot_c_base"}[dep],
                            "annual_km_fleet",
                        ],
                        "elig_share_of_fleet": fleet.loc[
                            {"Depot A": "depot_a_base", "Depot B": "depot_b50_base", "Depot C": "depot_c_base"}[dep],
                            "elig_share",
                        ],
                    }
                )
    write_csv(
        OUT / "normalised_by_stage.csv",
        pd.DataFrame(nm),
        "EUR (NPV 2025) or kg CO2 per km, stage total over five years divided by the kilometres of five years "
        "(eligible = BET trucks at the end of the horizon, equal km per truck is an ASSUMPTION)",
        all_ids,
    )

    # population table (km chain)
    pop = []
    for country in ("DE", "UK"):
        for scope in ("K5", "K2-K4"):
            e = eligible_km(country, scope, st)
            if country == "DE":
                k = "K5" if scope == "K5" else "K2-K4"
                pop.append(
                    {
                        "country": country,
                        "scope": scope,
                        "class_km_mio": st["km_de"][k],
                        "haulage_share_base": st["share_de_main"][k],
                        "haulage_share_low": st["share_de_low"][k],
                        "p_low": (P_K5 if scope == "K5" else P_SOLO)["low"],
                        "p_base": (P_K5 if scope == "K5" else P_SOLO)["base"],
                        "p_high": (P_K5 if scope == "K5" else P_SOLO)["high"],
                        "eligible_km_low": e["low"],
                        "eligible_km_base": e["base"],
                        "eligible_km_high": e["high"],
                        "source": "KBA VK 2025 Tab. 1.1, KBA VD 3.1 2025, KBA FZ 23 2026",
                    }
                )
            else:
                for c in ["K5"] if scope == "K5" else ["K2", "K3", "K4"]:
                    u = st["uk"][c]
                    pb = P_K5 if c == "K5" else P_SOLO
                    pop.append(
                        {
                            "country": country,
                            "scope": c + (" (basis)" if c == "K5" else " (transfer, ASSUMPTION)"),
                            "class_km_mio": u["km"],
                            "haulage_share_base": u["share"],
                            "haulage_share_low": u["share"],
                            "p_low": pb["low"],
                            "p_base": pb["base"],
                            "p_high": pb["high"],
                            "eligible_km_low": u["km"] * (1 - u["err"]) * u["share"] * pb["low"],
                            "eligible_km_base": u["km"] * u["share"] * pb["base"],
                            "eligible_km_high": u["km"] * (1 + u["err"]) * u["share"] * pb["high"],
                            "source": "DfT RFS0110, RFS0116, RFS0129 2025",
                        }
                    )
    pop.append(
        {
            "country": "DE",
            "scope": "K1 (named, not scaled, D45 point 4 b)",
            "class_km_mio": st["km_de"]["K1"],
            "haulage_share_base": st["share_de_main"]["K1"],
            "haulage_share_low": st["share_de_low"]["K1"],
            "p_low": np.nan,
            "p_base": np.nan,
            "p_high": np.nan,
            "eligible_km_low": np.nan,
            "eligible_km_base": np.nan,
            "eligible_km_high": np.nan,
            "source": "KBA VK 2025 (3.5 to 7.5 t), VD 3.1 solo share",
        }
    )
    pop.append(
        {
            "country": "UK",
            "scope": "K1 (named, not scaled, D45 point 4 b)",
            "class_km_mio": st["uk"]["K1"]["km"],
            "haulage_share_base": st["uk"]["K1"]["share"],
            "haulage_share_low": st["uk"]["K1"]["share"],
            "p_low": np.nan,
            "p_base": np.nan,
            "p_high": np.nan,
            "eligible_km_low": np.nan,
            "eligible_km_base": np.nan,
            "eligible_km_high": np.nan,
            "source": "DfT RFS0110, RFS0116 2025",
        }
    )
    # stock versus mileage weighting, K5 DE
    k5_stock = st["stock_de"]["K5"]
    pop.append(
        {
            "country": "DE",
            "scope": "check K5: trucks equivalent of eligible km (km weighting)",
            "class_km_mio": st["km_de"]["K5"],
            "haulage_share_base": st["share_de_main"]["K5"],
            "haulage_share_low": st["share_de_low"]["K5"],
            "p_low": P_K5["low"],
            "p_base": P_K5["base"],
            "p_high": P_K5["high"],
            "eligible_km_low": np.nan,
            "eligible_km_base": eligible_km("DE", "K5", st)["base"],
            "eligible_km_high": np.nan,
            "trucks_equiv_base": eligible_km("DE", "K5", st)["base"] * 1e6 / st["km_per_veh_de"]["K5"],
            "source": "trucks equivalent = eligible km divided by 67,479 km per truck (KBA VK 2025)",
        }
    )
    pop.append(
        {
            "country": "DE",
            "scope": "check K5: trucks by stock weighting (stock x holder share x p)",
            "class_km_mio": np.nan,
            "haulage_share_base": st["share_de_low"]["K5"],
            "haulage_share_low": st["share_de_low"]["K5"],
            "p_low": P_K5["low"],
            "p_base": P_K5["base"],
            "p_high": P_K5["high"],
            "eligible_km_low": np.nan,
            "eligible_km_base": np.nan,
            "eligible_km_high": np.nan,
            "trucks_equiv_base": k5_stock * st["share_de_low"]["K5"] * P_K5["base"],
            "source": f"KBA FZ 23.20.3 stock {k5_stock} x holder share Verkehr und Lagerei x p base",
        }
    )
    write_csv(
        OUT / "population.csv",
        pd.DataFrame(pop),
        "Mio km per year, shares dimensionless",
        "none (public statistics only, the sources named in docs/parameters_matrix.csv)",
    )

    # fig 7b input
    f7 = rec[
        (
            rec["output"].isin(
                ["capital_net_total_npv_meur", "gap_npv_meur", "gap_npv_cumulative_meur", "co2_avoided_kt"]
            )
        )
    ].copy()
    write_csv(
        OUT / "fig7b_input.csv",
        f7.drop(columns=["note"]),
        "MEUR real 2025 NPV per stage (capital_net_total, gap), kt CO2 per stage; scope K5 is the basis, the transfer "
        "scopes are an ASSUMPTION",
        all_ids,
        "Data only, no figure. The cash investment path of the layout draft cannot be drawn from the series, see "
        "national_not_available.csv.",
    )

    ri = run_info.copy()
    ri["slug"] = ri["slug"]
    write_csv(
        OUT / "run_data_check.csv",
        ri,
        "km per year and truck from the vehicle records of the last stage, counts",
        all_ids,
        "A2 check: mean km per BET truck against the fleet mean. Run folders read only via run_lookup.",
    )
    write_csv(
        OUT / "depot_capacity_by_stage.csv",
        depot_cap,
        "kWh per year (energy, PV, import), kWp, kWh, kW (capacities, observed import peak), points; BET path and "
        "diesel only run of the base pairs",
        all_ids,
        "Depot level, no scaling. grid_kw is the installed connection, peak_kw the observed hourly import maximum.",
    )
    # series check table
    chk = ser["checks"].copy()
    items_gap = pst.groupby("slug").apply(
        lambda g: float((g["items_sum_diff_eur"] - g["gap_npv_eur"]).abs().max()), include_groups=False
    )
    chk["max_stage_items_minus_stage_tco_eur"] = chk["slug"].map(items_gap)
    write_csv(
        OUT / "checks.csv",
        chk,
        "EUR or t, differences",
        all_ids,
        "Stage sums against the series totals. Items minus stage_tco_model is a diagnostic of the item list.",
    )

    # anonymity gate for everything written here
    bad = []
    for p in OUT.glob("*.csv"):
        b = leaked_names(p.read_text(encoding="utf-8"))
        if b:
            bad.append((p.name, b))
    if bad:
        raise RuntimeError(f"forwarder names leaked: {bad}")
    print("written to", OUT)
    print(
        summ[(summ["scope"].str.startswith("K5 arche")) & (~summ["key"].str.startswith("dstar"))][
            ["country", "key", "base", "sens_low", "sens_high", "fid_low", "fid_high", "stat_low", "stat_high"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
