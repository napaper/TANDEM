"""D54: analysis/tco_comparison.py on synthetic run folders.

The script compares a depot's base run with its diesel-only counterfactual. It must
1. sum the TCO (REVOL-E-TION NPV plus diesel operating cost plus ICET capital) per run and
   report the difference in EUR and percent,
2. split each stage into the cost items, read from the REVOL-E-TION summaries, and check that
   the REVOL-E-TION items add up to the stage NPV,
3. refuse runs with another model_version, another git_sha, another depot, a counterfactual that
   is not the base chain plus configs/scenarios/diesel_only.yaml, a counterfactual with any BET,
   or runs without the D54 fields (provenance rule 1),
4. write a CSV and a short Markdown summary that names both run IDs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WACC = 0.05
YEARS = (2025, 2030)


def _module():
    import sys

    spec = importlib.util.spec_from_file_location("tco_comparison", REPO / "analysis/tco_comparison.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module while the class is built
    spec.loader.exec_module(mod)
    return mod


def _df(year):
    return 1.0 / (1.0 + WACC) ** (year - YEARS[0])


# Per stage, REVOL-E-TION items at the start of the stage (positive cost), the diesel items and
# the ICET capital already at the base year, as the optimizer writes them.
BASE = {
    2025: dict(
        bet_capex=300.0,
        depot_capex=200.0,
        energy=100.0,
        bet_opex=20.0,
        mntex=10.0,
        fuel=500.0,
        dmaint=100.0,
        icet=400.0,
        n_bet=1,
        n_icet=2,
    ),
    2030: dict(
        bet_capex=900.0,
        depot_capex=50.0,
        energy=150.0,
        bet_opex=60.0,
        mntex=20.0,
        fuel=0.0,
        dmaint=0.0,
        icet=0.0,
        n_bet=3,
        n_icet=0,
    ),
}
DIESEL = {
    2025: dict(
        bet_capex=0.0,
        depot_capex=150.0,
        energy=80.0,
        bet_opex=0.0,
        mntex=8.0,
        fuel=750.0,
        dmaint=150.0,
        icet=600.0,
        n_bet=0,
        n_icet=3,
    ),
    2030: dict(
        bet_capex=0.0,
        depot_capex=10.0,
        energy=70.0,
        bet_opex=0.0,
        mntex=8.0,
        fuel=700.0,
        dmaint=130.0,
        icet=500.0,
        n_bet=0,
        n_icet=3,
    ),
}


def _summary(path, v, with_vehicles):
    rows = [
        ("scenario", "npv", -(v["bet_capex"] + v["depot_capex"] + v["energy"] + v["bet_opex"] + v["mntex"])),
        ("scenario", "mntex_dis", v["mntex"]),
        ("pv", "capex_dis", v["depot_capex"] * 0.5),
        ("grid", "capex_dis", v["depot_capex"] * 0.3),
        ("ess", "capex_dis", v["depot_capex"] * 0.2),
        ("dem", "capex_dis", 0.0),
        ("core", "capex_dis", 0.0),
        ("grid", "opex_dis", v["energy"]),
    ]
    if with_vehicles:
        rows += [("vehicles", "capex_dis", v["bet_capex"]), ("vehicles", "opex_dis", v["bet_opex"])]
    pd.DataFrame(rows, columns=["block", "key", "stage"]).to_csv(path, index=False)


def _make_run(root, name, depot, data, chain, version="v1.1", sha="a" * 40, fields=True):
    folder = root / name
    stages = {}
    for year, v in data.items():
        rev = folder / "revoletion" / f"261020_1200{year % 100:02d}_scenario_stage_{year}"
        rev.mkdir(parents=True)
        _summary(rev / f"{rev.name}_summary.csv", v, with_vehicles=v["n_bet"] > 0)
        npv = -(v["bet_capex"] + v["depot_capex"] + v["energy"] + v["bet_opex"] + v["mntex"])
        npv_dis = npv * _df(year)
        stage = {
            "stage_year": year,
            "status": "successful",
            "npv": npv,
            "npv_discounted": npv_dis,
            "discount_factor": _df(year),
            "fleet_size": 3,
            "fleet_electrified": v["n_bet"],
            "diesel_icet_count": v["n_icet"],
            "result_dir": f"/vm/runs/x/revoletion/{rev.name}",
        }
        diesel = v["fuel"] + v["dmaint"]
        stage.update({"diesel_opex_discounted_eur": diesel, "npv_discounted_incl_diesel": npv_dis - diesel})
        if fields:
            stage.update(
                {
                    "diesel_fuel_discounted_eur": v["fuel"],
                    "diesel_maintenance_discounted_eur": v["dmaint"],
                    "icet_capex_discounted_eur": v["icet"],
                    "npv_discounted_tco": npv_dis - diesel - v["icet"],
                    "fleet_annual_km": 300_000.0,
                }
            )
        stages[str(year)] = stage
    (folder / "multi_stage_results.json").write_text(json.dumps(stages), encoding="utf-8")
    manifest = {
        "run_id": f"2026-10-20_{name}_{version}",
        "model_version": version,
        "git_sha": sha,
        "depot": depot,
        "status": "done",
        "config_path": ", ".join(f"/vm/tandem/{c}" for c in chain),
        "parameters": {"wacc": WACC, "stage_duration_years": 5},
    }
    (folder / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return folder


BASE_CHAIN = [
    "configs/base.yaml",
    "configs/depots/depot_a.yaml",
    "configs/sensitivity/co2_pathway_none.yaml",
    "configs/sensitivity/diesel_opex_ets2.yaml",
]
CF_CHAIN = BASE_CHAIN + ["configs/scenarios/diesel_only.yaml"]


@pytest.fixture
def runs(tmp_path):
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN)
    return base, cf


def _tco(data):
    total = 0.0
    for year, v in data.items():
        ret = v["bet_capex"] + v["depot_capex"] + v["energy"] + v["bet_opex"] + v["mntex"]
        total += ret * _df(year) + v["fuel"] + v["dmaint"] + v["icet"]
    return total


def test_totals_difference_and_percent(runs):
    mod = _module()
    result = mod.compare(*runs)
    assert result.base.tco_total == pytest.approx(_tco(BASE))
    assert result.counterfactual.tco_total == pytest.approx(_tco(DIESEL))
    saving = _tco(DIESEL) - _tco(BASE)
    assert result.saving_eur == pytest.approx(saving)
    assert result.saving_pct == pytest.approx(100.0 * saving / _tco(DIESEL))
    # The D41 figure without ICET capital is reported next to it.
    incl = sum(
        v["fuel"]
        + v["dmaint"]
        + (v["bet_capex"] + v["depot_capex"] + v["energy"] + v["bet_opex"] + v["mntex"]) * _df(y)
        for y, v in BASE.items()
    )
    assert result.base.incl_diesel_total == pytest.approx(incl)


def test_per_stage_breakdown_adds_up(runs):
    mod = _module()
    table = mod.compare(*runs).table
    row = table[(table["run"] == "base") & (table["stage_year"] == 2030)].iloc[0]
    assert row["bet_capex_eur"] == pytest.approx(900.0 * _df(2030))
    assert row["depot_capex_eur"] == pytest.approx(50.0 * _df(2030))
    assert row["energy_opex_eur"] == pytest.approx(150.0 * _df(2030))
    assert row["maintenance_fixed_eur"] == pytest.approx(20.0 * _df(2030))
    items = [
        "bet_capex_eur",
        "icet_capex_eur",
        "depot_capex_eur",
        "energy_opex_eur",
        "bet_operating_eur",
        "maintenance_fixed_eur",
        "diesel_fuel_eur",
        "diesel_maintenance_eur",
    ]
    for _, r in table.iterrows():
        assert sum(r[i] for i in items) == pytest.approx(r["tco_eur"])
    # Toll is not modelled in either run and is reported as such, never as zero cost.
    assert table["toll_eur"].isna().all()
    cf = table[(table["run"] == "diesel_only") & (table["stage_year"] == 2025)].iloc[0]
    assert cf["bet_capex_eur"] == 0.0 and cf["icet_capex_eur"] == pytest.approx(600.0)


def test_per_truck_per_km_and_break_even(runs):
    mod = _module()
    result = mod.compare(*runs)
    assert result.base.tco_per_truck == pytest.approx(_tco(BASE) / 3)
    assert result.base.km_discounted > 0
    assert result.base.tco_per_km == pytest.approx(_tco(BASE) / result.base.km_discounted)
    # Cumulative: 2025 base is cheaper already (synthetic numbers), so the break-even is 2025.
    cum_base = _tco({2025: BASE[2025]})
    cum_cf = _tco({2025: DIESEL[2025]})
    assert result.break_even_stage == (2025 if cum_base <= cum_cf else 2030)


def test_writes_csv_and_markdown_with_both_run_ids(runs, tmp_path):
    mod = _module()
    out = tmp_path / "out"
    csv_path, md_path = mod.write_outputs(mod.compare(*runs), out)
    assert pd.read_csv(csv_path, comment="#").shape[0] == 2 * len(YEARS)
    header = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.startswith("#")]
    assert any("EUR" in line for line in header)  # analysis/the project rules: unit and run ID in the header
    assert any("2026-10-20_depot_a_base_v1.1" in line for line in header)
    text = md_path.read_text(encoding="utf-8")
    assert "2026-10-20_depot_a_base_v1.1" in text
    assert "2026-10-20_depot_a_diesel_only_v1.1" in text
    assert "toll" in text
    # English report (pre-release review 2): no German report text left.
    for german in ("Maut", "Strategie", "Stufe", "Dieselflotte", "nicht modelliert", "davon", "Gegenfall"):
        assert german not in text, german


@pytest.mark.parametrize("change", [dict(version="v1.0"), dict(sha="b" * 40)])
def test_refuses_another_version_or_commit(tmp_path, change):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN, **change)
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


def test_refuses_dirty_or_missing_provenance(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN, sha="a" * 40 + "-dirty")
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN, sha="a" * 40 + "-dirty")
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


def test_refuses_another_depot(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_b_diesel_only", "depot_b", DIESEL, CF_CHAIN)
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


def test_refuses_a_counterfactual_that_is_not_base_plus_diesel_only(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(
        tmp_path,
        "depot_a_diesel_only",
        "depot_a",
        DIESEL,
        BASE_CHAIN + ["configs/sensitivity/wacc_high.yaml", "configs/scenarios/diesel_only.yaml"],
    )
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


def test_refuses_a_counterfactual_with_bet(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", BASE, CF_CHAIN)
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


def test_refuses_runs_without_the_d54_fields(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN, fields=False)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN, fields=False)
    with pytest.raises(mod.ProvenanceError):
        mod.compare(base, cf)


# --- D25: toll in both runs ------------------------------------------------------------------------


def _add_toll(folder, toll_by_year):
    path = folder / "multi_stage_results.json"
    stages = json.loads(path.read_text(encoding="utf-8"))
    for year, (diesel, bet) in toll_by_year.items():
        s = stages[str(year)]
        s.update(
            {"toll_diesel_discounted_eur": diesel, "toll_bet_discounted_eur": bet, "toll_discounted_eur": diesel + bet}
        )
        s["npv_discounted_tco"] -= diesel + bet
    path.write_text(json.dumps(stages), encoding="utf-8")


def test_toll_is_a_tco_item_in_both_runs(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN)
    _add_toll(base, {2025: (200.0, 0.0), 2030: (0.0, 90.0)})
    _add_toll(cf, {2025: (300.0, 0.0), 2030: (280.0, 0.0)})
    result = mod.compare(base, cf)
    assert result.base.tco_total == pytest.approx(_tco(BASE) + 290.0)
    assert result.counterfactual.tco_total == pytest.approx(_tco(DIESEL) + 580.0)
    table = result.table
    row = table[(table["run"] == "base") & (table["stage_year"] == 2030)].iloc[0]
    assert row["toll_bet_eur"] == 90.0 and row["toll_diesel_eur"] == 0.0 and row["toll_eur"] == 90.0
    _, md = mod.write_outputs(result, tmp_path / "out")
    assert "Toll included for diesel and BET" in md.read_text(encoding="utf-8")


def test_toll_in_one_run_only_is_refused(tmp_path):
    mod = _module()
    base = _make_run(tmp_path, "depot_a_base", "depot_a", BASE, BASE_CHAIN)
    cf = _make_run(tmp_path, "depot_a_diesel_only", "depot_a", DIESEL, CF_CHAIN)
    _add_toll(base, {2025: (200.0, 0.0), 2030: (0.0, 90.0)})
    with pytest.raises(mod.ProvenanceError, match="toll"):
        mod.compare(base, cf)
