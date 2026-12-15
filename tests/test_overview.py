"""Run overview dashboard.html (src/tandem/reporting/overview.py, D187 redesign 2026-12-03)."""

import json
import re

from tandem.reporting import overview as ov
from tandem.reporting.dashboard import write_dashboard


def _stage(year, n_bet, n=3, tco=1e6):
    vehicles = [
        {
            "id": f"bev{i}",
            "class": 1,
            "in_scope": True,
            "powertrain": "bet" if i < n_bet else "icet",
            "annual_km": 50000.0,
        }
        for i in range(n)
    ]
    return {
        "status": "successful",
        "pv_size_total": 1e5,
        "ess_size_total": 2e4 + year,
        "grid_size_g2s": 6.3e5,
        "npc": tco,
        "npv": -tco,
        "npv_discounted": -0.6 * tco,
        "diesel_opex_discounted_eur": 0.3 * tco,
        "icet_capex_discounted_eur": 0.1 * tco,
        "toll_discounted_eur": 0.1 * tco,
        "ghg_quota_revenue_discounted_eur": 0.1 * tco,
        "npv_discounted_tco": -tco,
        "fleet_electrified": n_bet,
        "fleet_size": n,
        "vehicles": vehicles,
    }


def _run(root, name, stages, kpis=None):
    run = root / "runs" / name
    run.mkdir(parents=True)
    (run / "multi_stage_results.json").write_text(json.dumps(stages), encoding="utf-8")
    manifest = {
        "run_id": f"2026-12-03_{name}_illustrative_abc",
        "run": {"name": name},
        "solver": "highs",
        "inputs": {"scenario": {"path": "examples/example_depot/scenarios/base.csv"}},
        "parameters": {"stages": [int(y) for y in stages]},
        "kpis": kpis or {},
    }
    (run / "manifest.yaml").write_text(json.dumps(manifest), encoding="utf-8")
    return run


def test_cost_parts_add_up_to_the_stage_tco():
    c = ov.stage_costs(_stage(2025, 1))
    assert abs(c["system"] + c["diesel"] + c["toll"] + c["quota"] - c["tco"]) < 1e-6
    assert c["quota"] < 0 < c["system"]


def test_axis_ticks_are_round():
    lo, hi, ticks = ov._axis(0.0, 2.38)
    assert lo == 0 and hi == 3 and ticks == [0, 1, 2, 3]
    lo, hi, ticks = ov._axis(-0.12, 2.38)
    assert -0.2 < lo < 0 and ticks[0] == 0


def test_page_is_self_contained_and_compares_with_the_diesel_twin(tmp_path):
    years = (2025, 2030)
    base = _run(
        tmp_path,
        "example_base",
        {str(y): _stage(y, 1 + i) for i, y in enumerate(years)},
        {"co2_ttw_grid_project_t": 800.0},
    )
    _run(
        tmp_path,
        "example_diesel_only",
        {str(y): _stage(y, 0, tco=1.5e6) for y in years},
        {"co2_ttw_grid_project_t": 1000.0},
    )
    assert ov.find_diesel_twin(base, {"run": {"name": "example_base"}}).name == "example_diesel_only"
    page = ov.build_overview(base, depot="example", outputs_root=tmp_path / "outputs")
    assert page.startswith("<!doctype html>")
    assert not re.search(r"<link\b|<script\s[^>]*src=|https?://", page)
    assert "plotly" not in page.lower()
    assert "Example depot (synthetic, not citable)" in page and "Synthetic example." in page
    assert "−1.00" in page  # 2.0 M EUR path against 3.0 M EUR diesel
    assert "0.2<small>kt CO2</small>" in page  # 1000 t minus 800 t
    assert "report.html" in page
    assert len(page) < 100_000
    for bad in ("·", "—", "–", ";</p>"):
        assert bad not in page.split("<style>")[0] + page.split("</style>")[1].split("<script>")[0]


def test_run_without_results_still_builds(tmp_path):
    run = _run(tmp_path, "empty_base", {})
    assert "No stage results in this run" in ov.build_overview(run, depot="example")


def test_diesel_run_refreshes_the_overview_of_its_base_run(tmp_path):
    """The quickstart writes example_base before example_diesel_only exists. Once the twin is written, the base
    overview must show the comparison (public repo test 2026-12-04)."""
    years = (2025, 2030)
    base = _run(tmp_path, "example_base", {str(y): _stage(y, 1) for y in years})
    write_dashboard(base, depot="example", outputs_root=tmp_path / "outputs")
    assert "Diesel twin not found" in (base / "dashboard.html").read_text(encoding="utf-8")
    twin = _run(tmp_path, "example_diesel_only", {str(y): _stage(y, 0, tco=1.5e6) for y in years})
    write_dashboard(twin, depot="example", outputs_root=tmp_path / "outputs")
    page = (base / "dashboard.html").read_text(encoding="utf-8")
    assert "Diesel twin not found" not in page and "−1.00" in page
    assert ov.refresh_base_twin(base) is None  # a base run refreshes nothing


def test_write_dashboard_writes_overview_and_report(tmp_path):
    years = (2025, 2030)
    run = _run(tmp_path, "x_base", {str(y): _stage(y, 1) for y in years})
    out = write_dashboard(run, depot="example", outputs_root=tmp_path / "outputs")
    assert out.name == "dashboard.html" and (run / "report.html").is_file()
    assert "TANDEM run overview" in out.read_text(encoding="utf-8")
