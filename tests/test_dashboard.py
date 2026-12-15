"""
Tests for the post-run dashboard and its plausibility checks.

The failure mode worth guarding is not a wrong pixel, it is a green tick over
data that was never there. So most of these tests feed deliberately broken or
missing data and require the checks to say FAIL or n/a rather than pass.
"""

import json
from pathlib import Path

import pytest

from tandem.reporting import stages as stage_sections
from tandem.reporting.checks import (
    Status,
    check_all_stages_successful,
    check_capacity_monotonic,
    check_co2_limit,
    check_energy_flows,
    check_sign_conventions,
    check_stage_count,
    run_all_checks,
    summarise,
)
from tandem.reporting.dashboard import build_html, load_run, stage_wall_seconds, write_dashboard
from tandem.reporting.interactive import _collect_sens

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPOT_A = REPO_ROOT / "runs" / "_test" / "depot_a_golden_2026-09-02"


def stage(**overrides):
    base = {
        "status": "successful",
        "pv_size_total": 1_000_000.0,
        "ess_size_total": 500_000.0,
        "grid_size_g2s": 630_000.0,
        "npc": 1_000.0,
        "npv": -1_000.0,
        "co2_sim_kg": 40_000.0,
        "co2_limit_kg": 45_000.0,
        "grid_import_sim_kwh": 100.0,
        "grid_export_sim_kwh": 5.0,
        "pv_generation_sim_kwh": 60.0,
    }
    base.update(overrides)
    return base


class TestCapacityMonotonicity:
    def test_growing_capacity_passes(self):
        stages = {"2025": stage(), "2030": stage(pv_size_total=1_200_000.0)}
        pv = next(r for r in check_capacity_monotonic(stages) if "PV" in r.name)
        assert pv.status is Status.PASS

    def test_teardown_fails_invariant_2(self):
        stages = {"2025": stage(), "2030": stage(pv_size_total=800_000.0)}
        pv = next(r for r in check_capacity_monotonic(stages) if "PV" in r.name)
        assert pv.status is Status.FAIL
        assert "2025->2030" in pv.detail

    def test_missing_field_is_not_evaluable_rather_than_green(self):
        stages = {"2025": stage(pv_size_total=None), "2030": stage()}
        pv = next(r for r in check_capacity_monotonic(stages) if "PV" in r.name)
        assert pv.status is Status.SKIP


class TestCo2:
    def test_within_limit_passes_and_reports_slack(self):
        result = check_co2_limit({"2030": stage()})[0]
        assert result.status is Status.PASS
        assert "slack" in result.detail

    def test_exceeding_the_limit_fails(self):
        result = check_co2_limit({"2030": stage(co2_sim_kg=46_000.0)})[0]
        assert result.status is Status.FAIL

    def test_binding_exactly_on_the_limit_is_not_a_violation(self):
        result = check_co2_limit({"2030": stage(co2_sim_kg=45_000.0)})[0]
        assert result.status is Status.PASS

    def test_unconstrained_stage_is_skipped(self):
        """Stage 1 runs without a limit under emissions_auto_baseline."""
        result = check_co2_limit({"2025": stage(co2_limit_kg=None)})[0]
        assert result.status is Status.SKIP


class TestSignConventions:
    def test_matching_npc_and_npv_pass(self):
        assert check_sign_conventions({"2025": stage()})[0].status is Status.PASS

    def test_broken_identity_fails(self):
        result = check_sign_conventions({"2025": stage(npv=-2_000.0)})[0]
        assert result.status is Status.FAIL

    def test_negative_npc_fails_even_if_the_identity_holds(self):
        result = check_sign_conventions({"2025": stage(npc=-1_000.0, npv=1_000.0)})[0]
        assert result.status is Status.FAIL


class TestOtherChecks:
    def test_negative_energy_flow_fails(self):
        result = check_energy_flows({"2025": stage(grid_import_sim_kwh=-1.0)})[0]
        assert result.status is Status.FAIL

    def test_closed_balance_is_declared_not_evaluable(self):
        results = check_energy_flows({"2025": stage()})
        balance = next(r for r in results if r.name == "closed energy balance")
        assert balance.status is Status.SKIP
        assert "demand" in balance.detail

    def test_failed_stage_is_reported(self):
        assert check_all_stages_successful({"2025": stage(status="infeasible")}).status is Status.FAIL

    def test_missing_stage_against_config_fails(self):
        assert check_stage_count({"2025": stage()}, [2025, 2030]).status is Status.FAIL

    def test_no_configured_stages_is_skipped(self):
        assert check_stage_count({"2025": stage()}, None).status is Status.SKIP

    def test_summary_counts_each_status(self):
        stages = {"2025": stage(), "2030": stage(pv_size_total=800_000.0)}
        totals = summarise(run_all_checks(stages, [2025, 2030]))
        assert totals["fail"] >= 1
        assert set(totals) == {"pass", "fail", "skip"}


@pytest.mark.skipif(not DEPOT_A.is_dir(), reason="depot_a_base run not present")
class TestAgainstTheRealRun:
    def test_builds_self_contained_html(self):
        """Self-contained: no external stylesheet or script TAG in the document.

        Every assertion here compares small values on purpose. The page is about
        4.6 MB, and pytest explains a failed `"x" in page` by rendering the whole
        operand, which on a string that size does not finish. That is what hung
        this test, and with it the entire suite, from 2026-09-09 to 2026-09-28.
        The suite never reported a failure, it simply stopped, which is why the
        cause stayed unknown for three weeks.

        The assertion that failed was `"//cdn" not in page`. It was a false
        positive: the inlined Plotly bundle carries `https://cdn.plot.ly/` as the
        default value of its own topojsonURL option, and the same bundle carries
        map-tile attribution URLs for carto, maplibre and openstreetmap. None of
        those is a resource the document loads, they are string constants inside
        vendored JavaScript. A substring scan over an inlined bundle cannot tell
        a loaded URL from a string literal, so the tag-level checks below are the
        ones that carry the claim.
        """
        page = build_html(DEPOT_A)
        assert page.startswith("<!doctype html>")
        has_link_tag = "<link" in page
        has_script_src = "script src" in page
        has_inline_svg = "<svg" in page
        assert not has_link_tag, "document pulls in an external stylesheet"
        assert not has_script_src, "document pulls in an external script"
        assert has_inline_svg, "charts should be inline SVG"

    def test_real_run_passes_its_own_invariants(self):
        manifest, stages = load_run(DEPOT_A)
        results = run_all_checks(stages, (manifest.get("parameters") or {}).get("stages"))
        failures = [r for r in results if r.status is Status.FAIL]
        assert not failures, f"depot_a_base violates: {[(r.name, r.detail) for r in failures]}"

    def test_wall_time_is_derived_per_stage(self):
        wall = stage_wall_seconds(DEPOT_A)
        assert wall, "expected per-stage timings from the REVOL-E-TION logs"
        assert all(v is None or v > 0 for v in wall.values())

    def test_writes_the_file(self, tmp_path):
        page = write_dashboard(DEPOT_A)
        assert page.name == "dashboard.html" and page.stat().st_size > 10_000

    def test_missing_run_directory_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            write_dashboard(tmp_path / "does_not_exist")


# --------------------------------------------------------------------------- depot dashboard (D187)

PLOTLY = (REPO_ROOT / "src" / "tandem" / "reporting" / "assets" / "plotly.min.js").read_text(encoding="utf-8")


def _text(page: str) -> str:
    """The page without the vendored Plotly bundle, so string checks see only what the dashboard writes."""
    return page.replace(PLOTLY, "")


def _plan_run(root, name="example_base", scenario_path="D:\\repo\\examples\\example_depot\\scenarios\\base.csv"):
    run = root / "runs" / name
    run.mkdir(parents=True)
    stage = {
        "status": "successful",
        "pv_size_total": 1e5,
        "ess_size_total": 5e4,
        "grid_size_g2s": 6.3e5,
        "npc": 1000.0,
        "npv": -1000.0,
        "fleet_electrified": 2,
        "fleet_size": 3,
    }
    (run / "multi_stage_results.json").write_text(
        json.dumps({"stages": {"2025": stage, "2030": dict(stage, fleet_electrified=3)}}), encoding="utf-8"
    )
    manifest = {
        "run": {"name": "x"},
        "inputs": {"scenario": {"path": scenario_path}},
        "parameters": {"stages": [2025, 2030]},
    }
    (run / "manifest.yaml").write_text(json.dumps(manifest), encoding="utf-8")  # JSON is valid YAML
    return run


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _stage_outputs(outputs, depot="example"):
    base = outputs / depot
    _write(
        base / "prepare" / "prepare_report.json",
        json.dumps(
            {
                "observed_window": {
                    "start": "2025-03-03T00:00:00+01:00",
                    "end_exclusive": "2025-03-10T00:00:00+01:00",
                    "whole_weeks": 1,
                    "source": "depot.yaml observed_window",
                },
                "trucks": 2,
                "trips": 3,
                "km": 400.0,
                "sampling": {
                    "p5_s": 1.0,
                    "median_s": 1.0,
                    "p95_s": 2.0,
                    "share_above_max_gap": 0.001,
                    "max_gap_s": 30.0,
                },
                "gaps_in_trips": {"time_share_in_gaps": 0.0, "trips_with_gap": 0, "trips": 3},
                "per_truck": {
                    "1": {
                        "samples": 10,
                        "days_with_samples": 1,
                        "calendar_weeks_with_samples": 1,
                        "trips": 2,
                        "km": 300.0,
                        "km_source": {"odometer": 2, "gps": 0},
                        "stops_by_class": {"depot": 1, "site": 1},
                    },
                    "2": {
                        "samples": 5,
                        "days_with_samples": 1,
                        "calendar_weeks_with_samples": 1,
                        "trips": 1,
                        "km": 100.0,
                        "km_source": {"odometer": 0, "gps": 1},
                        "stops_by_class": {"depot": 1, "site": 0},
                    },
                },
            }
        ),
    )
    _write(
        base / "analyze" / "summary.json",
        json.dumps(
            {
                "meta": {"period_start": "2025-04-07", "period_end": "2025-04-14", "log_days": 7, "step_h": 0.25},
                "fleet": {
                    "trucks": 2,
                    "daily_km_mean": 200.0,
                    "daily_km_p90": 290.0,
                    "annual_km_mean": 50000.0,
                    "kwh_per_km": 1.1,
                    "depot_dwell_h_per_active_day_mean": 15.0,
                    "first_departure_median": "05:00",
                },
            }
        ),
    )
    _write(
        base / "analyze" / "per_truck.csv",
        "truck,vehicle_id,active_days,active_days_per_year,annual_km,daily_km_mean,daily_km_median,daily_km_p90,"
        "daily_km_max,daily_kwh_mean,kwh_per_km,first_departure_median_h,last_arrival_median_h,depot_dwell_h_mean,"
        "stops_away_per_active_day_mean,hours_at_stops_away_mean,tolled_share\n"
        "bev0,1,1,52,60000,300,300,300,300,330,1.1,5.25,13.5,14,0,0,0.5\n"
        "bev1,2,1,52,40000,100,100,100,100,110,1.1,6.0,12.0,16,0,0,\n",
    )
    _write(
        base / "analyze" / "per_day.csv",
        "truck,vehicle_id,date,active,km,kwh,depot_dwell_h,first_departure_h,last_arrival_h,stops_away,"
        "hours_at_stops_away\nbev0,1,2025-04-07,True,300,330,14,5.25,13.5,0,0\n"
        "bev1,2,2025-04-07,True,100,110,16,6.0,12.0,0,0\nbev1,2,2025-04-08,False,0,0,24,,,0,0\n",
    )
    _write(
        base / "electrify" / "electrify_report.json",
        json.dumps(
            {
                "energy": {
                    "gap_handling": "reject_trip",
                    "trips": 3,
                    "trips_model": 2,
                    "trips_fallback": 1,
                    "model_share_trips": 0.667,
                    "model_share_km": 0.75,
                    "fallback_reasons": {"gap": 1},
                    "fallback_kwh_per_km": 1.05,
                    "fleet_kwh_per_km": 1.1,
                    "per_vehicle_kwh_per_km": {"1": 1.12, "2": 1.05},
                },
                "period": {"sim_start": "2025-04-07", "sim_days": 7},
            }
        ),
    )
    _write(
        base / "electrify" / "trip_energy.csv",
        "trip,vehicle_id,start_time,stop_time,km,kwh,kwh_per_km,method,reason\n"
        "0,1,a,b,150,168,1.12,model,\n1,1,a,b,150,168,1.12,model,\n2,2,a,b,100,105,1.05,fallback,gap\n",
    )
    _write(
        base / "rank" / "ranking.csv",
        "rank,truck,vehicle_id,annual_km,annual_energy_kwh,electrification_class,in_scope,driving_days,"
        "feasible_day_share_depot_only,feasible_day_share_with_public_dc,cost_difference_eur_per_year,"
        "cost_difference_eur_per_km,break_even_km,plan_order\n"
        "1,bev0,1,60000,66000,1,True,5,1,1,-5000,-0.4,47500,2\n"
        "2,bev1,2,40000,44000,2,True,5,0,1,3000,-0.4,47500,1\n",
    )
    _write(
        base / "rank" / "rank_summary.json",
        json.dumps(
            {
                "meta": {"variant": "example_base", "year": 2025, "stage": "2025 to 2030", "wacc": 0.06},
                "disclaimer": "Screening only. The plan stage decides which truck switches when.",
                "approximations": {
                    "A1_energy": "energy at the grid price",
                    "A2_charger": "one charge point per BET",
                    "A3_timing": "new against new at the stage start",
                },
                "trucks": 2,
                "in_scope": 2,
                "class_counts": {"1": 1, "2": 1},
                "trucks_bet_cheaper": ["bev0"],
                "cost_difference_eur_per_year_total": -2000.0,
                "fleet_mean_line": {
                    "intercept_eur_per_year": 19000.0,
                    "slope_eur_per_km": -0.4,
                    "break_even_km": 47500.0,
                },
                "rank_order": ["bev0", "bev1"],
                "plan_order": ["bev1", "bev0"],
            }
        ),
    )


class TestDepotOfARun:
    def test_example_template_on_windows_path(self):
        assert (
            stage_sections.depot_from_scenario_path("D:\\x\\tandem\\examples\\example_depot\\scenarios\\base.csv")
            == "example"
        )

    def test_private_depot_on_vm_path(self):
        assert (
            stage_sections.depot_from_scenario_path(
                "/home/vm/tandem/data/processed/inputs/depot_q/scenarios/base_180d.csv"
            )
            == "depot_q"
        )

    def test_manifest_wins_over_the_folder_name(self, tmp_path):
        run = _plan_run(
            tmp_path, name="example_renamed", scenario_path="/srv/data/processed/inputs/depot_q/scenarios/base.csv"
        )
        manifest, _ = load_run(run)
        assert stage_sections.depot_for_run(run, manifest) == "depot_q"

    def test_variant_name_without_manifest(self, tmp_path):
        run = tmp_path / "example_diesel_only"
        run.mkdir()
        assert stage_sections.depot_for_run(run, {}) == "example"

    def test_unknown_run_gives_none(self, tmp_path):
        run = tmp_path / "zz_no_such_depot_run"
        run.mkdir()
        assert stage_sections.depot_for_run(run, {}) is None

    def test_example_label_and_passed_label(self):
        assert stage_sections.depot_label("example") == "Example depot (synthetic, not citable)"
        assert stage_sections.depot_label("depot_q") == "depot_q"
        assert stage_sections.depot_label("depot_q", "Depot Q") == "Depot Q"


class TestDepotDashboard:
    def test_all_stages_shown_in_method_order(self, tmp_path):
        run = _plan_run(tmp_path)
        _stage_outputs(tmp_path / "outputs")
        page = _text(build_html(run, outputs_root=tmp_path / "outputs"))
        positions = []
        for _, key, _ in stage_sections.STAGE_ORDER:
            marker = f"id='stage-{key}'" if f"id='stage-{key}'" in page else f'id="stage-{key}"'
            positions.append(page.index(marker))
        assert positions == sorted(positions)
        assert "Not run yet" not in page
        assert "could not be read" not in page
        assert "Example depot (synthetic, not citable)" in page
        for div in ("st1_km", "st1_stops", "st2_annual", "st2_daily", "st3_vehicle", "st3_trips", "st4_scatter"):
            assert f"id='{div}'" in page, div
        assert "A1" in page and "A3" in page and "Screening only." in page
        assert "Plan order" in page

    def test_missing_stages_show_the_command(self, tmp_path):
        run = _plan_run(tmp_path)
        page = _text(build_html(run, outputs_root=tmp_path / "outputs"))
        for stage in ("prepare", "analyze", "electrify", "rank"):
            assert f"Not run yet: <code>tandem {stage} --depot example</code>" in page, stage
        assert "tandem scale" in page

    def test_unidentified_depot_asks_for_it(self, tmp_path):
        run = _plan_run(tmp_path, name="zz_run", scenario_path="/elsewhere/base.csv")
        page = _text(build_html(run, outputs_root=tmp_path / "outputs"))
        assert "--depot &lt;name&gt;" in page

    def test_broken_stage_file_does_not_break_the_page(self, tmp_path):
        run = _plan_run(tmp_path)
        _stage_outputs(tmp_path / "outputs")
        (tmp_path / "outputs" / "example" / "electrify" / "electrify_report.json").write_text("{", encoding="utf-8")
        page = _text(build_html(run, outputs_root=tmp_path / "outputs"))
        assert "could not be read" in page
        assert "id='st4_scatter'" in page

    def test_self_contained_and_clean_text(self, tmp_path):
        run = _plan_run(tmp_path)
        _stage_outputs(tmp_path / "outputs")
        full = build_html(run, outputs_root=tmp_path / "outputs")
        assert full.count(PLOTLY) == 1, "Plotly must be inlined exactly once"
        page = _text(full)
        has_external = "<link" in page or "script src" in page
        assert not has_external
        bad_chars = [c for c in ("\u00b7", "\u2014", "&mdash;") if c in page]
        assert not bad_chars
        names = [n for n in ("Depot A", "Depot B") if n in page]
        assert not names
        assert len(page) < 400_000

    def test_run_without_results_still_builds(self, tmp_path):
        run = tmp_path / "runs" / "example_base"
        run.mkdir(parents=True)
        page = _text(build_html(run, depot="example", outputs_root=tmp_path / "outputs"))
        assert "No stage results in this run" in page

    def test_cli_rebuilds_an_existing_run(self, tmp_path, capsys):
        from tandem.reporting.dashboard import main

        run = _plan_run(tmp_path)
        _stage_outputs(tmp_path / "outputs")
        main(["--run", str(run), "--outputs", str(tmp_path / "outputs"), "--label", "Depot Test"])
        assert (run / "dashboard.html").is_file()
        assert "Depot Test" in _text((run / "dashboard.html").read_text(encoding="utf-8"))
        assert "dashboard written" in capsys.readouterr().out

    def test_sensitivity_panels_only_take_runs_of_the_depot(self, tmp_path):
        for name, pv in (("example_base", 1000.0), ("otherdepot_base", 9e6)):
            d = tmp_path / name
            d.mkdir()
            (d / "multi_stage_results.json").write_text(json.dumps({"2025": {"pv_size_total": pv}}), encoding="utf-8")
        data = _collect_sens(tmp_path, "example")
        assert data["WACC"]["PV"]["base_no"][0] == 1.0
