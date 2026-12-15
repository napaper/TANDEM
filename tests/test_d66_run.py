"""D66 / D85 / D87: the CLI helpers of the timing DP without a solver (settings, bands, LP plan,
projection, the depot's base chain)."""

import pytest
import yaml

from tests.d66_support import REPO, depot_trucks, num_stages
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.run import band_rule, depot_chain, load_settings, lp_plan, main, project_wall_time
from tandem.plan.timing.space import build_space


def test_settings_carry_the_d87_choices_and_the_d8_staffel():
    s = load_settings()
    assert s["tie_break"] == "annual_km_desc"  # D87 (2) b
    assert s["c3_floor_in_b"] is False  # D87 (3) a
    order = yaml.safe_load((REPO / "configs/checks/vehicle_order_check.yaml").read_text(encoding="utf-8"))
    order = order["vehicle_order_check"]
    assert s["markov_threshold_pct"] == order["gap_threshold_pct"]
    assert s["markov_threshold_eur"] == order["gap_threshold_eur"]


def test_settings_refuse_missing_and_unknown_keys(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"timing_dp": {"tie_break": "annual_km_desc"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_settings(p)


def test_band_labels():
    assert band_rule("quantile2") == BandRule.quantile(2)
    assert band_rule("per_truck") == BandRule.per_truck()
    assert band_rule("single") == BandRule.single()
    with pytest.raises(ValueError):
        band_rule("quantile")


@pytest.mark.parametrize("space,bands,lp", [("A", "quantile2", 227), ("B", "quantile2", 961), ("A", "per_truck", 2104)])
def test_lp_plan_matches_the_formulation(space, bands, lp):
    """The LP counts of the internal project notes (Depot A), with the D87 tie-break."""
    gs = build_groups(depot_trucks("depot_a"), band_rule(bands), tie_break="annual_km_desc")
    sp = build_space(gs, num_stages(), space, c3_floor_in_b=False)
    plan = lp_plan(sp, markov_extra=2, markov_max_pred=8, num_stages=num_stages())
    assert plan["lp_states"] == lp
    assert plan["lp_total_upper_bound"] == lp + 2 * num_stages() + plan["lp_markov_upper_bound"]
    assert plan["lp_markov_upper_bound"] <= 3 * 8 * (num_stages() - 1)


def test_projection_is_states_times_seconds():
    p = project_wall_time([2, 1], [10.0, 20.0], workers=2, contention=1.5)
    assert p["serial_hours"] == pytest.approx(40.0 / 3600)
    assert p["wall_hours"] == pytest.approx(40.0 * 1.5 / 2 / 3600)


def test_depot_chain_is_the_base_run():
    configs, scenario, variant = depot_chain("depot_a")
    assert variant == "depot_a_base"
    assert [c.relative_to(REPO).as_posix() for c in configs][:2] == ["configs/base.yaml", "configs/depots/depot_a.yaml"]
    assert scenario.relative_to(REPO).as_posix().startswith("data/")
    with pytest.raises(ValueError):
        depot_chain("nowhere")


def test_missing_scenario_stops_before_any_folder(tmp_path):
    out = tmp_path / "out"
    assert (
        main(
            [
                "--depot",
                "depot_a",
                "--space",
                "A",
                "--bands",
                "quantile2",
                "--out",
                str(out),
                "--scenario",
                str(tmp_path / "none.csv"),
                "--dry-run",
            ]
        )
        == 2
    )
    assert not out.exists()
