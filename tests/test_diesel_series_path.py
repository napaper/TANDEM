"""Diesel cost path for the second series (D10 step 1, D15, D26), checked against the
365-day logs and the per-depot distance unit.

Before 2026-10-06 fleet_replacement.diesel_opex_in_objective was read only by
coupled_search, so a run_variant series (SequentialStageOptimizer) with
configs/sensitivity/diesel_opex_ets2.yaml carried no diesel cost at all, and
coupled_search read the 180-day log in metres. Real logs, skipped if absent.
"""
from pathlib import Path

import pytest

from tandem.plan.config_loader import MultiStageConfig

REPO = Path(__file__).resolve().parents[1]
DEPOTS = {
    "depot_a": ("configs/depots/depot_a.yaml", "data/processed/inputs/depot_a/scenarios/base_180d.csv"),
    "depot_b": ("configs/depots/depot_b_180d.yaml", "data/processed/inputs/depot_b/scenarios/base_180d.csv"),
}


def _optimizer(tmp_path, depot, diesel=True):
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    depot_cfg, scenario = DEPOTS[depot]
    chain = ["configs/base.yaml", depot_cfg, "configs/sensitivity/co2_pathway_none.yaml"]
    if diesel:
        chain.append("configs/sensitivity/diesel_opex_ets2.yaml")
    # D25: synthetic tolled shares, the real files of scripts/toll_share_from_db.py are not read
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in chain]
                                           + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")])
    return SequentialStageOptimizer(cfg, REPO / scenario, tmp_path / "run")


def _log_present(depot):
    return (REPO / DEPOTS[depot][1]).parent.parent.joinpath("timeseries", "bev_log_365d.csv").is_file()


@pytest.mark.parametrize("depot", ["depot_a", "depot_b"])
def test_series_path_costs_the_icet_trucks(tmp_path, depot):
    if not _log_present(depot):
        pytest.skip("365-day log not present")
    opt = _optimizer(tmp_path, depot)
    km = opt._annual_km
    assert len(km) == opt.fleet_state.fleet_size
    # km, not metres: a heavy truck drives some 10^4 to 10^5 km a year
    mean_km = sum(km.values()) / len(km)
    assert 10_000 < mean_km < 200_000
    opt.fleet_state.advance_stage(0, 1)
    out = opt._diesel_opex_for_stage(0, 2025, {"npv_discounted": -1.0e6})
    fr = opt.config.fleet_replacement
    icet = [v for v, p in opt.fleet_state.history[0].items() if p == "ICET"]
    # Maintenance as the run books it: per km since v3.0 (D74 b), lump sum per year in the
    # sensitivity configs/sensitivity/maintenance_lump_sum.yaml.
    per_year, per_km = opt._diesel_maintenance()
    expected = sum(km[v] * (fr.diesel_opex_trajectory[2025] + (per_km or 0.0)) + (per_year or 0.0)
                   for v in icet) * opt.config.stage_duration_years
    assert out["diesel_opex_eur"] == pytest.approx(expected)
    # Base year stage: only the discounting inside the stage applies (D41 b).
    from tandem.plan.diesel_opex import diesel_opex_for_stage_present_value
    pv = diesel_opex_for_stage_present_value(opt.fleet_state.history[0], km, fr.diesel_opex_trajectory[2025],
                                             opt.config.stage_duration_years, opt.config.wacc,
                                             per_year or 0.0, maintenance_eur_per_km=per_km)
    assert out["diesel_opex_discounted_eur"] == pytest.approx(pv)
    assert pv < expected
    assert out["diesel_icet_count"] == len(icet) == opt.fleet_state.fleet_size - 1
    assert out["npv_discounted_incl_diesel"] == pytest.approx(-1.0e6 - pv)
    later = opt._diesel_opex_for_stage(0, 2030, {})
    assert later["diesel_opex_rate_eur_per_km"] == fr.diesel_opex_trajectory[2030]
    assert later["diesel_opex_discounted_eur"] < later["diesel_opex_eur"]


def test_flag_off_adds_nothing(tmp_path):
    if not _log_present("depot_a"):
        pytest.skip("365-day log not present")
    opt = _optimizer(tmp_path, "depot_a", diesel=False)
    assert opt._annual_km is None


def test_coupled_search_reads_the_template_log_in_the_depot_unit(tmp_path):
    if not _log_present("depot_a"):
        pytest.skip("365-day log not present")
    from tandem.plan.coupled_search import SearchPaths, _annual_km_for_search
    from tandem.plan.diesel_opex import annual_km_from_bev_log

    km = _annual_km_for_search(SearchPaths(repo_root=REPO, run_dir=tmp_path / "search"), 365)
    direct = annual_km_from_bev_log(REPO / "data/processed/inputs/depot_a/timeseries/bev_log_365d.csv",
                                    18, 365, dist_unit="km")
    assert km == direct


class TestIntraStageDiscountingD41b:
    """D41 (b): the reported diesel cost is discounted inside the stage exactly like
    REVOL-E-TION discounts opex (end of year) and mntex (beginning of year)."""

    def test_matches_revoletion_acc_discount(self):
        from revoletion.economics.utils import OccursAt, acc_discount
        from tandem.plan.diesel_opex import diesel_opex_for_stage_present_value

        plan = {"bev0": "ICET", "bev1": "BET", "bev2": "ICET"}
        km = {"bev0": 50_000.0, "bev1": 80_000.0, "bev2": 30_000.0}
        rate, maint, wacc, years = 0.4, 18_350.0, 0.0637, 5
        pv = diesel_opex_for_stage_present_value(plan, km, rate, years, wacc, maint)
        expected = (acc_discount(80_000.0 * rate, years, wacc, OccursAt.END)
                    + acc_discount(2 * maint, years, wacc, OccursAt.BEGIN))
        assert pv == pytest.approx(expected, rel=1e-12)

    def test_zero_wacc_equals_undiscounted(self):
        from tandem.plan.diesel_opex import diesel_opex_for_stage, diesel_opex_for_stage_present_value

        plan = {"bev0": "ICET"}
        km = {"bev0": 10_000.0}
        assert diesel_opex_for_stage_present_value(plan, km, 0.3, 5, 0.0, 1000.0) == pytest.approx(
            diesel_opex_for_stage(plan, km, 0.3, 5, 1000.0))

    def test_fractional_stage_years_are_refused(self):
        from tandem.plan.diesel_opex import diesel_opex_for_stage_present_value

        with pytest.raises(ValueError):
            diesel_opex_for_stage_present_value({"bev0": "ICET"}, {}, 0.3, 4.5, 0.05)
