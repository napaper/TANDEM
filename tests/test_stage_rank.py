"""Stage 4 Rank (tandem rank, D185): closed-form cost arithmetic by hand at WACC 0, break-even, and a full run on
the example depot against the plan's own class screen and order. Fast, no solver."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tandem.depots import resolve
from tandem.rank import screen as rk
from tandem.variants import load_config, resolve_chain

ROOT = Path(__file__).resolve().parents[1]


def _prices(wacc=0.0):
    return rk.StagePrices(
        year=2030,
        stage_years=5,
        wacc=wacc,
        country="DE",
        battery_wh=500_000.0,
        battery_eur_per_wh=0.2,
        glider_eur=140_000.0,
        charger_eur=20_000.0,
        bet_ls_years=8,
        mntex_fix_eur_per_year=500.0,
        mntex_spec_eur_per_wh_year=0.0,
        opex_dist_eur_per_km=0.15,
        grid_energy_eur_per_wh=0.0001,
        public_dc_eur_per_wh=0.0005,
    )


def _model(wacc=0.0, toll=(0.3, 0.1, 0.0, 0.0), quota=1000.0):
    return rk.CostModel(
        prices=_prices(wacc),
        diesel_rate_eur_per_km=0.5,
        diesel_maintenance_eur_per_year=0.0,
        diesel_maintenance_eur_per_km=0.2,
        icet_capex_eur=160_000.0,
        icet_ls_years=8,
        toll_rates=toll,
        ghg_quota_eur_per_bet_year=quota,
        grid_wh_per_vehicle_wh=1.2,
    )


class TestArithmetic:
    def test_hand_values_at_wacc_zero(self):
        # WACC 0: annuity = 5 years. Capital over a 5-year stage with ls 8: price x (1 - 3/8) / 5 = price / 8 per year.
        t = _model().terms(km=100_000.0, energy_kwh=110_000.0, tolled_share=0.5)
        bet_price = 0.2 * 500_000 + 140_000 + 20_000
        assert t["bet_capital_eur_per_year"] == pytest.approx(bet_price / 8)
        assert t["bet_operation_eur_per_year"] == pytest.approx(500 + 0.15 * 100_000 + 110_000 * 1.2 * 0.1)
        assert t["diesel_cost_eur_per_year"] == pytest.approx((0.5 + 0.2) * 100_000 + 160_000 / 8)
        assert t["toll_saving_eur_per_year"] == pytest.approx(100_000 * 0.5 * (0.3 - 0.1))
        assert t["ghg_quota_eur_per_year"] == pytest.approx(1000.0)
        expected = (bet_price / 8 + 500 + 15_000 + 13_200) - 90_000 - 10_000 - 1000
        assert t["cost_difference_eur_per_year"] == pytest.approx(expected)

    def test_linear_in_km_and_break_even(self):
        m = _model(wacc=0.0637)
        a, b, be = m.line(80_000.0, 90_000.0, 0.6)
        at = m.terms(120_000.0, 135_000.0, 0.6)["cost_difference_eur_per_year"]  # same kWh/km
        assert at == pytest.approx(a + b * 120_000.0)
        assert m.terms(be, be * 90_000 / 80_000, 0.6)["cost_difference_eur_per_year"] == pytest.approx(0.0, abs=1e-6)

    def test_toll_and_quota_off(self):
        t = _model(toll=None, quota=0.0).terms(50_000.0, 55_000.0, 0.9)
        assert t["toll_saving_eur_per_year"] == 0.0 and t["ghg_quota_eur_per_year"] == 0.0

    @pytest.mark.parametrize(
        "a,b,expected", [(1000.0, -0.1, 10_000.0), (-5.0, -0.1, 0.0), (1000.0, 0.1, float("nan")), (0.0, 0.0, 0.0)]
    )
    def test_break_even_cases(self, a, b, expected):
        got = rk.break_even(a, b)
        assert (got != got) if expected != expected else got == pytest.approx(expected)


@pytest.fixture(scope="module")
def rank_run(tmp_path_factory):
    depot = resolve("example")
    chain = resolve_chain(depot)
    out = tmp_path_factory.mktemp("rank")
    summ = rk.run_depot(depot, chain, depot.bev_log, 2025, out, ROOT)
    return depot, chain, summ, pd.read_csv(out / "ranking.csv"), out


class TestExampleDepot:
    def test_files_and_columns(self, rank_run):
        _, chain, summ, df, out = rank_run
        assert chain.name == "example_base"
        assert list(df.columns) == list(rk.RANKING_COLUMNS)
        assert (out / "cost_difference.svg").is_file() and (out / "cost_difference.png").is_file()
        on_disk = json.loads((out / "rank_summary.json").read_text(encoding="utf-8"))
        assert "plan stage" in on_disk["disclaimer"] and set(on_disk["approximations"]) == set(rk.APPROXIMATIONS)
        assert list(df["rank"]) == list(range(1, 7))

    def test_classes_are_the_plans(self, rank_run):
        """Same screen as the plan: compute_electrification_scores_optimizer_view on the effective template."""
        from tandem.plan.fleet_state import OptimizerVehiclePhysics, compute_electrification_scores_optimizer_view
        from tandem.plan.scenario_builder import ScenarioBuilder

        depot, chain, _, df, _ = rank_run
        cfg = load_config(chain)
        sb = ScenarioBuilder(chain.scenario, cfg)
        col = [c for c in sb.template.columns if c not in ("block", "key")][0]
        phys = OptimizerVehiclePhysics.from_template(sb.effective_template(col), col)
        scores = compute_electrification_scores_optimizer_view(
            depot.bev_log,
            6,
            phys,
            cfg.fleet_replacement.max_infeasible_day_frac,
            backup="strict",
            availability=cfg.demand_bev_log_availability,
        )
        by = df.set_index("truck")
        for s in scores:
            assert by.loc[s.vehicle_id, "electrification_class"] == s.electrification_class
        # examples/README.md: the long-haul pair needs public DC at the rest area, the others charge at the depot
        assert list(by.loc[["bev4", "bev5"], "electrification_class"]) == [2, 2]
        assert (by.loc[["bev4", "bev5"], "feasible_day_share_depot_only"] < 1).all()
        assert (by["feasible_day_share_with_public_dc"] == 1).all()

    def test_costs_follow_the_config(self, rank_run):
        _, chain, summ, df, _ = rank_run
        cfg = load_config(chain)
        p = summ["stage_prices"]
        assert summ["diesel_rates"]["fuel_eur_per_km"] == cfg.fleet_replacement.diesel_opex_trajectory[2025]
        assert summ["diesel_rates"]["icet_capex_eur"] == cfg.icet_costs.capex_for(2025)
        assert p["battery_eur_per_wh"] == pytest.approx(cfg.tech_costs["bev"].get_cost(2025))
        assert p["grid_energy_eur_per_wh"] == pytest.approx(cfg.electricity_price_trajectory["energy_eur_per_wh"][2025])
        assert summ["ghg_quota_eur_per_bet_year"] == cfg.ghg_quota.rate(2025)
        # the more a truck drives, the more it saves as a BET: cost difference falls with annual km in each class
        for _, sub in df.groupby("electrification_class"):
            s = sub.sort_values("annual_km")
            assert s["cost_difference_eur_per_year"].is_monotonic_decreasing

    def test_plan_order_is_the_plans_rule(self, rank_run):
        """Class 1 before class 2 (D37), then the highest D55 saving."""
        _, _, summ, df, _ = rank_run
        order = df.dropna(subset=["plan_order"]).sort_values("plan_order")
        assert list(order["electrification_class"]) == sorted(order["electrification_class"])
        assert summ["plan_order"] == list(order["truck"])

    def test_year_outside_stages_raises(self, rank_run, tmp_path):
        depot, chain, *_ = rank_run
        with pytest.raises(ValueError, match="no stage year"):
            rk.run_depot(depot, chain, depot.bev_log, 2027, tmp_path, ROOT, figures=False)


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="no variant"):
        resolve_chain(SimpleNamespace(name="nowhere", scenario=None))
