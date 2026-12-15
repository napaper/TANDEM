"""D76 (a), decided by Anna 2026-10-27: the vintage correction D11 as a reported term.

PV, storage, grid (as before) plus BET battery (bev,capex_spec) and charge point
(bev,capex_fix_charger), whose prices fall since D46 and D44 A6. Per stage
vintage_correction_discounted_eur and npv_discounted_tco_vintage, manifest totals. The
optimisation is unchanged (nothing here is written into a stage scenario).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tandem.plan import vintage
from tandem.plan.fleet_state import BET, FleetState, VehicleScore, forced_electrification_target
from tandem.plan.manifest import kpis_from_stage_results
from tandem.plan.sequential_optimizer import SequentialStageOptimizer

REPO = Path(__file__).resolve().parents[1]
YEARS = [2025, 2030, 2035]
BAT = {2025: 0.165, 2030: 0.12, 2035: 0.10}
CHG = {2025: 25549.0, 2030: 22000.0, 2035: 20000.0}


def _prices(flat=False):
    return {
        y: {
            "pv": 1.0,
            "ess": 0.5,
            "grid": 0.28,
            "bev_battery": BAT[2025] if flat else BAT[y],
            "bev_charger": CHG[2025] if flat else CHG[y],
        }
        for y in YEARS
    }


class TestModule:
    def test_docstring_no_longer_calls_battery_and_charger_flat(self):
        doc = vintage.__doc__
        assert "battery, glider and charger are flat" not in doc.replace("\n", " ")
        assert "D76" in doc

    def test_falling_battery_and_charger_cost_more_on_the_vintage_basis(self):
        v = vintage.build_bet_vintages({2025: 2, 2030: 0, 2035: 0}, _prices(), 572000.0, 8.0)
        assert [x.component for x in v] == ["bev_battery", "bev_charger"]
        c = vintage.compute_vintage_correction(v, YEARS, _prices(), 2025, 0.06, 5.0)
        # on the books 2025 and 2030 (2025 + 8 = 2033), not 2035 (renewed at the current price)
        share = 1 - 3 / 8 * 1.06**-5  # capex_dis share at wacc 0.06 (D154 2), 5 / 8 before
        exp_2030 = (2 * 572000.0 * (BAT[2025] - BAT[2030]) + 2 * (CHG[2025] - CHG[2030])) * share / 1.06**5
        assert c.by_stage == pytest.approx({2025: 0.0, 2030: exp_2030, 2035: 0.0})
        assert c.delta_discounted_eur == pytest.approx(sum(c.by_stage.values()))
        assert c.delta_discounted_eur > 0

    def test_flat_prices_give_zero(self):
        v = vintage.build_bet_vintages({2025: 3}, _prices(flat=True), 572000.0, 8.0)
        assert (
            vintage.compute_vintage_correction(v, YEARS, _prices(flat=True), 2025, 0.06, 5.0).delta_discounted_eur
            == 0.0
        )

    def test_missing_price_raises(self):
        prices = _prices()
        del prices[2030]["bev_charger"]
        with pytest.raises(ValueError, match="bev_charger"):
            vintage.build_bet_vintages({2030: 1}, prices, 572000.0, 8.0)

    def test_old_behaviour_without_retirement_kept_as_default(self):
        v = vintage.build_capacity_vintages(
            {2025: {"ess_size_invest": 10.0}}, _prices(), {"ess": 10.0}, components=("ess",)
        )
        assert v[0].retire_year is None
        v = vintage.build_capacity_vintages(
            {2025: {"ess_size_invest": 10.0}}, _prices(), {"ess": 10.0}, components=("ess",), retire_after_lifespan=True
        )
        assert v[0].retire_year == 2035 and not v[0].on_books(2035)


def _scores(n):
    return [
        VehicleScore(
            vehicle_id=f"bev{i}",
            range_feasible_day_frac=1.0,
            charge_feasible_day_frac=1.0,
            infeasible_day_frac=0.0,
            excluded=False,
            range_margin=1.0,
            charge_margin=1.0,
            electrification_class=1,
        )
        for i in range(n)
    ]


class TestPurchases:
    def test_new_and_renewed_bet_are_purchases(self):
        state = FleetState(_scores(4), 2, 2)
        for k in range(5):
            state.advance_stage(k, forced_electrification_target(k, 5, 4))
        assert state.bet_purchases[0] == ["bev0"]  # C3 target of stage 1
        assert state.bet_purchases[1] == ["bev1", "bev2", "bev3"]  # aged out into BET
        assert state.bet_purchases[2] == ["bev0"]  # renewal after 2 stages
        assert state.bet_purchases[3] == ["bev1", "bev2", "bev3"]
        assert all(p == BET for p in state.history[4].values())


class TestOptimizerWiring:
    def _optimizer(self, tmp_path):
        stages_dir = tmp_path / "stages"
        stages_dir.mkdir()
        for y in YEARS:
            rows = [
                ("pv", "capex_spec", 1.0),
                ("pv", "ls", 30),
                ("ess", "capex_spec", 0.5),
                ("ess", "ls", 15),
                ("grid", "capex_spec", 0.28),
                ("grid", "ls", 25),
                ("bev", "capex_spec", BAT[y]),
                ("bev", "capex_fix_charger", CHG[y]),
                ("bev", "ls", 8),
                ("bev", "size_storage_preexisting", 572000),
            ]
            pd.DataFrame(rows, columns=["block", "key", "s"]).to_csv(
                stages_dir / f"scenario_stage_{y}.csv", index=False
            )
        opt = SequentialStageOptimizer.__new__(SequentialStageOptimizer)
        opt.config = SimpleNamespace(stages=YEARS, wacc=0.06, stage_duration_years=5, stage_scenarios_dir=stages_dir)
        opt.output_dir = tmp_path
        opt.fleet_state = SimpleNamespace(bet_purchases={0: ["bev0", "bev1"], 1: [], 2: []})
        opt.stage_results = {
            y: {"pv_size_invest": 0, "ess_size_invest": 0, "grid_size_g2s_invest": 0, "npv_discounted_tco": -1.0e6}
            for y in YEARS
        }
        return opt

    def test_stage_fields_json_and_corrected_tco(self, tmp_path):
        opt = self._optimizer(tmp_path)
        out = opt._apply_vintage_correction()
        delta = out["delta_discounted_eur"]
        assert delta > 0
        assert sum(opt.stage_results[y]["vintage_correction_discounted_eur"] for y in YEARS) == pytest.approx(delta)
        s = opt.stage_results[2030]
        assert s["npv_discounted_tco_vintage"] == s["npv_discounted_tco"] - s["vintage_correction_discounted_eur"]
        assert json.loads((tmp_path / "vintage_correction.json").read_text())["bet_purchases_by_stage"]["2025"] == 2
        k = kpis_from_stage_results({y: {**opt.stage_results[y], "stage_year": y} for y in YEARS})
        assert k["vintage_correction_total_discounted_eur"] == pytest.approx(delta)
        assert k["npv_total_discounted_tco_vintage_eur"] == pytest.approx(-3.0e6 - delta)

    def test_missing_price_row_raises(self, tmp_path):
        opt = self._optimizer(tmp_path)
        p = opt.config.stage_scenarios_dir / "scenario_stage_2030.csv"
        df = pd.read_csv(p)
        df[df["key"] != "capex_fix_charger"].to_csv(p, index=False)
        with pytest.raises(ValueError, match="capex_fix_charger"):
            opt._apply_vintage_correction()

    def test_schema_defines_the_terms(self):
        props = json.loads((REPO / "docs/manifest.schema.json").read_text(encoding="utf-8"))["properties"]["kpis"][
            "properties"
        ]
        assert props["vintage_correction_total_discounted_eur"]["description"]
        assert props["npv_total_discounted_tco_vintage_eur"]["description"]
