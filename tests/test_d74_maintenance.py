"""D74 (b), decided by Anna 2026-10-27: vehicle maintenance per km for diesel and BET.

configs/base.yaml block `vehicle_maintenance` (mode per_km, diesel 0.219 and BET 0.157 EUR2025/km,
Basma et al. 2021 Tab. 8 x 1.182, Anna 2026-10-27), configs/sensitivity/maintenance_lump_sum.yaml restores the v2.1
accounting (diesel 18,350 EUR per truck and year, BET the template's bev,opex_spec_dist).

Checks:
1. Config: base carries Anna's values, a TODO(param) rate is refused by every run (check_runnable, the optimizer).
2. Lump sum: the diesel term is bit for bit the v2.1 formula, the template's BET rate stays.
3. Per km: diesel maintenance = km x rate, discounted at year end like fuel and like the
   BET's opex_spec_dist; the BET rate reaches bev,opex_spec_dist of the stage scenario.
4. No second source: a scenario override of bev,opex_spec_dist with per_km raises.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tandem.plan.config_loader import (
    TODO_PARAM,
    MultiStageConfig,
    VehicleMaintenanceConfig,
)
from tandem.plan.diesel_opex import (
    acc_discount_factor,
    diesel_opex_for_stage,
    diesel_opex_split_present_value,
    diesel_savings_by_vehicle,
    diesel_terms_by_vehicle,
)
from tandem.plan.fleet_state import BET, ICET
from tandem.plan.scenario_builder import ScenarioBuilder

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/base.yaml"
DEPOT_A = REPO / "configs/depots/depot_a.yaml"
LUMP = REPO / "configs/sensitivity/maintenance_lump_sum.yaml"


def _chain(tmp_path, *extra, inline=None):
    chain = [str(BASE), str(DEPOT_A)] + [str(p) for p in extra]
    if inline is not None:
        p = tmp_path / "inline.yaml"
        p.write_text(yaml.safe_dump(inline), encoding="utf-8")
        chain.append(str(p))
    return MultiStageConfig.from_yaml_chain(chain)


# --- 1. config ------------------------------------------------------------------------------


class TestConfig:
    def test_base_is_per_km_with_annas_values(self, tmp_path):
        """D74 addendum 2026-10-27, docs/parameters_matrix.csv: diesel 0.219, BET 0.157 EUR2025/km."""
        raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))["vehicle_maintenance"]
        assert raw == {"mode": "per_km", "diesel_eur_per_km": 0.219, "bet_eur_per_km": 0.157}
        cfg = _chain(tmp_path)
        assert cfg.vehicle_maintenance.todo_keys() == []
        assert cfg.vehicle_maintenance.diesel_rate_eur_per_km() == 0.219
        assert cfg.vehicle_maintenance.bet_opex_spec_dist() == 0.157

    def _todo_chain(self, tmp_path):
        return _chain(
            tmp_path, inline={"vehicle_maintenance": {"diesel_eur_per_km": TODO_PARAM, "bet_eur_per_km": TODO_PARAM}}
        )

    def test_run_with_todo_is_refused_at_config_check(self, tmp_path):
        cfg = self._todo_chain(tmp_path)
        assert cfg.vehicle_maintenance.todo_keys() == [
            "vehicle_maintenance.diesel_eur_per_km",
            "vehicle_maintenance.bet_eur_per_km",
        ]
        with pytest.raises(ValueError, match="TODO"):
            cfg.check_runnable()
        with pytest.raises(ValueError, match="TODO"):
            cfg.vehicle_maintenance.diesel_rate_eur_per_km()
        with pytest.raises(ValueError, match="TODO"):
            cfg.vehicle_maintenance.bet_opex_spec_dist()

    def test_optimizer_refuses_todo_before_anything_is_written(self, tmp_path):
        from tandem.plan.sequential_optimizer import SequentialStageOptimizer

        cfg = self._todo_chain(tmp_path)
        out = tmp_path / "run"
        with pytest.raises(ValueError, match="TODO"):
            SequentialStageOptimizer(cfg, tmp_path / "missing.csv", out)
        assert not out.exists()

    def test_lump_sum_sensitivity_is_runnable_and_reads_no_km_rate(self, tmp_path):
        cfg = _chain(tmp_path, LUMP)
        assert cfg.vehicle_maintenance == VehicleMaintenanceConfig(mode="lump_sum")
        cfg.vehicle_maintenance.check_runnable()
        assert cfg.vehicle_maintenance.diesel_eur_per_year(cfg.fleet_replacement) == 18350.0
        assert cfg.vehicle_maintenance.diesel_rate_eur_per_km() == 0.0
        assert cfg.vehicle_maintenance.bet_opex_spec_dist() is None
        assert yaml.safe_load(LUMP.read_text(encoding="utf-8")) == {"vehicle_maintenance": {"mode": "lump_sum"}}

    def test_config_without_block_is_the_v21_lump_sum(self):
        assert VehicleMaintenanceConfig.from_dict(None).mode == "lump_sum"

    def test_sourced_numbers_make_it_runnable(self, tmp_path):
        cfg = _chain(tmp_path, inline={"vehicle_maintenance": {"diesel_eur_per_km": 0.2, "bet_eur_per_km": 0.1}})
        cfg.vehicle_maintenance.check_runnable()
        assert cfg.vehicle_maintenance.diesel_eur_per_year(cfg.fleet_replacement) == 0.0
        assert cfg.vehicle_maintenance.diesel_rate_eur_per_km() == 0.2
        assert cfg.vehicle_maintenance.bet_opex_spec_dist() == 0.1

    @pytest.mark.parametrize(
        "bad",
        [
            {"mode": "per_year"},
            {"mode": "per_km", "diesel_eur_per_km": -0.1, "bet_eur_per_km": 0.1},
            {"mode": "per_km", "diesel_eur_per_km": "0.2", "bet_eur_per_km": 0.1},
            {"mode": "per_km", "bet_eur_per_km": 0.1},
            {"mode": "per_km", "diesel_eur_per_km": 0.2, "bet_eur_per_km": 0.1, "extra": 1},
        ],
    )
    def test_invalid_blocks_raise(self, bad):
        with pytest.raises(ValueError):
            VehicleMaintenanceConfig.from_dict(bad)

    def test_override_of_bet_rate_with_per_km_raises(self, tmp_path):
        with pytest.raises(ValueError, match="opex_spec_dist"):
            _chain(
                tmp_path,
                inline={
                    "vehicle_maintenance": {"diesel_eur_per_km": 0.2, "bet_eur_per_km": 0.1},
                    "scenario_overrides": [{"block": "bev", "key": "opex_spec_dist", "value": 0.2}],
                },
            )


# --- 2. and 3. diesel term ------------------------------------------------------------------

PLAN = {"bev0": ICET, "bev1": ICET, "bev2": BET}
KM = {"bev0": 50000.0, "bev1": 30000.0, "bev2": 40000.0}


def _v21_split(plan, km, rate, years, wacc, per_year):
    """The v2.1 body of diesel_opex_split_present_value, verbatim."""
    icet = [v for v, p in plan.items() if p == ICET]
    fuel = sum(km.get(v, 0.0) for v in icet) * rate
    maintenance = len(icet) * per_year
    return (
        fuel * acc_discount_factor(years, wacc, occurs_at_begin=False),
        maintenance * acc_discount_factor(years, wacc, occurs_at_begin=True),
    )


class TestDieselTerm:
    def test_lump_sum_is_bit_identical_to_v21(self):
        got = diesel_opex_split_present_value(PLAN, KM, 0.383, 5, 0.063725, 18350.0)
        assert got == _v21_split(PLAN, KM, 0.383, 5, 0.063725, 18350.0)
        assert diesel_opex_for_stage(PLAN, KM, 0.383, 5, 18350.0) == sum(
            (KM[v] * 0.383 + 18350.0) * 5 for v in ("bev0", "bev1")
        )

    def test_per_km_maintenance_is_km_times_rate_at_year_end(self):
        fuel, maint = diesel_opex_split_present_value(PLAN, KM, 0.383, 5, 0.063725, 0.0, maintenance_eur_per_km=0.2)
        assert maint == pytest.approx(80000.0 * 0.2 * acc_discount_factor(5, 0.063725, occurs_at_begin=False))
        assert fuel == _v21_split(PLAN, KM, 0.383, 5, 0.063725, 0.0)[0]
        assert diesel_opex_for_stage(PLAN, KM, 0.383, 5, maintenance_eur_per_km=0.2) == pytest.approx(
            80000.0 * (0.383 + 0.2) * 5
        )

    def test_both_forms_at_once_raise(self):
        with pytest.raises(ValueError, match="alternatives"):
            diesel_opex_split_present_value(PLAN, KM, 0.383, 5, 0.06, 18350.0, maintenance_eur_per_km=0.2)

    def test_per_vehicle_terms_and_savings_sum_to_the_stage(self):
        terms = diesel_terms_by_vehicle(PLAN, KM, 0.383, 5, 0.06, 0.9, maintenance_eur_per_km=0.2)
        fuel, maint = diesel_opex_split_present_value(PLAN, KM, 0.383, 5, 0.06, maintenance_eur_per_km=0.2)
        assert sum(t["diesel_maintenance_discounted_eur"] for t in terms.values()) == pytest.approx(maint * 0.9)
        savings = diesel_savings_by_vehicle(KM, 0.383, 5, 0.06, 0.9, maintenance_eur_per_km=0.2)
        assert savings["bev0"] > savings["bev2"] > savings["bev1"]  # per-km maintenance follows the km


# --- 3. BET rate into the stage scenario ----------------------------------------------------

COL = "s"
ROWS = [
    ("scenario", "prj_duration", "25"),
    ("scenario", "wacc", "0.05"),
    ("pv", "capex_spec", "0.9"),
    ("pv", "size_block_preexisting", "0"),
    ("ess", "capex_spec", "0.432"),
    ("ess", "size_storage_preexisting", "0"),
    ("ess", "crate_chg", "0.5"),
    ("ess", "crate_dis", "0.5"),  # D108 (5) scenario_paths
    ("grid", "capex_spec", "0"),
    ("grid", "co2_spec_g2s", "0.35"),
    ("grid", "opex_spec_peak", "0.18279"),
    ("grid", "peak_period", "year"),
    ("public", "opex_spec_g2s", "0.000134"),
    ("dem", "consumption_yrl", "1000000"),
    ("vehicles", "filename", "timeseries/bev_log"),
    ("bev", "num", "2"),
    ("bev", "capex_spec", "0.165"),
    ("bev", "pwr_chg_max", "50000"),
    ("bev", "capex_fix_charger", "25549"),
    ("bev", "mntex_fix_glider", "511"),
    ("bev", "capex_fix_glider", "138661"),  # D108 (2): scenario_paths writes this row, strict on a missing row
    ("bev", "opex_spec_ext_dc", "0.0005"),  # D125: scenario_paths writes this row, strict on a missing row
    ("bev", "opex_spec_dist", "0.13"),
    # v3.0 rows of the production templates (D73 d roof limit and feed-in price)
    ("pv", "size_block_max", "None"),
    ("pv_feedin", "opex_spec_s2g", "-0.00006"),
]


def _stage_rows(tmp_path, cfg):
    path = tmp_path / "depot" / "scenarios" / "base.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ROWS, columns=["block", "key", COL]).to_csv(path, index=False)
    cfg.stage_scenarios_dir = tmp_path / "stages"
    cfg.stage_scenarios_dir.mkdir(parents=True, exist_ok=True)
    builder = ScenarioBuilder(path, cfg)
    out = builder.create_stage_scenario(2030, tmp_path / "s.csv", scenario_column=COL)
    df = pd.read_csv(out, dtype=object, keep_default_na=False)
    eff = builder.effective_template(COL)
    return (
        {(b, k): v for b, k, v in zip(df["block"], df["key"], df[COL])},
        {(b, k): v for b, k, v in zip(eff["block"], eff["key"], eff[COL])},
    )


class TestBetRate:
    def test_lump_sum_keeps_the_template_rate(self, tmp_path):
        stage, eff = _stage_rows(tmp_path, _chain(tmp_path, LUMP))
        assert stage[("bev", "opex_spec_dist")] == "0.13"
        assert eff[("bev", "opex_spec_dist")] == "0.13"

    def test_per_km_writes_the_config_rate(self, tmp_path):
        cfg = _chain(tmp_path, inline={"vehicle_maintenance": {"diesel_eur_per_km": 0.2, "bet_eur_per_km": 0.11}})
        stage, eff = _stage_rows(tmp_path, cfg)
        assert float(stage[("bev", "opex_spec_dist")]) == 0.11
        assert float(eff[("bev", "opex_spec_dist")]) == 0.11

    def test_per_km_with_todo_does_not_build_a_stage(self, tmp_path):
        with pytest.raises(ValueError, match="TODO"):
            _stage_rows(
                tmp_path,
                _chain(
                    tmp_path,
                    inline={"vehicle_maintenance": {"diesel_eur_per_km": TODO_PARAM, "bet_eur_per_km": TODO_PARAM}},
                ),
            )
