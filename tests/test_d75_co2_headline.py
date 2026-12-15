"""D75 (a), decided by Anna 2026-10-27: CO2 headline Tank-to-Wheel plus grid.

Terms per stage (tandem.plan.co2_accounting): depot grid import (the old co2_prj_kg), public
charging (BET public AC and DC energy x the stage's grid factor), diesel tailpipe (km on ICET x
the depot's factor, questionnaire consumption x 2.67 kg CO2e/l, configs/depots/), and the total. Manifest names
and definitions in docs/manifest.schema.json, co2_project_t keeps its old meaning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tandem.plan.co2_accounting import STAGE_CO2_FIELDS, stage_co2_terms
from tandem.plan.config_loader import TODO_PARAM, DieselTailpipeCo2Config, MultiStageConfig
from tandem.plan.manifest import kpis_from_stage_results, validate_manifest

REPO = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((REPO / "docs/manifest.schema.json").read_text(encoding="utf-8"))

VEHICLES = [
    {
        "id": "bev0",
        "powertrain": "bet",
        "annual_km": 60000.0,
        "ext_ac_kwh_per_year": 100.0,
        "ext_dc_kwh_per_year": 900.0,
    },
    {
        "id": "bev1",
        "powertrain": "icet",
        "annual_km": 50000.0,
        "ext_ac_kwh_per_year": None,
        "ext_dc_kwh_per_year": None,
    },
    {
        "id": "bev2",
        "powertrain": "icet",
        "annual_km": 30000.0,
        "ext_ac_kwh_per_year": None,
        "ext_dc_kwh_per_year": None,
    },
]
STAGE = {"status": "successful", "co2_prj_kg": 5000.0, "co2_spec_g2s_kg_per_kwh": 0.3}


class TestTerms:
    def test_each_term_and_the_total(self):
        t = stage_co2_terms(STAGE, VEHICLES, 5.0, tailpipe_kg_per_km=0.8)
        assert t["co2_depot_grid_prj_kg"] == 5000.0
        assert t["co2_public_charging_prj_kg"] == pytest.approx(1000.0 * 0.3 * 5)
        assert t["co2_diesel_tailpipe_prj_kg"] == pytest.approx(80000.0 * 0.8 * 5)
        assert t["co2_ttw_grid_prj_kg"] == pytest.approx(5000.0 + 1500.0 + 320000.0)

    def test_without_tailpipe_block_the_total_is_none_not_partial(self):
        t = stage_co2_terms(STAGE, VEHICLES, 5.0, tailpipe_kg_per_km=None)
        assert t["co2_diesel_tailpipe_prj_kg"] is None and t["co2_ttw_grid_prj_kg"] is None
        assert t["co2_public_charging_prj_kg"] == pytest.approx(1500.0)

    def test_failed_stage_is_none_everywhere(self):
        assert stage_co2_terms({"status": "infeasible"}, [], 5.0, 0.8) == {f: None for f in STAGE_CO2_FIELDS}

    def test_missing_inputs_raise_instead_of_zero(self):
        with pytest.raises(ValueError, match="public charging"):
            stage_co2_terms(STAGE, [{**VEHICLES[0], "ext_dc_kwh_per_year": None}], 5.0, 0.8)
        with pytest.raises(ValueError, match="annual km"):
            stage_co2_terms(STAGE, [{**VEHICLES[1], "annual_km": None}], 5.0, 0.8)
        with pytest.raises(ValueError, match="co2_spec_g2s"):
            stage_co2_terms({"status": "successful", "co2_prj_kg": 1.0}, VEHICLES, 5.0, 0.8)


class TestConfig:
    def test_base_is_todo_and_depots_carry_annas_values(self):
        """D75 addendum 2026-10-27: Depot A 25.1 l/100 km -> 0.670, Depot B 26 l/100 km -> 0.694 kg/km
        (2.67 kg CO2e/l, GLEC v2.0, docs/parameters_matrix.csv). base.yaml keeps TODO(param), so a
        depot without a sourced value cannot run."""
        base = yaml.safe_load((REPO / "configs/base.yaml").read_text(encoding="utf-8"))["diesel_tailpipe_co2"]
        assert base == {"kg_per_km": TODO_PARAM}
        for depot, kg in (("depot_a.yaml", 0.670), ("depot_b_180d.yaml", 0.694)):
            raw = yaml.safe_load((REPO / "configs/depots" / depot).read_text(encoding="utf-8"))
            assert raw["diesel_tailpipe_co2"] == {"kg_per_km": kg}
            cfg = MultiStageConfig.from_yaml_chain(
                [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots" / depot)]
            )
            assert cfg.diesel_tailpipe_co2.kg_per_km_value() == kg

    def test_run_with_todo_factor_is_refused(self):
        cfg = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml")])
        assert cfg.diesel_tailpipe_co2.todo_keys() == ["diesel_tailpipe_co2.kg_per_km"]
        with pytest.raises(ValueError, match="diesel_tailpipe_co2"):
            cfg.check_runnable()

    def test_sourced_factor(self):
        c = DieselTailpipeCo2Config.from_dict({"kg_per_km": 0.8})
        c.check_runnable()
        assert c.kg_per_km_value() == 0.8
        c = DieselTailpipeCo2Config.from_dict({"kg_per_km": TODO_PARAM})
        with pytest.raises(ValueError, match="kg_per_km"):
            c.kg_per_km_value()

    @pytest.mark.parametrize(
        "bad",
        [
            {"kg_per_km": -1.0},
            {"kg_per_km": "0.7"},
            {},
            {"kg_per_km_by_duty_profile": {"long_haul": 0.8}, "duty_profile": "long_haul"},
            {"kg_per_km": 0.7, "extra": 1},
        ],
    )
    def test_invalid_blocks_raise(self, bad):
        with pytest.raises(ValueError):
            DieselTailpipeCo2Config.from_dict(bad)

    def test_absent_block_is_none(self):
        assert DieselTailpipeCo2Config.from_dict(None) is None


class TestManifest:
    def test_kpis_names_and_old_meaning_kept(self):
        stages = {}
        for year in (2025, 2030):
            s = {**STAGE, "stage_year": year, "co2_sim_kg": 1000.0}
            s.update(stage_co2_terms(s, VEHICLES, 5.0, 0.8))
            stages[year] = s
        k = kpis_from_stage_results(stages)
        assert k["co2_project_t"] == pytest.approx(10.0)  # depot grid import only, as before
        assert k["co2_depot_grid_project_t"] == k["co2_project_t"]
        assert k["co2_public_charging_project_t"] == pytest.approx(3.0)
        assert k["co2_diesel_tailpipe_project_t"] == pytest.approx(640.0)
        assert k["co2_ttw_grid_project_t"] == pytest.approx(10.0 + 3.0 + 640.0)
        assert k["per_stage"]["2030"]["co2_ttw_grid_project_t"] == pytest.approx(326.5)

    def test_schema_defines_every_term(self):
        props = SCHEMA["properties"]["kpis"]["properties"]
        for name in (
            "co2_project_t",
            "co2_depot_grid_project_t",
            "co2_public_charging_project_t",
            "co2_diesel_tailpipe_project_t",
            "co2_ttw_grid_project_t",
        ):
            assert props[name]["type"] == "number" and props[name]["description"]
        assert "grid import" in props["co2_project_t"]["description"]

    def test_manifest_with_the_terms_validates(self):
        m = {
            "run_id": "2026-10-27_depot_a_base_v3.0",
            "git_sha": "x",
            "config_hash": "y",
            "solver": "gurobi",
            "started": "2026-10-27T10:00:00+00:00",
            "status": "done",
            "kpis": {"co2_ttw_grid_project_t": 1.0, "co2_public_charging_project_t": 0.5},
        }
        assert validate_manifest(m, SCHEMA) == []
