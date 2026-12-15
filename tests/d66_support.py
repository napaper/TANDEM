"""Shared loaders for the D66 timing tests (tests/test_d66_*.py).

The fleet facts come from tests/fixtures/d66_fleet_v3_1.json (class, scope, annual km and the BET
sets per stage of the v3.1 base runs, provenance in the file). Start ages and due stages are
computed by the production functions from configs/base.yaml, never typed in here.
"""

import json
import math
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "d66_fleet_v3_1.json"


def load_fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def base_config():
    return yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))


def depot_trucks(depot: str):
    """Truck records of `depot` with start age and due stage from the production code."""
    from tandem.plan.config_loader import VehicleStartAgeConfig
    from tandem.plan.fleet_state import assign_start_ages, first_replacement_stages
    from tandem.plan.timing.groups import Truck

    cfg = base_config()
    data = load_fixture()["depots"][depot]
    ids = [t["id"] for t in data["trucks"]]
    ages = assign_start_ages(ids, VehicleStartAgeConfig.from_dict(cfg["vehicle_start_age"]))
    due = first_replacement_stages(
        ages,
        max_age_years=float(cfg["fleet_replacement"]["icet_max_age_years"]),
        stage_duration_years=float(cfg["stages"]["duration_years"]),
    )
    return [
        Truck(
            vehicle_id=t["id"],
            electrification_class=t["class"],
            in_scope=bool(t["in_scope"]),
            annual_km=float(t["annual_km"]),
            start_age_years=ages[t["id"]],
            due_stage=due[t["id"]],
        )
        for t in data["trucks"]
    ]


def num_stages() -> int:
    return len(base_config()["stages"]["years"])


def max_age_stages(years: float) -> int:
    """The rule of fleet_state.build_fleet_state._max_age_stages."""
    return max(1, math.ceil(years / float(base_config()["stages"]["duration_years"])))
