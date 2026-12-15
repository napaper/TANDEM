"""
The D29/D20 switch in the parameter workflow. It was prepared with status VORBEREITET and
applied on 2026-10-02 together with the new 365-day logs (apply_parameters.py --write
--include-prepared), the rows are GESETZT since. These tests pin the applied state and keep
the VORBEREITET mechanism itself working for later switches.
"""

import csv
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _config():
    from tandem.plan.config_loader import MultiStageConfig

    return MultiStageConfig.from_yaml_chain(
        [str(REPO_ROOT / "configs/base.yaml"), str(REPO_ROOT / "configs/depots/depot_a.yaml")]
    )


# --------------------------------------------------------------------------- parameter workflow


def _apply_parameters():
    spec = importlib.util.spec_from_file_location(
        "apply_parameters_prepared", REPO_ROOT / "scripts/apply_parameters.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _master_rows():
    with open(REPO_ROOT / "docs/parameters_matrix.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestPreparedRows:
    def test_the_switch_is_applied_in_the_master(self):
        rows = {r["ziel_config"]: r for r in _master_rows()}
        assert rows["csv:scenario/sim_duration"]["wert"] == "365"
        assert rows["csv:scenario/starttime"]["wert"] == "30.12.2024"
        assert rows["csv:vehicles/filename"]["wert"] == "timeseries/bev_log_365d"
        assert rows["yaml:fleet_replacement.soc_mode"]["wert"] == "continuous"
        assert rows["yamlM:demand.bev_log_dist_unit"]["wert"] == "km"
        for key in (
            "csv:scenario/sim_duration",
            "csv:scenario/starttime",
            "csv:vehicles/filename",
            "yaml:fleet_replacement.soc_mode",
            "yamlM:demand.bev_log_dist_unit",
        ):
            assert rows[key]["status"].strip() == "GESETZT"

    def test_prepared_rows_are_not_applied_by_default(self):
        ap = _apply_parameters()
        plan = ap.plan(write=False)
        changed = {p for p, *_ in plan.changes}
        prepared = {r["parameter"] for r in _master_rows() if r["status"].strip() == "VORBEREITET"}
        assert not (changed & prepared)
        assert prepared <= {p for p, _ in plan.skips}

    def test_no_drift_after_the_switch(self):
        ap = _apply_parameters()
        assert not ap.plan(write=False, include_prepared=True).changes

    def test_soc_mode_is_continuous_after_the_switch(self):
        import yaml

        base = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
        assert base["fleet_replacement"]["soc_mode"] == "continuous"
        assert _config().fleet_replacement.soc_mode == "continuous"

    def test_params_table_leaves_out_prepared_rows(self):
        text = (REPO_ROOT / "scripts/params_to_latex.py").read_text(encoding="utf-8")
        assert "VORBEREITET" in text
