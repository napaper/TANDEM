"""
D29: the simulation period is a configured value (scenario,sim_duration), never an
assumed 180 days. Every place that used to fall back to 180 now reads the configured
duration or fails loudly. Synthetic inputs only.
"""

import csv
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _config():
    from tandem.plan.config_loader import MultiStageConfig
    return MultiStageConfig.from_yaml_chain([str(REPO_ROOT / "configs/base.yaml"),
                                             str(REPO_ROOT / "configs/depots/depot_a.yaml")])


def _scenario_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "key", "stage"])
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- results_parser

class TestResultsParser:
    def test_reads_the_stage_scenario(self, tmp_path):
        from tandem.plan.results_parser import ResultsParser
        cfg = _config()
        cfg.stage_scenarios_dir = tmp_path / "stages"
        _scenario_csv(cfg.stage_scenarios_dir / "scenario_stage_2025.csv", [("scenario", "sim_duration", "365")])
        parser = ResultsParser(cfg)
        assert parser._read_sim_duration_from_scenario(tmp_path / "x" / "y", 2025) == 365.0

    def test_no_silent_180_day_default(self, tmp_path):
        from tandem.plan.results_parser import ResultsParser
        cfg = _config()
        cfg.stage_scenarios_dir = tmp_path / "empty"
        with pytest.raises(ValueError, match="sim_duration"):
            ResultsParser(cfg)._read_sim_duration_from_scenario(tmp_path / "a" / "b", 2025)


# --------------------------------------------------------------------------- coupled_search

class TestCoupledSearch:
    def test_takes_the_value_from_the_results(self, tmp_path):
        from tandem.plan.coupled_search import configured_sim_duration_days
        assert configured_sim_duration_days({"sim_duration_days": 365}, tmp_path / "none.csv") == 365.0

    def test_falls_back_to_the_template_not_to_180(self, tmp_path):
        from tandem.plan.coupled_search import configured_sim_duration_days
        template = _scenario_csv(tmp_path / "base.csv", [("scenario", "sim_duration", "365")])
        assert configured_sim_duration_days({}, template) == 365.0
        assert configured_sim_duration_days({"sim_duration_days": None}, template) == 365.0

    def test_fails_without_any_configured_value(self, tmp_path):
        from tandem.plan.coupled_search import configured_sim_duration_days
        with pytest.raises(ValueError, match="sim_duration"):
            configured_sim_duration_days({}, tmp_path / "none.csv")


# --------------------------------------------------------------------------- dashboard

class TestDashboardText:
    def _run_dir(self, tmp_path, days):
        stages = {"2025": {"stage_year": 2025, "sim_duration_days": days}} if days else {"2025": {}}
        (tmp_path / "multi_stage_results.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
        return tmp_path

    def test_methodology_names_the_configured_period(self, tmp_path):
        from tandem.reporting.dashboard import _methodology_html
        html = _methodology_html(self._run_dir(tmp_path, 365))
        assert "365-day" in html and "8760 hourly steps" in html
        assert "180-day" not in html and "4320" not in html

    def test_methodology_claims_no_period_it_does_not_know(self, tmp_path):
        from tandem.reporting.dashboard import _methodology_html
        html = _methodology_html(self._run_dir(tmp_path, None))
        assert "180-day" not in html and "4320" not in html
