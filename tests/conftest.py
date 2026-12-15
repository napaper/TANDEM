"""Shared test fixtures and configuration."""

import csv
from pathlib import Path
import pytest

# No sys.path correction for `revoletion` any more. Since decision D12 (a)
# src/revoletion/ is the package itself and part of the tandem install, so the
# namespace shadow of D-H3 cannot form. tests/test_vendored_layout.py pins that.

REPO_ROOT = Path(__file__).resolve().parent.parent
LUMP_SUM_MAINTENANCE = REPO_ROOT / "configs" / "sensitivity" / "maintenance_lump_sum.yaml"
NO_TAILPIPE_CO2 = REPO_ROOT / "tests" / "fixtures" / "no_tailpipe_co2.yaml"
TOLL_OFF = REPO_ROOT / "configs" / "sensitivity" / "toll_off.yaml"
SYNTHETIC_TOLL_SHARES = REPO_ROOT / "tests" / "fixtures" / "toll_shares_synthetic.yaml"


@pytest.fixture
def v21_accounting(monkeypatch):
    """Opt-in for tests that explicitly pin v2.1 numbers: every config chain gets
    configs/sensitivity/maintenance_lump_sum.yaml (diesel 18,350 EUR/a, BET template 0.13 EUR/km)
    and tests/fixtures/no_tailpipe_co2.yaml (no tailpipe term) and configs/sensitivity/toll_off.yaml
    (no toll, D25) appended, the v2.1 accounting bit for bit. Until v3.0 this was an autouse fallback while the D74 and
    D75 values were
    TODO(param). Since Anna's values of 2026-10-27 are in configs/ the default is the real v3.0
    chain, and only a test that requests this fixture keeps the v2.1 accounting."""
    from tandem.plan.config_loader import MultiStageConfig

    original = MultiStageConfig.from_yaml_chain.__func__

    def from_yaml_chain(cls, config_paths):
        return original(cls, list(config_paths) + [str(LUMP_SUM_MAINTENANCE), str(NO_TAILPIPE_CO2), str(TOLL_OFF)])

    monkeypatch.setattr(MultiStageConfig, "from_yaml_chain", classmethod(from_yaml_chain))


@pytest.fixture
def depot_a_reference_data():
    """Load Depot A reference values from external validation output."""
    base_dir = Path(__file__).parent.parent / "analysis" / "depot_a" / "external_validation_2026-08-23"

    # Load aggregate comparison
    agg_file = base_dir / "aggregate_comparison.csv"
    agg_data = {}
    with open(agg_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            agg_data[row["metric"]] = {
                "reference": float(row["reference_value"]),
                "historical": float(row["historical_summary_value"]) if row["historical_summary_value"] else None,
                "difference_pct": float(row["difference_percent"]) if row["difference_percent"] else None,
            }

    # Load stage metrics
    stage_file = base_dir / "stage_metrics.csv"
    stages = []
    with open(stage_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            stages.append(
                {
                    "stage_year": int(row["stage_year"]),
                    "npv_eur": float(row["npv_eur"]),
                    "npv_discounted_eur": float(row["npv_discounted_eur"]),
                    "capex_eur": float(row["capex_eur"]),
                    "co2_sim_kg": float(row["co2_sim_kg"]),
                    "co2_project_kg": float(row["co2_project_kg"]),
                }
            )

    return {
        "aggregate": agg_data,
        "stages": stages,
    }


@pytest.fixture
def tandem_root():
    """Return the TANDEM repository root."""
    return Path(__file__).parent.parent
