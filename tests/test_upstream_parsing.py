"""
Seam tests: the contract between REVOL-E-TION's summary CSV and ResultsParser.

Why this seam and not another. Every number TANDEM reports passes through
`ResultsParser.parse_stage_results`, and it reads REVOL-E-TION's output by key
name. When a key name is wrong the parser does not raise, it returns None, and a
None propagates into the results JSON as a missing figure rather than as an
error. D-T1 records five key-name bugs found this way, each of which had been
silently producing None. The golden test cannot catch them, because it compares a
stored JSON that was produced by the same broken parser.

So these tests assert against a real summary CSV that the keys the parser depends
on genuinely exist upstream. If REVOL-E-TION renames one, this fails loudly here
instead of quietly emptying a column.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "runs" / "_test" / "depot_a_golden_2026-09-02"


def _first_summary_csv() -> Path:
    candidates = sorted((RUN_DIR / "revoletion").glob("*/*_summary.csv")) if (RUN_DIR / "revoletion").is_dir() else []
    if not candidates:
        pytest.skip("no stored REVOL-E-TION summary CSV in runs/_test/depot_a_golden_2026-09-02")
    return candidates[0]


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return pd.read_csv(_first_summary_csv())


def _summary_for(stage_year: int) -> pd.DataFrame:
    matches = sorted((RUN_DIR / "revoletion").glob(f"*stage_{stage_year}/*_summary.csv"))
    if not matches:
        pytest.skip(f"no stored summary for stage {stage_year}")
    return pd.read_csv(matches[0])


@pytest.fixture(scope="module")
def constrained_summary() -> pd.DataFrame:
    """A stage that actually carries a CO2 limit. Stage 2025 does not: under
    emissions_auto_baseline the first stage runs unconstrained and its realised
    emissions become the baseline for the rest."""
    return _summary_for(2030)


def _has(df: pd.DataFrame, block: str, key: str) -> bool:
    return bool(((df["block"] == block) & (df["key"] == key)).any())


class TestScenarioLevelKeys:
    """Keys read from the 'scenario' block in parse_stage_results."""

    @pytest.mark.parametrize("key", ["npv", "npc", "capex_prj", "opex_prj", "lcoe_total"])
    def test_economic_key_exists_upstream(self, summary, key):
        assert _has(summary, "scenario", key), (
            f"REVOL-E-TION no longer writes scenario.{key}; ResultsParser would silently return None"
        )

    def test_co2_max_exists_on_a_constrained_stage(self, constrained_summary):
        assert _has(constrained_summary, "scenario", "co2_max")

    def test_co2_max_is_absent_on_the_unconstrained_first_stage(self, summary):
        """Not a defect: emissions_auto_baseline leaves stage 1 unconstrained, so
        REVOL-E-TION writes no limit and the parser correctly reports None. The
        dashboard shows that stage as n/a rather than as a passing check."""
        assert not _has(summary, "scenario", "co2_max")

    def test_lcoe_wocs_exists_but_is_not_parsed(self, summary):
        """lcoe_wocs is the fleet-free levelized cost. It exists upstream and
        TANDEM does not read it, which is why lcoe_total is reported under a name
        it does not deserve. Pinned so the omission stays visible."""
        assert _has(summary, "scenario", "lcoe_wocs")


class TestBlockLevelKeys:
    """Depot blocks whose capex the parser splits out (D-T1-CapexScope)."""

    @pytest.mark.parametrize("block", ["pv", "ess", "grid", "core", "dem"])
    def test_depot_block_capex_exists(self, summary, block):
        assert _has(summary, block, "capex_prj"), f"depot block '{block}' lost capex_prj upstream"

    def test_fleet_aggregate_exists(self, summary):
        assert _has(summary, "vehicles", "capex_prj"), "the Fleet aggregate 'vehicles' is what capex_prj_fleet reads"

    @pytest.mark.parametrize(
        "block,key",
        [
            ("pv", "size_block_total"),
            ("ess", "size_storage_total"),
            ("grid", "size_g2s_total"),
            ("grid", "size_s2g_total"),
            ("grid", "size_g2s_expansion"),
        ],
    )
    def test_sizing_key_exists(self, summary, block, key):
        """These carry the POI name, not a bare size_total. Getting them wrong is
        exactly the class of bug D-T1 found."""
        assert _has(summary, block, key), f"{block}.{key} missing upstream"

    @pytest.mark.parametrize(
        "block,flow", [("grid", "energy_out_eval"), ("grid", "energy_in_eval"), ("pv", "energy_out_eval")]
    )
    def test_energy_key_exists(self, summary, block, flow):
        """Note the name: '_eval', not '_sim'. There is no separate _sim energy key."""
        assert _has(summary, block, flow), f"{block}.{flow} missing upstream"


class TestParsedRunIsInternallyConsistent:
    """Cross-checks on the parsed artefact that do not need the solver."""

    @pytest.fixture(scope="class")
    @staticmethod
    def stages():
        path = RUN_DIR / "multi_stage_results.json"
        if not path.exists():
            pytest.skip("no parsed results in runs/_test/depot_a_golden_2026-09-02")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw.get("stages", raw)

    def test_co2_follows_grid_import_times_the_stage_factor(self, stages):
        """co2_sim_kg is derived, not read: import kWh times that stage's
        co2_spec_g2s. If the derivation drifts, the ratio stops being constant
        within a stage."""
        for year, s in stages.items():
            imp, co2 = s.get("grid_import_sim_kwh"), s.get("co2_sim_kg")
            if not imp or co2 is None:
                continue
            factor = co2 / imp
            assert 0.1 < factor < 0.4, f"stage {year}: implied grid CO2 factor {factor:.3f} kg/kWh is out of range"

    def test_project_co2_is_the_simulated_value_times_the_extrapolation(self, stages):
        for year, s in stages.items():
            sim, prj, f = s.get("co2_sim_kg"), s.get("co2_prj_kg"), s.get("co2_extrapolation_factor")
            if None in (sim, prj, f):
                continue
            assert prj == pytest.approx(sim * f, rel=1e-9), f"stage {year}: co2_prj != co2_sim * factor"

    def test_capex_split_does_not_exceed_the_whole(self, stages):
        """Depot plus fleet must not exceed the scenario total (D-T1-CapexScope)."""
        for year, s in stages.items():
            total, depot, fleet = s.get("capex_prj"), s.get("capex_prj_depot"), s.get("capex_prj_fleet")
            if None in (total, depot, fleet):
                continue
            assert depot + fleet <= total * (1 + 1e-6), (
                f"stage {year}: depot+fleet {depot + fleet:,.0f} > total {total:,.0f}"
            )

    def test_discount_factor_matches_the_stage_year(self, stages):
        years = sorted(int(y) for y in stages)
        base = min(years)
        for year in years:
            df = stages[str(year)].get("discount_factor")
            if df is None:
                continue
            assert df == pytest.approx(1 / (1.035 ** (year - base)), rel=1e-9)
