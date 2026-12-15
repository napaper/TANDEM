"""
D61 (d), decided 2026-10-20: one physical grid connection is charged once.

Before v2.1 REVOL-E-TION's GridConnection gave both directions, g2s and s2g, the same
`capex_spec` and `mntex_spec`. With `size_s2g_preexisting equal` and `invest_s2g equal` the
existing 630 kW and every expansion were charged twice (D61 chain of evidence: 630,000 W x 0.28448
EUR/W x 2 = 358,444.80 EUR). Fix: two optional grid keys `capex_spec_s2g` and
`mntex_spec_s2g` (fifth adaptation, src/revoletion/NOTICE), set to 0 in both depot templates
through docs/parameters_matrix.csv. g2s keeps the full price (D61 b, Vollkosten). Absent keys
keep the upstream behaviour (s2g priced like g2s).

1. Solver tests on the minimal scenario: existing capacity and expanded capacity are charged
   exactly once (g2s yes, s2g zero), capital and maintenance.
2. Without the new keys the upstream double charge is unchanged (default kept).
3. Both depot templates, the matrix and a stage scenario written by ScenarioBuilder (stage
   linking above 630 kW) carry the s2g price 0 and the full g2s price.
"""

import csv
from pathlib import Path

import pandas as pd
import pytest

from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario

REPO = Path(__file__).resolve().parent.parent
TEMPLATES = {
    "depot_a": REPO / "data/processed/inputs/depot_a/scenarios/base_180d.csv",
    "depot_b": REPO / "data/processed/inputs/depot_b/scenarios/base_180d.csv",
}

# Test numbers only, not model parameters: a price per W and a maintenance rate per W and year
# chosen so the expected charges are easy to read.
SPEC = 0.001
MNTEX = 0.0001
DEMAND_W = 100.0  # constant load of the minimal scenario (DEMAND_CONSUMPTION_YRL / 8760)


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


needs_solver = pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")


def _set(df: pd.DataFrame, block: str, key: str, value) -> pd.DataFrame:
    mask = (df["block"] == block) & (df["key"] == key)
    if mask.any():
        df.loc[mask, "test"] = value
        return df
    return pd.concat([df, pd.DataFrame([[block, key, value]], columns=df.columns)], ignore_index=True)


def _grid_scenario(path: Path, *, preexisting_w: float, invest: bool, single_charge: bool) -> Path:
    df = build_minimal_scenario(grid_size_g2s_preexisting=preexisting_w, invest_g2s=invest, include_gen=False)
    df = _set(df, "grid", "capex_g2s_preexisting", True)
    df = _set(df, "grid", "capex_s2g_preexisting", True)
    df = _set(df, "grid", "size_s2g_preexisting", "equal")
    df = _set(df, "grid", "size_s2g_max", "equal")
    df = _set(df, "grid", "invest_s2g", "equal")
    df = _set(df, "grid", "capex_spec", SPEC)
    df = _set(df, "grid", "mntex_spec", MNTEX)
    if single_charge:
        df = _set(df, "grid", "capex_spec_s2g", 0)
        df = _set(df, "grid", "mntex_spec_s2g", 0)
    df.to_csv(path, index=False)
    return path


def _grid_summary(output_dir: Path) -> pd.Series:
    hits = sorted(Path(output_dir).rglob("*_summary.csv"))
    assert hits, f"no summary in {output_dir}"
    df = pd.read_csv(hits[-1])
    grid = df[df["block"] == "grid"].set_index("key")
    return grid[grid.columns[-1]]


def _f(series: pd.Series, key: str) -> float:
    return float(series.loc[key])


# --- 1. the connection is charged once ---------------------------------------------------------


@needs_solver
def test_existing_connection_is_charged_once(tmp_path):
    from tests.fixtures.revoletion_harness import run_scenario

    csv_path = _grid_scenario(tmp_path / "existing.csv", preexisting_w=1000.0, invest=False, single_charge=True)
    result = run_scenario(csv_path, tmp_path / "out")
    assert result.status == "successful", result.exception
    s = _grid_summary(result.output_dir)

    assert _f(s, "size_g2s_preexisting") == pytest.approx(1000.0)
    assert _f(s, "size_s2g_preexisting") == pytest.approx(1000.0)  # size stays equal to g2s
    assert _f(s, "capex_preexisting") == pytest.approx(1000.0 * SPEC)  # g2s only, was 2x
    assert _f(s, "capex_expansion") == pytest.approx(0.0)
    assert _f(s, "mntex_yrl") == pytest.approx(1000.0 * MNTEX)  # g2s only, was 2x


@needs_solver
def test_expanded_connection_is_charged_once(tmp_path):
    from tests.fixtures.revoletion_harness import run_scenario

    pre = 40.0
    csv_path = _grid_scenario(tmp_path / "expanded.csv", preexisting_w=pre, invest=True, single_charge=True)
    result = run_scenario(csv_path, tmp_path / "out")
    assert result.status == "successful", result.exception
    s = _grid_summary(result.output_dir)

    expansion = _f(s, "size_g2s_expansion")
    assert expansion == pytest.approx(DEMAND_W - pre, rel=1e-6)  # the load forces the expansion
    assert _f(s, "size_s2g_expansion") == pytest.approx(expansion, rel=1e-6)  # expansion_equal holds
    assert _f(s, "capex_preexisting") == pytest.approx(pre * SPEC)
    assert _f(s, "capex_expansion") == pytest.approx(expansion * SPEC)  # once, not twice
    assert _f(s, "mntex_yrl") == pytest.approx((pre + expansion) * MNTEX)


# --- 2. upstream default unchanged without the keys --------------------------------------------


@needs_solver
def test_without_the_keys_both_directions_are_priced_as_upstream(tmp_path):
    from tests.fixtures.revoletion_harness import run_scenario

    csv_path = _grid_scenario(tmp_path / "upstream.csv", preexisting_w=1000.0, invest=False, single_charge=False)
    result = run_scenario(csv_path, tmp_path / "out")
    assert result.status == "successful", result.exception
    s = _grid_summary(result.output_dir)
    assert _f(s, "capex_preexisting") == pytest.approx(2 * 1000.0 * SPEC)
    assert _f(s, "mntex_yrl") == pytest.approx(2 * 1000.0 * MNTEX)


def test_pydantic_model_accepts_the_keys_and_defaults_to_upstream():
    from revoletion.models import GridConnectionModel

    fields = GridConnectionModel.model_fields
    assert "capex_spec_s2g" in fields and "mntex_spec_s2g" in fields
    assert fields["capex_spec_s2g"].default is None and fields["mntex_spec_s2g"].default is None


# --- 3. templates, matrix and stage scenario ---------------------------------------------------


def _template_value(path: Path, block: str, key: str):
    df = pd.read_csv(path)
    hit = df[(df["block"] == block) & (df["key"] == key)]
    assert len(hit) == 1, f"{path.name}: {block},{key} found {len(hit)} times"
    return hit.iloc[0, 2]


def _matrix_rows():
    with open(REPO / "docs/parameters_matrix.csv", encoding="utf-8") as fh:
        return {r["key_code"]: r for r in csv.DictReader(fh)}


@pytest.mark.parametrize("key", ["grid/capex_spec_s2g", "grid/mntex_spec_s2g"])
def test_matrix_sets_the_s2g_price_to_zero_for_both_depots(key):
    row = _matrix_rows()[key]
    assert float(row["wert"]) == 0.0
    assert row["ziel_config"] == f"csv:{key}"
    assert "D61" in row["anmerkung"]


@pytest.mark.parametrize("depot", sorted(TEMPLATES))
def test_template_charges_g2s_fully_and_s2g_not(depot):
    path = TEMPLATES[depot]
    if not path.is_file():
        pytest.skip("depot template not present (data/ is not in git)")
    matrix = _matrix_rows()
    assert float(_template_value(path, "grid", "capex_spec_s2g")) == 0.0
    assert float(_template_value(path, "grid", "mntex_spec_s2g")) == 0.0
    assert float(_template_value(path, "grid", "capex_spec")) == pytest.approx(float(matrix["grid/capex_spec"]["wert"]))
    assert float(_template_value(path, "grid", "mntex_spec")) == pytest.approx(float(matrix["grid/mntex_spec"]["wert"]))
    assert str(_template_value(path, "grid", "capex_g2s_preexisting")) == "True"  # D61 (b), Vollkosten
    assert str(_template_value(path, "grid", "size_s2g_preexisting")) == "equal"
    assert str(_template_value(path, "grid", "invest_s2g")) == "equal"


@pytest.mark.parametrize("depot", sorted(TEMPLATES))
def test_stage_scenario_above_the_existing_630_kw_keeps_the_single_charge(depot, tmp_path):
    """Stage 2 after a stage that expanded the grid: the linked sizes change, the prices not."""
    path = TEMPLATES[depot]
    if not path.is_file():
        pytest.skip("depot template not present (data/ is not in git)")
    from tandem.plan.config_loader import BlockConfig, MultiStageConfig, TechCostConfig
    from tandem.plan.scenario_builder import ScenarioBuilder

    column = pd.read_csv(path, nrows=0).columns[2]
    config = MultiStageConfig(
        stages=[2025, 2030],
        stage_duration_years=5,
        tech_costs={"pv": TechCostConfig(2025, 1000, 0.05)},
        demand_base_year=2025,
        demand_base_num_vehicles=100,
        demand_annual_growth_rate=0.02,
        emissions_pathway_type="none",
        emissions_base_year=2025,
        emissions_base_limit_kg=500000,
        emissions_final_year=2050,
        emissions_final_limit_kg=100000,
        wacc=0.035,
        investable_blocks=[BlockConfig("pv", size_preexisting_key="size_block_preexisting")],
        demand_blocks=[],
        revoletion_settings_path=tmp_path,
        revoletion_results_base_dir=tmp_path,
        stage_scenarios_dir=tmp_path,
        summary_output_dir=tmp_path,
    )
    expanded = 900_000.0
    out = tmp_path / "stage_2030.csv"
    ScenarioBuilder(path, config).create_stage_scenario(
        stage_year=2030,
        output_path=out,
        previous_stage_results={"pv_size_total": 0.0, "grid_size_g2s": expanded, "grid_size_s2g": expanded},
        scenario_column=column,
    )
    assert float(_template_value(out, "grid", "size_g2s_preexisting")) == pytest.approx(expanded)
    assert float(_template_value(out, "grid", "size_s2g_preexisting")) == pytest.approx(expanded)
    assert float(_template_value(out, "grid", "capex_spec_s2g")) == 0.0
    assert float(_template_value(out, "grid", "mntex_spec_s2g")) == 0.0
    assert float(_template_value(out, "grid", "capex_spec")) > 0.0
