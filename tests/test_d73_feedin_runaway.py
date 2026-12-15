"""
D73 (d), decided by Anna 2026-10-27: the feed-in runaway of v2.1.

Two Depot A cost sensitivities of v2.1 stop in stage 2040 with Gurobi's INF_OR_UNBD. Re-solved with
DualReductions=0 the stage is UNBOUNDED: PV without a roof limit, a feed-in price for any amount, and
since D61 (d) export capacity costs only the g2s price, coupled to it by invest_s2g 'equal'.

Three parts, all configured, none hard-coded:
(c) grid_export.s2g_max 'preexisting': export at most the connection of the template, the g2s side
    still expands for import (ScenarioBuilder._apply_grid_export_cap, no REVOL-E-TION change).
(b) pv_feedin_tariff: price per stage into pv_feedin,opex_spec_s2g. Since Anna's values of
    2026-10-27 one solar market value for all plant sizes, the size classes are gone (D81 moot).
(a) pv_roof.size_block_max_kwp per depot into pv,size_block_max.
Values that are still TODO(param) leave the row untouched and make tandem.plan.main refuse the run.

1. Solver: a minimal scenario with an investable source, export revenue above source plus grid cost
   and the v2.1 coupling is UNBOUNDED (DualReductions=0); the same scenario after the export cap
   solves, without expanding the export side.
2. Builder rows for (a) to (c), TODO(param) handling and the refusal list.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario

REPO = Path(__file__).resolve().parent.parent
TODO = "TODO(param)"

# Test numbers only, not model parameters: an investable source and an export price chosen so
# that every W of source and connection pays for itself many times over within the one simulated day.
SOURCE_CAPEX_EUR_PER_W = 0.0001
GRID_CAPEX_EUR_PER_W = 0.0001
EXPORT_REVENUE_EUR_PER_WH = 0.0001
CONNECTION_W = 1000.0


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


needs_solver = pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")


def _gurobi_usable() -> bool:
    """Return True if Gurobi itself can solve here, needed where a test reads Gurobi's own status."""
    from tests.fixtures.solvers import gurobi_usable

    return gurobi_usable()


# DualReductions=0 and the status "unbounded" are Gurobi's, HiGHS ends the same model without that verdict.
needs_gurobi = pytest.mark.skipif(not _gurobi_usable(), reason="Gurobi not usable here (no valid licence)")


def _set(df: pd.DataFrame, block: str, key: str, value) -> pd.DataFrame:
    mask = (df["block"] == block) & (df["key"] == key)
    if mask.any():
        df.loc[mask, "test"] = value
        return df
    return pd.concat([df, pd.DataFrame([[block, key, value]], columns=df.columns)], ignore_index=True)


def _runaway_scenario() -> pd.DataFrame:
    """The v2.1 mechanism in miniature: investable source, export revenue, coupled directions."""
    df = build_minimal_scenario(grid_size_g2s_preexisting=CONNECTION_W, invest_g2s=True, include_gen=True)
    df = _set(df, "gen", "invest_block", True)
    df = _set(df, "gen", "capex_spec", SOURCE_CAPEX_EUR_PER_W)
    df = _set(df, "gen", "opex_spec", 0.0)
    df = _set(df, "grid", "capex_spec", GRID_CAPEX_EUR_PER_W)
    df = _set(df, "grid", "capex_spec_s2g", 0)  # D61 (d): export capacity costs nothing extra
    df = _set(df, "grid", "mntex_spec_s2g", 0)
    df = _set(df, "grid", "size_s2g_preexisting", "equal")
    df = _set(df, "grid", "size_s2g_max", "equal")
    df = _set(df, "grid", "invest_s2g", "equal")
    df = _set(df, "public", "pwr_s2g", "None")
    df = _set(df, "public", "opex_spec_s2g", -EXPORT_REVENUE_EUR_PER_WH)
    return df


def _builder_for(template: pd.DataFrame, **config):
    from tandem.plan.scenario_builder import ScenarioBuilder

    builder = ScenarioBuilder.__new__(ScenarioBuilder)
    builder.template = template.copy()
    builder.config = SimpleNamespace(**config)
    builder.unsourced = set()
    return builder


@pytest.fixture
def dual_reductions_off(monkeypatch):
    """Gurobi DualReductions=0, so INF_OR_UNBD is resolved into INFEASIBLE or UNBOUNDED."""
    from oemof.solph import _models

    seen = []
    original = _models.Model.solve

    def solve(self, *args, **kwargs):
        options = dict(kwargs.get("cmdline_options") or {})
        options["DualReductions"] = 0
        kwargs["cmdline_options"] = options
        result = original(self, *args, **kwargs)
        seen.append(str(result.solver.termination_condition))
        return result

    monkeypatch.setattr(_models.Model, "solve", solve)
    return seen


# --- 1. solver: the ray exists before and is closed after ---------------------------------------


@needs_gurobi
def test_coupled_export_is_unbounded(tmp_path, dual_reductions_off):
    from tests.fixtures.revoletion_harness import run_scenario

    path = tmp_path / "runaway.csv"
    _runaway_scenario().to_csv(path, index=False)
    result = run_scenario(path, tmp_path / "out")
    assert result.status != "successful"
    assert dual_reductions_off == ["unbounded"]


@needs_solver
def test_export_cap_closes_the_ray(tmp_path, dual_reductions_off):
    from tests.fixtures.revoletion_harness import run_scenario

    df = _runaway_scenario()
    builder = _builder_for(df, grid_export_s2g_max="preexisting")
    fixed = builder._apply_grid_export_cap(df.copy(), "test")
    path = tmp_path / "capped.csv"
    fixed.to_csv(path, index=False)
    result = run_scenario(path, tmp_path / "out")
    assert result.status == "successful", result.exception
    assert dual_reductions_off == ["optimal"]

    summary = pd.read_csv(sorted(Path(result.output_dir).rglob("*_summary.csv"))[-1])
    grid = summary[summary["block"] == "grid"].set_index("key")
    grid = grid[grid.columns[-1]]
    assert float(grid["size_s2g_total"]) == pytest.approx(CONNECTION_W)
    assert float(grid["size_s2g_expansion"]) == pytest.approx(0.0, abs=1e-6)
    export = result.flows[("grid", "in")]
    assert float(export.max()) <= CONNECTION_W + 1e-6


# --- 2. builder rows -----------------------------------------------------------------------------


def _grid_template(**over) -> pd.DataFrame:
    rows = {
        "size_g2s_preexisting": "630000",
        "invest_g2s": "True",
        "size_g2s_max": "None",
        "size_s2g_preexisting": "equal",
        "invest_s2g": "equal",
        "size_s2g_max": "equal",
    }
    rows.update(over)
    df = pd.DataFrame([("grid", k, v) for k, v in rows.items()], columns=["block", "key", "test"])
    extra = [("pv", "size_block_max", "None"), ("pv_feedin", "opex_spec_s2g", "-0.00006")]
    # dtype object as ScenarioBuilder reads its template (scenario values mix types)
    return pd.concat([df, pd.DataFrame(extra, columns=df.columns)], ignore_index=True).astype(object)


def _row(df, block, key):
    return df.loc[(df["block"] == block) & (df["key"] == key), "test"].values[0]


def test_export_cap_decouples_the_directions():
    template = _grid_template()
    builder = _builder_for(template, grid_export_s2g_max="preexisting")
    out = builder._apply_grid_export_cap(template.copy(), "test")
    assert _row(out, "grid", "invest_s2g") is True
    assert float(_row(out, "grid", "size_s2g_max")) == 630000.0
    assert float(_row(out, "grid", "size_s2g_preexisting")) == 630000.0
    assert _row(out, "grid", "invest_g2s") == "True"  # import side untouched
    assert _row(out, "grid", "size_g2s_max") == "None"


def test_export_cap_keeps_the_template_connection_after_stage_linking():
    """Stage 2 after an import-driven expansion: g2s grows, the export cap stays the template's."""
    template = _grid_template()
    builder = _builder_for(template, grid_export_s2g_max="preexisting")
    stage = _grid_template(size_g2s_preexisting="900000", size_s2g_preexisting="630000")
    out = builder._apply_grid_export_cap(stage, "test")
    assert float(_row(out, "grid", "size_s2g_max")) == 630000.0
    assert _row(out, "grid", "size_g2s_preexisting") == "900000"


def test_export_cap_refuses_an_equal_import_side():
    template = _grid_template(invest_g2s="equal", invest_s2g="True")
    builder = _builder_for(template, grid_export_s2g_max="preexisting")
    with pytest.raises(ValueError, match="also cap the import"):
        builder._apply_grid_export_cap(template.copy(), "test")


def test_no_export_cap_keeps_v21():
    template = _grid_template()
    builder = _builder_for(template, grid_export_s2g_max=None)
    out = builder._apply_grid_export_cap(template.copy(), "test")
    pd.testing.assert_frame_equal(out, template)


def _tariff(path=None):
    from tandem.plan.config_loader import PvFeedinTariff

    path = path if path is not None else {2025: 0.08, 2030: 0.07}
    return PvFeedinTariff.from_dict({"eur_per_kwh": path})


def test_feedin_price_per_stage():
    template = _grid_template()
    builder = _builder_for(template, pv_feedin_tariff=_tariff())
    out = builder._update_pv_feedin_tariff(template.copy(), 2030, "test")
    assert float(_row(out, "pv_feedin", "opex_spec_s2g")) == pytest.approx(-0.00007)
    assert not builder.unsourced


def test_feedin_todo_leaves_the_row_and_is_recorded():
    template = _grid_template()
    builder = _builder_for(template, pv_feedin_tariff=_tariff(path=TODO))
    out = builder._update_pv_feedin_tariff(template.copy(), 2030, "test")
    assert _row(out, "pv_feedin", "opex_spec_s2g") == "-0.00006"
    assert builder.unsourced == {"pv_feedin_tariff (2030)"}


def test_feedin_missing_stage_year_is_an_error():
    with pytest.raises(ValueError, match="no value for 2035"):
        _tariff().price_eur_per_kwh(2035)


def test_feedin_size_classes_are_refused():
    """D81 moot (Anna 2026-10-27, solar market value for all sizes): the class structure of the
    energy branch draft is rejected with a pointer, never half read."""
    from tandem.plan.config_loader import PvFeedinTariff

    with pytest.raises(ValueError, match="D81"):
        PvFeedinTariff.from_dict({"class": "x", "classes": {"x": {"max_kwp": None, "eur_per_kwh": {2025: 0.05}}}})


def test_roof_limit_written_in_watt():
    template = _grid_template()
    builder = _builder_for(template, pv_roof_size_block_max_kwp=250.0)
    out = builder._apply_pv_roof_limit(template.copy(), "test")
    assert float(_row(out, "pv", "size_block_max")) == 250000.0


def test_roof_limit_todo_leaves_the_row():
    template = _grid_template()
    builder = _builder_for(template, pv_roof_size_block_max_kwp=TODO)
    out = builder._apply_pv_roof_limit(template.copy(), "test")
    assert _row(out, "pv", "size_block_max") == "None"
    assert builder.unsourced == {"pv_roof.size_block_max_kwp"}


@pytest.mark.parametrize("depot", ["depot_a.yaml", "depot_b_180d.yaml"])
def test_production_chain_is_capped_and_sourced(depot):
    """base.yaml carries the cap and the solar market value, the depot its roof (Anna 2026-10-27).
    No D73 key of the production chain is left at TODO(param)."""
    from tandem.plan.config_loader import MultiStageConfig, unsourced_parameters

    config = MultiStageConfig.from_yaml_chain([str(REPO / "configs/base.yaml"), str(REPO / "configs/depots" / depot)])
    assert config.grid_export_s2g_max == "preexisting"
    assert config.pv_roof_size_block_max_kwp == {"depot_a.yaml": 340.0, "depot_b_180d.yaml": 233}[depot]
    assert {config.pv_feedin_tariff.price_eur_per_kwh(y) for y in config.stages} == {0.04508}
    missing = unsourced_parameters(config)
    assert not [m for m in missing if m.startswith(("pv_feedin_tariff", "pv_roof"))]


def test_todo_roof_and_feedin_are_refused(tmp_path):
    import yaml

    from tandem.plan.config_loader import MultiStageConfig, unsourced_parameters

    extra = tmp_path / "todo.yaml"
    extra.write_text(
        yaml.safe_dump({"pv_roof": {"size_block_max_kwp": TODO}, "pv_feedin_tariff": {"eur_per_kwh": TODO}})
    )
    config = MultiStageConfig.from_yaml_chain(
        [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml"), str(extra)]
    )
    missing = unsourced_parameters(config)
    assert "pv_feedin_tariff.eur_per_kwh" in missing
    assert "pv_roof.size_block_max_kwp" in missing
    with pytest.raises(ValueError, match="pv_roof.size_block_max_kwp"):
        config.check_runnable()


def test_sourced_chain_is_not_refused(tmp_path):
    import yaml

    from tandem.plan.config_loader import MultiStageConfig, unsourced_parameters

    years = [2025, 2030, 2035, 2040, 2045, 2050]
    extra = tmp_path / "sourced.yaml"
    extra.write_text(
        yaml.safe_dump(
            {
                "pv_roof": {"size_block_max_kwp": 100.0},
                "pv_feedin_tariff": {"eur_per_kwh": {y: 0.05 for y in years}},
            }
        )
    )
    config = MultiStageConfig.from_yaml_chain(
        [str(REPO / "configs/base.yaml"), str(REPO / "configs/depots/depot_a.yaml"), str(extra)]
    )
    assert unsourced_parameters(config) == []
