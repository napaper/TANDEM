"""
D84, decided by Anna 2026-10-28: the existing Depot B PV (233 kWp) enters as pre-existing
capacity without investment cost, chained like every pre-existing size, in every Depot B case
including the status quo variants. The roof limit stays 233 kWp including the existing plant.

1. REVOL-E-TION: a pre-existing size whose capex is not considered (capex_block_preexisting False)
   and that is not replaced within the stage carries no cost and no residual credit. Before the
   seventh adaptation (src/revoletion/NOTICE) it earned a residual credit of 25/30 of its price
   per five-year stage, for an asset nobody paid for.
2. Config: pv_preexisting.size_kwp per depot, Depot B 233, Depot A absent.
3. ScenarioBuilder: stage 1 writes the existing plant, every stage books it without capex, and a
   chain that could mix the uncharged existing plant with new PV in one block is refused.
4. The status quo variants of Depot B keep the existing plant and build no new PV.
5. D11 vintage correction: the existing plant creates no vintage.
6. Depot A: the stage scenarios regenerated from the current configs equal the v3.1 run.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/base.yaml"
DEPOT_B = REPO / "configs/depots/depot_b_180d.yaml"
DEPOT_A = REPO / "configs/depots/depot_a.yaml"
DEPOT_B_TEMPLATE = REPO / "data/processed/inputs/depot_b/scenarios/base_180d.csv"
DEPOT_B_EXISTING_KWP = 233  # docs/parameters_matrix.csv (D84)


def _run_variant():
    spec = importlib.util.spec_from_file_location("run_variant_d84", REPO / "scripts/run_variant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- 1. REVOL-E-TION: no residual for a pre-existing size nobody paid for --------------------


def _eco(prj_years: int = 5):
    from revoletion.economics.params import EcoParams

    dti = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    return EcoParams(
        prj_duration_yrs=prj_years,
        discount_rate=0.06,
        compensate_sim_prj=True,
        eval_yr_rat=1 / 365,
        sim_yr_rat=1 / 365,
        eval_prj_rat=1 / (prj_years * 365),
        sim_prj_rat=1 / (prj_years * 365),
        dti_sim=dti,
        dti_eval=dti,
        timestep_hours=1.0,
    )


def _capex(consider: bool, age: int = 0, ls: int = 30):
    from revoletion.economics.evaluators import CapexEvaluator

    return CapexEvaluator(
        name="pv_block",
        eco=_eco(),
        spec=1.0,
        fix=0.0,
        consider_preexisting=consider,
        ls=ls,
        age_preexisting=age,
        ccr=1.0,
        residual_at_ls=0.0,
    )


def test_uncharged_preexisting_size_earns_no_residual_credit():
    ev = _capex(consider=False)
    assert list(ev._calc_cashflow_preexisting(1000.0)) == [0.0] * 6
    ev.evaluate(size_preexisting=1000.0, size_expansion=0.0)
    assert ev.prj == 0.0 and ev.dis == 0.0


def test_charged_preexisting_size_is_unchanged():
    """The stage-linked case of every other block (capex flag True): bought at the stage start,
    linear residual 25/30 at the end of the five-year stage, as before."""
    factors = _capex(consider=True)._calc_cashflow_factor_preexisting()
    assert factors[0] == 1.0
    assert factors[-1] == pytest.approx(-25 / 30)


def _solver_available() -> bool:
    """Return True if a solver for the scenario runs is usable here, Gurobi with a licence or HiGHS."""
    from tests.fixtures.solvers import solver_usable

    return solver_usable()


@pytest.mark.skipif(not _solver_available(), reason="no usable solver (Gurobi licence or HiGHS)")
def test_solved_scenario_books_no_capex_for_an_uncharged_preexisting_source(tmp_path):
    """End to end through REVOL-E-TION: the fixture's source is pre-existing with the capex flag
    False. With a price on it (a test number, not a parameter) the block's capex must stay zero,
    upstream reported a negative capex (the residual credit)."""
    from tests.fixtures.minimal_revoletion_scenario import build_minimal_scenario
    from tests.fixtures.revoletion_harness import run_scenario

    df = build_minimal_scenario(include_gen=True)
    df.loc[(df["block"] == "gen") & (df["key"] == "capex_spec"), "test"] = 0.5
    path = tmp_path / "s.csv"
    df.to_csv(path, index=False)
    result = run_scenario(path, tmp_path / "out")
    assert result.status == "successful", result.exception
    summary = pd.read_csv(sorted(Path(result.output_dir).rglob("*_summary.csv"))[-1])
    gen = summary[summary["block"] == "gen"].set_index("key")
    gen = gen[gen.columns[-1]]
    capex_keys = [
        k for k in gen.index if str(k).startswith("capex_") and str(k).split("_")[-1] in ("init", "prj", "dis", "ann")
    ]
    assert "capex_prj" in capex_keys
    for key in capex_keys:
        assert float(gen[key]) == 0.0, key


def test_uncharged_preexisting_size_replaced_within_the_stage_keeps_upstream_residual():
    """Only the empty case changes: a replacement inside the stage is bought and keeps its residual."""
    factors = _capex(consider=False, age=28)._calc_cashflow_factor_preexisting()
    assert factors[2] == 1.0
    assert factors[-1] < 0.0


# --- 2. config -------------------------------------------------------------------------------


def test_depot_b_carries_the_existing_plant_and_depot_a_none():
    from tandem.plan.config_loader import MultiStageConfig

    depot_b = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_B)])
    depot_a = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_A)])
    assert depot_b.pv_preexisting_size_kwp == DEPOT_B_EXISTING_KWP
    assert depot_b.pv_roof_size_block_max_kwp == DEPOT_B_EXISTING_KWP  # roof incl. the existing plant
    assert depot_a.pv_preexisting_size_kwp is None


def test_existing_plant_todo_is_refused(tmp_path):
    import yaml

    from tandem.plan.config_loader import TODO_PARAM, MultiStageConfig

    extra = tmp_path / "todo.yaml"
    extra.write_text(yaml.safe_dump({"pv_preexisting": {"size_kwp": TODO_PARAM}}))
    cfg = MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_A), str(extra)])
    assert "pv_preexisting.size_kwp" in cfg.unsourced_parameters()


def test_unknown_key_is_refused(tmp_path):
    import yaml

    from tandem.plan.config_loader import MultiStageConfig

    extra = tmp_path / "bad.yaml"
    extra.write_text(yaml.safe_dump({"pv_preexisting": {"size_kw": 1.0}}))
    with pytest.raises(ValueError, match="pv_preexisting"):
        MultiStageConfig.from_yaml_chain([str(BASE), str(DEPOT_A), str(extra)])


# --- 3. ScenarioBuilder ----------------------------------------------------------------------


def _pv_template(**over) -> pd.DataFrame:
    rows = {
        "size_block_preexisting": "0",
        "capex_block_preexisting": "True",
        "size_block_max": "None",
        "invest_block": "True",
    }
    rows.update(over)
    return pd.DataFrame([("pv", k, v) for k, v in rows.items()], columns=["block", "key", "test"]).astype(object)


def _builder(existing_kwp, roof_kwp=None):
    from tandem.plan.scenario_builder import ScenarioBuilder

    builder = ScenarioBuilder.__new__(ScenarioBuilder)
    builder.template = _pv_template()
    builder.config = SimpleNamespace(pv_preexisting_size_kwp=existing_kwp, pv_roof_size_block_max_kwp=roof_kwp)
    builder.unsourced = set()
    return builder


def _row(df, key):
    return df.loc[(df["block"] == "pv") & (df["key"] == key), "test"].values[0]


def test_first_stage_writes_the_existing_plant_without_capex():
    builder = _builder(DEPOT_B_EXISTING_KWP, DEPOT_B_EXISTING_KWP)
    out = builder._apply_pv_preexisting(_pv_template(), "test", previous_stage_results=None)
    out = builder._apply_pv_roof_limit(out, "test")
    builder._check_pv_preexisting(out, "test")
    assert float(_row(out, "size_block_preexisting")) == pytest.approx(233000.0)
    assert _row(out, "capex_block_preexisting") is False


def test_later_stage_keeps_the_linked_plant_without_capex():
    builder = _builder(DEPOT_B_EXISTING_KWP, DEPOT_B_EXISTING_KWP)
    linked = _pv_template(size_block_preexisting="233000.0")  # what _apply_stage_linking wrote
    out = builder._apply_pv_preexisting(linked, "test", previous_stage_results={"pv_size_total": 233000.0})
    assert _row(out, "size_block_preexisting") == "233000.0"
    assert _row(out, "capex_block_preexisting") is False


def test_new_pv_carried_next_to_the_existing_plant_is_refused():
    builder = _builder(DEPOT_B_EXISTING_KWP, 400.0)
    linked = _pv_template(size_block_preexisting="300000.0")
    with pytest.raises(NotImplementedError, match="D84"):
        builder._apply_pv_preexisting(linked, "test", previous_stage_results={"pv_size_total": 300000.0})


@pytest.mark.parametrize("roof_kwp", [400.0, None])
def test_roof_above_the_existing_plant_is_refused_while_pv_is_investable(roof_kwp):
    builder = _builder(DEPOT_B_EXISTING_KWP, roof_kwp)
    out = builder._apply_pv_preexisting(_pv_template(), "test", previous_stage_results=None)
    out = builder._apply_pv_roof_limit(out, "test")
    with pytest.raises(NotImplementedError, match="D84"):
        builder._check_pv_preexisting(out, "test")


def test_roof_below_the_existing_plant_is_refused():
    builder = _builder(DEPOT_B_EXISTING_KWP, 0.0)
    out = builder._apply_pv_preexisting(_pv_template(), "test", previous_stage_results=None)
    out = builder._apply_pv_roof_limit(out, "test")
    with pytest.raises(ValueError, match="below the existing"):
        builder._check_pv_preexisting(out, "test")


def test_no_pv_investment_allows_any_roof_above_the_plant():
    builder = _builder(DEPOT_B_EXISTING_KWP, 400.0)
    out = builder._apply_pv_preexisting(_pv_template(invest_block=False), "test", previous_stage_results=None)
    out = builder._apply_pv_roof_limit(out, "test")
    builder._check_pv_preexisting(out, "test")  # no new PV can be bought, nothing to mix


def test_without_existing_plant_the_template_is_untouched():
    builder = _builder(None, 340.0)
    template = _pv_template()
    out = builder._apply_pv_preexisting(template.copy(), "test", previous_stage_results=None)
    builder._check_pv_preexisting(out, "test")
    pd.testing.assert_frame_equal(out, template)


# --- 4. Depot B variants on the real template --------------------------------------------------

DEPOT_B_VARIANTS = [
    "depot_b_charger_50kw",
    "depot_b_diesel_only",
    "depot_b_energy_status_quo",
    "depot_b_diesel_energy_status_quo",
]


@pytest.mark.parametrize("variant", DEPOT_B_VARIANTS)
def test_every_depot_b_chain_carries_the_existing_plant(variant):
    from tandem.plan.config_loader import MultiStageConfig

    spec = _run_variant().VARIANTS[variant]
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in spec["configs"]])
    assert cfg.pv_preexisting_size_kwp == DEPOT_B_EXISTING_KWP
    assert cfg.pv_roof_size_block_max_kwp == DEPOT_B_EXISTING_KWP
    cfg.check_runnable()


@pytest.mark.skipif(not DEPOT_B_TEMPLATE.is_file(), reason="Depot B template not present (data/ not in git)")
@pytest.mark.parametrize(
    "variant, invest",
    [("depot_b_charger_50kw", True), ("depot_b_energy_status_quo", False), ("depot_b_diesel_energy_status_quo", False)],
)
def test_depot_b_first_stage_on_the_real_template(variant, invest, tmp_path):
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.scenario_builder import ScenarioBuilder

    spec = _run_variant().VARIANTS[variant]
    cfg = MultiStageConfig.from_yaml_chain([str(REPO / c) for c in spec["configs"]])
    builder = ScenarioBuilder(REPO / spec["scenario"], cfg)
    out = tmp_path / "stage_2025.csv"
    builder.create_stage_scenario(
        stage_year=2025, output_path=out, previous_stage_results=None, electrified_vehicle_ids=None
    )
    df = pd.read_csv(out, dtype=str, keep_default_na=False).set_index(["block", "key"]).iloc[:, 0]
    assert float(df[("pv", "size_block_preexisting")]) == pytest.approx(233000.0)
    assert df[("pv", "capex_block_preexisting")] == "False"
    assert float(df[("pv", "size_block_max")]) == pytest.approx(233000.0)
    assert (df[("pv", "invest_block")] == "True") is invest


# --- 5. vintage correction -------------------------------------------------------------------


def test_existing_plant_creates_no_vintage():
    from tandem.plan.vintage import build_capacity_vintages, compute_vintage_correction

    results = {
        y: {"pv_size_total": 233000.0, "pv_size_invest": 0.0, "ess_size_invest": 0.0, "grid_size_g2s_invest": 0.0}
        for y in (2025, 2030)
    }
    prices = {2025: {"pv": 0.8, "ess": 0.5, "grid": 0.28}, 2030: {"pv": 0.6, "ess": 0.4, "grid": 0.28}}
    vintages = build_capacity_vintages(results, prices, {"pv": 30, "ess": 15, "grid": 40}, retire_after_lifespan=True)
    assert vintages == []
    corr = compute_vintage_correction(vintages, [2025, 2030], prices, 2025, 0.06, 5.0)
    assert corr.delta_discounted_eur == 0.0


# --- 6. Depot A unchanged ----------------------------------------------------------------------

DEPOT_A_REFERENCES = {
    "depot_a_base": REPO / "runs/depot_a_base",
    "depot_a_diesel_only": REPO / "runs/depot_a_diesel_only",
}


@pytest.mark.xfail(
    reason=(
        "neue Referenzlaeufe nach D108: the pinned reference run predates the D108 cost parameters "
        "(templates and stage values changed, decision D108, D114), re-pin after the next base run"
    ),
    strict=False,
)
@pytest.mark.parametrize("variant", sorted(DEPOT_A_REFERENCES))
def test_depot_a_chains_regenerate_bit_identically(variant, tmp_path):
    """The current configs of the variant (not the run's snapshot) rebuild every stage scenario of
    the v3.1 run line for line, and every stage log to its recorded hash."""
    from tandem.plan import global_optimum as go

    folder = DEPOT_A_REFERENCES[variant]
    if not (folder / "multi_stage_results.json").is_file():
        pytest.skip(f"{folder} not present")
    ref = go.ReferenceRun.load(folder, REPO)
    if not ref.template.is_file():
        pytest.skip("Depot A template not present (data/ not in git)")
    spec = _run_variant().VARIANTS[variant]
    ref = dataclasses.replace(ref, config_files=[REPO / c for c in spec["configs"]])
    files = go.regenerate_reference_stages(ref, tmp_path, verify=True)  # raises on any difference
    assert sorted(files) == [2025, 2030, 2035, 2040, 2045, 2050]
