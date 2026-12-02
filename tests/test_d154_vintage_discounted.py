"""D154 (2): the vintage correction charges a stage the share of an asset's price that REVOL-E-TION
books into the stage's npv. npv = -totex_dis, totex_dis contains capex_dis: the purchase at the stage
start minus the linear residual at the stage end discounted with the scenario's WACC,
1 - (L - tau)/L (1 + r)^-tau (0.72465 at L = 8, tau = 5, r = 0.063725). Before the fix the vintage
used the undiscounted capex_prj share tau/L (0.625), so the vintage KPI npv_total_discounted_tco_vintage_eur
mixed two bases. Numbers below are the measured REVOL-E-TION values of runs/depot_a_base stage 2025
(bev0 capex_prj 203,434.795, capex_dis 235,870.572, scenario wacc 0.063725), where present."""

from pathlib import Path

import pandas as pd
import pytest

from tandem.plan import vintage
from tandem.plan.residual import stage_charge_fraction

REPO = Path(__file__).resolve().parents[1]
WACC = 0.063725  # the base chain's WACC, read from the run below where the run is present


def test_discounted_fraction_is_the_revoletion_capex_dis_share():
    assert stage_charge_fraction(8, 5, WACC) == pytest.approx(1 - 3 / 8 * (1 + WACC) ** -5, rel=1e-12)
    assert stage_charge_fraction(8, 5, WACC) == pytest.approx(0.72465, abs=5e-6)
    # with zero WACC the share is the undiscounted capex_prj share tau / L
    assert stage_charge_fraction(8, 5, 0.0) == pytest.approx(5 / 8)
    assert stage_charge_fraction(30, 5, 0.0) == pytest.approx(5 / 30)


def test_lifespan_shorter_than_the_stage_is_replaced_inside_it():
    """REVOL-E-TION buys again at t = L inside the stage (CapexEvaluator._calc_cashflow_factors)."""
    r = 0.05
    assert stage_charge_fraction(4, 5, r) == pytest.approx(1 + 1.05 ** -4 - 3 / 4 * 1.05 ** -5, rel=1e-12)
    assert stage_charge_fraction(5, 5, r) == pytest.approx(1.0)


def test_vintage_charge_uses_the_wacc_it_is_given():
    v = vintage.CapacityVintage("pv", 2025, 1.0, 1.0, 30)
    out = vintage.compute_vintage_correction([v], [2025, 2030], {2025: {"pv": 1.0}, 2030: {"pv": 0.8}},
                                             2025, WACC, 5)
    f = 1 - 25 / 30 * (1 + WACC) ** -5
    assert out.vintage_charge_eur == pytest.approx(f * (1 + (1 + WACC) ** -5), rel=1e-12)
    assert out.delta_discounted_eur == pytest.approx(0.2 * f * (1 + WACC) ** -5, rel=1e-12)


def _summary(run, year):
    hits = sorted((REPO / "runs" / run / "revoletion").glob(f"*scenario_stage_{year}/*_summary.csv"))
    if not hits:
        pytest.skip(f"runs/{run} not present")
    df = pd.read_csv(hits[0], header=None, names=["block", "key", "value"], dtype=str)
    return {(b, k): v for b, k, v in zip(df.block, df.key, df.value)}


def test_fraction_reproduces_the_capex_dis_of_a_real_run():
    from tandem.plan.results_parser import ResultsParser

    s = _summary("depot_a_base", 2025)
    stage = REPO / "runs/depot_a_base/stages/scenario_stage_2025.csv"
    wacc = ResultsParser._read_scenario_value(stage, "scenario", "wacc")
    prj = ResultsParser._read_scenario_value(stage, "scenario", "prj_duration")
    ls = float(s[("bev0", "ls")])
    capex_prj, capex_dis = float(s[("bev0", "capex_prj")]), float(s[("bev0", "capex_dis")])
    price = capex_prj / stage_charge_fraction(ls, prj, 0.0)
    assert price * stage_charge_fraction(ls, prj, wacc) == pytest.approx(capex_dis, rel=1e-9)
    # and npv is minus totex_dis, the discounted basis
    assert float(s[("scenario", "npv")]) == pytest.approx(-float(s[("scenario", "totex_dis")]), rel=1e-12)


def _run(name):
    run = REPO / "runs" / name
    if not (run / "multi_stage_results.json").is_file() or not (run / "vintage_correction.json").is_file():
        pytest.skip(f"runs/{name} not present")
    return run


@pytest.mark.parametrize("name", ["depot_a_base", "depot_a_diesel_only"])
def test_recompute_with_the_old_share_reproduces_the_stored_correction(name, monkeypatch, tmp_path):
    """The recomputation without a solve rebuilds the same vintages as the chain did: with the old
    undiscounted share it returns the stored correction stage by stage."""
    from tandem.plan import vintage_run

    run = _run(name)
    stored = __import__("json").loads((run / "vintage_correction.json").read_text(encoding="utf-8"))
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    orig = vintage.stage_charge_fraction
    monkeypatch.setattr(vintage, "stage_charge_fraction", lambda L, tau, wacc: orig(L, tau, 0.0))
    old = vintage_run.recompute_run(run, tmp_path / "out")
    for y, d in stored["by_stage_delta_eur"].items():
        assert old["vintage_correction"]["by_stage_delta_eur"][y] == pytest.approx(d, rel=1e-9, abs=1e-6)
    assert old["npv_total_discounted_tco_vintage_eur_new"] == pytest.approx(
        old["npv_total_discounted_tco_vintage_eur_old"], rel=1e-12)
    monkeypatch.undo()
    new = vintage_run.recompute_run(run, tmp_path / "out")
    # every on-books delta grows by the ratio of the shares, never shrinks in magnitude
    assert abs(new["vintage_correction_total_discounted_eur_new"]) >= abs(
        new["vintage_correction_total_discounted_eur_old"])
    assert (tmp_path / "out" / f"{name}_vintage.json").is_file()
    assert {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()} == before  # read only


def test_recompute_refuses_to_write_into_the_run(tmp_path):
    from tandem.plan import vintage_run

    run = _run("depot_a_base")
    with pytest.raises(ValueError, match="never writes into the run folder"):
        vintage_run.recompute_run(run, run / "vintage_new")
