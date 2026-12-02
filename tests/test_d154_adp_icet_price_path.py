"""D154 (1): the closed-form diesel truck capital of the ADP follows the diesel truck price path
(icet_costs.capex_eur_by_year, D108 2) exactly as the stage chain books it
(SequentialStageOptimizer._diesel_opex_for_stage, ic.capex_for(year)). Before the fix the ADP used the
flat 2025 price for every stage. Without a path (configs/no_tech_learning.yaml) both stay on the flat
price."""

from pathlib import Path

import pytest

from tandem.plan.config_loader import MultiStageConfig, discount_factor
from tandem.plan.diesel_opex import icet_capex_for_stage_present_value
from tandem.plan.fleet_state import ICET
from tandem.plan.timing.hybrid import Period, truck_period_cost, vehicle_cost_params_from_chain
from tandem.plan.timing.run import REPO, depot_chain

ROWS = {"capex_fix_glider": 1.0, "capex_spec": 1.0, "size_storage_preexisting": 1.0, "ls": 8.0, "ccr": 1.0,
        "opex_spec_dist": 0.1}  # synthetic BET rows, the diesel capital does not read them


def _config(depot, extra=()):
    configs, _, _ = depot_chain(depot)
    return MultiStageConfig.from_yaml_chain([str(c) for c in configs] + [str(REPO / e) for e in extra])


def _adp_capital(config, year, k):
    pr = vehicle_cost_params_from_chain(config, lambda y, key: ROWS[key], "stage_constant")
    return truck_period_cost(pr, 50_000.0, 0.7, ICET, Period(year, int(config.stage_duration_years), k))["capital"]


def _chain_formula(config, year):
    """Per-truck form of sequential_optimizer._diesel_opex_for_stage, icet_capex_discounted_eur."""
    ic = config.icet_costs
    base = min(config.stages)
    return icet_capex_for_stage_present_value(1, ic.capex_for(year), ic.ls_years,
                                              float(config.stage_duration_years), config.wacc) \
        * discount_factor(year, base, config.wacc)


@pytest.mark.parametrize("depot", ["depot_a", "depot_b", "uk_depot_c"])
def test_adp_diesel_capital_follows_the_price_path(depot):
    config = _config(depot)
    ic = config.icet_costs
    assert ic.capex_eur_by_year, "the base chain carries a diesel truck price path (D108 2)"
    prices = [ic.capex_for(int(y)) for y in config.stages]
    assert len(set(prices)) > 1  # otherwise the test cannot tell the flat price from the path
    for k, year in enumerate(config.stages):
        assert _adp_capital(config, int(year), k) == pytest.approx(_chain_formula(config, int(year)), rel=1e-12)


def test_adp_diesel_capital_without_a_path_stays_flat():
    config = _config("depot_a", ("configs/no_tech_learning.yaml",))
    ic = config.icet_costs
    assert not ic.capex_eur_by_year
    for k, year in enumerate(config.stages):
        assert ic.capex_for(int(year)) == ic.capex_eur_per_vehicle
        assert _adp_capital(config, int(year), k) == pytest.approx(_chain_formula(config, int(year)), rel=1e-12)


def _log_present(depot):
    _, scenario, _ = depot_chain(depot)
    return Path(scenario).parent.parent.joinpath("timeseries", "bev_log_365d.csv").is_file()


@pytest.mark.parametrize("extra", [(), ("configs/no_tech_learning.yaml",)])
def test_adp_diesel_capital_equals_the_capital_the_chain_books(tmp_path, extra):
    """Against the chain's own booking, not a copy of its formula: _diesel_opex_for_stage of the real
    optimizer, per ICET truck, in every stage."""
    if not _log_present("depot_a"):
        pytest.skip("365-day log not present")
    from tandem.plan.sequential_optimizer import SequentialStageOptimizer

    configs, scenario, _ = depot_chain("depot_a")
    config = MultiStageConfig.from_yaml_chain([str(c) for c in configs] + [str(REPO / e) for e in extra]
                                              + [str(REPO / "tests/fixtures/toll_shares_synthetic.yaml")])
    opt = SequentialStageOptimizer(config, scenario, tmp_path / "run")
    opt.fleet_state.advance_stage(0, 0)  # stage 0 all on diesel
    n_icet = opt.fleet_state.fleet_size
    for k, year in enumerate(config.stages):
        booked = opt._diesel_opex_for_stage(0, int(year), {"npv_discounted": -1.0})["icet_capex_discounted_eur"]
        assert _adp_capital(config, int(year), k) == pytest.approx(booked / n_icet, rel=1e-12), year
