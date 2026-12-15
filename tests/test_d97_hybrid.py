"""D97 (b): the hybrid ADP (the internal project notes. Pure, no solver.

Vehicle cost numbers below are synthetic (a hand calculation needs round numbers), never model values.
The depot cost is a stub function of the BET counts, no LP. Real trucks only enter through the D66
fixture (tests/d66_support.py) for the LP count of the dry run."""

import math

import numpy as np
import pytest

from tandem.plan.diesel_opex import diesel_opex_split_present_value, icet_capex_for_stage_present_value
from tandem.plan.config_loader import discount_factor
from tandem.plan.fleet_state import BET, ICET, first_replacement_stages
from tandem.plan.timing.dp import backward_dp
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.hybrid import (
    DepotGrid,
    Period,
    VehicleCostParams,
    VehicleCostTable,
    aggregate,
    axes_of,
    axis_nodes,
    build_depot_grid,
    build_period_space,
    build_periods,
    check_settings,
    coarse_grid,
    costs_as_dicts,
    dense_backward_dp,
    depot_cost_at_node,
    depot_weights,
    due_periods,
    fill_axis,
    interpolation_error,
    lp_plan,
    period_cost_arrays,
    retime_trucks,
    stage_assignment,
    switch_periods,
    truck_period_cost,
    validation_points,
)
from tandem.plan.timing.space import build_space
from tests.test_d66_groups import _toy

YEARS = (2025, 2030, 2035, 2040, 2045, 2050)
MAX_AGE = 7.7  # synthetic, the toy's ages and due stages were written for it (tests/test_d66_groups.py)


def _config_max_age():
    from tests.d66_support import base_config

    return float(base_config()["fleet_replacement"]["icet_max_age_years"])


def _params(rate_mode="stage_constant", toll=True, lump_sum=False):
    """Synthetic round numbers for the hand calculation, not model values."""
    flat = lambda v: {y: v for y in YEARS}  # noqa: E731
    return VehicleCostParams(
        base_year=2025,
        wacc=0.05,
        stage_years=YEARS,
        stage_duration=5,
        icet_capex_eur=100_000.0,
        icet_ls_years=8,
        diesel_fuel_eur_per_km={2025: 0.40, 2030: 0.50, 2035: 0.60, 2040: 0.60, 2045: 0.60, 2050: 0.60},
        diesel_maintenance_eur_per_km=0.0 if lump_sum else 0.20,
        diesel_maintenance_eur_per_year=1_000.0 if lump_sum else 0.0,
        bet_capex_eur={
            2025: 200_000.0,
            2030: 180_000.0,
            2035: 160_000.0,
            2040: 150_000.0,
            2045: 140_000.0,
            2050: 130_000.0,
        },
        bet_ls_years=8,
        bet_maintenance_eur_per_km=flat(0.15),
        toll_diesel_eur_per_km=flat(0.30) if toll else None,
        toll_bet_eur_per_km={2025: 0.0, 2030: 0.10, 2035: 0.20, 2040: 0.20, 2045: 0.20, 2050: 0.20} if toll else None,
        rate_mode=rate_mode,
    )


# --- annual vehicle cost against a hand calculation ----------------------------------------------


def test_annual_vehicle_cost_matches_hand_calculation():
    q = 1.05
    p = Period(2027, 1, 0)
    df = q**-2
    # production stage booking of a truck with ls 8 over 5 years: price now, residual 3/8 after 5 years
    stage_factor = 1.0 - (3.0 / 8.0) / q**5
    per_year = stage_factor / sum(q**-t for t in range(5))
    km, share = 50_000.0, 0.8

    icet = truck_period_cost(_params(), km, share, ICET, p)
    assert icet["capital"] == pytest.approx(100_000.0 * per_year * df, rel=1e-12)
    assert icet["fuel"] == pytest.approx(km * 0.40 / q * df, rel=1e-12)
    assert icet["maintenance"] == pytest.approx(km * 0.20 / q * df, rel=1e-12)
    assert icet["toll"] == pytest.approx(km * share * 0.30 / q * df, rel=1e-12)
    assert icet["total"] == pytest.approx(sum(icet[k] for k in ("capital", "fuel", "maintenance", "toll")))

    bet = truck_period_cost(_params(), km, share, BET, p)
    assert bet["capital"] == pytest.approx(200_000.0 * per_year * df, rel=1e-12)
    assert bet["fuel"] == 0.0  # BET energy stays in the depot LP (design point 2)
    assert bet["maintenance"] == pytest.approx(km * 0.15 / q * df, rel=1e-12)
    assert bet["toll"] == pytest.approx(0.0)


def test_lump_sum_maintenance_is_charged_at_the_begin_of_the_year():
    q = 1.05
    p = Period(2031, 1, 1)
    c = truck_period_cost(_params(lump_sum=True), 10_000.0, 0.5, ICET, p)
    assert c["maintenance"] == pytest.approx(1_000.0 * q**-6, rel=1e-12)


def test_linear_rate_mode_interpolates_between_stage_points():
    q = 1.05
    c = truck_period_cost(_params(rate_mode="linear"), 10_000.0, 0.5, ICET, Period(2027, 1, 0))
    assert c["fuel"] == pytest.approx(10_000.0 * (0.40 + 0.4 * 0.10) / q * q**-2, rel=1e-12)
    b = truck_period_cost(_params(rate_mode="linear"), 10_000.0, 0.5, BET, Period(2027, 1, 0))
    assert b["toll"] == pytest.approx(10_000.0 * 0.5 * 0.04 / q * q**-2, rel=1e-12)


def test_stage_period_cost_is_the_production_stage_term():
    """A five-year period books exactly what SequentialStageOptimizer._diesel_opex_for_stage books for
    an ICET (fuel and maintenance after D41 b, ICET capital after D54, toll after D25)."""
    pr = _params()
    for k, year in enumerate(YEARS):
        to_base = discount_factor(year, 2025, pr.wacc)
        fuel, mnt = diesel_opex_split_present_value(
            {"v": ICET}, {"v": 40_000.0}, pr.diesel_fuel_eur_per_km[year], 5, pr.wacc, 0.0, maintenance_eur_per_km=0.20
        )
        cap = icet_capex_for_stage_present_value(1, 100_000.0, 8, 5, pr.wacc)
        from tandem.plan.toll import toll_terms_by_vehicle

        toll = toll_terms_by_vehicle(
            {"v": ICET}, {"v": 40_000.0}, {"v": 0.7}, 0.30, pr.toll_bet_eur_per_km[year], 5, pr.wacc, to_base
        )["v"]["toll_diesel_discounted_eur"]
        got = truck_period_cost(pr, 40_000.0, 0.7, ICET, Period(year, 5, k))["total"]
        assert got == pytest.approx((fuel + mnt + cap) * to_base + toll, rel=1e-12)


@pytest.mark.parametrize("powertrain", [ICET, BET])
def test_annual_costs_of_a_constant_stage_sum_to_the_stage_cost(powertrain):
    pr = _params()
    annual = build_periods(YEARS, 5, "annual")
    for k, year in enumerate(YEARS):
        parts = [truck_period_cost(pr, 30_000.0, 0.6, powertrain, p)["total"] for p in annual if p.stage_index == k]
        stage = truck_period_cost(pr, 30_000.0, 0.6, powertrain, Period(year, 5, k))["total"]
        assert sum(parts) == pytest.approx(stage, rel=1e-12)


# --- periods, due periods, space -------------------------------------------------------------


def test_periods_cover_the_horizon_of_the_chain():
    annual = build_periods(YEARS, 5, "annual")
    assert len(annual) == 26
    assert [p.year for p in annual[:6]] == [2025, 2026, 2027, 2028, 2029, 2030]
    assert annual[-1] == Period(2050, 5, 5)
    assert sum(p.duration for p in annual) == 30
    assert build_periods(YEARS, 5, "stage") == tuple(Period(y, 5, k) for k, y in enumerate(YEARS))


def test_due_periods_on_the_stage_grid_are_the_production_rule():
    from tests.d66_support import depot_trucks

    for depot in ("depot_a", "depot_b"):
        trucks = depot_trucks(depot)
        ages = {t.vehicle_id: t.start_age_years for t in trucks}
        assert due_periods(ages, MAX_AGE, build_periods(YEARS, 5, "stage")) == first_replacement_stages(
            ages, MAX_AGE, 5.0
        )


def test_annual_due_period_is_the_first_year_at_maximum_age():
    annual = build_periods(YEARS, 5, "annual")
    due = due_periods({"a": 6.5, "b": 0.5, "c": 7.7}, MAX_AGE, annual)
    assert annual[due["a"]].year == 2027  # 6.5 + 2 >= 7.7, 6.5 + 1 < 7.7
    assert annual[due["b"]].year == 2033
    assert due["c"] == 0


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
def test_stage_resolution_space_is_the_five_year_space(mode, floor):
    stage = build_periods(YEARS, 5, "stage")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, stage), BandRule.single(), tie_break="annual_km_desc")
    hyb = build_period_space(groups, stage, len(YEARS), mode, c3_floor_in_b=floor)
    ref = build_space(
        build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc"), len(YEARS), mode, c3_floor_in_b=floor
    )
    for t in range(len(YEARS)):
        assert list(hyb.iter_states(t)) == list(ref.iter_states(t))
        assert hyb.floor(t) == ref.floor(t)


def test_c3_floor_holds_in_every_year_of_its_stage():
    annual = build_periods(YEARS, 5, "annual")
    groups = build_groups(retime_trucks(_toy(), MAX_AGE, annual), BandRule.single(), tie_break="annual_km_desc")
    sp = build_period_space(groups, annual, len(YEARS), "A", c3_floor_in_b=False)
    ref = build_space(
        build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc"), len(YEARS), "A", c3_floor_in_b=False
    )
    for i, p in enumerate(annual):
        assert sp.c3_floor[i] == ref.c3_floor[p.stage_index]


# --- depot grid and interpolation (stub LP cost, no solver) ------------------------------------


def _stub_depot(m):
    """Stub depot cost, smooth and increasing in the BET counts, not a model value."""
    a, b = m
    return 50_000.0 + 9_000.0 * a + 7_000.0 * b + 400.0 * math.sqrt(1.0 + a * b) + 30.0 * a * a


def test_multilinear_is_exact_at_nodes_and_for_bilinear_functions():
    grid = DepotGrid([(0,), (1,)], [[(0, 2, 4, 6), (0, 3, 5)]])
    bilinear = {n: 10.0 + 2.0 * n[0] - 3.0 * n[1] + 0.5 * n[0] * n[1] for n in grid.nodes(0)}
    pts = np.array([[a, b] for a in range(7) for b in range(6)], dtype=float)
    got = grid.interpolate(0, bilinear, pts)
    want = 10.0 + 2.0 * pts[:, 0] - 3.0 * pts[:, 1] + 0.5 * pts[:, 0] * pts[:, 1]
    assert np.allclose(got, want)
    with pytest.raises(ValueError):
        grid.interpolate(0, bilinear, [[7, 0]])  # no extrapolation


def test_interpolation_error_metric_at_intermediate_points():
    grid = DepotGrid([(0,), (1,)], [[axis_nodes(0, 16, 5), axis_nodes(0, 63, 5)]])
    values = {n: _stub_depot(n) for n in grid.nodes(0)}
    pts = validation_points(grid, 0, 6, seed=87)
    assert pts and all(p not in set(grid.nodes(0)) for p in pts)
    exact = {p: _stub_depot(p) for p in pts}
    rep = interpolation_error(grid, 0, values, exact, threshold_eur=10_000.0, threshold_pct=0.5)
    approx = grid.interpolate(0, values, np.asarray(pts, dtype=float))
    errs = [abs(a - exact[p]) for a, p in zip(approx, pts)]
    assert rep["max_abs_eur"] == pytest.approx(max(errs))
    assert rep["max_pct"] == pytest.approx(max(100.0 * e / exact[p] for e, p in zip(errs, pts)))
    assert rep["max_abs_eur"] > 0.0  # the stub is not bilinear
    assert rep["verdict"] in ("below both thresholds", "above a threshold")
    # a quadratic term of 30 EUR per BET squared over cells of 4 BET: a few hundred EUR, below the staffel
    assert rep["verdict"] == "below both thresholds"


def test_coarse_grid_error_needs_no_extra_lp():
    full = DepotGrid([(0,), (1,)], [[tuple(range(7)), tuple(range(6))]])
    values = {n: _stub_depot(n) for n in full.nodes(0)}
    cg = coarse_grid(full, 3)
    assert cg.nodes_by_stage[0] == ((0, 3, 6), (0, 3, 5))  # equidistant, rounded half up
    exact = {n: v for n, v in values.items() if n not in set(cg.nodes(0))}
    rep = interpolation_error(cg, 0, {n: values[n] for n in cg.nodes(0)}, exact, threshold_eur=1e4, threshold_pct=0.5)
    assert len(rep["points"]) == len(exact) and rep["max_abs_eur"] > 0


def test_infinite_node_only_spreads_into_its_cells():
    grid = DepotGrid([(0,)], [[(0, 2, 4)]])
    vals = {(0,): 1.0, (2,): 2.0, (4,): math.inf}
    got = grid.interpolate(0, vals, [[0], [1], [2], [3]])
    assert list(got[:3]) == [1.0, 1.5, 2.0] and math.isinf(got[3])


def test_fill_axis_spreads_by_group_size_oldest_first():
    groups = build_groups(_toy(), BandRule.quantile(2), tie_break="annual_km_desc")
    axes = axes_of(groups, "class")
    assert [[groups.groups[gi].key[0] for gi in ax] for ax in axes] == [[1, 1], [2, 2]]
    for m in [(0, 0), (1, 1), (3, 2), (4, 2)]:
        n = fill_axis(groups, axes, m)
        assert aggregate(n, axes) == m
        assert all(0 <= c <= s for c, s in zip(n, groups.sizes))


def test_depot_cost_at_node_removes_exactly_the_closed_form_vehicle_cost():
    groups = build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc")
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    share = {v: 0.5 for v in km}
    table = VehicleCostTable(_params(), groups, build_periods(YEARS, 5, "stage"), km, share)
    bet = ["bev3", "bev4"]
    d = 123_456.0
    stage_cost = d + table.set_cost(1, bet)
    assert depot_cost_at_node(stage_cost, bet, table, 1) == pytest.approx(d)
    assert math.isinf(depot_cost_at_node(None, bet, table, 1))


# --- DP: monotonicity, equality with backward_dp, reduction to the five-year DP ----------------


def _hybrid_setup(resolution, mode, floor, depot_fleet, rule=None, max_nodes=9, rate_mode="stage_constant"):
    periods = build_periods(YEARS, 5, resolution)
    groups = build_groups(
        retime_trucks(_toy(), MAX_AGE, periods), rule or BandRule.single(), tie_break="annual_km_desc"
    )
    space = build_period_space(groups, periods, len(YEARS), mode, c3_floor_in_b=floor)
    weights = depot_weights(periods, depot_fleet, 0.05)
    axes = axes_of(groups, "class")
    grid = build_depot_grid(space, periods, len(YEARS), axes, weights, max_nodes)
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    share = {v: 0.6 for v in km}
    table = VehicleCostTable(_params(rate_mode=rate_mode), groups, periods, km, share)
    depot = [{n: _stub_depot(n) * (1.0 - 0.05 * k) for n in grid.nodes(k)} for k in range(len(YEARS))]
    return periods, groups, space, weights, grid, table, depot


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
@pytest.mark.parametrize("depot_fleet", ["bet_years", "stage_end"])
def test_dense_dp_equals_backward_dp_on_the_annual_grid(mode, floor, depot_fleet):
    periods, groups, space, weights, grid, table, depot = _hybrid_setup(
        "annual", mode, floor, depot_fleet, BandRule.quantile(2)
    )
    arrays = period_cost_arrays(space, table, grid, depot, weights)
    dense = dense_backward_dp(arrays)
    ref = backward_dp(space, costs_as_dicts(space, arrays))
    assert dense.value == pytest.approx(ref.value, rel=1e-12)
    assert dense.path == ref.path
    assert sum(dense.cost_by_period) == pytest.approx(dense.value, rel=1e-12)


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
def test_policy_is_monotone_and_admissible(mode, floor):
    periods, groups, space, weights, grid, table, depot = _hybrid_setup(
        "annual", mode, floor, "bet_years", BandRule.quantile(2)
    )
    dp = dense_backward_dp(period_cost_arrays(space, table, grid, depot, weights))
    assert space.contains_path(dp.path)
    for a, b in zip(dp.path, dp.path[1:]):
        assert all(y >= x for x, y in zip(a, b))
    assert dp.path[-1] == groups.sizes  # terminal condition, every truck in scope BET


def test_interpolation_keeps_monotone_node_values_monotone():
    grid = DepotGrid([(0,), (1,)], [[axis_nodes(0, 16, 5), axis_nodes(0, 63, 5)]])
    values = {n: _stub_depot(n) for n in grid.nodes(0)}
    pts = np.array([[a, b] for a in range(17) for b in range(64)], dtype=float)
    got = grid.interpolate(0, values, pts).reshape(17, 64)
    assert (np.diff(got, axis=0) >= -1e-9).all() and (np.diff(got, axis=1) >= -1e-9).all()


@pytest.mark.parametrize("mode,floor", [("A", False), ("B", False), ("B", True)])
@pytest.mark.parametrize("depot_fleet", ["bet_years", "stage_end"])
def test_reduction_to_the_five_year_exact_dp(mode, floor, depot_fleet):
    """resolution 'stage': the hybrid is the exact five-year DP of dp.backward_dp over build_space with
    the stage cost f_k(n) + D_k(m(n)), whatever the depot fleet rule (one period per stage)."""
    periods, groups, space, weights, grid, table, depot = _hybrid_setup("stage", mode, floor, depot_fleet)
    assert weights == (1.0,) * len(YEARS)
    dense = dense_backward_dp(period_cost_arrays(space, table, grid, depot, weights))

    five = build_space(
        build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc"), len(YEARS), mode, c3_floor_in_b=floor
    )
    costs = [
        {
            n: table.fleet_cost(k, n) + float(grid.interpolate(k, depot[k], [aggregate(n, grid.axes)])[0])
            for n in five.iter_states(k)
        }
        for k in range(len(YEARS))
    ]
    ref = backward_dp(five, costs)
    assert dense.value == pytest.approx(ref.value, rel=1e-12)
    assert dense.path == ref.path


def test_annual_dp_with_stage_constant_costs_never_beats_the_annual_optimum_and_holds_the_stage_paths():
    """Every five-year path, held constant over its stage's years, is a path of the annual space B, and
    its annual cost equals its five-year cost. The annual optimum is therefore never worse."""
    periods, groups, space, weights, grid, table, depot = _hybrid_setup("annual", "B", False, "bet_years")
    stage = _hybrid_setup("stage", "B", False, "bet_years")
    s_periods, s_groups, s_space, s_weights, s_grid, s_table, s_depot = stage
    annual = dense_backward_dp(period_cost_arrays(space, table, grid, depot, weights))
    s_dp = dense_backward_dp(period_cost_arrays(s_space, s_table, s_grid, s_depot, s_weights))
    held = tuple(s_dp.path[p.stage_index] for p in periods)
    assert space.contains_path(held)
    arrays = period_cost_arrays(space, table, grid, depot, weights)
    held_cost = sum(float(arrays[i][n]) for i, n in enumerate(held))
    assert held_cost == pytest.approx(s_dp.value, rel=1e-9)
    assert annual.value <= held_cost + 1e-6


@pytest.mark.parametrize("rule", [BandRule.single(), BandRule.quantile(2)])
def test_stage_constant_prices_collapse_space_b_to_stage_years(rule):
    """With the prices of a stage held for all its years and the depot weighted by present value, the cost
    of every year is the stage's cost function scaled by the year's discount factor. In space B (no age
    floor inside the stage) the annual optimum is then the five-year optimum: same value, switches only in
    stage years. This is why rate_mode is an open decision (section 12)."""
    annual = _hybrid_setup("annual", "B", False, "bet_years", rule)
    stage = _hybrid_setup("stage", "B", False, "bet_years", rule)
    a = dense_backward_dp(period_cost_arrays(*[annual[i] for i in (2, 5, 4, 6, 3)]))
    s5 = dense_backward_dp(period_cost_arrays(*[stage[i] for i in (2, 5, 4, 6, 3)]))
    assert a.value == pytest.approx(s5.value, rel=1e-12)
    periods = annual[0]
    for vid, p in switch_periods(annual[1], a.path).items():
        assert p is None or periods[p].year in YEARS


def test_linear_prices_give_the_annual_grid_its_own_optimum():
    annual = _hybrid_setup("annual", "B", False, "bet_years", BandRule.quantile(2), rate_mode="linear")
    a = dense_backward_dp(period_cost_arrays(*[annual[i] for i in (2, 5, 4, 6, 3)]))
    held = _hybrid_setup("stage", "B", False, "bet_years", BandRule.quantile(2), rate_mode="linear")
    s5 = dense_backward_dp(period_cost_arrays(*[held[i] for i in (2, 5, 4, 6, 3)]))
    path = tuple(s5.path[p.stage_index] for p in annual[0])
    arrays = period_cost_arrays(*[annual[i] for i in (2, 5, 4, 6, 3)])
    assert a.value <= sum(float(arrays[i][n]) for i, n in enumerate(path)) + 1e-6
    years = {annual[0][p].year for p in switch_periods(annual[1], a.path).values() if p is not None}
    assert years - set(YEARS), "the synthetic prices move at least one switch off the stage years"


# --- policy to the stage chain ------------------------------------------------------------------


def test_stage_assignment_of_switch_years():
    periods = build_periods(YEARS, 5, "annual")
    year = {p.year: i for i, p in enumerate(periods)}
    switch = {"a": year[2030], "b": year[2032], "c": year[2033], "d": year[2049], "e": year[2050], "f": None}
    end = depot_weights(periods, "stage_end", 0.05)
    assert stage_assignment(switch, periods, end) == {"a": 1, "b": 1, "c": 1, "d": 4, "e": 5}
    years = depot_weights(periods, "bet_years", 0.05)
    assert stage_assignment(switch, periods, years) == {"a": 1, "b": 1, "c": 2, "d": 5, "e": 5}


def test_depot_weights_are_present_value_shares_of_the_stage():
    periods = build_periods(YEARS, 5, "annual")
    q = 1.05
    w = depot_weights(periods, "bet_years", 0.05)
    first = [w[i] for i, p in enumerate(periods) if p.stage_index == 0]
    annuity = sum(q**-j for j in range(5))
    assert first == pytest.approx([q**-j / annuity for j in range(5)], rel=1e-12)
    for k in range(len(YEARS)):
        assert sum(w[i] for i, p in enumerate(periods) if p.stage_index == k) == pytest.approx(1.0)
        e = depot_weights(periods, "stage_end", 0.05)
        assert [e[i] for i, p in enumerate(periods) if p.stage_index == k][-1] == 1.0


def test_switch_periods_name_the_oldest_first():
    periods, groups, space, weights, grid, table, depot = _hybrid_setup("annual", "B", False, "bet_years")
    dp = dense_backward_dp(period_cost_arrays(space, table, grid, depot, weights))
    sw = switch_periods(groups, dp.path)
    for g in groups.groups:
        got = [sw[v] for v in g.members]
        assert got == sorted(got)


# --- settings and the LP count of the dry run -----------------------------------------------------


def test_settings_file_is_complete_and_valid():
    from tandem.plan.timing.hybrid import require_decided
    from tandem.plan.timing.hybrid_run import load_hybrid_settings

    s = load_hybrid_settings()
    assert s["bet_energy"] == "lp" and s["inheritance"] == "reference"
    bad = dict(s, depot_fleet="halfway")
    with pytest.raises(ValueError):
        check_settings(bad)
    with pytest.raises(ValueError):
        check_settings({k: v for k, v in s.items() if k != "rate_mode"})
    # rate_mode is an open decision: the file may leave it null, a solve refuses until it is set
    with pytest.raises(ValueError):
        require_decided(dict(s, rate_mode=None))
    require_decided(dict(s, rate_mode="linear"))


def test_solve_refuses_while_rate_mode_is_open(tmp_path):
    """A settings file that leaves rate_mode open stops a solve before the start gate."""
    import yaml
    from tandem.plan.timing.hybrid_run import HYBRID_BLOCK, load_hybrid_settings, main

    open_file = tmp_path / "timing_hybrid.yaml"
    open_file.write_text(yaml.safe_dump({HYBRID_BLOCK: dict(load_hybrid_settings(), rate_mode=None)}), encoding="utf-8")
    with pytest.raises(ValueError, match="still open"):
        main(
            [
                "--depot",
                "depot_a",
                "--space",
                "B",
                "--bands",
                "quantile2",
                "--out",
                str(tmp_path / "x"),
                "--scenario",
                __file__,
                "--hybrid-settings",
                str(open_file),
            ]
        )


def test_settings_file_carries_the_decided_rate_mode():
    from tandem.plan.timing.hybrid_run import load_hybrid_settings

    assert load_hybrid_settings()["rate_mode"] == "linear_legal_toll"  # D99 question 1 (b+), 2026-11-03


@pytest.mark.parametrize("depot,nodes", [("depot_a", [42, 42, 42, 42, 42, 1]), ("depot_b", [81, 81, 81, 81, 81, 1])])
def test_grid_lp_count_of_the_dry_run(depot, nodes):
    """Space B without C3 floor, quantile(2), the settings file's node count, class axes (D97, the v3.9 grid,
    D107 check V1): the grid LPs per stage of `hybrid_run --dry-run --grid-axes class` for Depot A (Depot A,
    every integer a node) and Depot B (Depot B). Group axes: tests/test_d107_hybrid_fixes.py."""
    from tandem.plan.timing.hybrid_run import build_model, load_hybrid_settings
    from tandem.plan.timing.run import load_settings
    from tests.d66_support import depot_trucks

    hybrid = dict(load_hybrid_settings(), grid_axes="class")
    periods, groups, space, weights, axes, grid = build_model(
        depot_trucks(depot),
        BandRule.quantile(2),
        load_settings(),
        hybrid,
        YEARS,
        5,
        _config_max_age(),
        "B",
        False,
        0.05,
    )
    assert grid.count() == nodes
    plan = lp_plan(grid, hybrid["validation_points_per_stage"], 2, 8, len(YEARS))
    assert plan["lp_grid"] == sum(nodes)
    assert len(periods) == 26 and space.count_states(25) == 1


# --- the orchestration of a run with a stub solver and a stub chain (no REVOL-E-TION) ----------------


def test_solve_orchestration_with_stub_lp_and_stub_chain(tmp_path, monkeypatch):
    """hybrid_run._solve end to end on the toy fleet with the real config chain of Depot A for the prices:
    the stub stage cost is a bilinear depot function of the class counts plus the closed-form vehicle
    cost of the LP's trucks. Then every node, the reference consistency and the recomputation must close
    exactly, and the Markov spread is zero (the stub ignores the inheritance)."""
    import json
    from types import SimpleNamespace

    import tandem.plan.timing.stage_eval as se
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.timing import hybrid_run
    from tandem.plan.timing.hybrid import vehicle_cost_params_from_chain
    from tandem.plan.timing.run import depot_chain, load_settings, markov_settings

    configs, _, _ = depot_chain("depot_a")
    config = MultiStageConfig.from_yaml_chain([str(c) for c in configs])
    years = [int(y) for y in config.stages]
    bev_rows = {
        "capex_fix_glider": 90_000.0,
        "capex_spec": 0.1,
        "size_storage_preexisting": 500_000.0,
        "ls": 8.0,
        "ccr": 1.0,
        "opex_spec_dist": 0.15,
    }  # synthetic, not model values

    def write_stage_scenarios(folder):
        import pandas as pd

        (folder / "stages").mkdir(parents=True, exist_ok=True)
        for y in years:
            # as ScenarioBuilder writes it: block, key and the template's own scenario column (named after
            # the template, not "value"), other blocks around the bev rows
            pd.DataFrame(
                {
                    "block": ["scenario"] + ["bev"] * len(bev_rows),
                    "key": ["wacc"] + list(bev_rows),
                    "depot_a_180d": [0.09] + list(bev_rows.values()),
                }
            ).to_csv(folder / "stages" / f"scenario_stage_{y}.csv", index=False)

    hybrid = dict(hybrid_run.load_hybrid_settings(), rate_mode="stage_constant", grid_axes="class")  # stub per class
    settings = load_settings()
    trucks = _toy()
    km = {t.vehicle_id: t.annual_km for t in trucks}
    share = {v: 0.6 for v in km}
    periods, groups, space, weights, axes, grid = hybrid_run.build_model(
        trucks,
        BandRule.quantile(2),
        settings,
        hybrid,
        years,
        int(config.stage_duration_years),
        MAX_AGE,
        "B",
        False,
        float(config.wacc),
    )
    params = vehicle_cost_params_from_chain(config, lambda y, k: bev_rows[k], "stage_constant")
    stage_table = VehicleCostTable(params, groups, build_periods(years, 5, "stage"), km, share)

    def stub_depot(k, bet):
        a, b = aggregate(groups.counts_for_vehicles(bet), axes)
        return 40_000.0 + 8_000.0 * a + 6_000.0 * b + 300.0 * a * b - 1_000.0 * k

    def stage_cost(k, bet):
        return stub_depot(k, bet) + stage_table.set_cost(k, bet)

    def solver(req, key):
        return {"status": "successful", "npv_discounted_tco": -stage_cost(req.stage_index, req.bet_ids), "result": {}}

    def fake_chain(
        config_paths, scenario, folder, *, label, electrification_stage=None, space=None, check_c3_target=True
    ):
        folder = tmp_path / "run" / folder.name
        write_stage_scenarios(folder)
        stages = []
        for k, y in enumerate(years):
            if electrification_stage is None:
                bet = sorted(groups.vehicles_for_counts(tuple(min(s, k) for s in groups.sizes)))
            else:
                bet = sorted(v for v, s in electrification_stage.items() if s <= k)
            c = stage_cost(k, bet)
            stages.append(
                {
                    "stage_index": k,
                    "year": y,
                    "status": "successful",
                    "cost_eur": c,
                    "npv_discounted_tco": -c,
                    "npv_discounted_tco_vintage": -c,
                    "bet_ids": bet,
                    "outputs": se.inheritance_from_result({}, config),
                }
            )
        return {
            "complete": True,
            "stages": stages,
            "tco_eur": -sum(s["cost_eur"] for s in stages),
            "tco_vintage_eur": None,
            "error": None,
        }

    monkeypatch.setattr(se, "run_chain", fake_chain)
    out = tmp_path / "run"
    out.mkdir()
    scenario = tmp_path / "scenario.csv"
    scenario.write_text("block,key,value\n", encoding="utf-8")
    # scenario_column None as in production (SequentialStageOptimizer default, run 2026-11-08 KeyError None)
    fake = SimpleNamespace(
        base=SimpleNamespace(_annual_km=km, _toll_shares=SimpleNamespace(share_by_vehicle=share), scenario_column=None)
    )
    fake_solver = lambda req, key: solver(req, key)  # noqa: E731
    fake_solver.base = fake.base
    markov = markov_settings(settings)
    args = SimpleNamespace(workers=1, space="B", no_markov=False)
    result = hybrid_run._solve(
        args,
        out,
        fake_solver,
        config,
        years,
        periods,
        groups,
        space,
        weights,
        grid,
        hybrid,
        configs,
        scenario,
        False,
        markov,
        {"years": years},
        SimpleNamespace(git_sha="stub"),
    )

    rec = result["recomputation"]
    assert rec["complete"]
    assert rec["gap"] == pytest.approx(0.0, abs=1e-6)  # stage_constant: switches in stage years, chain = DP
    for row in result["reference_consistency"]:
        assert row["difference_eur"] == pytest.approx(0.0, abs=1e-6)
    for stage in result["interpolation_error"].values():
        assert stage["max_abs_eur"] in (None,) or stage["max_abs_eur"] == pytest.approx(0.0, abs=1e-6)
    assert result["markov_check"]["verdict"] == "below both thresholds"
    assert set(result["policy_stage_by_truck"]) == {v for g in groups.groups for v in g.members}
    assert json.loads((out / "adp_result.json").read_text(encoding="utf-8"))["recomputation"]["gap"] == rec["gap"]


# --- stage scenario reader (run 2026-11-08_depot_a_adp_hybrid_b_quantile2_v3.7, KeyError None) ------


def _stage_csv(folder, year, rows, column="depot_a_180d"):
    """A stage scenario as ScenarioBuilder writes it: block, key and the one scenario column it kept, the
    column named after the template. Values are synthetic. Mixed text rows make pandas read the column
    as strings, like in the real file (starttime 30.12.2024, timestep 1h)."""
    lines = [
        "block,key," + column,
        "scenario,starttime,30.12.2024",
        "scenario,timestep,1h",
        "scenario,wacc,0.09",
        "dem,load_profile,const",
    ]
    lines += [f"bev,{k},{v}" for k, v in rows.items()]
    lines += ["mobile,capex_spec,0.2"]  # same key as bev,capex_spec in another block
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"scenario_stage_{year}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


_BEV_ROWS = {
    "size_storage_preexisting": 500000,
    "capex_fix_glider": 90000,
    "ccr": 1,
    "ls": 8,
    "opex_spec_dist": 0.15,
    "capex_spec": 0.1,
}  # synthetic, not model values


def test_scenario_reader_finds_the_template_column_when_the_optimizer_has_none(tmp_path):
    """The production optimizer keeps scenario_column None (ScenarioBuilder takes the template's first data
    column), the reader must find that sole column in the file and read every row the hybrid needs."""
    from tandem.plan.timing import hybrid_run
    from tandem.plan.timing.hybrid import BET_SCENARIO_ROWS

    for y in YEARS:
        _stage_csv(tmp_path, y, _BEV_ROWS)
    value = hybrid_run.scenario_reader(tmp_path, None)
    for y in YEARS:
        for key in BET_SCENARIO_ROWS:
            assert value(y, key) == pytest.approx(float(_BEV_ROWS[key]))
    assert value(2025, "capex_spec") == pytest.approx(0.1)  # bev block, not mobile
    named = hybrid_run.scenario_reader(tmp_path, "depot_a_180d")
    assert named(2030, "ls") == pytest.approx(8.0)


def test_vehicle_cost_params_from_chain_with_the_real_reader(tmp_path):
    """The call of hybrid_run._solve: vehicle_cost_params_from_chain over scenario_reader(dir, None)."""
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.timing import hybrid_run
    from tandem.plan.timing.hybrid import vehicle_cost_params_from_chain
    from tandem.plan.timing.run import depot_chain

    configs, _, _ = depot_chain("depot_a")
    config = MultiStageConfig.from_yaml_chain([str(c) for c in configs])
    for y in config.stages:
        _stage_csv(tmp_path, int(y), _BEV_ROWS)
    params = vehicle_cost_params_from_chain(config, hybrid_run.scenario_reader(tmp_path, None), "stage_constant")
    assert params.bet_ls_years == 8
    assert all(v == pytest.approx(90000 + 0.1 * 500000) for v in params.bet_capex_eur.values())
    assert all(v == pytest.approx(0.15) for v in params.bet_maintenance_eur_per_km.values())


@pytest.mark.parametrize(
    "case, match",
    [
        ("missing_row", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("missing_file", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("empty_value", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("text_value", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("duplicate_row", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("two_columns", r"bev,opex_spec_dist.*2030.*scenario_stage_2030\.csv"),
        ("named_column_absent", r"bev,opex_spec_dist.*2030.*'other'.*scenario_stage_2030\.csv"),
    ],
)
def test_scenario_reader_names_parameter_year_and_file_on_every_miss(tmp_path, case, match):
    """No KeyError None and no default: a miss stops with the parameter, the stage year and the file."""
    from tandem.plan.timing import hybrid_run

    rows = dict(_BEV_ROWS)
    column = None
    if case == "missing_row":
        rows.pop("opex_spec_dist")
    elif case == "empty_value":
        rows["opex_spec_dist"] = ""
    elif case == "text_value":
        rows["opex_spec_dist"] = "TODO(param)"
    elif case == "named_column_absent":
        column = "other"
    if case != "missing_file":
        _stage_csv(tmp_path, 2030, rows)
    path = tmp_path / "scenario_stage_2030.csv"
    if case == "duplicate_row":
        path.write_text(path.read_text(encoding="utf-8") + "bev,opex_spec_dist,0.2\n", encoding="utf-8")
    if case == "two_columns":
        text = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([text[0] + ",second"] + [t + ",x" for t in text[1:]]) + "\n", encoding="utf-8")
    value = hybrid_run.scenario_reader(tmp_path, column)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        value(2030, "opex_spec_dist")


def test_hybrid_run_names_the_missing_annual_km():
    """The hybrid vehicle cost needs km per truck. Without them (diesel_opex_in_objective off) the run
    stops with a clear message, not with dict(None)."""
    from types import SimpleNamespace

    from tandem.plan.timing import hybrid_run

    with pytest.raises(ValueError, match="annual km"):
        hybrid_run.annual_km_of(SimpleNamespace(_annual_km=None))
    assert hybrid_run.annual_km_of(SimpleNamespace(_annual_km={"bev1": 1.0})) == {"bev1": 1.0}


# --- D99 (b+): linear prices, BET toll by the legal step --------------------------------------------


def _chain_params(extra=()):
    """VehicleCostParams of Depot A's base chain (plus `extra` configs) in 'linear_legal_toll'. The BET
    scenario rows are synthetic, the toll rates and the exemption date come from the config."""
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.timing.hybrid import vehicle_cost_params_from_chain
    from tandem.plan.timing.run import REPO, depot_chain

    configs, _, _ = depot_chain("depot_a")
    config = MultiStageConfig.from_yaml_chain([str(c) for c in configs] + [str(REPO / e) for e in extra])
    rows = {
        "capex_fix_glider": 1.0,
        "capex_spec": 1.0,
        "size_storage_preexisting": 1.0,
        "ls": 8.0,
        "ccr": 1.0,
        "opex_spec_dist": 0.1,
    }
    return config, vehicle_cost_params_from_chain(config, lambda y, k: rows[k], "linear_legal_toll")


def _annual_period(year):
    return next(p for p in build_periods(YEARS, 5, "annual") if p.year == year)


def test_legal_bet_toll_per_year_2029_to_2036():
    from datetime import date

    config, pr = _chain_params()
    path = config.toll.bet_eur_per_km_trajectory
    end = date.fromisoformat(config.toll.bet_exempt_until)
    assert (end.month, end.day) == (6, 30)  # the hand calculation below assumes the half year
    full = float(path[2035])  # first stage that starts after the exemption
    want = {
        2029: 0.0,
        2030: 0.0,
        2031: 0.5 * full,
        2032: full,
        2033: full,
        2034: full,
        2035: float(path[2035]),
        2036: float(path[2035]) + 0.2 * (float(path[2040]) - float(path[2035])),
    }
    got = {y: pr.bet_toll_rate(_annual_period(y)) for y in want}
    assert got == pytest.approx(want, rel=1e-12, abs=1e-15)
    # the diesel toll is unchanged, the config's own rate in every year
    for y in want:
        assert pr.rate(pr.toll_diesel_eur_per_km, _annual_period(y), "diesel toll") == pytest.approx(
            config.toll.diesel_rate(y)
        )
    # and it reaches the cost: 2031 pays half the rate, discounted like the fuel
    q = 1.0 + pr.wacc
    c = truck_period_cost(pr, 40_000.0, 0.7, BET, _annual_period(2031))
    assert c["toll"] == pytest.approx(40_000.0 * 0.7 * 0.5 * full / q * q ** -(2031 - 2025), rel=1e-12)


@pytest.mark.parametrize(
    "extra,expected_gap", [((), -0.002), (("configs/sensitivity/d44a_toll_bet_eu75.yaml",), 0.002)]
)
def test_legal_toll_over_the_2030_stage_against_the_chain_stage_rate(extra, expected_gap):
    """The chain charges the 2030 stage with 0.7 x the full rate, rounded to three decimals in the config
    (docs/parameters_matrix.csv). The annual legal step pays 3.5 years of the full rate. The sum over
    2030 to 2034 is exactly 3.5 x full, and differs from 5 x the chain's 2030 rate only by that rounding:
    base 5 x 0.118 = 0.590 against 3.5 x 0.168 = 0.588, sensitivity eu75 5 x 0.036 = 0.180 against
    3.5 x 0.052 = 0.182 (EUR/km summed over the five years, undiscounted)."""
    config, pr = _chain_params(extra)
    path = config.toll.bet_eur_per_km_trajectory
    annual = sum(pr.bet_toll_rate(_annual_period(y)) for y in range(2030, 2035))
    assert annual == pytest.approx(3.5 * float(path[2035]), rel=1e-12)
    gap = annual - 5.0 * float(path[2030])
    assert gap == pytest.approx(expected_gap, abs=1e-9)
    assert abs(gap) <= 5 * 0.0005 + 1e-12  # within the rounding of the config value to 0.001 EUR/km


def test_legal_toll_mode_needs_a_month_end_exemption_date():
    from dataclasses import replace as dc_replace

    _, pr = _chain_params()
    with pytest.raises(ValueError, match="last day of a month"):
        dc_replace(pr, toll_bet_exempt_until="2031-06-15")
    with pytest.raises(ValueError, match="bet_exempt_until"):
        dc_replace(pr, toll_bet_exempt_until=None)
    # the other modes keep the stage path and ignore the date
    assert dc_replace(pr, rate_mode="stage_constant").bet_toll_rate(_annual_period(2031)) == pytest.approx(
        float(pr.toll_bet_eur_per_km[2030])
    )
