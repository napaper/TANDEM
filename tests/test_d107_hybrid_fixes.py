"""D107 (a), Anna 2026-11-10: the toll of the depot cost table and the grid axes per group.

The stage LP is a stub (no REVOL-E-TION): its cost is a stub depot function plus the closed-form vehicle cost
of its trucks booked like the stage chain (stage_constant). Vehicle cost numbers and the depot stubs are
synthetic, never model values. Prices and the toll come from Depot A's real config chain."""

import math

import pytest

from tandem.plan.timing.groups import BandRule
from tandem.plan.timing.hybrid import VehicleCostTable, build_periods, fill_axis, stage_vehicle_table
from tests.test_d66_groups import _toy
from tests.test_d97_hybrid import MAX_AGE

BEV_ROWS = {
    "capex_fix_glider": 90_000.0,
    "capex_spec": 0.1,
    "size_storage_preexisting": 500_000.0,
    "ls": 8.0,
    "ccr": 1.0,
    "opex_spec_dist": 0.15,
}  # synthetic, not model values


def _class_stub(groups):
    """Depot stub of the class counts only, as in test_d97_hybrid (smooth, no truck identity)."""
    from tandem.plan.timing.hybrid import aggregate, axes_of

    axes = axes_of(groups, "class")

    def depot(k, bet):
        a, b = aggregate(groups.counts_for_vehicles(bet), axes)
        return 40_000.0 + 8_000.0 * a + 6_000.0 * b + 300.0 * a * b - 1_000.0 * k

    return depot


def _truck_stub(groups, km):
    """Depot stub that depends on which trucks are BET: a per-km term per BET (like public DC charging of a
    high-mileage truck) plus a concave term in the number of BET (a shared charging park). Two BET sets with
    the same class counts cost differently, which is the cause of D107."""

    def depot(k, bet):
        bet = list(bet)
        return 40_000.0 + sum(0.9 * km[v] for v in bet) + 4_000.0 * math.sqrt(len(bet)) - 1_000.0 * k

    return depot


def _stub_solve(tmp_path, monkeypatch, overrides, depot_of=_class_stub, rule=None):
    """hybrid_run._solve end to end on the toy fleet with Depot A's config chain for the prices. The stage cost
    of a BET set is depot(k, bet) plus the chain's stage_constant vehicle cost of the set."""
    from types import SimpleNamespace

    import tandem.plan.timing.stage_eval as se
    from tandem.plan.config_loader import MultiStageConfig
    from tandem.plan.timing import hybrid_run
    from tandem.plan.timing.hybrid import vehicle_cost_params_from_chain
    from tandem.plan.timing.run import depot_chain, load_settings

    configs, _, _ = depot_chain("depot_a")
    config = MultiStageConfig.from_yaml_chain([str(c) for c in configs])
    years = [int(y) for y in config.stages]

    def write_stage_scenarios(folder):
        import pandas as pd

        (folder / "stages").mkdir(parents=True, exist_ok=True)
        for y in years:
            pd.DataFrame(
                {"block": ["bev"] * len(BEV_ROWS), "key": list(BEV_ROWS), "depot_a_180d": list(BEV_ROWS.values())}
            ).to_csv(folder / "stages" / f"scenario_stage_{y}.csv", index=False)

    hybrid = hybrid_run.check_settings_overrides(hybrid_run.load_hybrid_settings(), overrides)
    settings = load_settings()
    trucks = _toy()
    km = {t.vehicle_id: t.annual_km for t in trucks}
    share = {v: 0.6 for v in km}
    periods, groups, space, weights, axes, grid = hybrid_run.build_model(
        trucks,
        rule or BandRule.quantile(2),
        settings,
        hybrid,
        years,
        int(config.stage_duration_years),
        MAX_AGE,
        "B",
        False,
        float(config.wacc),
    )
    chain_params = vehicle_cost_params_from_chain(config, lambda y, k: BEV_ROWS[k], "stage_constant")
    chain_table = VehicleCostTable(chain_params, groups, build_periods(years, 5, "stage"), km, share)
    depot = depot_of(groups) if depot_of is _class_stub else depot_of(groups, km)

    def stage_cost(k, bet):
        return depot(k, bet) + chain_table.set_cost(k, bet)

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
    base = SimpleNamespace(_annual_km=km, _toll_shares=SimpleNamespace(share_by_vehicle=share), scenario_column=None)
    solved = []

    def fake_solver(req, key):
        solved.append((req.stage_index, tuple(sorted(req.bet_ids))))
        return {"status": "successful", "npv_discounted_tco": -stage_cost(req.stage_index, req.bet_ids), "result": {}}

    fake_solver.base = base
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
        load_settings_markov(settings),
        {"years": years},
        SimpleNamespace(git_sha="stub"),
    )
    ctx = SimpleNamespace(
        years=years,
        groups=groups,
        grid=grid,
        space=space,
        periods=periods,
        weights=weights,
        depot=depot,
        stage_cost=stage_cost,
        chain_table=chain_table,
        chain_params=chain_params,
        km=km,
        share=share,
        config=config,
        solved=solved,
        hybrid=hybrid,
    )
    return result, ctx


def load_settings_markov(settings):
    from tandem.plan.timing.run import markov_settings

    return markov_settings(settings)


def _node(text):
    return tuple(int(x) for x in text.split(","))


# --- 1. toll in the depot cost table (D107 diagnosis 2) --------------------------------------------------


def test_stage_vehicle_table_books_the_chain_toll_of_the_2030_stage():
    """The table subtracted from a stage LP books the BET toll the chain books, 2030 included, whatever the
    rate mode of the period grid. The legal step on the stage grid would book 0 for 2030."""
    from tests.test_d97_hybrid import _chain_params

    config, legal = _chain_params()
    groups = _groups()
    km = {t.vehicle_id: t.annual_km for t in _toy()}
    share = {v: 0.6 for v in km}
    years = tuple(int(y) for y in config.stages)
    table = stage_vehicle_table(legal, groups, years, 5, km, share)
    assert table.params.rate_mode == "stage_constant"
    k2030 = years.index(2030)
    stage = table.periods[k2030]
    assert table.params.bet_toll_rate(stage) == pytest.approx(config.toll.bet_rate(2030))
    assert config.toll.bet_rate(2030) > 0.0
    assert legal.bet_toll_rate(stage) == 0.0  # what the period mode books for the whole stage


def test_depot_cost_at_nodes_holds_no_toll_of_the_chain_under_the_legal_toll_mode(tmp_path, monkeypatch):
    """Production settings (annual, linear_legal_toll): D_k at every node is exactly the stub depot, in 2030
    too. Before the fix the 2030 nodes kept the chain's BET toll (v3.9, D107 diagnosis 2)."""
    result, ctx = _stub_solve(tmp_path, monkeypatch, {"grid_axes": "class", "rate_mode": "linear_legal_toll"})
    k2030 = ctx.years.index(2030)
    checked_2030 = 0
    for k, y in enumerate(ctx.years):
        for text, value in result["depot_cost_by_node"][str(y)].items():
            node = _node(text)
            bet = ctx.groups.vehicles_for_counts(fill_axis(ctx.groups, ctx.grid.axes, node))
            assert value == pytest.approx(ctx.depot(k, bet), abs=1e-6), (y, node)
            checked_2030 += int(k == k2030 and sum(node) > 0)
    assert checked_2030 > 0


def test_stage_grid_refuses_the_legal_toll_mode():
    from tandem.plan.timing.hybrid import check_settings
    from tandem.plan.timing.hybrid_run import load_hybrid_settings

    s = load_hybrid_settings()
    with pytest.raises(ValueError, match="stage_constant"):
        check_settings(dict(s, resolution="stage", rate_mode="linear_legal_toll"))
    check_settings(dict(s, resolution="stage", rate_mode="stage_constant"))
    check_settings(dict(s, resolution="annual", rate_mode="linear_legal_toll"))


def _groups(rule=None):
    from tandem.plan.timing.groups import build_groups

    return build_groups(_toy(), rule or BandRule.quantile(2), tie_break="annual_km_desc")


# --- 2. grid axes per group (D107 diagnosis 1, option a) ---------------------------------------------------


def test_settings_file_uses_group_axes():
    from tandem.plan.timing.hybrid_run import load_hybrid_settings

    assert load_hybrid_settings()["grid_axes"] == "group"  # D107 (a), Anna 2026-11-10


def _model(depot, overrides, rule=None):
    from tandem.plan.timing.hybrid_run import build_model, check_settings_overrides, load_hybrid_settings
    from tandem.plan.timing.run import load_settings
    from tests.d66_support import depot_trucks
    from tests.test_d97_hybrid import YEARS, _config_max_age

    hybrid = check_settings_overrides(load_hybrid_settings(), overrides)
    return build_model(
        depot_trucks(depot),
        rule or BandRule.quantile(2),
        load_settings(),
        hybrid,
        YEARS,
        5,
        _config_max_age(),
        "B",
        False,
        0.05,
    )


@pytest.mark.parametrize("resolution,rate_mode", [("annual", None), ("stage", "stage_constant")])
def test_depot_a_has_the_192_states_of_the_exact_dp_as_nodes(resolution, rate_mode):
    """Depot A (Depot A), space B, quantile2, the settings file: 192 nodes per stage and 1 in 2050, exactly the
    states of the exact five-year DP v3.5 (2026-11-01_depot_a_adp_b_quantile2_v3.5, states_per_stage). Every
    DP state of every period is a node, so no value is interpolated."""
    from tandem.plan.timing.groups import build_groups
    from tandem.plan.timing.hybrid import grid_exact_at_states
    from tandem.plan.timing.space import build_space
    from tests.d66_support import depot_trucks
    from tests.test_d97_hybrid import YEARS

    periods, groups, space, weights, axes, grid = _model("depot_a", {"resolution": resolution, "rate_mode": rate_mode})
    assert groups.sizes == (3, 3, 3, 2)
    assert grid.count() == [192, 192, 192, 192, 192, 1]
    assert grid_exact_at_states(space, periods, grid, weights) == [True] * 6
    exact = build_space(
        build_groups(depot_trucks("depot_a"), BandRule.quantile(2), tie_break="annual_km_desc"),
        len(YEARS),
        "B",
        c3_floor_in_b=False,
    )
    for k in range(len(YEARS)):
        assert sorted(grid.nodes(k)) == sorted(exact.iter_states(k))


def test_class_axes_are_not_exact_at_the_states():
    from tandem.plan.timing.hybrid import grid_exact_at_states

    periods, groups, space, weights, axes, grid = _model("depot_a", {"grid_axes": "class"})
    assert grid.count() == [42, 42, 42, 42, 42, 1]  # the v3.9 grid
    assert not any(grid_exact_at_states(space, periods, grid, weights))


@pytest.mark.parametrize("max_nodes,per_stage", [(9, 9 * 9 * 9 * 9), (5, 5**4), (4, 4**4), (3, 3**4)])
def test_depot_b_node_count_per_group_axis_is_bounded(max_nodes, per_stage):
    """Depot B (Depot B), groups of 8, 8, 32 and 31 trucks: grid_max_nodes_per_axis caps every group axis
    (D107 (i)), the ends of every axis stay nodes, the grid is then not exact and validation LPs exist."""
    from tandem.plan.timing.hybrid import grid_exact_at_states, lp_plan

    periods, groups, space, weights, axes, grid = _model("depot_b", {"grid_max_nodes_per_axis": max_nodes})
    assert groups.sizes == (8, 8, 32, 31)
    assert grid.count() == [per_stage] * 5 + [1]
    for k in range(5):
        for ax, nodes in zip(axes, grid.nodes_by_stage[k]):
            assert len(nodes) <= max_nodes and nodes[0] == 0 and nodes[-1] == groups.sizes[ax[0]]
    assert not any(grid_exact_at_states(space, periods, grid, weights)[:5])
    assert lp_plan(grid, 2, 2, 8, 6)["lp_validation"] == 10


def test_grid_lp_holds_exactly_the_trucks_of_the_dp_state_with_group_axes():
    """At every state of every period the grid LP of the node computes the trucks of the DP state under group
    axes. Under class axes it does not, at Depot A already in 2025 (D107 diagnosis 1)."""
    from tandem.plan.timing.hybrid import aggregate, axes_of, node_trucks

    periods, groups, space, weights, axes, grid = _model("depot_a", {})
    for i in range(len(periods)):
        for n in space.iter_states(i):
            assert node_trucks(groups, axes, aggregate(n, axes)) == groups.vehicles_for_counts(n)
    cls = axes_of(groups, "class")
    differ = [
        n for n in space.iter_states(0) if node_trucks(groups, cls, aggregate(n, cls)) != groups.vehicles_for_counts(n)
    ]
    assert differ, "class axes put other trucks into the LP than the DP state names"


def test_run_name_marks_group_axes():
    from tandem.plan.timing.hybrid_run import hybrid_run_name

    assert hybrid_run_name("depot_a", "B", "quantile2", False, "annual", "class") == "depot_a_adp_hybrid_b_quantile2"
    assert (
        hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "class") == "depot_a_adp_hybrid_stage_b_quantile2"
    )
    assert (
        hybrid_run_name("depot_a", "B", "quantile2", False, "annual", "group") == "depot_a_adp_hybrid_group_b_quantile2"
    )
    assert (
        hybrid_run_name("depot_a", "B", "quantile2", False, "stage", "group")
        == "depot_a_adp_hybrid_stage_group_b_quantile2"
    )


def test_cli_takes_the_grid_axes_override():
    from tandem.plan.timing.hybrid_run import build_parser, check_settings_overrides, load_hybrid_settings

    args = build_parser().parse_args(
        [
            "--depot",
            "depot_a",
            "--space",
            "B",
            "--bands",
            "quantile2",
            "--grid-axes",
            "class",
            "--resolution",
            "stage",
            "--rate-mode",
            "stage_constant",
        ]
    )
    s = check_settings_overrides(
        load_hybrid_settings(),
        {"grid_axes": args.grid_axes, "resolution": args.resolution, "rate_mode": args.rate_mode, "depot_fleet": None},
    )
    assert (s["grid_axes"], s["resolution"], s["rate_mode"]) == ("class", "stage", "stage_constant")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--depot", "depot_a", "--space", "B", "--bands", "q", "--grid-axes", "band"])


def _exact_five_year(ctx):
    """The exact five-year DP of v3.5 on the stub: dp.backward_dp over build_space, the stage cost of a state
    is the stub LP of exactly its trucks."""
    from tandem.plan.timing.dp import backward_dp
    from tandem.plan.timing.groups import build_groups
    from tandem.plan.timing.space import build_space

    groups = build_groups(_toy(), BandRule.quantile(2), tie_break="annual_km_desc")
    assert groups.sizes == ctx.groups.sizes
    space = build_space(groups, len(ctx.years), "B", c3_floor_in_b=False)
    costs = [
        {n: ctx.stage_cost(k, groups.vehicles_for_counts(n)) for n in space.iter_states(k)}
        for k in range(len(ctx.years))
    ]
    return backward_dp(space, costs)


def test_v2_group_axes_on_the_stage_grid_is_the_exact_five_year_dp(tmp_path, monkeypatch):
    """Check V2 on a stub: group axes, stage grid, stage_constant. The hybrid DP value and path are the exact
    five-year DP over the LPs of exactly the trucks of each state, the recomputation closes, nothing is
    interpolated."""
    result, ctx = _stub_solve(
        tmp_path,
        monkeypatch,
        {"grid_axes": "group", "resolution": "stage", "rate_mode": "stage_constant"},
        depot_of=_truck_stub,
    )
    exact = _exact_five_year(ctx)
    assert result["dp"]["value"] == pytest.approx(exact.value, rel=1e-12)
    assert [tuple(n) for n in result["dp"]["path"]] == [tuple(n) for n in exact.path]
    rec = result["recomputation"]
    assert rec["gap"] == pytest.approx(0.0, abs=1e-6)
    assert rec["weighting_gap_eur"] == pytest.approx(0.0, abs=1e-6)
    assert rec["chain_minus_grid_eur"] == pytest.approx(0.0, abs=1e-6)
    assert all(v["points"] == [] for v in result["interpolation_error"].values())  # no validation LP needed


def test_v1_class_axes_on_the_stage_grid_miss_the_exact_dp(tmp_path, monkeypatch):
    """Check V1 on the same stub: class axes put other trucks into the grid LPs, the DP value moves away from
    the exact optimum and the recomputation no longer closes (D107 diagnosis 1)."""
    result, ctx = _stub_solve(
        tmp_path,
        monkeypatch,
        {"grid_axes": "class", "resolution": "stage", "rate_mode": "stage_constant"},
        depot_of=_truck_stub,
    )
    exact = _exact_five_year(ctx)
    assert abs(result["dp"]["value"] - exact.value) > 1.0
    assert abs(result["recomputation"]["gap"]) > 1.0


def test_v3_annual_gap_is_the_weighting_with_group_axes(tmp_path, monkeypatch):
    """Check V3 on the stub: group axes on the annual grid. The stub ignores the inheritance and the grid is
    exact, so the whole gap recomputed minus DP is the bet_years weighting (D107 (ii)), split per stage."""
    result, ctx = _stub_solve(tmp_path, monkeypatch, {"grid_axes": "group"}, depot_of=_truck_stub)
    rec = result["recomputation"]
    assert rec["complete"]
    assert rec["chain_minus_grid_eur"] == pytest.approx(0.0, abs=1e-6)
    assert rec["gap"] == pytest.approx(rec["weighting_gap_eur"], abs=1e-6)
    per = [w + c for w, c in zip(rec["weighting_gap_by_stage_eur"], rec["chain_minus_grid_by_stage_eur"])]
    want = [a - b for a, b in zip(rec["depot_by_stage_chain_eur"], rec["depot_by_stage_dp_eur"])]
    assert per == pytest.approx(want, abs=1e-6)


# --- 3. the calls of the checks V1 to V3 (the internal project notes, D107) ---------------------------------


CHECK_BASE = ["--depot", "depot_a", "--space", "B", "--bands", "quantile2", "--workers", "4", "--vm", "compute-vm"]
CHECKS = {
    "V1": (
        ["--resolution", "stage", "--grid-axes", "class", "--rate-mode", "stage_constant", "--grid-max-nodes", "9"],
        "depot_a_adp_hybrid_stage_b_quantile2",
        [42] * 5 + [1],
        327,
    ),
    "V2": (
        ["--resolution", "stage", "--grid-axes", "group", "--rate-mode", "stage_constant", "--grid-max-nodes", "9"],
        "depot_a_adp_hybrid_stage_group_b_quantile2",
        [192] * 5 + [1],
        1077,
    ),
    "V3": (
        [
            "--resolution",
            "annual",
            "--grid-axes",
            "group",
            "--rate-mode",
            "linear_legal_toll",
            "--depot-fleet",
            "bet_years",
            "--grid-max-nodes",
            "9",
        ],
        "depot_a_adp_hybrid_group_b_quantile2",
        [192] * 5 + [1],
        1077,
    ),
}


@pytest.mark.parametrize("check", sorted(CHECKS))
def test_check_calls_give_name_grid_and_lp_count(check):
    """The documented CLI of V1 to V3 on Depot A's trucks: run name, nodes per stage and LP upper bound as in
    `--dry-run`. V2 reproduces the v3.5 plan (lp_total_upper_bound 1077)."""
    from tandem.plan.timing.hybrid import lp_plan
    from tandem.plan.timing.hybrid_run import (
        build_model,
        build_parser,
        check_settings_overrides,
        hybrid_run_name,
        load_hybrid_settings,
    )
    from tandem.plan.timing.run import load_settings, markov_settings
    from tests.d66_support import depot_trucks
    from tests.test_d97_hybrid import YEARS, _config_max_age

    extra, name, nodes, lps = CHECKS[check]
    args = build_parser().parse_args(CHECK_BASE + extra)
    hybrid = check_settings_overrides(
        load_hybrid_settings(),
        {
            "resolution": args.resolution,
            "depot_fleet": args.depot_fleet,
            "grid_axes": args.grid_axes,
            "grid_max_nodes_per_axis": args.grid_max_nodes,
            "rate_mode": args.rate_mode,
        },
    )
    assert hybrid_run_name(args.depot, args.space, args.bands, False, hybrid["resolution"], hybrid["grid_axes"]) == name
    settings = load_settings()
    periods, groups, space, weights, axes, grid = build_model(
        depot_trucks("depot_a"), BandRule.quantile(2), settings, hybrid, YEARS, 5, _config_max_age(), "B", False, 0.05
    )
    markov = markov_settings(settings)
    plan = lp_plan(
        grid,
        hybrid["validation_points_per_stage"],
        markov["extra_states_per_stage"],
        markov["max_predecessors"],
        len(YEARS),
    )
    assert plan["grid_nodes_per_stage"] == nodes
    assert plan["lp_total_upper_bound"] == lps


# --- 4. measure of the checks: recomputed policy TCO against the exact optimum (D107 ii) -------------------


def _results(hybrid_stage, exact_bet, h_tco, e_tco):
    """Synthetic result files in the layout of hybrid_run and run (adp_result.json), not model values."""
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    head = {"depot": "depot_a", "space": "B", "bands": "quantile2", "c3_floor_in_b": False, "years": years}
    hybrid = dict(
        head,
        run_id="h",
        policy_stage_by_truck=hybrid_stage,
        policy_chain={"complete": True, "tco_eur": h_tco, "tco_vintage_eur": h_tco - 10.0},
        reference_chain={"tco_eur": -100.0},
        plan={"grid_exact_at_states": [True] * 6},
        recomputation={
            "dp_value": 1.0,
            "recomputed_value": 3.0,
            "gap": 2.0,
            "weighting_gap_eur": 1.5,
            "chain_minus_grid_eur": 0.5,
        },
    )
    exact = dict(
        head,
        run_id="e",
        policy_bet_by_stage=exact_bet,
        policy_chain={"complete": True, "tco_eur": e_tco, "tco_vintage_eur": e_tco - 10.0},
        reference_chain={"tco_eur": -100.0},
        recomputation={"gap": -0.1},
    )
    return hybrid, exact


def _bet_by_stage(first):
    years = [2025, 2030, 2035, 2040, 2045, 2050]
    return {str(y): sorted((v for v, s in first.items() if s <= y), key=lambda v: int(v[3:])) for y in years}


def test_comparison_with_the_exact_optimum_same_policy():
    from tandem.plan.timing.hybrid_compare import compare_with_exact

    first = {"bev10": 2025, "bev13": 2025, "bev0": 2030, "bev2": 2030, "bev1": 2040}
    hybrid, exact = _results(first, _bet_by_stage(first), -16_767_164.41, -16_767_164.41)
    out = compare_with_exact(hybrid, exact, threshold_eur=10_000.0, threshold_pct=0.5)
    assert out["same_policy"] and out["extra_cost_eur"] == 0.0
    assert out["verdict"] == "below both thresholds"
    sep = out["reported_separately"]
    assert (sep["weighting_gap_eur"], sep["chain_minus_grid_eur"], sep["hybrid_gap_eur"]) == (1.5, 0.5, 2.0)


def test_comparison_with_the_exact_optimum_names_the_extra_cost():
    from tandem.plan.timing.hybrid_compare import compare_with_exact

    first = {"bev10": 2025, "bev13": 2025, "bev0": 2030}
    other = {"bev10": 2025, "bev13": 2030, "bev0": 2030}
    hybrid, exact = _results(first, _bet_by_stage(other), -16_858_604.84, -16_767_164.41)
    out = compare_with_exact(hybrid, exact, threshold_eur=10_000.0, threshold_pct=0.5)
    assert out["extra_cost_eur"] == pytest.approx(91_440.43)  # TCO negative is cost, positive extra = dearer
    assert out["extra_cost_pct"] == pytest.approx(100.0 * 91_440.43 / 16_767_164.41)
    assert out["verdict"] == "above a threshold"
    assert out["same_fleet_by_stage"]["2025"] is False and out["same_fleet_by_stage"]["2030"] is True
    assert out["bet_count_by_stage"]["2025"] == [2, 1]


def test_comparison_refuses_different_runs_and_incomplete_chains():
    from tandem.plan.timing.hybrid_compare import compare_with_exact

    first = {"bev10": 2025}
    hybrid, exact = _results(first, _bet_by_stage(first), -1.0, -1.0)
    with pytest.raises(ValueError, match="depot"):
        compare_with_exact(dict(hybrid, depot="depot_b"), exact, threshold_eur=1.0, threshold_pct=0.5)
    with pytest.raises(ValueError, match="not complete"):
        compare_with_exact(dict(hybrid, policy_chain={"complete": False}), exact, threshold_eur=1.0, threshold_pct=0.5)
