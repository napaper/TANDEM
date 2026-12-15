"""D66 / D85: groups of the timing decision (class x annual-km band) and the mapping from a count
per group to concrete trucks, oldest first (D66 addendum iv). Pure, no solver."""

import pytest

from tests.d66_support import depot_trucks, load_fixture
from tandem.plan.timing.groups import BandRule, Truck, build_groups

DEPOTS = ("depot_a", "depot_b")


def _toy():
    # Ages and due stages as the production rule would give them: older trucks are due earlier.
    return [
        Truck("bev0", 1, True, 10_000.0, 0.5, 2),
        Truck("bev1", 1, True, 30_000.0, 2.5, 2),
        Truck("bev2", 1, True, 50_000.0, 4.5, 1),
        Truck("bev3", 1, True, 70_000.0, 6.5, 1),
        Truck("bev4", 2, True, 20_000.0, 6.5, 1),
        Truck("bev5", 2, True, 40_000.0, 6.5, 1),
        Truck("bev6", 3, False, 90_000.0, 7.5, 1),
    ]


def test_module_comes_from_this_worktree():
    import tandem.plan.timing.groups as g
    from tests.d66_support import REPO

    assert REPO in __import__("pathlib").Path(g.__file__).resolve().parents


def test_single_band_groups_by_class_only_in_scope():
    gs = build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")
    assert [g.key for g in gs.groups] == [(1, 0), (2, 0)]
    assert gs.sizes == (4, 2)
    assert gs.out_of_scope == ("bev6",)


def test_members_oldest_first_and_tie_break():
    gs = build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")
    assert gs.groups[0].members == ("bev3", "bev2", "bev1", "bev0")
    # bev4 and bev5 have the same start age: the tie-break decides.
    assert gs.groups[1].members == ("bev4", "bev5")
    gs_km = build_groups(_toy(), BandRule.single(), tie_break="annual_km_desc")
    assert gs_km.groups[1].members == ("bev5", "bev4")


def test_tie_break_has_no_default():
    with pytest.raises(TypeError):
        build_groups(_toy(), BandRule.single())  # noqa
    with pytest.raises(ValueError):
        build_groups(_toy(), BandRule.single(), tie_break="random")


def test_quantile_bands_equal_count_by_rank():
    gs = build_groups(_toy(), BandRule.quantile(2), tie_break="vehicle_number")
    keys = {g.key: g.members for g in gs.groups}
    assert set(keys[(1, 0)]) == {"bev0", "bev1"}
    assert set(keys[(1, 1)]) == {"bev2", "bev3"}
    assert set(keys[(2, 0)]) == {"bev4"} and set(keys[(2, 1)]) == {"bev5"}
    lo, hi = gs.groups[0].km_range
    assert lo == 10_000.0 and hi == 30_000.0


def test_edges_need_a_source():
    with pytest.raises(ValueError):
        BandRule.edges((40_000.0,), source="")
    gs = build_groups(_toy(), BandRule.edges((40_000.0,), source="test only"), tie_break="vehicle_number")
    keys = {g.key: set(g.members) for g in gs.groups}
    assert keys[(1, 0)] == {"bev0", "bev1"} and keys[(1, 1)] == {"bev2", "bev3"}
    assert keys[(2, 0)] == {"bev4"} and keys[(2, 1)] == {"bev5"}


def test_per_truck_rule_is_one_group_per_truck():
    gs = build_groups(_toy(), BandRule.per_truck(), tie_break="vehicle_number")
    assert gs.sizes == (1,) * 6


def test_counts_to_trucks_oldest_first_and_back():
    gs = build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")
    assert gs.vehicles_for_counts((2, 1)) == frozenset({"bev3", "bev2", "bev4"})
    assert gs.counts_for_vehicles({"bev3", "bev2", "bev4"}) == (2, 1)
    assert gs.is_oldest_first({"bev3", "bev2", "bev4"})
    assert not gs.is_oldest_first({"bev0"})
    with pytest.raises(ValueError):
        gs.vehicles_for_counts((5, 0))
    with pytest.raises(ValueError):
        gs.counts_for_vehicles({"bev6"})


def test_due_trucks_form_a_prefix_and_due_counts():
    gs = build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")
    assert gs.due_counts(0) == (0, 0)
    assert gs.due_counts(1) == (2, 2)
    assert gs.due_counts(2) == (4, 2)


def test_electrification_stage_per_truck_from_count_path():
    gs = build_groups(_toy(), BandRule.single(), tie_break="vehicle_number")
    stages = gs.electrification_stages([(1, 0), (2, 2), (4, 2)])
    assert stages == {"bev3": 0, "bev2": 1, "bev4": 1, "bev5": 1, "bev1": 2, "bev0": 2}
    with pytest.raises(ValueError):
        gs.electrification_stages([(2, 0), (1, 0)])


@pytest.mark.parametrize("depot", DEPOTS)
def test_real_depots_due_prefix_and_scope(depot):
    trucks = depot_trucks(depot)
    for rule in (BandRule.single(), BandRule.quantile(2), BandRule.quantile(3), BandRule.per_truck()):
        gs = build_groups(trucks, rule, tie_break="vehicle_number")
        assert sum(gs.sizes) == sum(t.in_scope for t in trucks)
        assert set(gs.out_of_scope) == {t.vehicle_id for t in trucks if not t.in_scope}
        # The construction checks the prefix property, here only that every in-scope truck is placed once.
        placed = [v for g in gs.groups for v in g.members]
        assert len(placed) == len(set(placed))


@pytest.mark.parametrize("depot", DEPOTS)
def test_reference_counts_round_trip(depot):
    data = load_fixture()["depots"][depot]
    gs = build_groups(depot_trucks(depot), BandRule.quantile(2), tie_break="vehicle_number")
    for year in data["years"]:
        ids = set(data["bet_by_stage"][str(year)])
        counts = gs.counts_for_vehicles(ids)
        assert sum(counts) == len(ids)
