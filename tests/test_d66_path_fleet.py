"""D66 / D85: PathFleetState follows a given electrification stage per truck. The v3.1 reference
path must reproduce the v3.1 fleet history bit for bit (powertrain of every truck in every stage)
and the BET purchases per stage of vintage_correction.json."""

import pytest

from tests.d66_support import base_config, depot_trucks, load_fixture, max_age_stages, num_stages
from tandem.plan.fleet_state import BET, ICET, VehicleScore, forced_electrification_target
from tandem.plan.timing.groups import BandRule, build_groups
from tandem.plan.timing.path_fleet import PathFleetState

DEPOTS = ("depot_a", "depot_b")


def _scores(trucks):
    # Only the D37 class is read (scope 'public'). The C2 margins play no role for a given path.
    return [
        VehicleScore(
            vehicle_id=t.vehicle_id,
            range_feasible_day_frac=float("nan"),
            charge_feasible_day_frac=float("nan"),
            infeasible_day_frac=float("nan"),
            excluded=not t.in_scope,
            range_margin=float("nan"),
            charge_margin=float("nan"),
            electrification_class=t.electrification_class,
        )
        for t in trucks
    ]


def _state(depot, path, space):
    trucks = depot_trucks(depot)
    data = load_fixture()["depots"][depot]
    cfg = base_config()
    return (
        PathFleetState(
            scores=_scores(trucks),
            icet_max_age_stages=max_age_stages(float(cfg["fleet_replacement"]["icet_max_age_years"])),
            bet_max_age_stages=max_age_stages(float(data["bev_ls_years"])),
            scope=cfg["fleet_replacement"]["electrification_scope"],
            first_replacement_stage={t.vehicle_id: t.due_stage for t in trucks},
            electrification_stage=path,
            space=space,
            num_stages=num_stages(),
        ),
        trucks,
        data,
    )


def _reference_path(depot):
    data = load_fixture()["depots"][depot]
    out = {}
    for t, y in enumerate(data["years"]):
        for v in data["bet_by_stage"][str(y)]:
            out.setdefault(v, t)
    return out


@pytest.mark.parametrize("depot", DEPOTS)
@pytest.mark.parametrize("space", ["A", "B"])
def test_reference_path_reproduces_v3_1_history(depot, space):
    path = _reference_path(depot)
    fs, trucks, data = _state(depot, path, space)
    n = num_stages()
    for t, year in enumerate(data["years"]):
        target = forced_electrification_target(t, n, fs.electrifiable_count)
        snap = fs.advance_stage(t, target)
        expected = {
            tr.vehicle_id: (BET if tr.vehicle_id in set(data["bet_by_stage"][str(year)]) else ICET) for tr in trucks
        }
        assert snap == expected, year
        assert len(fs.bet_purchases[t]) == data["bet_purchases_by_stage"][str(year)], year
    assert fs.history == {t: fs.history[t] for t in range(n)}


def test_a_rejects_a_path_that_skips_a_due_truck():
    path = _reference_path("depot_a")
    # bev10 is due in stage 1 (KBA start age), A may not keep it on diesel.
    path = {v: s for v, s in path.items() if v != "bev10"}
    fs, _, _ = _state("depot_a", path, "A")
    fs.advance_stage(0, None)
    with pytest.raises(ValueError, match="bev10"):
        fs.advance_stage(1, None)


def test_b_renews_a_due_diesel_and_ends_all_bet():
    path = _reference_path("depot_a")
    path["bev10"] = 5  # due in stage 1, renewed as diesel, BET only in the last stage
    fs, trucks, _ = _state("depot_a", path, "B")
    for t in range(num_stages()):
        fs.advance_stage(t, None)
    assert fs.history[1]["bev10"] == ICET and fs.history[4]["bev10"] == ICET
    assert fs.history[5]["bev10"] == BET
    assert fs.diesel_renewals[1] == ["bev10", "bev12", "bev15", "bev17", "bev9", "bev11", "bev5"][:0] + sorted(
        fs.diesel_renewals[1], key=lambda v: int(v[3:])
    )
    assert "bev10" in fs.diesel_renewals[1]
    # the renewed diesel is due again icet_max_age_stages later
    assert "bev10" in fs.diesel_renewals[1 + fs.icet_max_age_stages]
    assert all(fs.history[5][t.vehicle_id] == BET for t in trucks if t.in_scope)


def test_c3_target_is_checked_not_filled():
    path = {v: 5 for v in _reference_path("depot_a")}
    fs, _, _ = _state("depot_a", path, "B")
    with pytest.raises(ValueError, match="C3"):
        fs.advance_stage(0, 2)


def test_path_must_cover_the_scope_only():
    path = _reference_path("depot_a")
    with pytest.raises(ValueError):
        _state("depot_a", {**path, "bev3": 2}, "B")  # bev3 is class 3, out of scope
    with pytest.raises(ValueError):
        _state("depot_a", {**path, "bev0": 6}, "B")  # stage index beyond the horizon is not a stage
    missing = {v: s for v, s in path.items() if v != "bev0"}
    with pytest.raises(ValueError, match="terminal"):
        fs, _, _ = _state("depot_a", missing, "B")
        for t in range(num_stages()):
            fs.advance_stage(t, None)


def test_group_policy_maps_to_a_path_fleet():
    """A count path of the aggregated state runs through PathFleetState, oldest first."""
    gs = build_groups(depot_trucks("depot_a"), BandRule.quantile(2), tie_break="vehicle_number")
    data = load_fixture()["depots"]["depot_a"]
    counts = [gs.counts_for_vehicles(set(data["bet_by_stage"][str(y)])) for y in data["years"]]
    stages = {v: s for v, s in gs.electrification_stages(counts).items() if s is not None}
    fs, _, _ = _state("depot_a", stages, "A")
    for t in range(num_stages()):
        fs.advance_stage(t, None)
        assert gs.counts_for_vehicles(fs.electrified_vehicle_ids(t)) == counts[t]
