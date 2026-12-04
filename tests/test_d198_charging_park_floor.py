"""D198: the shared park's lower bound leaves out this stage's own points, so the previous stage's own
points are not counted twice, and the whole park still covers the previous one (capacity monotonicity)."""

import pytest

from tandem.plan import charging_points as cp


def test_no_previous_park_stays_none():
    assert cp.shared_park_floor(None, 2, 50.0) is None


def test_without_own_points_the_floor_is_the_previous_park():
    prev = {50.0: 6, 150.0: 2}
    assert cp.shared_park_floor(prev, 0, 50.0) == prev


def test_own_points_come_off_their_level_only():
    prev = {50.0: 6, 150.0: 2}
    assert cp.shared_park_floor(prev, 2, 50.0) == {50.0: 4, 150.0: 2}
    assert prev == {50.0: 6, 150.0: 2}          # input untouched


def test_floor_never_negative():
    assert cp.shared_park_floor({50.0: 1}, 3, 50.0) == {50.0: 0}
    assert cp.shared_park_floor({150.0: 4}, 2, 50.0) == {150.0: 4, 50.0: 0}


@pytest.mark.parametrize("prev,own", [({50.0: 6}, 2), ({50.0: 34, 150.0: 1}, 1), ({50.0: 1}, 3)])
def test_park_built_on_the_floor_covers_the_previous_park(prev, own):
    """The example depot before D198: 6 points with 2 own ones grew to 8, 10, 12 at constant fleet.
    With the floor the smallest park (floor plus own points) equals the previous one, never less."""
    floor = cp.shared_park_floor(prev, own, 50.0)
    park = dict(floor)
    park[50.0] = park.get(50.0, 0) + own
    for kw, n in prev.items():
        assert park.get(kw, 0) >= n
    assert sum(park.values()) == max(sum(prev.values()), sum(prev.values()) - min(own, prev.get(50.0, 0)) + own)
