"""Admissible states and actions of the timing decision (D66, D85). Pure, no solver.

State s_t = (n_g,t), the number of BET per group g in stage t (groups.GroupSet order). Action
a_t = n_t - n_{t-1} >= 0 componentwise, a BET stays a BET (fleet_state monotonicity). The transition
is deterministic, n_t = n_{t-1} + a_t, with n_{-1} = 0. Which trucks a state names follows the
oldest-first mapping of groups.GroupSet.vehicles_for_counts.

Space A (D85 (1), comparison): the age rule of D80 (a) is the latest moment. Every in-scope truck
whose original diesel is due by stage t is BET in t, so n_g,t >= due_g,t. The C3 ramp
(fleet_state.forced_electrification_target) stays the floor on the total. Only earlier
electrification is free. This is the production rule with the choice of the extra trucks set free.

Space B (D85 (1), core): a due diesel may be replaced by a new diesel, so there is no lower bound
from the age rule. Terminal condition: every truck in scope is BET in the last stage. Whether the
C3 floor also binds in B is open (decision D87), so it is a required switch without
default.

The counts below are the sizes the doc the internal project notes reports. Nothing here knows about
costs.
"""

import itertools
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from ..fleet_state import forced_electrification_target
from .groups import GroupSet

SPACES = ("A", "B")

DENSE_PATH_COUNT_LIMIT = 5_000_000
"""Largest dense state grid (product of group size + 1) for which count_paths runs the exact
prefix-sum recursion. Above it count_paths returns None and only the upper bound is given. A
memory guard, not a model value."""


class DecisionSpace:
    """Admissible states and actions of the timing decision for one group set, space A or B.

    Per stage, each group count lies between a lower and an upper bound, and the total BET count meets the stage floor.
    """

    def __init__(self, groups: GroupSet, num_stages: int, space: str, c3_floor_in_b: bool):
        if space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}, got {space!r}")
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        self.groups = groups
        self.num_stages = int(num_stages)
        self.space = space
        self.c3_floor_in_b = bool(c3_floor_in_b)
        size = groups.scope_size
        self._c3 = tuple(forced_electrification_target(t, self.num_stages, size) for t in range(self.num_stages))
        self._upper = groups.sizes
        last = self.num_stages - 1
        lowers: List[Tuple[int, ...]] = []
        for t in range(self.num_stages):
            if t == last:
                lowers.append(self._upper)  # A: C3 is 100 % of the scope, B: terminal condition
            elif space == "A":
                lowers.append(groups.due_counts(t))
            else:
                lowers.append((0,) * len(groups.groups))
        self._lower = tuple(lowers)

    # --- bounds -------------------------------------------------------------------------------

    @property
    def c3_floor(self) -> Tuple[int, ...]:
        """C3 floor on the total BET count per stage (production ramp), whether it binds or not."""
        return self._c3

    def floor(self, t: int) -> int:
        """Binding lower bound on the total BET count in stage t."""
        if self.space == "A" or self.c3_floor_in_b:
            return self._c3[t]
        return sum(self._lower[t])

    def lower(self, t: int) -> Tuple[int, ...]:
        """Lower bound of the count per group in stage t."""
        return self._lower[t]

    def upper(self) -> Tuple[int, ...]:
        """Upper bound of the count per group, the group sizes."""
        return self._upper

    def due_vehicles(self, t: int) -> Tuple[str, ...]:
        """In-scope trucks whose original diesel reaches the maximum age in stage t (D80 a). In A
        they are BET from t on, in B they may be renewed as diesel."""
        out = [v for g in self.groups.groups for v, d in zip(g.members, g.due_stages) if d == t]
        from .groups import vehicle_number

        return tuple(sorted(out, key=vehicle_number))

    # --- states and actions -------------------------------------------------------------------

    def is_state(self, t: int, n: Sequence[int]) -> bool:
        """True if `n` is an admissible state of stage t: within the group bounds and at or above the floor."""
        n = tuple(n)
        if len(n) != len(self._upper):
            return False
        if any(not lo <= x <= hi for x, lo, hi in zip(n, self._lower[t], self._upper)):
            return False
        return sum(n) >= self.floor(t)

    def iter_states(self, t: int) -> Iterator[Tuple[int, ...]]:
        """Every admissible state of stage t, in lexicographic order."""
        ranges = [range(lo, hi + 1) for lo, hi in zip(self._lower[t], self._upper)]
        floor = self.floor(t)
        for n in itertools.product(*ranges):
            if sum(n) >= floor:
                yield n

    def iter_actions(self, t: int, prev: Sequence[int]) -> Iterator[Tuple[int, ...]]:
        """Admissible successor states of `prev` (a state of stage t - 1) in stage t, t >= 1."""
        if t < 1:
            raise ValueError("actions start in stage 1, stage 0 starts from no BET")
        prev = tuple(prev)
        if not self.is_state(t - 1, prev):
            raise ValueError(f"{prev} is not a state of stage {t - 1}")
        ranges = [range(max(p, lo), hi + 1) for p, lo, hi in zip(prev, self._lower[t], self._upper)]
        floor = self.floor(t)
        for n in itertools.product(*ranges):
            if sum(n) >= floor:
                yield n

    def contains_path(self, path: Sequence[Sequence[int]]) -> bool:
        """True if `path` has one admissible state per stage and never decreases in any group."""
        if len(path) != self.num_stages:
            return False
        prev = None
        for t, n in enumerate(path):
            n = tuple(n)
            if not self.is_state(t, n):
                return False
            if prev is not None and any(b < a for a, b in zip(prev, n)):
                return False
            prev = n
        return True

    # --- sizes --------------------------------------------------------------------------------

    def count_states(self, t: int) -> int:
        """|S_t| without enumeration: distribution of the total over the groups."""
        dist = {0: 1}
        for lo, hi in zip(self._lower[t], self._upper):
            new: Dict[int, int] = {}
            for s, c in dist.items():
                for x in range(lo, hi + 1):
                    new[s + x] = new.get(s + x, 0) + c
            dist = new
        floor = self.floor(t)
        return sum(c for s, c in dist.items() if s >= floor)

    def count_transitions(self, t: int) -> int:
        """Pairs (s_{t-1}, s_t) of admissible states with s_{t-1} <= s_t, t >= 1."""
        if t < 1:
            raise ValueError("transitions start in stage 1")
        dist = {(0, 0): 1}
        for lo0, lo1, hi in zip(self._lower[t - 1], self._lower[t], self._upper):
            pairs = [(a, b) for a in range(lo0, hi + 1) for b in range(max(a, lo1), hi + 1)]
            new: Dict[Tuple[int, int], int] = {}
            for (sa, sb), c in dist.items():
                for a, b in pairs:
                    key = (sa + a, sb + b)
                    new[key] = new.get(key, 0) + c
            dist = new
        f0, f1 = self.floor(t - 1), self.floor(t)
        return sum(c for (sa, sb), c in dist.items() if sa >= f0 and sb >= f1)

    def count_paths_upper_bound(self) -> int:
        """Monotone paths over all stages ignoring the floor on the total, the product over the
        groups of the monotone count sequences of each group. Exact when no floor binds beyond the
        group bounds (B without C3 floor)."""
        total = 1
        for gi, hi in enumerate(self._upper):
            ways = {0: 1}  # count in the previous stage -> number of sequences
            for t in range(self.num_stages):
                lo = self._lower[t][gi]
                new: Dict[int, int] = {}
                for p, c in ways.items():
                    for x in range(max(p, lo), hi + 1):
                        new[x] = new.get(x, 0) + c
                ways = new
            total *= sum(ways.values())
        return total

    def count_paths(self) -> Optional[int]:
        """Number of admissible full paths, exact, by a prefix-sum recursion on the dense grid of
        states. None when the grid exceeds DENSE_PATH_COUNT_LIMIT."""
        dims = tuple(h + 1 for h in self._upper)
        if math.prod(dims) > DENSE_PATH_COUNT_LIMIT:
            return None
        import numpy as np

        grid = np.indices(dims).reshape(len(dims), -1).T if dims else np.zeros((1, 0), dtype=int)
        totals = grid.sum(axis=1)

        def mask(t):
            m = totals >= self.floor(t)
            for gi, lo in enumerate(self._lower[t]):
                m &= grid[:, gi] >= lo
            return m.reshape(dims)

        paths = np.zeros(dims, dtype=object)
        paths[mask(0)] = 1
        for t in range(1, self.num_stages):
            acc = paths
            for axis in range(len(dims)):
                acc = np.cumsum(acc, axis=axis)
            paths = np.where(mask(t), acc, 0).astype(object)
        return int(paths.sum())

    def lp_counts(self) -> Dict[str, object]:
        """Sizes per stage and the LP count of the three cost evaluations of the doc:
        lp_per_state (stage cost depends on s_t only), lp_per_transition (on s_{t-1} and s_t),
        paths (every full path chained, the exact reference)."""
        states = [self.count_states(t) for t in range(self.num_stages)]
        trans = [self.count_transitions(t) for t in range(1, self.num_stages)]
        return {
            "space": self.space,
            "c3_floor_in_b": self.c3_floor_in_b,
            "groups": len(self._upper),
            "group_sizes": list(self._upper),
            "states_per_stage": states,
            "transitions_per_stage": trans,
            "lp_per_state": sum(states),
            "lp_per_transition": states[0] + sum(trans),
            "paths": self.count_paths(),
            "paths_upper_bound": self.count_paths_upper_bound(),
        }


def build_space(groups: GroupSet, num_stages: int, space: str, *, c3_floor_in_b: bool) -> DecisionSpace:
    """Space A or B over `groups`. `c3_floor_in_b` is required (open decision D87) and has no effect
    in A, where the C3 floor always binds."""
    return DecisionSpace(groups, num_stages, space, c3_floor_in_b)
