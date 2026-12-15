"""Groups of the timing decision (D66, D85): D37 class x annual-km band.

A group is a set of trucks in the electrification scope that the aggregated state counts together.
Inside a group the oldest truck switches first (D66 addendum iv), so a count per
group names concrete trucks: the first n_g members in the group order. The order is fixed at the
start of the horizon by the start age (fleet_state.assign_start_ages), oldest first. With the
production rule (fleet_state.first_replacement_stages) an older truck is never due later than a
younger one, so the trucks due by any stage form a prefix of the group order, which build_groups
checks.

The band edges are a modelling choice and not a parameter value. Four rules exist, none is a
default (decision D87, open):
- single: one band per class.
- quantile(k): k bands of (nearly) equal size per class by rank of the annual km. Derived from the
  data only, no number enters.
- edges(e, source): fixed edges in km per year, only with a non-empty source.
- per_truck: every truck its own group, the exact state without aggregation.
"""

from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

TIE_BREAKS = ("vehicle_number", "annual_km_desc")
"""Order of trucks with the same start age inside a group. 'vehicle_number': ascending vehicle
number. 'annual_km_desc': the higher annual km first, then the vehicle number. Which one applies is
open (decision D87), so build_groups has no default."""

BAND_MODES = ("single", "quantile", "edges", "per_truck")


def vehicle_number(vehicle_id: str) -> int:
    """'bev12' -> 12, the numbering of fleet_state."""
    digits = "".join(ch for ch in vehicle_id if ch.isdigit())
    if not digits:
        raise ValueError(f"vehicle id {vehicle_id!r} carries no number")
    return int(digits)


@dataclass(frozen=True)
class Truck:
    """One real truck as the timing decision sees it. `due_stage` is the stage index in which its
    original diesel reaches the maximum age (fleet_state.first_replacement_stages, D80 a)."""

    vehicle_id: str
    electrification_class: Optional[int]
    in_scope: bool
    annual_km: float
    start_age_years: float
    due_stage: int


@dataclass(frozen=True)
class BandRule:
    """Rule for the annual-km bands inside a class, one of BAND_MODES, validated on construction."""

    mode: str
    n_bands: Optional[int] = None
    edges_km: Optional[Tuple[float, ...]] = None
    source: Optional[str] = None

    def __post_init__(self):
        if self.mode not in BAND_MODES:
            raise ValueError(f"band mode must be one of {BAND_MODES}, got {self.mode!r}")
        if self.mode == "quantile" and (self.n_bands is None or int(self.n_bands) != self.n_bands or self.n_bands < 1):
            raise ValueError("quantile bands need a whole number n_bands >= 1")
        if self.mode == "edges":
            if not self.edges_km or list(self.edges_km) != sorted(set(self.edges_km)):
                raise ValueError("edges_km must be a non-empty strictly increasing sequence")
            if not (isinstance(self.source, str) and self.source.strip()):
                raise ValueError("band edges need a source (no number without evidence)")

    @classmethod
    def single(cls) -> "BandRule":
        """One band per class."""
        return cls("single")

    @classmethod
    def quantile(cls, n_bands: int) -> "BandRule":
        """`n_bands` bands of nearly equal size per class by rank of the annual km."""
        return cls("quantile", n_bands=n_bands)

    @classmethod
    def edges(cls, edges_km: Sequence[float], source: str) -> "BandRule":
        """Fixed band edges in km per year, with the required source."""
        return cls("edges", edges_km=tuple(float(e) for e in edges_km), source=source)

    @classmethod
    def per_truck(cls) -> "BandRule":
        """Every truck its own group."""
        return cls("per_truck")

    def label(self) -> str:
        """Short text label of the rule, for example 'quantile2' or 'single'."""
        if self.mode == "quantile":
            return f"quantile{self.n_bands}"
        if self.mode == "edges":
            return "edges" + "_".join(f"{e:g}" for e in self.edges_km)
        return self.mode


@dataclass(frozen=True)
class Group:
    """One group of trucks: key, members in switching order, their due stages and the annual-km range."""

    key: Tuple[int, int]
    """(class, band index). With per_truck the band index is the vehicle number."""
    members: Tuple[str, ...]
    """Vehicle ids, the order in which they switch: oldest first, then the tie-break."""
    due_stages: Tuple[int, ...]
    """Due stage of each member, same order, non-decreasing (checked)."""
    km_range: Tuple[float, float]

    @property
    def size(self) -> int:
        """Number of trucks in the group."""
        return len(self.members)

    def due_count(self, stage: int) -> int:
        """Members whose original diesel is due in `stage` or earlier, a prefix of `members`."""
        return sum(1 for d in self.due_stages if d <= stage)


class GroupSet:
    """The groups of one depot, in a fixed order (class, then band). A state is a tuple with one
    count per group in this order."""

    def __init__(self, groups: Sequence[Group], out_of_scope: Sequence[str], rule: BandRule, tie_break: str):
        self.groups: Tuple[Group, ...] = tuple(groups)
        self.out_of_scope: Tuple[str, ...] = tuple(out_of_scope)
        self.rule = rule
        self.tie_break = tie_break
        self._group_of: Dict[str, int] = {}
        for gi, g in enumerate(self.groups):
            for v in g.members:
                if v in self._group_of:
                    raise ValueError(f"truck {v} is in two groups")
                self._group_of[v] = gi

    @property
    def sizes(self) -> Tuple[int, ...]:
        """Size of every group, in group order."""
        return tuple(g.size for g in self.groups)

    @property
    def scope_size(self) -> int:
        """Number of trucks in the electrification scope, the sum of all group sizes."""
        return sum(self.sizes)

    def _check_counts(self, counts: Sequence[int]) -> Tuple[int, ...]:
        counts = tuple(int(c) for c in counts)
        if len(counts) != len(self.groups):
            raise ValueError(f"need one count per group ({len(self.groups)}), got {len(counts)}")
        bad = [(g.key, c) for g, c in zip(self.groups, counts) if not 0 <= c <= g.size]
        if bad:
            raise ValueError(f"counts outside 0..group size: {bad}")
        return counts

    def vehicles_for_counts(self, counts: Sequence[int]) -> FrozenSet[str]:
        """The BET trucks of a state: the first n_g members of every group (oldest first)."""
        counts = self._check_counts(counts)
        return frozenset(v for g, c in zip(self.groups, counts) for v in g.members[:c])

    def counts_for_vehicles(self, vehicle_ids: Iterable[str]) -> Tuple[int, ...]:
        """Count per group of a set of BET trucks (any set, not only an oldest-first one)."""
        counts = [0] * len(self.groups)
        for v in vehicle_ids:
            if v not in self._group_of:
                raise ValueError(f"truck {v} is not in the electrification scope of these groups")
            counts[self._group_of[v]] += 1
        return tuple(counts)

    def is_oldest_first(self, vehicle_ids: Iterable[str]) -> bool:
        """Is the set exactly what the oldest-first mapping gives for its own counts."""
        ids = frozenset(vehicle_ids)
        return self.vehicles_for_counts(self.counts_for_vehicles(ids)) == ids

    def due_counts(self, stage: int) -> Tuple[int, ...]:
        """Count per group of members whose original diesel is due in `stage` or earlier."""
        return tuple(g.due_count(stage) for g in self.groups)

    def electrification_stages(self, path: Sequence[Sequence[int]]) -> Dict[str, Optional[int]]:
        """Electrification stage index of every truck in scope for a count path (one state per
        stage, monotone), None for a truck still on diesel in the last stage of the path."""
        out: Dict[str, Optional[int]] = {v: None for g in self.groups for v in g.members}
        prev = (0,) * len(self.groups)
        for t, n in enumerate(path):
            n = self._check_counts(n)
            if any(b < a for a, b in zip(prev, n)):
                raise ValueError(f"stage {t}: count path decreases ({prev} -> {n}), a BET never reverts")
            for g, a, b in zip(self.groups, prev, n):
                for v in g.members[a:b]:
                    out[v] = t
            prev = n
        return out


def _sort_members(trucks: List[Truck], tie_break: str) -> List[Truck]:
    if tie_break == "vehicle_number":
        key = lambda t: (-t.start_age_years, vehicle_number(t.vehicle_id))  # noqa: E731
    else:
        key = lambda t: (-t.start_age_years, -t.annual_km, vehicle_number(t.vehicle_id))  # noqa: E731
    return sorted(trucks, key=key)


def _band_index(trucks: List[Truck], rule: BandRule) -> Dict[str, int]:
    """Band per truck of one class."""
    if rule.mode == "single":
        return {t.vehicle_id: 0 for t in trucks}
    if rule.mode == "per_truck":
        return {t.vehicle_id: vehicle_number(t.vehicle_id) for t in trucks}
    if rule.mode == "edges":
        return {t.vehicle_id: bisect_right(rule.edges_km, t.annual_km) for t in trucks}
    ranked = sorted(trucks, key=lambda t: (t.annual_km, vehicle_number(t.vehicle_id)))
    n = len(ranked)
    return {t.vehicle_id: (i * rule.n_bands) // n for i, t in enumerate(ranked)}


def build_groups(trucks: Sequence[Truck], rule: BandRule, *, tie_break: str) -> GroupSet:
    """Groups of the in-scope trucks. Trucks out of scope (D37 class 3 under scope 'public') are
    listed apart, they never enter the state. Empty bands are dropped."""
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")
    ids = [t.vehicle_id for t in trucks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate vehicle ids")
    in_scope = [t for t in trucks if t.in_scope]
    if any(t.electrification_class is None for t in in_scope):
        raise ValueError("every truck in scope needs its D37 class")
    out_of_scope = sorted((t.vehicle_id for t in trucks if not t.in_scope), key=vehicle_number)

    groups: List[Group] = []
    for cls in sorted({t.electrification_class for t in in_scope}):
        members = [t for t in in_scope if t.electrification_class == cls]
        band = _band_index(members, rule)
        for b in sorted(set(band.values())):
            ordered = _sort_members([t for t in members if band[t.vehicle_id] == b], tie_break)
            due = tuple(t.due_stage for t in ordered)
            if list(due) != sorted(due):
                raise ValueError(
                    f"group (class {cls}, band {b}): an older truck is due later than a younger one, the "
                    "due trucks are not a prefix of the oldest-first order (start ages and due stages "
                    "do not come from the same rule)"
                )
            kms = [t.annual_km for t in ordered]
            groups.append(
                Group(
                    key=(int(cls), int(b)),
                    members=tuple(t.vehicle_id for t in ordered),
                    due_stages=due,
                    km_range=(min(kms), max(kms)),
                )
            )
    return GroupSet(groups, out_of_scope, rule, tie_break)
