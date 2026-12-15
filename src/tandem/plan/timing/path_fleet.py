"""A FleetState that follows a given electrification stage per truck (D66, D85).

The production FleetState fills the C3 target with a priority rule (D55) and forces every due ICET
in scope to BET (D80 a). For the timing decision the choice comes from outside, as a stage index
per truck (groups.GroupSet.electrification_stages of a count path, or any per-truck path).
PathFleetState applies exactly that and keeps every other rule of FleetState.advance_stage:
ageing, BET renewal at bet_max_age_stages (stays BET, counts as a purchase, D76 a), diesel renewal
of trucks out of scope. The snapshot, history and bet_purchases have the same form, so the
production stage chain can run on it unchanged for the exact re-evaluation of a policy.

Space A: a due ICET in scope must be electrified in its due stage, a path that keeps it on diesel
is rejected (the age rule is the latest moment). Space B: a due ICET in scope that the path does
not electrify in this stage is renewed as a diesel (age reset, due again icet_max_age_stages
later), and every truck in scope must be BET in the last stage (terminal condition).

The C3 target is checked, never filled: if the caller passes one and the path stays below it, the
stage fails. With check_c3_target False the target is ignored, which is space B without the C3 floor
(D87 (3) a): the production chain passes the ramp target to every advance_stage, and in that space it
is not a bound. Production code is not changed by this module.
"""

from typing import Dict, List, Optional

from ..fleet_state import BET, ICET, FleetState, VehicleScore, _vehicle_number
from .space import SPACES


class PathFleetState(FleetState):
    """FleetState that electrifies each truck in the stage given per truck, see the module docstring."""

    def __init__(
        self,
        scores: List[VehicleScore],
        icet_max_age_stages: int,
        bet_max_age_stages: int,
        scope: str,
        first_replacement_stage: Optional[Dict[str, int]],
        electrification_stage: Dict[str, int],
        space: str,
        num_stages: int,
        check_c3_target: bool = True,
    ):
        super().__init__(
            scores,
            icet_max_age_stages,
            bet_max_age_stages,
            scope=scope,
            priority="c2_margin",
            first_replacement_stage=first_replacement_stage,
        )
        if space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}, got {space!r}")
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        unknown = sorted(set(electrification_stage) - set(self.states), key=_vehicle_number)
        if unknown:
            raise ValueError(f"electrification path names trucks not in the fleet: {unknown}")
        outside = sorted((v for v in electrification_stage if not self.in_scope(v)), key=_vehicle_number)
        if outside:
            raise ValueError(f"electrification path names trucks out of the electrification scope: {outside}")
        bad = {
            v: s
            for v, s in electrification_stage.items()
            if isinstance(s, bool) or int(s) != s or not 0 <= int(s) < num_stages
        }
        if bad:
            raise ValueError(f"electrification stages must be stage indices 0..{num_stages - 1}, got {bad}")
        self.electrification_stage: Dict[str, int] = {v: int(s) for v, s in electrification_stage.items()}
        self.space = space
        self.num_stages = int(num_stages)
        if space == "A" and not check_c3_target:
            raise ValueError("space A keeps the C3 floor (the internal project notes, check_c3_target must stay True")
        self.check_c3_target = bool(check_c3_target)
        # Per stage index the trucks whose diesel is replaced by a new diesel (out of scope, or in
        # scope in space B). Reported only.
        self.diesel_renewals: Dict[int, List[str]] = {}

    @classmethod
    def from_fleet_state(
        cls,
        state: FleetState,
        electrification_stage: Dict[str, int],
        space: str,
        num_stages: int,
        check_c3_target: bool = True,
    ) -> "PathFleetState":
        """A PathFleetState on the trucks, scores, maximum ages, scope and first replacement stages
        of a production FleetState that has not advanced yet (SequentialStageOptimizer builds that
        one from the stage-1 log, the C2 screen and the start ages)."""
        if state.history:
            raise ValueError(
                "the production fleet state has already advanced, build the path state before the first stage"
            )
        return cls(
            scores=list(state.scores.values()),
            icet_max_age_stages=state.icet_max_age_stages,
            bet_max_age_stages=state.bet_max_age_stages,
            scope=state.scope,
            first_replacement_stage=(
                dict(state.first_replacement_stage) if state.first_replacement_stage is not None else None
            ),
            electrification_stage=electrification_stage,
            space=space,
            num_stages=num_stages,
            check_c3_target=check_c3_target,
        )

    def advance_stage(self, stage_index: int, target_electrified_count: Optional[int] = None) -> Dict[str, str]:
        """Advance the fleet by one stage along the given electrification stages.

        Ages the trucks, applies the planned switches and the renewals, checks the rules of the space and,
        if enabled, the C3 target. Returns the powertrain snapshot of the stage (vehicle id to ICET or BET).
        """
        if stage_index != len(self.history):
            raise ValueError(f"Stage {stage_index}: stages run 0, 1, 2, ... without gaps, {len(self.history)} are done")
        if stage_index >= self.num_stages:
            raise ValueError(f"Stage {stage_index} is beyond the horizon of {self.num_stages} stages")
        electrified_before = self.electrified_count()

        # Judged before ageing, the rule of FleetState.advance_stage.
        icet_due = {
            vid for vid, st in self.states.items() if st.powertrain == ICET and self.icet_ages_out(vid, stage_index)
        }
        for state in self.states.values():
            state.age_stages += 1

        planned_now = [vid for vid in self.states if self.electrification_stage.get(vid) == stage_index]
        purchased: List[str] = []
        renewed: List[str] = []
        for vid, state in self.states.items():
            if state.powertrain == ICET and vid in icet_due:
                self._original_icet.discard(vid)
                if not self.in_scope(vid):
                    state.age_stages = 0
                    renewed.append(vid)
                elif self.electrification_stage.get(vid) == stage_index:
                    pass  # electrified below with the rest of the path
                elif self.space == "A":
                    raise ValueError(
                        f"Stage {stage_index}: {vid} reaches its maximum age as an ICET, space A makes the age "
                        f"rule the latest moment, but the path electrifies it in stage "
                        f"{self.electrification_stage.get(vid)}"
                    )
                else:
                    state.age_stages = 0
                    renewed.append(vid)
            elif state.powertrain == BET and state.age_stages >= self.bet_max_age_stages:
                state.age_stages = 0
                purchased.append(vid)

        for vid in planned_now:
            state = self.states[vid]
            if state.powertrain != ICET:
                raise AssertionError(f"Stage {stage_index}: {vid} is already BET")
            state.powertrain = BET
            state.age_stages = 0
            self._original_icet.discard(vid)
            purchased.append(vid)

        current = self.electrified_count()
        if self.check_c3_target and target_electrified_count is not None and current < target_electrified_count:
            raise ValueError(
                f"Stage {stage_index}: the path gives {current} BET, below the C3 target {target_electrified_count}"
            )
        if stage_index == self.num_stages - 1:
            left = sorted(
                (v for v in self.states if self.in_scope(v) and self.states[v].powertrain != BET), key=_vehicle_number
            )
            if left:
                raise ValueError(
                    f"Stage {stage_index}: terminal condition, every truck in scope is BET in the "
                    f"last stage, still on diesel: {left}"
                )
        if current < electrified_before:
            raise AssertionError(f"Stage {stage_index}: electrified count fell from {electrified_before} to {current}")

        snapshot = {vid: state.powertrain for vid, state in self.states.items()}
        self.history[stage_index] = snapshot
        self.bet_purchases[stage_index] = sorted(purchased, key=_vehicle_number)
        self.diesel_renewals[stage_index] = sorted(renewed, key=_vehicle_number)
        return snapshot
