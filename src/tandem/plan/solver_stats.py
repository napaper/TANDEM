"""
Record the tolerance each inner solve of the coupled multi-period search terminated at (D8 step 0).

Why this exists. The outer loop ranks candidate electrification schedules by
differences in total discounted cost. A ranking is only meaningful above the
tolerance the inner solves actually terminate at: two candidate plans whose costs
differ by less than that tolerance are not distinguishable, they are noise. The
D8 prototype reported a 0.27% difference between two candidates without
recording what the inner solves had converged to, so that number stood on an
unstated assumption. This module removes the assumption by parsing the tolerance
and the achieved objective out of the solver's own log for every inner run.

What the log actually shows (measured 2026-09-03, Depot A stage 2025, the
prototype's own scenario). REVOL-E-TION's stage problem is a pure LP:

    Optimize a model with 384541 rows, 388868 columns and 1017414 nonzeros (Min)
    Concurrent LP optimizer: primal simplex, dual simplex, and barrier
    Optimal objective  2.918782048e+05

There is no "Variable types: ... integer (... binary)" line, no root relaxation
and no branch-and-bound node log, because the model declares no integer or binary
variables at all: REVOL-E-TION sizes capacity as a continuous investment variable
and breaks dispatch ties with cost epsilons rather than with binaries. An LP has
no MIP gap. The tolerance that binds is the LP optimality tolerance, which
REVOL-E-TION already sets to 1e-09 (its `optimality_tol` setting, five orders
tighter than Gurobi's own 1e-06 default and seven orders tighter than the 1e-04
that "0.01% MIP gap" would mean). This is recorded per run rather than asserted
once, because it is a property of the model as configured, and a later change to
the formulation could introduce binaries without anyone noticing.

Requires the inner run to be invoked with `--debugmode True`, which sets the
solver's `tee` and nothing else that affects the solution (it also raises the log
level; it does not touch the model). Without it the solver writes no log and
`parse_solver_log` reports `captured=False` rather than guessing.
"""

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

# "Optimize a model with 384541 rows, 388868 columns and 1017414 nonzeros (Min)"
_MODEL_SIZE_RE = re.compile(
    r"Optimize a model with\s+(?P<rows>\d+)\s+rows,\s+(?P<cols>\d+)\s+columns"
    r"\s+and\s+(?P<nonzeros>\d+)\s+nonzeros"
)
# "Variable types: 87756 continuous, 54 integer (54 binary)" - absent for a pure LP.
_VAR_TYPES_RE = re.compile(
    r"Variable types:\s*(?P<continuous>\d+)\s+continuous,\s*(?P<integer>\d+)\s+integer"
    r"(?:\s*\((?P<binary>\d+)\s+binary\))?"
)
# Gurobi echoes every parameter it was given a non-default value for.
_NONDEFAULT_TOL_RE = re.compile(r"^\s*(?P<name>OptimalityTol|FeasibilityTol|MIPGap)\s+(?P<value>\S+)\s*$")
# Final line of an LP solve, and of a MIP solve's summary.
_OPTIMAL_OBJ_RE = re.compile(r"Optimal objective\s+(?P<value>[-+0-9.eE]+)")
# "Best objective 1.23e+05, best bound 1.23e+05, gap 0.0012%" - MIP only.
_MIP_GAP_RE = re.compile(r"best bound\s+(?P<bound>[-+0-9.eE]+),\s*gap\s+(?P<gap>[-+0-9.eE]+)%")
# "Solved in 52982 iterations and 5.76 seconds (3.89 work units)"
_SOLVE_TIME_RE = re.compile(r"Solved in \d+ iterations and\s+(?P<seconds>[0-9.]+)\s+seconds")
_BARRIER_TIME_RE = re.compile(r"Barrier solved model in \d+ iterations and\s+(?P<seconds>[0-9.]+)\s+seconds")

# Any of these appearing in a solver log means branch-and-bound ran, i.e. the model
# was a MIP after all. Checked explicitly so a future formulation change that adds
# binaries cannot silently keep being reported as an LP.
_MIP_MARKERS = ("Variable types:", "Root relaxation:", "Explored ", "MIP start", "Found heuristic solution")


@dataclass
class SolverStats:
    """What one inner REVOL-E-TION solve actually converged to.

    `mip_gap_pct` is None for an LP, where the concept does not apply; it is not
    reported as 0.0, because "no gap" and "a gap that happened to close" are
    different statements and only one of them is true here.
    """

    captured: bool
    problem_class: Optional[str] = None  # "LP" or "MIP"
    n_rows: Optional[int] = None
    n_cols: Optional[int] = None
    n_nonzeros: Optional[int] = None
    n_integer_vars: Optional[int] = None
    n_binary_vars: Optional[int] = None
    optimality_tol: Optional[float] = None
    mip_gap_pct: Optional[float] = None
    objective: Optional[float] = None
    solve_seconds: Optional[float] = None
    terminated_optimal: Optional[bool] = None
    note: str = ""

    def to_dict(self) -> Dict:
        """Return all fields as a plain dict."""
        return asdict(self)

    @property
    def resolution_floor_pct(self) -> Optional[float]:
        """Relative cost difference below which two candidate plans are not
        distinguishable by this solve, in percent.

        For an LP this is the optimality tolerance expressed as a percentage; for
        a MIP it is the achieved gap, which is the weaker of the two bounds.
        """
        if self.problem_class == "MIP":
            return self.mip_gap_pct
        if self.optimality_tol is not None:
            return self.optimality_tol * 100.0
        return None


def parse_solver_log(text: str) -> SolverStats:
    """Extract inner-solve statistics from captured REVOL-E-TION stdout.

    `text` is the combined stdout/stderr of one `python -m revoletion` invocation
    run with `--debugmode True`. Returns `captured=False` when the text holds no
    solver log at all, rather than inventing a tolerance.
    """
    size_match = _MODEL_SIZE_RE.search(text)
    if size_match is None:
        return SolverStats(
            captured=False,
            note="no solver log in captured output - was the run invoked with --debugmode True?",
        )

    stats = SolverStats(
        captured=True,
        n_rows=int(size_match.group("rows")),
        n_cols=int(size_match.group("cols")),
        n_nonzeros=int(size_match.group("nonzeros")),
    )

    var_types = _VAR_TYPES_RE.search(text)
    if var_types is not None:
        stats.n_integer_vars = int(var_types.group("integer"))
        stats.n_binary_vars = int(var_types.group("binary") or 0)
    else:
        # No variable-type line: Gurobi only prints it when integer variables exist.
        stats.n_integer_vars = 0
        stats.n_binary_vars = 0

    is_mip = any(marker in text for marker in _MIP_MARKERS) or bool(stats.n_integer_vars)
    stats.problem_class = "MIP" if is_mip else "LP"

    for line in text.splitlines():
        tol_match = _NONDEFAULT_TOL_RE.match(line)
        if tol_match and tol_match.group("name") == "OptimalityTol":
            stats.optimality_tol = float(tol_match.group("value"))

    gap_match = _MIP_GAP_RE.search(text)
    if gap_match is not None:
        stats.mip_gap_pct = float(gap_match.group("gap"))

    obj_matches = _OPTIMAL_OBJ_RE.findall(text)
    if obj_matches:
        # The crossover prints a second, final "Optimal objective" after the
        # barrier's own; the last one is the solution actually returned.
        stats.objective = float(obj_matches[-1])
        stats.terminated_optimal = True
    else:
        stats.terminated_optimal = False
        stats.note = "no 'Optimal objective' line - solve did not terminate optimally"

    time_match = _SOLVE_TIME_RE.search(text) or _BARRIER_TIME_RE.search(text)
    if time_match is not None:
        stats.solve_seconds = float(time_match.group("seconds"))

    return stats


def worst_resolution_floor_pct(all_stats: List[SolverStats]) -> Optional[float]:
    """The loosest resolution floor across a set of inner solves.

    A candidate ranking is only trustworthy above this value. Returns None when
    no run reported a usable tolerance, which is itself a reason not to trust a
    ranking rather than a reason to assume one.
    """
    floors = [s.resolution_floor_pct for s in all_stats if s.resolution_floor_pct is not None]
    return max(floors) if floors else None
