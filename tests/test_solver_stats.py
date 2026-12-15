"""
Tests for solver_stats, the parser of the solver log of a stage LP.

The LP excerpt below is real output, copied from a Depot A stage-2025 solve run
on 2026-09-03 against the scenario of the coupled prototype
(runs/_prototype_coupled_milp/baseline_greedy/stages/scenario_stage_2025.csv),
invoked with --debugmode True. It is kept verbatim rather than paraphrased so the
parser is tested against the format the solver actually emits.
"""

import pytest

from tandem.plan.solver_stats import SolverStats, parse_solver_log, worst_resolution_floor_pct

REAL_LP_LOG = (
    "\n2026-09-03 09:14:02  INFO      depot_a_180d   Horizon 1 of 1 - Optimization problem built; "
    "starting optimization with gurobi\n"
    """Set parameter Username
Gurobi Optimizer version 13.0.3 build v13.0.3rc0 (win64 - Windows 11)

Non-default parameters:
OptimalityTol  1e-09

Optimize a model with 384541 rows, 388868 columns and 1017414 nonzeros (Min)
Model fingerprint: 0x33e5c46a
Model has 116655 linear objective coefficients
Coefficient statistics:
  Matrix range     [1e-05, 1e+00]
  Objective range  [1e-08, 9e+00]
  Bounds range     [4e+04, 2e+05]
  RHS range        [1e+00, 8e+06]

Presolve removed 317646 rows and 301112 columns
Presolve time: 0.53s
Presolved: 66895 rows, 87756 columns, 216476 nonzeros

Concurrent LP optimizer: primal simplex, dual simplex, and barrier
Showing barrier log only...

Barrier statistics:
 Free vars  : 12
 AA' NZ     : 3.3e+05

Barrier solved model in 68 iterations and 4.97 seconds (3.29 work units)
Optimal objective 2.91909653e+05

Solved with barrier

Extra simplex iterations after uncrush: 3
   52982    2.9187820e+05   0.000000e+00   0.000000e+00      6s

Solved in 52982 iterations and 5.76 seconds (3.89 work units)
Optimal objective  2.918782048e+05
"""
)

SYNTHETIC_MIP_LOG = """
Optimize a model with 1000 rows, 800 columns and 4000 nonzeros (Min)
Variable types: 746 continuous, 54 integer (54 binary)

Root relaxation: objective 1.234000e+05, 210 iterations, 0.05 seconds

Explored 137 nodes (4210 simplex iterations) in 12.40 seconds
Best objective 1.240000000000e+05, best bound 1.239876000000e+05, gap 0.0100%
Optimal objective  1.240000000e+05
"""


def test_real_stage_solve_is_a_pure_lp():
    """The load-bearing fact behind the solver statistics: REVOL-E-TION's stage
    problem declares no integer variables, so it has no MIP gap to tighten."""
    stats = parse_solver_log(REAL_LP_LOG)

    assert stats.captured is True
    assert stats.problem_class == "LP"
    assert stats.n_integer_vars == 0
    assert stats.n_binary_vars == 0
    assert stats.mip_gap_pct is None, "an LP must not report a MIP gap, not even 0.0"


def test_real_stage_solve_reports_model_size_and_objective():
    stats = parse_solver_log(REAL_LP_LOG)

    assert (stats.n_rows, stats.n_cols, stats.n_nonzeros) == (384541, 388868, 1017414)
    # The crossover's final objective, not the barrier's intermediate one.
    assert stats.objective == 2.918782048e05
    assert stats.terminated_optimal is True
    assert stats.solve_seconds == 5.76


def test_lp_resolution_floor_comes_from_the_optimality_tolerance():
    """1e-09 as a tolerance is 1e-07 percent - about six orders of magnitude below
    the 0.27% the coupled prototype reported, which is what makes that finding
    safe from the "inside solver noise" objection."""
    stats = parse_solver_log(REAL_LP_LOG)

    assert stats.optimality_tol == 1e-09
    assert stats.resolution_floor_pct == pytest.approx(1e-07)
    assert stats.resolution_floor_pct < 0.27


def test_mip_log_is_recognised_and_its_gap_is_the_floor():
    """If the formulation ever gains binaries, the reported floor has to switch to
    the achieved branch-and-bound gap instead of the LP tolerance."""
    stats = parse_solver_log(SYNTHETIC_MIP_LOG)

    assert stats.problem_class == "MIP"
    assert stats.n_integer_vars == 54
    assert stats.n_binary_vars == 54
    assert stats.mip_gap_pct == 0.01
    assert stats.resolution_floor_pct == 0.01


def test_missing_solver_log_is_reported_not_guessed():
    stats = parse_solver_log("some ordinary stdout with no solver output at all")

    assert stats.captured is False
    assert stats.problem_class is None
    assert stats.resolution_floor_pct is None
    assert "debugmode" in stats.note


def test_worst_floor_is_the_loosest_across_runs():
    lp = parse_solver_log(REAL_LP_LOG)
    mip = parse_solver_log(SYNTHETIC_MIP_LOG)

    assert worst_resolution_floor_pct([lp, mip]) == 0.01
    assert worst_resolution_floor_pct([lp]) == pytest.approx(1e-07)
    assert worst_resolution_floor_pct([SolverStats(captured=False)]) is None
