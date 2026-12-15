"""Which commercial solver the tests can actually use (D206, TANDEM v6.1.1).

`pip install gurobipy` ships a size-limited licence that expires with the release, so `import gurobipy` working
says nothing about whether Gurobi can solve. `gurobi_usable()` therefore solves a one-variable model. The tests
that solve a REVOL-E-TION scenario take `scenario_solver()`, Gurobi where a valid licence exists and the open-source
HiGHS everywhere else, so they run on every machine. Tests that need Gurobi itself are skipped without a licence.
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def gurobi_usable() -> bool:
    """Return True if gurobipy is installed and a valid licence lets it solve a tiny model."""
    try:
        import gurobipy as gp

        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
            x = model.addVar(lb=0.0, ub=1.0)
            model.setObjective(x, gp.GRB.MAXIMIZE)
            model.optimize()
            return model.Status == gp.GRB.OPTIMAL
    except Exception:  # noqa: BLE001  (no gurobipy, no licence, expired licence: all mean "not usable")
        return False


def scenario_solver():
    """Return the REVOL-E-TION solver the solver-backed tests use: Gurobi if usable, otherwise the open HiGHS."""
    from revoletion.optimization import Solver

    return Solver.GUROBI if gurobi_usable() else Solver.HIGHS


def solver_usable() -> bool:
    """Return True if the solver-backed tests can solve here: Gurobi with a licence, or HiGHS installed."""
    if gurobi_usable():
        return True
    try:
        import highspy  # noqa: F401

        return True
    except ImportError:
        return False
