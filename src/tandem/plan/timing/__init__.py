"""Optimal electrification timing (docs/decisions.md D66, D85), pure building blocks.

The stage-wise decision 'which trucks become BET in which stage' as a deterministic dynamic
programme over aggregated states (docs/adp_formulierung.md):

- groups.py: groups g = D37 class x annual-km band, trucks oldest first inside a group, the
  mapping from a count per group to concrete trucks (D66 Nachtrag iv).
- space.py: admissible states and actions of space A (age rule as the latest moment, C3 floor)
  and space B (due diesel may be renewed as diesel, every truck in scope BET in the last stage).
- path_fleet.py: a FleetState that follows a given electrification stage per truck, so that a
  policy can be re-evaluated exactly with the production stage chain.

- dp.py: exact backward DP over a space for given stage costs, forward recomputation of the policy,
  Markov check of D87 (6). No solver.
- stage_eval.py: the stage cost -npv_discounted_tco (D57, D87 (5) a) of a state through the production
  stage machinery (REVOL-E-TION subprocess), cached by stage, BET set, inheritance and config chain,
  evaluated in parallel, and the six-stage chain on a policy for the exact recomputation.
- run.py: the CLI (python -m tandem.plan.timing.run), with a dry run that only counts.
- hybrid.py and hybrid_run.py: the hybrid ADP of D97 (b), annual fleet decision with closed-form vehicle
  cost, depot cost per five-year stage interpolated on a grid of stage LPs (docs/adp_formulierung.md 12).

groups, space, path_fleet, dp and hybrid call no solver. Production modules are not changed.
"""
