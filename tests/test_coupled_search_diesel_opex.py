"""
Regression test for coupled_search.py's diesel-opex wiring (D10 step 1, VORLAEUFIG
without D15's cost trajectories, the internal decision log).

Confirms two things against the real cached evaluations from the original
coupled search (runs/2026-09-03_depot_a_search-3a2_df0d6d1), copied into a
throwaway directory so the reference run's own files are never touched:

1. diesel_opex_in_objective=False reproduces the exact npc_discounted_eur-based
   ranking (best plan, greedy plan, greedy's rank and gap) that the reference run's
   own search_summary.json recorded before this change existed - the regression
   check this task asked for.
2. diesel_opex_in_objective=True changes the optimal plan (the whole point of the
   change) and does so by exactly npc_energy_system_eur + diesel_opex_discounted_eur
   per plan, never a different formula in disguise.

Scope: the copy omits the reference run's ~490 MB workspace/ (per-plan REVOL-E-TION
scenario CSVs, used only for embedded_residual_credit_eur pricing lookups), so this
does not check the residual-inclusive figures - only npc_discounted_eur and what is
built from it, which is also all the ranking itself uses (read_stage_prices()
degrades to {} gracefully without them, exercised here on purpose).
"""

import json
import shutil
from pathlib import Path

import pytest

from tandem.plan.coupled_search import SearchPaths, diesel_priority_order, phase_combine

REPO_ROOT = Path(__file__).resolve().parent.parent

# The reference search was moved into runs/_archive/ by the runs/ cleanup on
# 2026-09-12, and this path was not followed. The eight tests below then skipped
# themselves silently on "reference coupled_search run not present", so the D10
# diesel-opex work lost its test coverage without anything turning red. Both
# locations are accepted now, so another tidy-up cannot disable them again.
_SEARCH_RUN = "2026-09-03_depot_a_search-3a2_df0d6d1"
REFERENCE_RUN = next(
    (
        c
        for c in (REPO_ROOT / "runs" / _SEARCH_RUN, REPO_ROOT / "runs" / "_archive" / _SEARCH_RUN)
        if (c / "search_summary.json").is_file()
    ),
    REPO_ROOT / "runs" / _SEARCH_RUN,
)


@pytest.fixture
def search_paths(tmp_path, monkeypatch):
    """A throwaway run directory holding only the cached stage1/stage2 evaluations
    copied from the real search - no re-solving, no mutation of the reference run's
    own files.

    The cache belongs to the C2 depot set. Since D37 (C) and D39 configs/base.yaml
    widens the set to classes 1 and 2 and judges with availability shares, which
    would ask combine for plans the cache does not hold. The config of the search is
    therefore pinned to electrification_scope 'depot' and availability 'flag' here,
    the state the cache was evaluated against (2026-10-06)."""
    import dataclasses

    import tandem.plan.coupled_search as cs

    original = cs.fresh_config

    def pinned(paths):
        cfg = original(paths)
        cfg.fleet_replacement = dataclasses.replace(cfg.fleet_replacement, electrification_scope="depot")
        cfg.demand_bev_log_availability = "flag"
        return cfg

    monkeypatch.setattr(cs, "fresh_config", pinned)
    if not (REFERENCE_RUN / "search_summary.json").is_file():
        pytest.skip("reference coupled_search run not present")

    # V11 (2026-10-31): the C2 screen of load_context runs on today's template, whose screen gives
    # 6 depot vehicles (bev1, bev4, bev7, bev8, bev13, bev14) instead of the cache's 9 since the
    # 572 kWh battery with its SOC window (D24), the 365-day logs (D20, D29) and the 50 kW depot
    # level (D23). The cache only holds sets of the 9, so the screen is pinned to the vehicles and
    # order the search recorded itself (search_summary.json case.feasible_vehicles), as the scope
    # and availability above. The values the tests compare are then the cache's own again.
    feasible = _reference_summary()["case"]["feasible_vehicles"]
    original_context = cs.load_context

    def pinned_context(paths):
        _, *rest = original_context(paths)
        return (list(feasible), *rest)

    monkeypatch.setattr(cs, "load_context", pinned_context)

    # Same for the annual km behind the diesel-aware order (D8-R2): today's template points at the
    # 365-day log in km (D20, D29), the cache was evaluated on the 180-day log in metres. That log
    # is still in data/ with the SHA-256 the search recorded (REMOVED_TELEMATICS.md, 17ff6bed...).
    log_180d = REPO_ROOT / "data/processed/inputs/depot_a/timeseries/bev_log_180d.csv"
    if not log_180d.is_file():
        pytest.skip("180-day Depot A log of the reference search not present")

    def pinned_km(paths, sim_duration_days):
        return cs.annual_km_from_bev_log(
            log_180d, num_vehicles=cs.FULL_FLEET_SIZE, sim_duration_days=sim_duration_days, dist_unit="m"
        )

    monkeypatch.setattr(cs, "_annual_km_for_search", pinned_km)
    run_dir = tmp_path / "run"
    (run_dir / "evaluations").mkdir(parents=True)
    for pattern in ("s1_*.json", "s2_*.json"):
        for src in (REFERENCE_RUN / "evaluations").glob(pattern):
            shutil.copy(src, run_dir / "evaluations" / src.name)
    return SearchPaths(repo_root=REPO_ROOT, run_dir=run_dir)


def _reference_summary():
    return json.loads((REFERENCE_RUN / "search_summary.json").read_text(encoding="utf-8"))


def _run(search_paths, diesel_opex_in_objective):
    phase_combine(search_paths, diesel_opex_in_objective=diesel_opex_in_objective)
    return json.loads((search_paths.run_dir / "search_summary.json").read_text(encoding="utf-8"))


class TestFlagOffMatchesBeforeThisChange:
    def test_ranking_matches_the_original_search_summary(self, search_paths):
        got = _run(search_paths, diesel_opex_in_objective=False)
        want = _reference_summary()

        assert got["result"]["best"]["stage1_set"] == want["result"]["best"]["stage1_set"]
        assert got["result"]["best"]["stage2_set"] == want["result"]["best"]["stage2_set"]
        assert got["result"]["best"]["npc_discounted_eur"] == pytest.approx(
            want["result"]["best"]["npc_discounted_eur"]
        )
        assert got["result"]["greedy"]["npc_discounted_eur"] == pytest.approx(
            want["result"]["greedy"]["npc_discounted_eur"]
        )
        assert got["result"]["greedy_rank"] == want["result"]["greedy_rank"]
        assert got["result"]["greedy_gap_eur"] == pytest.approx(want["result"]["greedy_gap_eur"], rel=1e-6)

    def test_npc_discounted_eur_equals_energy_system_only_when_flag_is_off(self, search_paths):
        """The new fields must not silently change npc_discounted_eur when the flag
        is off: it must equal npc_energy_system_eur exactly, for every plan, not
        just the winner."""
        got = _run(search_paths, diesel_opex_in_objective=False)
        for plan in got["ranking_top10"]:
            assert plan["npc_discounted_eur"] == pytest.approx(plan["npc_energy_system_eur"])

    def test_default_reads_the_config_flag(self, search_paths):
        """Passing None (the default) must behave like the on-disk
        configs/base.yaml default, which is False."""
        default = _run(search_paths, diesel_opex_in_objective=None)
        off = _run(search_paths, diesel_opex_in_objective=False)
        assert default["result"]["best"]["npc_discounted_eur"] == pytest.approx(
            off["result"]["best"]["npc_discounted_eur"]
        )


class TestFlagOnAddsDieselOpex:
    def test_npc_discounted_eur_equals_energy_system_plus_diesel_when_flag_is_on(self, search_paths):
        got = _run(search_paths, diesel_opex_in_objective=True)
        for plan in got["ranking_top10"]:
            assert plan["npc_discounted_eur"] == pytest.approx(
                plan["npc_energy_system_eur"] + plan["diesel_opex_discounted_eur"]
            )

    def test_changes_the_optimal_plan(self, search_paths):
        """The whole point of D10 step 1: pricing diesel must be able to move
        which plan is cheapest, not just relabel the same one with a bigger
        number."""
        off = _run(search_paths, diesel_opex_in_objective=False)
        on = _run(search_paths, diesel_opex_in_objective=True)
        assert off["result"]["best"]["stage1_set"] != on["result"]["best"]["stage1_set"]

    def test_always_diesel_vehicles_are_excluded_and_reported(self, search_paths):
        """The 9 permanently non-electrifiable vehicles must never appear in
        costed_vehicles, and their (unadded) annual cost must still be reported."""
        got = _run(search_paths, diesel_opex_in_objective=True)
        meta = got["diesel_opex"]
        costed = set(meta["costed_vehicles"])
        excluded = set(meta["always_diesel_vehicles_excluded_from_npc"])
        assert len(costed) == 9
        assert len(excluded) == 9
        assert costed.isdisjoint(excluded)
        assert meta["always_diesel_vehicles_annual_cost_eur_undiscounted"] > 0


class TestDieselPriorityOrder:
    """D8-R2 (the internal decision log): the C2-margin greedy is only near-optimal
    without diesel costs. diesel_priority_order() is the replacement criterion
    for this comparison, ordering the same C2-feasible vehicles by their own
    diesel-opex barwert instead of by feasibility margin."""

    def test_orders_by_descending_diesel_barwert(self):
        priority_order = ["bevA", "bevB", "bevC"]
        annual_km = {"bevA": 1_000.0, "bevB": 50_000.0, "bevC": 10_000.0}
        order = diesel_priority_order(
            priority_order,
            annual_km,
            diesel_rate=0.49,
            stage_duration_years=5,
            base_year=2025,
            wacc=0.035,
        )
        assert order == ["bevB", "bevC", "bevA"]

    def test_is_a_permutation_not_a_subset(self):
        priority_order = ["bevA", "bevB", "bevC"]
        annual_km = {"bevA": 0.0, "bevB": 0.0, "bevC": 0.0}
        order = diesel_priority_order(priority_order, annual_km, 0.49, 5, 2025, 0.035)
        assert sorted(order) == sorted(priority_order)


class TestGreedyDieselAwareAgainstTheRealSearch:
    """Pins the actual D8-R2 finding against the real cached evaluations, so a
    change to diesel_priority_order's formula or to the underlying data would
    be caught rather than silently reported differently next time."""

    def test_diesel_aware_greedy_matches_the_true_optimum_when_priced(self, search_paths):
        got = _run(search_paths, diesel_opex_in_objective=True)
        assert got["result"]["greedy_diesel_aware_rank"] == 1
        assert got["result"]["greedy_diesel_aware_gap_eur"] == pytest.approx(0.0, abs=1.0)
        assert got["result"]["greedy_diesel_aware"]["stage1_set"] == got["result"]["best"]["stage1_set"]

    def test_diesel_aware_greedy_is_the_worst_plan_when_not_priced(self, search_paths):
        """Confirms the criterion is diesel-specific, not generally better: without
        the diesel term it must rank dead last, not merely somewhere worse than
        the margin greedy."""
        got = _run(search_paths, diesel_opex_in_objective=False)
        assert got["result"]["greedy_diesel_aware_rank"] == got["search"]["plan_space_size"]
