"""
One source for the discount factor (Invariant 4, the model invariants).

the internal project notes R1 records that this one formula existed five times, and that the
canonical implementation, MultiStageConfig.get_discount_factor, was dead code
while ResultsParser reimplemented it inline twice.

There is no behavioural difference to test, because all copies computed the same
number. What is testable, and what actually matters, is the contract: the parser
must ask the config rather than know the formula. Monkeypatching the canonical
method is the cheapest way to prove that. Before the refactor the parser ignores
the patch, which is exactly the failure this test is for.
"""

from pathlib import Path

import pytest

from tandem.plan.config_loader import MultiStageConfig
from tandem.plan.results_parser import ResultsParser

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def config():
    return MultiStageConfig.from_yaml_chain(
        [str(REPO_ROOT / "configs/base.yaml"), str(REPO_ROOT / "configs/depots/depot_a.yaml")]
    )


class TestSingleSource:
    def test_parser_delegates_discounting_to_the_config(self, config, monkeypatch):
        """If the parser still holds its own copy of the formula, patching the
        canonical method changes nothing and this fails."""
        monkeypatch.setattr(type(config), "get_discount_factor", lambda self, year: 0.5)
        parser = ResultsParser(config)

        results = parser._create_infeasible_results(stage_year=2040, result_dir=Path("nowhere"))

        assert results["discount_factor"] == 0.5

    def test_canonical_method_matches_the_stage_years_it_is_asked_about(self, config):
        base = min(config.stages)
        for year in config.stages:
            assert config.get_discount_factor(year) == pytest.approx(
                1 / ((1 + config.wacc) ** (year - base))
            )

    def test_base_year_is_the_first_stage_and_is_undiscounted(self, config):
        assert config.get_discount_factor(min(config.stages)) == 1.0
