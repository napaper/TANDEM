"""
Residual value accounting of the stage chain (invariant 3, D8 step 1).

The finding, and it reverses the assumption the task was set under.
`the internal decision log` D8, `the internal project notes` and `the internal project notes` all
stated that residual value is missing from the code and that late investments are
therefore penalized. Neither half is true.

REVOL-E-TION implements residual value in `revoletion/economics/utils.py`
(`calc_lifetime_remaining`, `calc_residual_value`) and applies it in
`CapexEvaluator._calc_cashflow_factors`, which puts a negative capital
expenditure in the final period of every scenario's own project horizon. Because
TANDEM runs each stage as its own scenario with `prj_duration = stage_duration`,
the effect is that each stage is charged only the share of an asset's price that
the stage actually consumes.

This is measured, not inferred. A battery electric truck costs
172,800 + 20,000 + 0.15 * 500,000 = 267,800 EUR new, and has a ten year life. In
the prototype's own summary files, `vehicles capex_prj` is 401,700 EUR for three
vehicles in stage 2025 and 803,400 EUR for six vehicles in stage 2030, which is
133,900 EUR per vehicle in both, exactly half the new price and exactly the five
of ten years each five year stage consumes. Carried-over vehicles are charged
again in the next stage at the same per-stage rate, so a vehicle bought in the
first stage is charged twice over the reduced horizon and one bought in the
second stage is charged once.

That measurement is the undiscounted `capex_prj`, which REVOL-E-TION only reports.
What enters the stage's npv (= -totex_dis) and thus every discounted TCO of the
chain is `capex_dis`, where the residual value at the stage end is discounted to
the stage start: 1 - (L - tau)/L (1 + r)^-tau instead of tau/L (D154 2, measured
in runs/depot_a_base stage 2025, bev0: capex_prj 203,434.8 = 0.625 x 325,496 EUR,
capex_dis 235,870.6 = 0.72465 x 325,496 EUR at r = 0.063725). stage_charge_fraction
takes the WACC and gives either basis.

Two consequences follow, and both matter for the manuscript.

Invariant 3 is already satisfied in the sense that matters. An asset bought late
is charged only for the stages in which it is used, never for life beyond the
horizon, so late investment is not artificially unattractive. That is the whole
purpose of the invariant.

An additional horizon credit would therefore be a double count, not a correction.
There is no unamortized balance left dangling at the planning horizon to credit,
because every stage's charge is self-contained. This module deliberately does not
add one. It measures the credit that is already embedded so that it can be
reported as its own line item and removed for comparison, which is what makes the
invariant auditable instead of merely asserted.

What remains genuinely wrong is narrower than "residual value is missing", and it
is recorded in `the internal project notes` for the full build. Because
`CapexEvaluator.__init__` forces `age_preexisting` to zero whenever
`consider_preexisting` is true, and every `capex_*_preexisting` flag in the
Depot A scenario is true, an asset never ages: it is charged the same per-stage
share in its twenty-sixth year as in its first, it is never retired, and the
per-stage charge is levied at the current stage's replacement price rather than
at the price actually paid.

Sign convention, stated once. A residual credit is a positive number of EUR and
reduces cost. `npc` is a positive cost and equals `-npv` exactly for this project,
which has no revenue, and that identity is asserted in the tests.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ICET vehicles carry no cost of any kind in the Depot A scenario: there is no
# icev block, no acquisition cost, no fuel and no maintenance. Only the `bev`
# SubFleet is costed. A residual for a vehicle whose purchase was never charged
# would be an asymmetric gain. `icet_max_age_years` is sourced since 2026-09-14
# (KBA FZ 16, see docs/parameters_matrix.csv), but the other input such
# a term would need, an ICET purchase price, does not exist anywhere in the model.
ICET_RESIDUAL_STATUS = (
    "not modeled: ICET vehicles carry no capex in the scenario, so crediting their residual "
    "without charging their acquisition would be asymmetric. TODO(param): ICET purchase price, "
    "unsourced - see docs/parameters_matrix.csv and REQUESTS.md."
)


def remaining_lifetime_years(age_years: float, lifespan_years: float) -> float:
    """Remaining technical life of an asset of the given age, in years.

    Uses REVOL-E-TION's own convention (`economics/utils.calc_lifetime_remaining`,
    `(-project_duration - init_age) % ls`): an asset that has run exactly its
    lifespan has been replaced and starts over, so remaining life is periodic in
    `ls` rather than clipped at zero. Age 10 with a ten year lifespan gives 0, and
    age 25 with a thirty year lifespan gives 5.
    """
    if lifespan_years <= 0:
        raise ValueError(f"lifespan_years must be positive, got {lifespan_years}")
    return (-age_years) % lifespan_years


def linear_residual_fraction(age_years: float, lifespan_years: float) -> float:
    """Share of an asset's replacement price still on the books at the given age,
    under linear depreciation. Matches `economics/utils.calc_residual_value` with
    `residual_at_ls = 0`, which is the scenario's own setting."""
    return remaining_lifetime_years(age_years, lifespan_years) / lifespan_years


def stage_charge_fraction(lifespan_years: float, stage_duration_years: float, wacc: float) -> float:
    """Share of an asset's replacement price that one stage is charged, valued at the stage start.

    The cash flow of REVOL-E-TION's CapexEvaluator._calc_cashflow_factors for an asset of age 0
    (every capex_*_preexisting True, residual_at_ls 0, ccr 1): a purchase at t = 0, L, 2L, ... inside
    the stage and the linear residual value at the stage end t = tau, each discounted with
    (1 + wacc)^-t. With the scenario's WACC this is the share inside `capex_dis`, and therefore inside
    `scenario,npv` (= -totex_dis), which every discounted TCO of the chain is built from (D154 2):
    1 - (L - tau)/L (1 + r)^-tau for L >= tau, 0.72465 at L = 8, tau = 5, r = 0.063725. With wacc 0
    it is the undiscounted share inside `capex_prj`, tau / L for L >= tau: 0.5 for a ten year vehicle
    in a five year stage, the value the prototype's summary files show for capex_prj (133,900 of
    267,800 EUR).
    """
    if lifespan_years <= 0:
        raise ValueError(f"lifespan_years must be positive, got {lifespan_years}")
    if stage_duration_years <= 0:
        raise ValueError(f"stage_duration_years must be positive, got {stage_duration_years}")
    q = 1.0 + float(wacc)
    purchases = 0.0
    t = 0.0
    while t < stage_duration_years:
        purchases += q**-t
        t += lifespan_years
    residual = linear_residual_fraction(stage_duration_years, lifespan_years) * q**-stage_duration_years
    return purchases - residual


def embedded_residual_credit(
    replacement_price_eur: float,
    lifespan_years: float,
    stage_duration_years: float,
) -> float:
    """The residual credit already inside one stage's cost for one asset.

    Equals the replacement price minus what the stage is charged. Reported so the
    credit can be shown as its own line item and removed for a with and without
    comparison, rather than being invisible inside `capex_prj`.
    """
    return replacement_price_eur * linear_residual_fraction(stage_duration_years, lifespan_years)


@dataclass
class AssetOnBooks:
    """One asset operated in one stage, at that stage's replacement price."""

    component: str
    stage_year: int
    replacement_price_eur: float
    lifespan_years: float
    quantity: Optional[float] = None
    unit: str = ""

    def credit_eur(self, stage_duration_years: float) -> float:
        """Undiscounted residual credit embedded in the stage cost of this asset, in EUR."""
        return embedded_residual_credit(self.replacement_price_eur, self.lifespan_years, stage_duration_years)

    def charge_eur(self, stage_duration_years: float) -> float:
        """Undiscounted charge of the stage (capex_prj basis, wacc 0), the counterpart of the
        undiscounted credit_eur: both add up to the replacement price."""
        return self.replacement_price_eur * stage_charge_fraction(self.lifespan_years, stage_duration_years, 0.0)


@dataclass
class ResidualReport:
    """The residual credit embedded in a plan's cost, discounted to the base year.

    `total_discounted_eur` is a positive number. It is NOT subtracted from the
    reported cost, because the cost already contains it. It is reported so that
    `npc_excluding_residual = npc + total_discounted_eur` can be shown alongside,
    which is the "without residual value" comparison.
    """

    base_year: int
    wacc: float
    stage_duration_years: float
    total_discounted_eur: float
    by_component: Dict[str, float] = field(default_factory=dict)
    by_stage: Dict[int, float] = field(default_factory=dict)
    assets: List[AssetOnBooks] = field(default_factory=list)
    icet_status: str = ICET_RESIDUAL_STATUS

    def to_dict(self) -> Dict:
        """Return the report as a JSON-ready dict with its definition text and the totals by component and stage."""
        return {
            "definition": (
                "Residual value credit already embedded in the reported cost. Each stage is "
                "charged only the share of an asset's replacement price that the stage "
                "consumes, and the remainder is the credit counted here. Positive number, "
                "discounted to the base year at the real WACC. It is already inside the "
                "reported NPC and must not be subtracted from it again."
            ),
            "base_year": self.base_year,
            "wacc": self.wacc,
            "stage_duration_years": self.stage_duration_years,
            "total_discounted_eur": self.total_discounted_eur,
            "by_component_discounted_eur": self.by_component,
            "by_stage_discounted_eur": self.by_stage,
            "n_assets_on_books": len(self.assets),
            "icet_status": self.icet_status,
        }


def discount_factor(from_year: int, base_year: int, wacc: float) -> float:
    """Real discount factor from `from_year` back to `base_year` (Invariant 4).

    Same convention as ResultsParser.parse_stage_results, so the credit lands on
    the same base year as every figure it is reported next to. Delegates to the one
    formula, config_loader.discount_factor (review 2026-10-27).
    """
    from .config_loader import discount_factor as _canonical

    return _canonical(from_year, base_year, wacc)


def compute_embedded_residual(
    assets: List[AssetOnBooks],
    base_year: int,
    wacc: float,
    stage_duration_years: float,
) -> ResidualReport:
    """Total residual credit embedded across every stage of a plan."""
    by_component: Dict[str, float] = {}
    by_stage: Dict[int, float] = {}
    total = 0.0

    for asset in assets:
        df = discount_factor(asset.stage_year, base_year, wacc)
        value = asset.credit_eur(stage_duration_years) * df
        total += value
        by_component[asset.component] = by_component.get(asset.component, 0.0) + value
        by_stage[asset.stage_year] = by_stage.get(asset.stage_year, 0.0) + value

    return ResidualReport(
        base_year=base_year,
        wacc=wacc,
        stage_duration_years=stage_duration_years,
        total_discounted_eur=total,
        by_component=by_component,
        by_stage=by_stage,
        assets=list(assets),
    )


def build_vehicle_assets(
    stage_vehicle_ids: Dict[int, List[str]],
    stage_years: List[int],
    bet_unit_cost_by_stage: Dict[int, float],
    bet_lifespan_years: float,
) -> List[AssetOnBooks]:
    """One entry per vehicle per stage it is operated in.

    Every stage charges every vehicle on its books, not only the newly added ones,
    which is what the prototype's summaries show. A vehicle electrified in the
    first stage therefore appears in both stages and is charged twice, while one
    electrified in the second appears once. That difference is the investment
    timing effect, and it is visible in the cost without any extra term.
    """
    assets: List[AssetOnBooks] = []
    for stage_index in sorted(stage_vehicle_ids):
        stage_year = stage_years[stage_index]
        unit_cost = bet_unit_cost_by_stage.get(stage_year)
        if unit_cost is None:
            continue
        for _vehicle_id in stage_vehicle_ids[stage_index]:
            assets.append(
                AssetOnBooks(
                    component="bev",
                    stage_year=stage_year,
                    replacement_price_eur=unit_cost,
                    lifespan_years=bet_lifespan_years,
                    quantity=1.0,
                    unit="vehicle",
                )
            )
    return assets


def build_depot_assets(
    stage_results: Dict[int, dict],
    stage_capex_specs: Dict[int, Dict[str, float]],
    lifespans: Dict[str, float],
) -> List[AssetOnBooks]:
    """Depot capacity on the books in each stage, at that stage's own price.

    Uses `*_size_total`, the capacity actually operated in the stage, not
    `*_size_invest`: a stage is charged for everything it runs, including capacity
    inherited from the stage before.
    """
    total_keys = {
        "pv": "pv_size_total",
        "ess": "ess_size_total",
        "grid": "grid_size_g2s",
    }
    units = {"pv": "W", "ess": "Wh", "grid": "W"}

    assets: List[AssetOnBooks] = []
    for stage_year in sorted(stage_results):
        results = stage_results[stage_year]
        specs = stage_capex_specs.get(stage_year, {})
        for component, key in total_keys.items():
            quantity = results.get(key)
            spec = specs.get(component)
            lifespan = lifespans.get(component)
            if not quantity or spec is None or lifespan is None:
                continue
            assets.append(
                AssetOnBooks(
                    component=component,
                    stage_year=stage_year,
                    replacement_price_eur=quantity * spec,
                    lifespan_years=lifespan,
                    quantity=quantity,
                    unit=units[component],
                )
            )
    return assets
