"""
Vintage price basis for multi-period cost accounting (D11, decided 2026-09-03).

The defect. Each stage charges an asset the share of its price that the stage
consumes, which is the right shape. It charges that share at the *current stage's*
price, because REVOL-E-TION's `CapexEvaluator._calc_preexisting` multiplies the
carried-over capacity by `self.spec`, and `scenario_builder._update_costs` rewrites
`capex_spec` from the learning curve for every stage. Photovoltaic and storage
prices fall across stages, so an asset bought early is progressively revalued
downward and never carries what it cost. Over the six Depot A stages a
photovoltaic array carries 70.67 percent of its purchase price and storage 57.86
percent.

Why this is an accounting correction and not a change of the optimum. The
carried-over capacity enters a stage's objective as `size_preexisting * spec`,
and `size_preexisting` is a fixed input written by TANDEM from the previous
stage's result. A fixed quantity times a fixed price is a constant in that
stage's objective, and a constant does not move an argmin. The price a new
purchase pays is the current stage's price, which is already correct and stays
untouched. Therefore correcting the vintage basis changes reported cost and the
comparison between plans that build at different times, and it cannot change the
photovoltaic, storage or grid capacity the model selects. That prediction is
checked against a rerun rather than asserted.

What is affected. Photovoltaics and storage, whose prices fall (D44 A7 paths), and since
D46 and D44 A6 also the BET battery (bev,capex_spec on the technology_costs.bev path) and the
charge point (bev,capex_fix_charger scaled by charger_cost_trajectory). Both fall across the
stages too, so a BET bought in 2030 and still in the fleet in 2035 is charged the 2035 battery
and charge point price. The grid connection and the glider are flat, their correction is zero
by construction. (Before 2026-10-27 this docstring called battery and charger flat, which
stopped being true with D46 and D44 A6.)

Where it is reported (D76 a). SequentialStageOptimizer builds the vintages of
a finished run from the stage scenarios it wrote (the prices REVOL-E-TION was given) and the
purchases of the fleet state, and reports per stage `vintage_correction_discounted_eur` and
`npv_discounted_tco_vintage` (manifest kpis vintage_correction_total_discounted_eur and
npv_total_discounted_tco_vintage_eur). Reported only: the optimisation is not changed.

An asset is on the books from the stage it is bought in until its lifespan ends
(`retire_year`). From then on REVOL-E-TION charges a replacement at the current price, which is
the replacement price itself, so both bases agree and the vintage stops contributing.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .config_loader import discount_factor
from .residual import stage_charge_fraction


def charge_for_one_stage(price: float, lifespan_years: float, stage_duration_years: float, wacc: float) -> float:
    """What one stage is charged for an asset it operates, at the given price, valued at the stage start.

    Uses the share REVOL-E-TION books into the stage's npv (`capex_dis`, residual value at the stage
    end discounted with the scenario's WACC), residual.stage_charge_fraction: 1 - (L - tau)/L (1 + r)^-tau,
    0.72465 of the price at L = 8, tau = 5, r = 0.063725 (D154 2). Before D154 this was the undiscounted
    capex_prj share tau / L (0.625), which the npv the vintage KPI is subtracted from does not contain.
    `wacc` must be the WACC of the stage scenarios (config.wacc), 0 gives the capex_prj share.
    """
    return price * stage_charge_fraction(lifespan_years, stage_duration_years, wacc)


def total_charge_replacement_basis(
    prices_by_stage: Sequence[float],
    lifespan_years: float,
    stage_duration_years: float,
    wacc: float,
) -> float:
    """Total charged over the stages under the current, defective basis: each stage
    charges its own price (each stage's charge valued at its own start)."""
    return sum(charge_for_one_stage(p, lifespan_years, stage_duration_years, wacc) for p in prices_by_stage)


def total_charge_vintage_basis(
    vintage_price: float,
    n_stages: int,
    lifespan_years: float,
    stage_duration_years: float,
    wacc: float,
) -> float:
    """Total charged over the stages under the corrected basis: every stage charges
    the price actually paid in the year of acquisition (each stage's charge valued at its own start)."""
    return n_stages * charge_for_one_stage(vintage_price, lifespan_years, stage_duration_years, wacc)


def distortion_ratio(
    prices_by_stage: Sequence[float],
    lifespan_years: float,
    stage_duration_years: float,
) -> float:
    """Replacement-basis total divided by vintage-basis total, for an asset bought
    in the first of the given stages and held throughout. 1.0 means no distortion,
    which is what a flat price series gives. The stage share cancels in the ratio, so it is
    independent of the WACC (computed undiscounted)."""
    vintage = total_charge_vintage_basis(
        prices_by_stage[0], len(prices_by_stage), lifespan_years, stage_duration_years, 0.0
    )
    if vintage == 0:
        return 1.0
    return total_charge_replacement_basis(prices_by_stage, lifespan_years, stage_duration_years, 0.0) / vintage


@dataclass
class CapacityVintage:
    """A quantity of one component bought in one stage, at that stage's price."""

    component: str
    install_year: int
    quantity: float
    price_at_install: float
    lifespan_years: float
    retire_year: Optional[float] = None
    """First stage year in which this vintage is no longer on the books (install year plus
    lifespan). None keeps it on the books in every later stage (the behaviour before 2026-10-27)."""

    def on_books(self, stage_year: int) -> bool:
        """True if the vintage is installed and not yet retired in the given stage year."""
        return stage_year >= self.install_year and (self.retire_year is None or stage_year < self.retire_year)

    def charge_in_stage(self, stage_duration_years: float, wacc: float) -> float:
        """Charge for this vintage in one stage, quantity times the per-unit stage charge at its install price."""
        return self.quantity * charge_for_one_stage(
            self.price_at_install, self.lifespan_years, stage_duration_years, wacc
        )


@dataclass
class VintageCorrection:
    """The correction to a run's reported cost from pricing carried-over capacity
    at its acquisition price instead of the current stage's price.

    `delta_discounted_eur` is positive when the corrected accounting costs MORE
    than what was reported, which is the expected direction for falling prices.
    """

    base_year: int
    wacc: float
    stage_duration_years: float
    reported_charge_eur: float
    vintage_charge_eur: float
    delta_discounted_eur: float
    by_component: Dict[str, float] = field(default_factory=dict)
    vintages: List[CapacityVintage] = field(default_factory=list)
    by_stage: Dict[int, float] = field(default_factory=dict)
    """Delta per stage year, discounted to the base year. Sums to delta_discounted_eur."""

    def to_dict(self) -> Dict:
        """Return the correction with its definition as a JSON-ready mapping."""
        return {
            "definition": (
                "Correction to reported cost from charging carried-over capacity at the price "
                "paid when it was bought rather than at the current stage's price. Positive "
                "means the corrected accounting is more expensive than what was reported. "
                "Affects photovoltaics, storage, the BET battery and the charge point, whose prices "
                "fall across the stages; grid and glider are flat. Reported only (D76 a)."
            ),
            "base_year": self.base_year,
            "wacc": self.wacc,
            "stage_duration_years": self.stage_duration_years,
            "reported_charge_discounted_eur": self.reported_charge_eur,
            "vintage_charge_discounted_eur": self.vintage_charge_eur,
            "delta_discounted_eur": self.delta_discounted_eur,
            "by_component_delta_eur": self.by_component,
            "by_stage_delta_eur": {str(k): v for k, v in self.by_stage.items()},
            "n_vintages": len(self.vintages),
        }


def build_capacity_vintages(
    stage_results: Dict[int, dict],
    stage_prices: Dict[int, Dict[str, float]],
    lifespans: Dict[str, float],
    components: Sequence[str] = ("pv", "ess", "grid"),
    retire_after_lifespan: bool = False,
) -> List[CapacityVintage]:
    """One vintage per component per stage, from the capacity newly installed in
    that stage priced at that stage's own capex_spec.

    Uses `*_size_invest` (the stage's own expansion), because that is what was
    bought at that stage's price. Capacity carried in from earlier stages already
    has its own vintage from the stage that bought it.
    """
    invest_keys = {"pv": "pv_size_invest", "ess": "ess_size_invest", "grid": "grid_size_g2s_invest"}
    vintages: List[CapacityVintage] = []
    for stage_year in sorted(stage_results):
        results = stage_results[stage_year]
        prices = stage_prices.get(stage_year, {})
        for component in components:
            quantity = results.get(invest_keys[component])
            price = prices.get(component)
            lifespan = lifespans.get(component)
            if not quantity or price is None or lifespan is None:
                continue
            vintages.append(
                CapacityVintage(
                    component=component,
                    install_year=stage_year,
                    quantity=quantity,
                    price_at_install=price,
                    lifespan_years=lifespan,
                    retire_year=stage_year + lifespan if retire_after_lifespan else None,
                )
            )
    return vintages


BET_COMPONENTS = ("bev_battery", "bev_charger")
"""Vintage components of a BET purchase (D76 a): battery (quantity Wh, price bev,capex_spec in
EUR/Wh) and charge point (quantity 1 per BET, price bev,capex_fix_charger), lifespan bev,ls."""


def build_bet_vintages(
    purchases_by_year: Dict[int, int],
    stage_prices: Dict[int, Dict[str, float]],
    battery_wh_per_bet: float,
    lifespan_years: float,
) -> List[CapacityVintage]:
    """One battery and one charge point vintage per stage with BET purchases (newly electrified
    or renewed trucks, FleetState.bet_purchases), priced at that stage's own bev,capex_spec and
    bev,capex_fix_charger, on the books until the end of bev,ls. One charge point per BET as in
    the scenario until D71. A missing price for a stage with purchases raises."""
    vintages: List[CapacityVintage] = []
    for year in sorted(purchases_by_year):
        n = purchases_by_year[year]
        if not n:
            continue
        prices = stage_prices.get(year, {})
        missing = [c for c in BET_COMPONENTS if prices.get(c) is None]
        if missing:
            raise ValueError(f"D76: stage {year} buys {n} BET but has no price for {missing}")
        vintages.append(
            CapacityVintage(
                "bev_battery",
                year,
                n * battery_wh_per_bet,
                prices["bev_battery"],
                lifespan_years,
                retire_year=year + lifespan_years,
            )
        )
        vintages.append(
            CapacityVintage(
                "bev_charger", year, float(n), prices["bev_charger"], lifespan_years, retire_year=year + lifespan_years
            )
        )
    return vintages


def park_component(kw: float) -> str:
    """Vintage component name of one charge point class of the D71 park, e.g. 'charger_50kw'."""
    return f"charger_{int(round(float(kw)))}kw"


def build_park_vintages(
    parks_by_year: Dict[int, Optional[Dict]],
    lifespan_years: float,
    class_price: Callable[[int, float], float],
) -> List[CapacityVintage]:
    """Charge point vintages from the D71 (a) park instead of one point per BET.

    With the park the stage scenario charges the whole park at the stage's price
    (bev,capex_fix_charger = park cost / BET of the stage), so the replacement basis of a point
    class is its level cost times the stage's cost factor, `class_price(year, kw)`. A vintage is
    the points of a class the park adds in a stage (the previous park is the lower bound,
    Invariant 2), priced at that stage, on the books until install year plus bev,ls. A park that
    shrinks raises, it would break Invariant 2."""
    vintages: List[CapacityVintage] = []
    previous: Dict[float, int] = {}
    for year in sorted(parks_by_year):
        park = parks_by_year[year]
        if not park:
            continue
        points = {float(k): int(v) for k, v in park.get("points", {}).items()}
        for kw in sorted(set(points) | set(previous)):
            added = points.get(kw, 0) - previous.get(kw, 0)
            if added < 0:
                raise ValueError(f"D76/D71: the park of {year} has fewer {kw:g} kW points than the stage before")
            if added:
                vintages.append(
                    CapacityVintage(
                        park_component(kw),
                        year,
                        float(added),
                        class_price(year, kw),
                        lifespan_years,
                        retire_year=year + lifespan_years,
                    )
                )
        previous = points
    return vintages


def compute_vintage_correction(
    vintages: Sequence[CapacityVintage],
    stage_years: Sequence[int],
    stage_prices: Dict[int, Dict[str, float]],
    base_year: int,
    wacc: float,
    stage_duration_years: float,
) -> VintageCorrection:
    """Difference between the vintage-priced and the replacement-priced charge,
    summed over every stage in which each vintage is on the books, discounted to
    the base year.

    An asset installed in stage w is on the books in stage w and every later
    stage. It is charged once per stage under both bases; only the price differs.
    The stage share is the discounted capex_dis share of REVOL-E-TION with this `wacc`
    (charge_for_one_stage, D154 2), the basis of the npv the correction is subtracted from.
    """
    reported = 0.0
    corrected = 0.0
    by_component: Dict[str, float] = {}
    by_stage: Dict[int, float] = {int(y): 0.0 for y in stage_years}

    for vintage in vintages:
        for stage_year in stage_years:
            if not vintage.on_books(stage_year):
                continue
            discount = discount_factor(stage_year, base_year, wacc)
            current_price = stage_prices.get(stage_year, {}).get(vintage.component)
            if current_price is None:
                continue
            per_stage_reported = (
                vintage.quantity
                * charge_for_one_stage(current_price, vintage.lifespan_years, stage_duration_years, wacc)
                * discount
            )
            per_stage_corrected = vintage.charge_in_stage(stage_duration_years, wacc) * discount
            reported += per_stage_reported
            corrected += per_stage_corrected
            by_component[vintage.component] = (
                by_component.get(vintage.component, 0.0) + per_stage_corrected - per_stage_reported
            )
            by_stage[int(stage_year)] += per_stage_corrected - per_stage_reported

    return VintageCorrection(
        base_year=base_year,
        wacc=wacc,
        stage_duration_years=stage_duration_years,
        reported_charge_eur=reported,
        vintage_charge_eur=corrected,
        delta_discounted_eur=corrected - reported,
        by_component=by_component,
        vintages=list(vintages),
        by_stage=by_stage,
    )
