"""Stage 4 Rank: which truck can switch to battery-electric, and which pays off first. A SCREENING tool.

The rank only orders trucks. The plan stage (``tandem plan``: the linked stage LPs of the depot energy system plus
the switching-year program) decides which truck switches when. Nothing here enters the plan.

Inputs. The vehicle log of the depot (``outputs/<depot>/electrify/bev_log.csv`` if stage 3 wrote it, else
``<depot>/timeseries/bev_log.csv``), the scenario template and the config chain of a plan variant
(``tandem.variants``, default ``<depot>_base``). Every parameter comes from that chain and template, none is set here.

Technical part (reused model code). The electrification classes of D37 from
``tandem.plan.fleet_state.compute_electrification_scores_optimizer_view``, the screen the plan itself runs (D35
optimizer view with REVOL-E-TION's vehicle physics, ``OptimizerVehiclePhysics.from_template`` on the effective
template): battery ``bev,size_storage_preexisting``, SOC window ``bev,soc_min/soc_max``, depot power
``bev,pwr_chg_max``, public DC power ``bev,pwr_ext_dc_max`` at the recorded ``atdc`` stops, charging windows per
``demand.bev_log_availability``, criterion (ii) always ``strict`` so that the public DC share and the class exist.
Class 1: depot-only failures within ``fleet_replacement.max_infeasible_day_frac`` and no failed day with public DC.
Class 2: not class 1, no failed day with public DC. Class 3: the rest.

Economic part (closed-form terms of the plan, one stage). For the stage that starts in the chosen year (``--year``,
must be a stage year of the chain) every term is the plan's present value at the stage start, in real EUR of that
year (not discounted to the base year):

    diesel side   fuel (stage diesel rate) + maintenance + ICET capital (icet_costs, REVOL-E-TION capex convention)
                  tandem.plan.diesel_opex.diesel_terms_by_vehicle / diesel_savings_by_vehicle
    toll          diesel minus BET toll of the truck, tandem.plan.toll.toll_savings_by_vehicle (if toll is on)
    GHG quota     revenue per BET and year, tandem.plan.ghg_quota (if on and the template country is in scope)
    BET side      capital of battery (bev,capex_spec x bev,size_storage_preexisting), glider (bev,capex_fix_glider)
                  and one charge point (bev,capex_fix_charger) over bev,ls with the REVOL-E-TION capex convention
                  (tandem.plan.diesel_opex.icet_capex_for_stage_present_value, the same CapexEvaluator mirror:
                  price at the stage start, replacement at end of life, linear residual value at the stage end),
                  maintenance bev,mntex_fix_glider (+ bev,mntex_spec x battery) at the begin of each year, distance
                  cost bev,opex_spec_dist x km and energy at the end of each year. All rows read from the stage
                  scenario that tandem.plan.scenario_builder.ScenarioBuilder writes for that year, so cost paths and
                  overrides are applied exactly as in the plan.

The annual cost difference is (BET side - diesel side - toll saving - GHG quota) / annuity factor of the stage
(end of year, tandem.plan.diesel_opex.acc_discount_factor), an equivalent annual value. Negative = the BET is
cheaper. The difference is linear in the annual km of a truck (its energy per km and tolled share held fixed),
the break-even km is where it crosses zero.

APPROXIMATIONS (the depot energy system needs the LP, which this stage does not run):
  A1  Energy: the BET's energy is priced at the depot grid energy price of the stage (public,opex_spec_g2s), drawn
      from the grid as vehicle consumption / (depot charging efficiency x cell efficiency), the factors of
      OptimizerVehiclePhysics. No PV, no stationary storage, no demand charge (grid,opex_spec_peak), no grid
      extension, no public charging price. For trucks that need public DC (class 2) this is a lower bound.
  A2  Charging infrastructure: one charge point per BET at bev,capex_fix_charger of the stage, not the charging
      park heuristic of the plan (tandem.plan.charging_points).
  A3  Timing: a new BET against a new diesel truck bought at the stage start. Start ages and the switching year
      of the plan are not considered.

Outputs in ``outputs/<depot>/rank/``:

``ranking.csv``, one row per truck, sorted by rank:
    rank (1 = first candidate: trucks in the plan's electrification scope first, then lowest cost difference),
    truck (bev<i>), vehicle_id (local id, empty without vehicle map), annual_km (km/a), annual_energy_kwh (kWh/a at
    the vehicle), electrification_class (1, 2, 3), in_scope (bool, fleet_replacement.electrification_scope),
    driving_days (days with consumption in the simulated window), feasible_day_share_depot_only and
    feasible_day_share_with_public_dc (1, share of driving days without a failed day), cost_difference_eur_per_year
    (EUR/a, BET minus diesel, negative = BET cheaper), cost_difference_eur_per_km (EUR/km, slope in annual km),
    break_even_km (km/a where the difference is zero, empty if there is none above 0 km), plan_order (position in
    the plan's own order for this stage, fleet_replacement.priority, FleetState.stage_order, empty out of scope),
    tolled_share (1), bet_capital_eur_per_year, bet_operation_eur_per_year (maintenance, distance cost, energy A1),
    diesel_cost_eur_per_year (fuel, maintenance, capital), toll_saving_eur_per_year, ghg_quota_eur_per_year
    (all EUR/a, equivalent annual values of the stage, positive = cost on the BET side, saving or revenue for the
    last two).

``rank_summary.json``: meta (depot, variant, config chain, template, log, year, stage, WACC, simulated days), the
stage prices used, the approximations A1 to A3, class counts, trucks with a negative difference, the fleet mean
cost line and its break-even km, and the disclaimer that the plan decides.

``cost_difference.svg`` / ``.png``: cost difference against annual km per truck, by class, with the zero line and
the fleet mean cost line.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Screening only. The rank orders trucks by closed-form vehicle costs and the D37 classes. The plan "
    "stage (tandem plan: stage LPs of the depot energy system plus the switching-year program) decides "
    "which truck switches when."
)

RANKING_COLUMNS = (
    "rank",
    "truck",
    "vehicle_id",
    "annual_km",
    "annual_energy_kwh",
    "electrification_class",
    "in_scope",
    "driving_days",
    "feasible_day_share_depot_only",
    "feasible_day_share_with_public_dc",
    "cost_difference_eur_per_year",
    "cost_difference_eur_per_km",
    "break_even_km",
    "plan_order",
    "tolled_share",
    "bet_capital_eur_per_year",
    "bet_operation_eur_per_year",
    "diesel_cost_eur_per_year",
    "toll_saving_eur_per_year",
    "ghg_quota_eur_per_year",
)

APPROXIMATIONS = {
    "A1_energy": "BET energy priced at the depot grid energy price of the stage (public,opex_spec_g2s), grid draw = "
    "vehicle consumption / (depot charging x cell efficiency). No PV, storage, demand charge, grid "
    "extension or public charging price. Lower bound for trucks that need public DC.",
    "A2_charger": "One charge point per BET at bev,capex_fix_charger of the stage, not the plan's charging park.",
    "A3_timing": "New BET against new diesel truck at the stage start. Start ages and switching years not considered.",
}


@dataclass(frozen=True)
class StagePrices:
    """Template rows of the stage scenario that the BET side needs (REVOL-E-TION units)."""

    year: int
    stage_years: int
    wacc: float
    country: str
    battery_wh: float
    battery_eur_per_wh: float
    glider_eur: float
    charger_eur: float
    bet_ls_years: int
    mntex_fix_eur_per_year: float
    mntex_spec_eur_per_wh_year: float
    opex_dist_eur_per_km: float
    grid_energy_eur_per_wh: float
    public_dc_eur_per_wh: float

    @property
    def bet_price_eur(self) -> float:
        """Purchase price of one BET in EUR: battery, glider and one charge point."""
        return self.battery_eur_per_wh * self.battery_wh + self.glider_eur + self.charger_eur


def _row(df: pd.DataFrame, column: str, block: str, key: str) -> str:
    mask = (df["block"] == block) & (df["key"] == key)
    if not mask.any():
        raise ValueError(f"stage scenario has no '{block},{key}' row")
    return str(df.loc[mask, column].values[0])


def stage_scenario(builder, column: str, year: int) -> pd.DataFrame:
    """The stage scenario the plan writes for `year` (no stage linking, no fleet subset: only cost and technology
    rows are read from it). ScenarioBuilder's progress prints are swallowed."""
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        path = builder.create_stage_scenario(year, Path(tmp) / f"stage_{year}.csv", scenario_column=column)
        return pd.read_csv(path, dtype=str)


def stage_prices(df: pd.DataFrame, column: str, year: int, stage_years: float, wacc: float) -> StagePrices:
    """Read the BET-side prices of the stage scenario `df` into StagePrices.

    Raises when bev,ccr is not 1 or bev,ls is not a whole number of years.
    """
    num = lambda b, k: float(_row(df, column, b, k))  # noqa: E731
    if num("bev", "ccr") != 1.0:
        raise NotImplementedError("bev,ccr != 1: the closed-form capital term mirrors REVOL-E-TION for ccr 1 only")
    ls = num("bev", "ls")
    if ls != int(ls):
        raise ValueError(f"bev,ls must be whole years, got {ls}")
    return StagePrices(
        year=year,
        stage_years=int(round(stage_years)),
        wacc=wacc,
        country=_row(df, column, "scenario", "country"),
        battery_wh=num("bev", "size_storage_preexisting"),
        battery_eur_per_wh=num("bev", "capex_spec"),
        glider_eur=num("bev", "capex_fix_glider"),
        charger_eur=num("bev", "capex_fix_charger"),
        bet_ls_years=int(ls),
        mntex_fix_eur_per_year=num("bev", "mntex_fix_glider"),
        mntex_spec_eur_per_wh_year=num("bev", "mntex_spec"),
        opex_dist_eur_per_km=num("bev", "opex_spec_dist"),
        grid_energy_eur_per_wh=num("public", "opex_spec_g2s"),
        public_dc_eur_per_wh=num("bev", "opex_spec_ext_dc"),
    )


def annual_energy_kwh(log_path: Path, truck_ids: List[str], sim_duration_days: float) -> Dict[str, float]:
    """Traction energy per truck and year at the vehicle, kWh: consumption (W) x step length summed over the log,
    scaled with 365 / sim_duration like tandem.plan.diesel_opex.annual_km_from_bev_log (Invariant 5)."""
    df = pd.read_csv(log_path, header=[0, 1], index_col=0, low_memory=False)
    idx = pd.to_datetime(df.index, utc=True)
    steps = pd.Series(idx[1:] - idx[:-1]).unique()
    if len(steps) != 1:
        raise ValueError(f"{log_path}: irregular time grid")
    step_h = pd.Timedelta(steps[0]).total_seconds() / 3600.0
    factor = 365.0 / sim_duration_days
    return {t: float(df[(t, "consumption")].astype(float).sum()) * step_h / 1e3 * factor for t in truck_ids}


# ------------------------------------------------------------------------------------------------ cost arithmetic


@dataclass
class CostModel:
    """The closed-form terms of one stage, a function of the annual km and energy of a truck."""

    prices: StagePrices
    diesel_rate_eur_per_km: float
    diesel_maintenance_eur_per_year: float
    diesel_maintenance_eur_per_km: float
    icet_capex_eur: Optional[float]
    icet_ls_years: Optional[int]
    toll_rates: Optional[tuple]  # (diesel EUR/km, BET EUR/km, diesel levy EUR/a, BET levy EUR/a)
    ghg_quota_eur_per_bet_year: float
    grid_wh_per_vehicle_wh: float  # A1: grid draw per Wh of vehicle consumption

    @property
    def annuity(self) -> float:
        """Present value factor of 1 EUR per year over the stage, payments at year end."""
        from tandem.plan.diesel_opex import acc_discount_factor

        return acc_discount_factor(self.prices.stage_years, self.prices.wacc, occurs_at_begin=False)

    def terms(self, km: float, energy_kwh: float, tolled_share: float) -> Dict[str, float]:
        """Equivalent annual terms (EUR/a) for one truck. Each from the plan's own functions where it has one."""
        from tandem.plan.diesel_opex import (
            acc_discount_factor,
            diesel_terms_by_vehicle,
            icet_capex_for_stage_present_value,
        )
        from tandem.plan.fleet_state import ICET
        from tandem.plan.ghg_quota import ghg_quota_savings_by_vehicle
        from tandem.plan.toll import toll_savings_by_vehicle

        p = self.prices
        years, wacc = p.stage_years, p.wacc
        diesel = diesel_terms_by_vehicle(
            {"t": ICET},
            {"t": km},
            self.diesel_rate_eur_per_km,
            years,
            wacc,
            1.0,
            self.diesel_maintenance_eur_per_year,
            self.icet_capex_eur,
            self.icet_ls_years,
            maintenance_eur_per_km=self.diesel_maintenance_eur_per_km,
        )["t"]
        diesel_pv = diesel["diesel_opex_discounted_eur"] + (diesel["icet_capex_discounted_eur"] or 0.0)
        toll_pv = 0.0
        if self.toll_rates is not None:
            toll_pv = toll_savings_by_vehicle(
                {"t": km},
                {"t": tolled_share},
                self.toll_rates[0],
                self.toll_rates[1],
                years,
                wacc,
                1.0,
                self.toll_rates[2],
                self.toll_rates[3],
            )["t"]
        quota_pv = 0.0
        if self.ghg_quota_eur_per_bet_year:
            quota_pv = ghg_quota_savings_by_vehicle(["t"], self.ghg_quota_eur_per_bet_year, years, wacc, 1.0)["t"]
        capital_pv = icet_capex_for_stage_present_value(1, p.bet_price_eur, p.bet_ls_years, years, wacc)
        begin = acc_discount_factor(years, wacc, occurs_at_begin=True)
        end = acc_discount_factor(years, wacc, occurs_at_begin=False)
        energy_wh = energy_kwh * 1e3 * self.grid_wh_per_vehicle_wh
        operation_pv = (p.mntex_fix_eur_per_year + p.mntex_spec_eur_per_wh_year * p.battery_wh) * begin + (
            p.opex_dist_eur_per_km * km + energy_wh * p.grid_energy_eur_per_wh
        ) * end
        a = self.annuity
        out = {
            "bet_capital_eur_per_year": capital_pv / a,
            "bet_operation_eur_per_year": operation_pv / a,
            "diesel_cost_eur_per_year": diesel_pv / a,
            "toll_saving_eur_per_year": toll_pv / a,
            "ghg_quota_eur_per_year": quota_pv / a,
        }
        out["cost_difference_eur_per_year"] = (
            out["bet_capital_eur_per_year"]
            + out["bet_operation_eur_per_year"]
            - out["diesel_cost_eur_per_year"]
            - out["toll_saving_eur_per_year"]
            - out["ghg_quota_eur_per_year"]
        )
        out["plan_saving_pv_eur"] = diesel_pv + toll_pv + quota_pv  # what the plan's D55 order ranks by
        return out

    def line(self, km: float, energy_kwh: float, tolled_share: float):
        """(intercept EUR/a, slope EUR/km, break-even km or NaN) of the cost difference in the annual km, with the
        truck's energy per km and tolled share fixed."""
        at0 = self.terms(0.0, 0.0, tolled_share)["cost_difference_eur_per_year"]
        if km <= 0:
            return at0, float("nan"), (0.0 if at0 <= 0 else float("nan"))
        at = self.terms(km, energy_kwh, tolled_share)["cost_difference_eur_per_year"]
        slope = (at - at0) / km
        return at0, slope, break_even(at0, slope)


def break_even(intercept: float, slope: float) -> float:
    """Annual km where intercept + slope x km = 0, if that lies above 0 km. 0 if the BET is cheaper at every km
    (intercept <= 0 and slope <= 0), NaN if there is no break-even."""
    if slope != 0:
        km = -intercept / slope
        if km > 0:
            return km
    return 0.0 if intercept <= 0 and slope <= 0 else float("nan")


def build_cost_model(cfg, prices: StagePrices, physics) -> CostModel:
    """CostModel from the config chain (tandem.plan.config_loader.MultiStageConfig) and the stage prices. The rate
    and maintenance helpers follow SequentialStageOptimizer._diesel_rate / _diesel_maintenance / _toll_rates."""
    year = prices.year
    fr = cfg.fleet_replacement
    rate = (fr.diesel_opex_trajectory or {}).get(year, fr.diesel_opex_eur_per_km)
    vm = cfg.vehicle_maintenance
    ic = cfg.icet_costs
    toll = cfg.toll if (cfg.toll is not None and cfg.toll.enabled) else None
    quota = getattr(cfg, "ghg_quota", None)
    quota_rate = quota.rate(year) if (quota is not None and quota.enabled and quota.applies_to(prices.country)) else 0.0
    return CostModel(
        prices=prices,
        diesel_rate_eur_per_km=float(rate),
        diesel_maintenance_eur_per_year=float(vm.diesel_eur_per_year(fr)),
        diesel_maintenance_eur_per_km=float(vm.diesel_rate_eur_per_km()),
        icet_capex_eur=ic.capex_for(year) if ic is not None else None,
        icet_ls_years=ic.ls_years if ic is not None else None,
        toll_rates=(
            (toll.diesel_rate(year), toll.bet_rate(year), toll.diesel_levy(year), toll.bet_levy(year))
            if toll is not None
            else None
        ),
        ghg_quota_eur_per_bet_year=float(quota_rate),
        grid_wh_per_vehicle_wh=physics.cell_per_consumption / physics.depot_to_cell,
    )


# ------------------------------------------------------------------------------------------------------- ranking


def rank_table(
    scores,
    annual_km: Dict[str, float],
    energy: Dict[str, float],
    shares: Optional[Dict[str, float]],
    model: CostModel,
    scope: str,
    priority: str,
    local_ids: Optional[Dict[str, object]] = None,
) -> pd.DataFrame:
    """ranking.csv as a frame (columns in the module docstring). ``shares`` None: tolled shares unknown (no file),
    the costs use a share of zero and the tolled_share column stays empty."""
    from tandem.plan.fleet_state import FleetState

    shares_known = shares is not None
    shares = shares or {}
    fleet = FleetState(scores, 1, 1, scope=scope, priority=priority)
    if priority == "diesel_savings":
        fleet.set_diesel_savings(
            {
                0: {
                    s.vehicle_id: model.terms(
                        annual_km[s.vehicle_id], energy[s.vehicle_id], shares.get(s.vehicle_id, 0.0)
                    )["plan_saving_pv_eur"]
                    for s in scores
                }
            }
        )
    order = {vid: i + 1 for i, vid in enumerate(fleet.stage_order(0))}

    rows = []
    for s in scores:
        vid = s.vehicle_id
        km, kwh, share = annual_km[vid], energy[vid], shares.get(vid, 0.0)
        terms = model.terms(km, kwh, share)
        _, slope, be = model.line(km, kwh, share)
        n = s.driving_days or 0
        rows.append(
            {
                "truck": vid,
                "vehicle_id": (local_ids or {}).get(vid),
                "annual_km": km,
                "annual_energy_kwh": kwh,
                "electrification_class": s.electrification_class,
                "in_scope": fleet.in_scope(vid),
                "driving_days": n,
                "feasible_day_share_depot_only": (1.0 - s.depot_failed_days / n) if n else 1.0,
                "feasible_day_share_with_public_dc": max(0.0, 1.0 - s.backup_failed_days / n) if n else 1.0,
                "cost_difference_eur_per_year": terms["cost_difference_eur_per_year"],
                "cost_difference_eur_per_km": slope,
                "break_even_km": be,
                "plan_order": order.get(vid),
                "tolled_share": share if model.toll_rates is not None and shares_known else None,
                **{
                    k: terms[k]
                    for k in (
                        "bet_capital_eur_per_year",
                        "bet_operation_eur_per_year",
                        "diesel_cost_eur_per_year",
                        "toll_saving_eur_per_year",
                        "ghg_quota_eur_per_year",
                    )
                },
            }
        )
    df = pd.DataFrame(rows)
    num = df["truck"].str[3:].astype(int)
    df = (
        df.assign(_out=~df["in_scope"], _num=num)
        .sort_values(["_out", "cost_difference_eur_per_year", "_num"])
        .drop(columns=["_out", "_num"])
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    df["plan_order"] = df["plan_order"].astype("Int64")
    return df.reset_index(drop=True)[list(RANKING_COLUMNS)]


def summary(df: pd.DataFrame, model: CostModel, meta: Dict) -> Dict:
    """Summary dict of the ranking: inputs, rates, class counts, totals and the cost line at the fleet mean."""
    mean_km = float(df["annual_km"].mean())
    mean_kwh = float(df["annual_energy_kwh"].mean())
    mean_share = float(df["tolled_share"].astype(float).mean()) if df["tolled_share"].notna().any() else 0.0
    a0, slope, be = model.line(mean_km, mean_kwh, mean_share)
    classes = df["electrification_class"].value_counts().to_dict()
    return {
        "meta": meta,
        "disclaimer": DISCLAIMER,
        "approximations": APPROXIMATIONS,
        "stage_prices": asdict(model.prices) | {"bet_price_eur": model.prices.bet_price_eur},
        "diesel_rates": {
            "fuel_eur_per_km": model.diesel_rate_eur_per_km,
            "maintenance_eur_per_year": model.diesel_maintenance_eur_per_year,
            "maintenance_eur_per_km": model.diesel_maintenance_eur_per_km,
            "icet_capex_eur": model.icet_capex_eur,
            "icet_ls_years": model.icet_ls_years,
        },
        "toll_rates": (
            dict(
                zip(
                    ("diesel_eur_per_km", "bet_eur_per_km", "diesel_levy_eur_per_year", "bet_levy_eur_per_year"),
                    model.toll_rates,
                )
            )
            if model.toll_rates
            else None
        ),
        "ghg_quota_eur_per_bet_year": model.ghg_quota_eur_per_bet_year,
        "grid_wh_per_vehicle_wh": model.grid_wh_per_vehicle_wh,
        "annuity_factor": model.annuity,
        "trucks": int(len(df)),
        "class_counts": {str(int(k)): int(v) for k, v in sorted(classes.items())},
        "in_scope": int(df["in_scope"].sum()),
        "trucks_bet_cheaper": df.loc[df["cost_difference_eur_per_year"] < 0, "truck"].tolist(),
        "cost_difference_eur_per_year_total": float(df["cost_difference_eur_per_year"].sum()),
        "fleet_mean_line": {
            "annual_km": mean_km,
            "annual_energy_kwh": mean_kwh,
            "tolled_share": mean_share,
            "intercept_eur_per_year": a0,
            "slope_eur_per_km": slope,
            "break_even_km": be,
        },
        "rank_order": df["truck"].tolist(),
        "plan_order": df.dropna(subset=["plan_order"]).sort_values("plan_order")["truck"].tolist(),
    }


def figure(df: pd.DataFrame, summ: Dict, out_dir: Path) -> List[Path]:
    """Plot the annual cost difference per truck against its annual km, by class, and save the figure.

    Returns the paths of the written files.
    """
    from tandem import figstyle as fs

    plt = fs.pyplot()
    fig, ax = fs.figure()
    style = {
        1: dict(color=fs.BLUE, marker="o"),
        2: dict(color=fs.ORANGE, marker="s"),
        3: dict(color="white", marker="^"),
    }
    for cls, sub in df.groupby("electrification_class"):
        st = style.get(int(cls), dict(color="white", marker="D"))
        ax.scatter(
            sub["annual_km"] / 1e3,
            sub["cost_difference_eur_per_year"] / 1e3,
            s=28,
            c=st["color"],
            marker=st["marker"],
            edgecolors=fs.INK,
            linewidths=fs.LW_AXIS,
            zorder=3,
            label=f"Class {int(cls)}",
        )
    # labels alternate above and below in the order of the cost difference, so near-twin trucks stay readable
    for i, (_, r) in enumerate(df.sort_values("cost_difference_eur_per_year").iterrows()):
        ax.annotate(
            r["truck"],
            (r["annual_km"] / 1e3, r["cost_difference_eur_per_year"] / 1e3),
            xytext=(5, 4 if i % 2 else -11),
            textcoords="offset points",
            color=fs.INK,
        )
    line = summ["fleet_mean_line"]
    be = line["break_even_km"]
    xmax = max(float(df["annual_km"].max()) * 1.15, be * 1.1 if math.isfinite(be) else 0.0)
    xs = np.linspace(0, xmax, 50)
    ax.plot(
        xs / 1e3,
        (line["intercept_eur_per_year"] + line["slope_eur_per_km"] * xs) / 1e3,
        color=fs.INK,
        linestyle="--",
        linewidth=fs.LW_THIN,
        label="Fleet mean cost line",
    )
    ax.axhline(0, color=fs.INK, linewidth=fs.LW_THIN)
    if math.isfinite(line["break_even_km"]) and line["break_even_km"] > 0:
        ax.axvline(
            line["break_even_km"] / 1e3,
            color=fs.INK,
            linestyle=":",
            linewidth=fs.LW_THIN,
            label=f"Break-even {line['break_even_km'] / 1e3:,.0f}k km",
        )
    ax.set_xlim(0, xmax / 1e3)
    ax.set_xlabel("Annual distance (1,000 km)")
    ax.set_ylabel("Cost difference BET minus diesel\n(1,000 EUR per year)")
    ax.legend(frameon=False, loc="best")
    out = fs.save(fig, out_dir / "cost_difference")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------------------------- driver


def run_depot(
    depot, chain, log_path: Path, year: Optional[int], out_dir: Path, repo_root: Path, figures: bool = True, warn=print
) -> Dict:
    """Stage 4 for one depot: classes, costs, ranking, outputs. Returns the summary. A missing tolled share file
    gives a warning, no toll saving and an empty tolled_share column."""
    from tandem.plan.diesel_opex import annual_km_from_bev_log
    from tandem.plan.fleet_state import OptimizerVehiclePhysics, compute_electrification_scores_optimizer_view
    from tandem.plan.scenario_builder import ScenarioBuilder
    from tandem.plan.toll import load_tolled_shares, vehicle_map_path
    from tandem.variants import load_config

    cfg = load_config(chain)
    if year is None:
        year = min(cfg.stages)
    if year not in cfg.stages:
        raise ValueError(f"--year {year} is no stage year of the chain, stages are {cfg.stages}")
    builder = ScenarioBuilder(chain.scenario, cfg)
    column = [c for c in builder.template.columns if c not in ("block", "key")][0]
    template = builder.effective_template(column)
    physics = OptimizerVehiclePhysics.from_template(template, column)
    num = int(float(_row(template, column, "bev", "num")))
    sim_days = float(_row(template, column, "scenario", "sim_duration"))
    fr = cfg.fleet_replacement

    scores = compute_electrification_scores_optimizer_view(
        log_path,
        num,
        physics,
        fr.max_infeasible_day_frac,
        backup="strict",
        availability=cfg.demand_bev_log_availability,
    )
    ids = [s.vehicle_id for s in scores]
    km = annual_km_from_bev_log(log_path, num, sim_days, dist_unit=cfg.demand_bev_log_dist_unit)
    energy = annual_energy_kwh(log_path, ids, sim_days)

    map_log = log_path if vehicle_map_path(log_path).is_file() else depot.bev_log
    local_ids = None
    if vehicle_map_path(map_log).is_file():
        vm = pd.read_csv(vehicle_map_path(map_log), dtype={"model_id": str})
        local_ids = dict(zip(vm["model_id"], vm["vehicle_id"]))
    shares: Optional[Dict[str, float]] = {}
    if cfg.toll is not None and cfg.toll.enabled:
        try:
            shares = load_tolled_shares(cfg.toll, ids, map_log, root=repo_root).share_by_vehicle
        except FileNotFoundError as exc:
            warn(f"warning: {exc}. Toll saving set to zero, the tolled_share column stays empty")
            shares = None

    prices = stage_prices(stage_scenario(builder, column, year), column, year, cfg.stage_duration_years, cfg.wacc)
    model = build_cost_model(cfg, prices, physics)
    scope = getattr(fr, "electrification_scope", "depot")
    priority = getattr(fr, "priority", "c2_margin")
    df = rank_table(scores, km, energy, shares, model, scope, priority, local_ids)

    def rel(p: Path) -> str:
        try:
            return Path(p).resolve().relative_to(Path(repo_root).resolve()).as_posix()
        except ValueError:
            return Path(p).name

    meta = {
        "depot": depot.name,
        "variant": chain.name,
        "configs": [rel(p) for p in chain.configs],
        "scenario_template": rel(chain.scenario),
        "bev_log": rel(log_path),
        "year": year,
        "stage": f"{year} to {year + int(cfg.stage_duration_years)}",
        "wacc": cfg.wacc,
        "sim_duration_days": sim_days,
        "electrification_scope": scope,
        "priority": priority,
        "max_infeasible_day_frac": fr.max_infeasible_day_frac,
        "availability": cfg.demand_bev_log_availability,
        "classes_from": "tandem.plan.fleet_state.compute_electrification_scores_optimizer_view (backup strict)",
        "depot_power_w": physics.depot_power_w,
        "public_dc_power_w": physics.ext_dc_power_w,
        "battery_wh": physics.capacity_wh,
        "soc_window": [physics.soc_lo, physics.soc_hi],
    }
    summ = summary(df, model, meta)

    from tandem.figstyle import json_clean

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ranking.csv", index=False, float_format="%.4f", lineterminator="\n")
    text = json.dumps(json_clean(summ), indent=2, default=_json_default, allow_nan=False)
    (out_dir / "rank_summary.json").write_text(text + "\n", encoding="utf-8")
    if figures:
        figure(df, summ, out_dir)
    return summ


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)
