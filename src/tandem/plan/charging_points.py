"""
Size the depot charging point park of each stage with a preprocessing heuristic (D71 a).

Preprocessing step before the stage LP. Ported from the pre-analysis
analysis/charging_points/cp_common.py and cp_sizing.py (variant B), documented in
the docstring of tandem.plan.charging_points. Every number comes from the stage scenario or the config:

  windows   per BET, maximal runs of log steps with atbase_share > 0 (D39). Available time =
            sum of the shares x step length. Windows shorter than charging_park.min_window_h are
            no charging opportunity, their trips count towards the next kept window.
  need      grid-side energy that refills the vehicle to the top of its SOC window before it
            leaves, with the vehicle physics of the LP (tandem.plan.fleet_state.OptimizerVehiclePhysics):
            start full, draw consumption / sqrt(eta_rt), public charging on the way (atac/atdc
            shares at pwr_ext_ac_max / pwr_ext_dc_max) only as much as needed to arrive above the
            reserve, need = cell deficit / (eff_chg x sqrt(eta_rt)).
  park      integer number of points per class (classes and cost: depot_charging_levels), found by
            coordinate descent on  annual point cost + penalty x energy the park does not serve.
            Penalty = public DC price of the stage (bev,opex_spec_ext_dc), as in the LP.
  variant B one contiguous charging block per window at one point, the point is occupied only
            while the truck charges and free afterwards. A point serves at most K windows per
            operating day (charging_park.moves_per_point_per_day, operating day from
            operating_day_start_hour). Within a step a point that finished one truck may serve
            the next for the rest of the step (used fraction tracked, never more than one point-step).
  hand-over the energy the block delivers in each step, as a share of the nominal charging power:
            atbase_share' = E / (P_nom x step), P_nom = largest class of the park, written into
            bev,pwr_chg_max. REVOL-E-TION bounds the depot charging flow with exactly that share
            (events.availability, D39), no change in REVOL-E-TION.

This is a heuristic, an upper bound of the park cost (the docstring of tandem.plan.charging_points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

YEAR = pd.Timedelta(days=365)
"""Length of a year for annual quantities, as REVOL-E-TION's EcoParams (economics/params.py,
'no leap years'). Only used to annualise the penalty of the simulated window."""


@dataclass(frozen=True)
class ChargePhysics:
    """The LP's vehicle physics in kWh and kW, from OptimizerVehiclePhysics."""

    soc_lo_kwh: float
    soc_hi_kwh: float
    cell_per_consumption: float
    depot_to_cell: float
    ext_ac_kw: float
    ext_ac_to_cell: float
    ext_dc_kw: float
    ext_dc_to_cell: float

    @classmethod
    def from_optimizer(cls, physics) -> "ChargePhysics":
        """Build the charging physics from an OptimizerVehiclePhysics, converting Wh and W to kWh and kW."""
        cap = physics.capacity_wh / 1000.0
        return cls(
            soc_lo_kwh=physics.soc_lo * cap,
            soc_hi_kwh=physics.soc_hi * cap,
            cell_per_consumption=physics.cell_per_consumption,
            depot_to_cell=physics.depot_to_cell,
            ext_ac_kw=physics.ext_ac_power_w / 1000.0,
            ext_ac_to_cell=physics.ext_ac_to_cell,
            ext_dc_kw=physics.ext_dc_power_w / 1000.0,
            ext_dc_to_cell=physics.ext_dc_to_cell,
        )


@dataclass(frozen=True)
class PointClass:
    """One charge point class: nominal power in kW, stage capex, annual maintenance and annual cost in EUR."""

    power_kw: float
    capex_eur: float  # price of the stage (2025 level cost x charge point cost path)
    mntex_eur_per_year: float
    annual_eur: float  # capex annuity over the charger life at the WACC plus maintenance


def capital_recovery_factor(rate: float, years: float) -> float:
    """Return the capital recovery factor for interest `rate` over `years`, 1 / years at a zero rate."""
    if rate == 0:
        return 1.0 / years
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


def point_classes(
    levels: Dict[int, Dict[str, float]], wacc: float, life_years: float, capex_factor: float = 1.0
) -> List[PointClass]:
    """depot_charging_levels of configs/base.yaml as point classes, slowest first."""
    crf = capital_recovery_factor(wacc, life_years)
    out = []
    for kw in sorted(levels):
        capex = float(levels[kw]["capex_eur"]) * capex_factor
        mnt = float(levels[kw]["mntex_eur_per_year"])
        out.append(PointClass(float(kw), capex, mnt, capex * crf + mnt))
    return out


# --------------------------------------------------------------------------- log and windows
def read_log(path: Path, timezone=None) -> pd.DataFrame:
    """A bev_log as written by fleet_state.select_and_rename_vehicles, index = time."""
    df = pd.read_csv(path, header=[0, 1])
    df = df.set_index(pd.to_datetime(df.iloc[:, 0], utc=True)).drop(df.columns[0], axis=1)
    if timezone is not None:
        df = df.tz_convert(timezone)
    return df


def step_hours(index: pd.DatetimeIndex) -> float:
    """Return the timestep of a regular time index in hours, ValueError if the steps are not uniform."""
    steps = pd.Series(index).diff().dropna().unique()  # unit-safe (pandas 3 may store us)
    if len(steps) != 1:
        raise ValueError("charging park: the log has no regular timestep")
    return pd.Timedelta(steps[0]).total_seconds() / 3600.0


def charging_windows(
    log: pd.DataFrame,
    vehicle_ids: Sequence[str],
    phys: ChargePhysics,
    min_window_h: float,
    depot_cap_kw: Optional[float] = None,
) -> pd.DataFrame:
    """One row per kept window: truck, first and last step (a, e, inclusive), available hours,
    grid-side need, public energy used on the way, failed (reserve not reachable), p_req.
    public_ac_cell_kwh and public_dc_cell_kwh split public_cell_kwh by channel, each step's gain in
    proportion to the energy the two channels offer in that step (read by the decoupled_mix benchmark of
    the hybrid ADP, decide nothing in the park).
    depot_cap_kw (D163 revision, screen_capped): None refills the truck to the top at every kept window. A
    number caps the grid-side refill of a window at avail_h times depot_cap_kw, the shortfall carries into the
    next trip, which then starts below the top and draws more public energy; need_kwh is then the delivered
    refill. None keeps the result bit for bit."""
    dt = step_hours(log.index)
    rows = []
    for vid in vehicle_ids:
        s = log[(vid, "atbase_share")].to_numpy(float)
        cons_kwh = log[(vid, "consumption")].to_numpy(float) * dt / 1000.0
        ac = log[(vid, "atac_share")].to_numpy(float) if (vid, "atac_share") in log.columns else np.zeros(len(s))
        dc = log[(vid, "atdc_share")].to_numpy(float) if (vid, "atdc_share") in log.columns else np.zeros(len(s))
        on = s > 0
        d = np.diff(np.r_[0, on.astype(int), 0])
        st = np.where(d == 1)[0]
        en = np.where(d == -1)[0] - 1
        avail = np.array([s[a : e + 1].sum() * dt for a, e in zip(st, en)])
        keep = avail >= min_window_h - 1e-12
        prev_end = 0
        soc_start = phys.soc_hi_kwh
        for a, e, av in zip(st[keep], en[keep], avail[keep]):
            lo = prev_end
            n = a - lo + 1
            draw = cons_kwh[lo : a + 1] * phys.cell_per_consumption
            gdc = phys.ext_dc_kw * dc[lo : a + 1] * phys.ext_dc_to_cell * dt
            gac = phys.ext_ac_kw * ac[lo : a + 1] * phys.ext_ac_to_cell * dt
            gmax = (
                phys.ext_dc_kw * dc[lo : a + 1] * phys.ext_dc_to_cell
                + phys.ext_ac_kw * ac[lo : a + 1] * phys.ext_ac_to_cell
            ) * dt
            # backward: lowest content needed before each step if public energy is used lazily
            s_req = np.empty(n)
            after = phys.soc_lo_kwh
            failed = False
            for i in range(n - 1, -1, -1):
                need_after_charge = after + draw[i]
                if need_after_charge > phys.soc_hi_kwh + 1e-9:
                    failed = True
                    need_after_charge = phys.soc_hi_kwh
                s_req[i] = need_after_charge
                after = max(phys.soc_lo_kwh, need_after_charge - gmax[i])
            # forward: start full (or at the capped refill), charge publicly only up to the lazy requirement
            soc = soc_start
            public = 0.0
            public_ac = public_dc = 0.0
            for i in range(n):
                if gmax[i] > 0 and soc < s_req[i]:
                    gain = min(gmax[i], s_req[i] - soc, phys.soc_hi_kwh - soc)
                    soc += gain
                    public += gain
                    split = gac[i] + gdc[i]
                    public_ac += gain * gac[i] / split if split > 0 else 0.0
                    public_dc += gain * gdc[i] / split if split > 0 else gain
                soc -= draw[i]
                if soc < phys.soc_lo_kwh - 1e-9:
                    failed = True
                    soc = phys.soc_lo_kwh
            need = (phys.soc_hi_kwh - soc) / phys.depot_to_cell
            if depot_cap_kw is not None:
                need = min(need, float(depot_cap_kw) * float(av))
                soc_start = min(phys.soc_hi_kwh, soc + need * phys.depot_to_cell)
            rows.append(
                dict(
                    truck=vid,
                    a=int(a),
                    e=int(e),
                    avail_h=float(av),
                    need_kwh=float(need),
                    public_cell_kwh=float(public),
                    failed=failed,
                    public_ac_cell_kwh=float(public_ac),
                    public_dc_cell_kwh=float(public_dc),
                )
            )
            prev_end = e
    w = pd.DataFrame(
        rows,
        columns=[
            "truck",
            "a",
            "e",
            "avail_h",
            "need_kwh",
            "public_cell_kwh",
            "failed",
            "public_ac_cell_kwh",
            "public_dc_cell_kwh",
        ],
    )
    w["p_req_kw"] = np.where(w.need_kwh > 0, w.need_kwh / w.avail_h.where(w.avail_h > 0, 1.0), 0.0)
    return w


# --------------------------------------------------------------------------- variant B simulation
@dataclass
class BlockProblem:
    """Arrays of the charging park problem of one stage, built by prepare().

    One entry per charging window with positive need: start step `a`, end step `e`, need in kWh and the
    truck column `tcol`. `shares` and `cum` hold the at-base shares per step and truck, `day` the operating
    day of each step, `dt` the step length in hours and `starts` the windows by start step.
    """

    a: np.ndarray
    e: np.ndarray
    need: np.ndarray
    tcol: np.ndarray
    shares: np.ndarray  # steps x trucks, atbase_share
    cum: np.ndarray  # (steps + 1) x trucks, cumulative shares
    day: np.ndarray  # operating day of each step
    dt: float
    trucks: List[str]
    starts: Dict[int, List[int]] = field(default_factory=dict)


def prepare(
    windows: pd.DataFrame, log: pd.DataFrame, vehicle_ids: Sequence[str], day_start_hour: float
) -> BlockProblem:
    """Build the BlockProblem from the charging windows and the bev_log of one stage.

    Windows with a need of at most 1e-6 kWh are dropped. Operating days start at `day_start_hour`.
    """
    x = windows[windows.need_kwh > 1e-6].sort_values(["a", "e"]).reset_index(drop=True)
    trucks = list(vehicle_ids)
    col = {t: i for i, t in enumerate(trucks)}
    shares = (
        np.column_stack([log[(t, "atbase_share")].to_numpy(float) for t in trucks])
        if trucks
        else np.zeros((len(log), 0))
    )
    cum = np.vstack([np.zeros((1, shares.shape[1])), np.cumsum(shares, axis=0)])
    local = log.index - pd.Timedelta(hours=float(day_start_hour))
    day = pd.factorize(local.normalize())[0]
    starts: Dict[int, List[int]] = {}
    for j, a in enumerate(x.a.to_numpy()):
        starts.setdefault(int(a), []).append(j)
    return BlockProblem(
        a=x.a.to_numpy(),
        e=x.e.to_numpy(),
        need=x.need_kwh.to_numpy(),
        tcol=x.truck.map(col).to_numpy(),
        shares=shares,
        cum=cum,
        day=day,
        dt=step_hours(log.index),
        trucks=trucks,
        starts=starts,
    )


def simulate(P: BlockProblem, n: Dict[float, int], K: int, record: bool = False) -> Dict:
    """Variant B for park n {power_kw: count}. Returns served/unserved kWh, and with record=True
    the delivered energy per step and truck (kWh) and the class per window."""
    powers = [p for p in sorted(n, reverse=True) for _ in range(int(n[p]))]
    m = len(powers)
    cp_win = [-1] * m
    cp_day = [-1] * m
    cp_cnt = [0] * m
    rem = P.need.astype(float).copy()
    energy = np.zeros_like(P.shares) if record else None
    win_class = np.zeros(len(rem))
    waiting: List[int] = []
    dt = P.dt
    for t in range(P.shares.shape[0]):
        waiting.extend(P.starts.get(t, ()))
        if not waiting and all(c < 0 for c in cp_win):
            continue
        used = [0.0] * m
        # deliver on active points
        for k in range(m):
            j = cp_win[k]
            if j < 0:
                continue
            frac = P.shares[t, P.tcol[j]]
            d = min(rem[j], powers[k] * dt * frac)
            rem[j] -= d
            if record:
                energy[t, P.tcol[j]] += d
            used[k] = d / (powers[k] * dt)
            if rem[j] <= 1e-9 or P.e[j] <= t:
                cp_win[k] = -1
        if not waiting:
            continue
        waiting = [j for j in waiting if P.e[j] >= t and rem[j] > 1e-9]
        day = P.day[t]
        free = [k for k in range(m) if cp_win[k] < 0 and used[k] < 1 - 1e-9 and (cp_day[k] != day or cp_cnt[k] < K)]
        if not free or not waiting:
            continue

        def hours_left(j):
            c = P.tcol[j]
            return float(P.cum[P.e[j] + 1, c] - P.cum[t, c]) * dt

        fmax = max(powers[k] for k in free)
        waiting.sort(key=lambda j: hours_left(j) - rem[j] / fmax)
        assigned = set()
        for j in list(waiting):
            if not free:
                break
            left = hours_left(j)
            pick = None
            for k in sorted(free, key=lambda q: powers[q]):  # slowest that finishes in time
                if powers[k] * left >= rem[j] - 1e-9:
                    pick = k
                    break
            if pick is None:
                pick = max(free, key=lambda q: powers[q])
            free.remove(pick)
            cp_win[pick] = j
            if cp_day[pick] != day:
                cp_day[pick], cp_cnt[pick] = day, 0
            cp_cnt[pick] += 1
            assigned.add(j)
            win_class[j] = powers[pick]
            frac = min(P.shares[t, P.tcol[j]], 1.0 - used[pick])
            d = min(rem[j], powers[pick] * dt * frac)
            rem[j] -= d
            if record:
                energy[t, P.tcol[j]] += d
            used[pick] += d / (powers[pick] * dt)
            if rem[j] <= 1e-9:
                cp_win[pick] = -1
                if used[pick] < 1 - 1e-9 and cp_cnt[pick] < K:
                    free.append(pick)
        waiting = [j for j in waiting if j not in assigned]
    served = float(P.need.sum() - rem.sum())
    out = dict(served_kwh=served, unserved_kwh=float(rem.sum()))
    if record:
        out.update(energy=energy, win_class=win_class, unserved_by_window=rem)
    return out


def park_cost(n: Dict[float, int], classes: Sequence[PointClass]) -> float:
    """Return the annual cost in EUR of a park with `n` points per class power (annuity plus maintenance)."""
    return sum(n[c.power_kw] * c.annual_eur for c in classes)


def optimise_park(
    P: BlockProblem,
    classes: Sequence[PointClass],
    penalty_eur_per_kwh: float,
    K: int,
    year_factor: float,
    n_min: Optional[Dict[float, int]] = None,
    n_max: Optional[int] = None,
) -> Dict:
    """Coordinate descent over the integer park (moves of +-step in one class and swaps between
    two classes, steps 8, 4, 2, 1, several starts), as cp_sizing.optimise_block. year_factor
    turns the unserved energy of the simulated window into energy per year."""
    powers = [c.power_kw for c in classes]
    n_trucks = max(1, len(P.trucks))
    hi = n_max if n_max is not None else n_trucks
    lo = {p: int((n_min or {}).get(p, 0)) for p in powers}
    cache: Dict[Tuple[int, ...], Tuple[float, Dict]] = {}

    def clip(v):
        return tuple(int(np.clip(v[i], lo[powers[i]], max(hi, lo[powers[i]]))) for i in range(len(powers)))

    def f(key):
        if key not in cache:
            n = dict(zip(powers, key))
            r = simulate(P, n, K)
            cache[key] = (park_cost(n, classes) + penalty_eur_per_kwh * r["unserved_kwh"] * year_factor, r)
        return cache[key][0]

    base_starts = [(0, 0, 1), (4, 2, 1), (10, 5, 2)]
    starts = [clip(s[: len(powers)] + (0,) * max(0, len(powers) - len(s))) for s in base_starts]
    starts.append(clip(tuple(lo[p] for p in powers)))
    best_key, best_val = None, math.inf
    for s in dict.fromkeys(starts):
        cur, val = s, f(s)
        for step in (8, 4, 2, 1):
            improved = True
            while improved:
                improved = False
                moves = set()
                for i in range(len(powers)):
                    for d in (step, -step):
                        c = list(cur)
                        c[i] += d
                        moves.add(clip(c))
                    for j in range(len(powers)):
                        if i != j:
                            c = list(cur)
                            c[i] += step
                            c[j] -= step
                            moves.add(clip(c))
                moves.discard(cur)
                best_move, best_mv = None, val
                for cand in sorted(moves):
                    v = f(cand)
                    if v < best_mv - 1e-9:
                        best_move, best_mv = cand, v
                if best_move is not None:
                    cur, val, improved = best_move, best_mv, True
        if val < best_val - 1e-9:
            best_key, best_val = cur, val
    n = dict(zip(powers, best_key))
    return dict(
        n=n, objective_eur_per_year=best_val, cp_cost_eur_per_year=park_cost(n, classes), evaluations=len(cache)
    )


# --------------------------------------------------------------------------- stage park
@dataclass
class StagePark:
    """Sized charging park of one stage: points per class, nominal power, cost, served and unserved energy."""

    n: Dict[float, int]
    p_nom_kw: float
    capex_eur: float  # investment of the park, prices of the stage
    capex_2025_eur: float  # same park at the 2025 level cost (before the cost path)
    mntex_eur_per_year: float
    need_kwh: float
    unserved_kwh: float
    penalty_eur_per_kwh: float
    k: int
    n_bet: int
    windows: int
    windows_failed: int
    evaluations: int
    energy: np.ndarray = field(repr=False, default=None)

    def summary(self) -> Dict:
        """Return the park as a JSON-ready dict of point counts, installed power, cost and energy figures."""
        return {
            "points": {str(int(p)): int(c) for p, c in sorted(self.n.items())},
            "points_total": int(sum(self.n.values())),
            "installed_kw": float(sum(p * c for p, c in self.n.items())),
            "p_nom_kw": self.p_nom_kw,
            "capex_eur": self.capex_eur,
            "capex_2025_eur": self.capex_2025_eur,
            "mntex_eur_per_year": self.mntex_eur_per_year,
            "need_kwh": self.need_kwh,
            "unserved_kwh": self.unserved_kwh,
            "unserved_share": self.unserved_kwh / self.need_kwh if self.need_kwh else 0.0,
            "penalty_eur_per_kwh": self.penalty_eur_per_kwh,
            "moves_per_point_per_day": self.k,
            "n_bet": self.n_bet,
            "bet_per_point": self.n_bet / max(1, sum(self.n.values())),
            "windows": self.windows,
            "windows_failed": self.windows_failed,
            "evaluations": self.evaluations,
        }


def plan_park(
    log: pd.DataFrame,
    vehicle_ids: Sequence[str],
    phys: ChargePhysics,
    levels: Dict[int, Dict[str, float]],
    *,
    wacc: float,
    life_years: float,
    capex_factor: float,
    penalty_eur_per_kwh: float,
    k: int,
    min_window_h: float,
    day_start_hour: float,
    sim_window: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    n_min: Optional[Dict[float, int]] = None,
) -> StagePark:
    """Park of one stage. `log` at its own resolution; `sim_window` (the stage's simulation
    start and end, end exclusive) restricts it to what the LP sees, the penalty is annualised
    over that window."""
    if sim_window is not None:
        log = log.loc[(log.index >= sim_window[0]) & (log.index < sim_window[1])]
    classes = point_classes(levels, wacc, life_years, capex_factor)
    windows = charging_windows(log, vehicle_ids, phys, min_window_h)
    P = prepare(windows, log, vehicle_ids, day_start_hour)
    span = (log.index[-1] - log.index[0]) + pd.Timedelta(hours=P.dt)
    year_factor = YEAR / span
    best = optimise_park(P, classes, penalty_eur_per_kwh, k, year_factor, n_min=n_min)
    n = best["n"]
    rec = simulate(P, n, k, record=True)
    used = [p for p, c in n.items() if c > 0]
    by_kw = {c.power_kw: c for c in classes}
    return StagePark(
        n=n,
        p_nom_kw=max(used) if used else 0.0,
        capex_eur=sum(n[p] * by_kw[p].capex_eur for p in n),
        capex_2025_eur=sum(n[p] * float(levels[int(p)]["capex_eur"]) for p in n),
        mntex_eur_per_year=sum(n[p] * by_kw[p].mntex_eur_per_year for p in n),
        need_kwh=float(P.need.sum()),
        unserved_kwh=rec["unserved_kwh"],
        penalty_eur_per_kwh=penalty_eur_per_kwh,
        k=k,
        n_bet=len(vehicle_ids),
        windows=int(len(P.need)),
        windows_failed=int(windows.failed.sum()),
        evaluations=best["evaluations"],
        energy=rec["energy"],
    )


def shared_park_floor(
    n_min: Optional[Dict[float, int]], dedicated_count: int, level_kw: float
) -> Optional[Dict[float, int]]:
    """Lower bound of the shared park in a stage whose park also gets `dedicated_count` own points at
    `level_kw` (D198). `n_min` is the previous stage's whole park, own points included. The own points of
    this stage are added after the shared park is planned (add_dedicated_points), so they are taken off the
    floor here, else the points the previous stage already built are counted twice. The whole park still
    covers the previous one (capacity monotonicity): shared >= n_min - own, park = shared + own >= n_min."""
    if n_min is None:
        return None
    out = dict(n_min)
    if dedicated_count > 0:
        lvl = float(level_kw)
        out[lvl] = max(0, int(out.get(lvl, 0)) - int(dedicated_count))
    return out


def add_dedicated_points(
    park: StagePark, count: int, level_kw: float, levels: Dict[int, Dict[str, float]], capex_factor: float
) -> StagePark:
    """The park plus `count` own points at the depot level `level_kw` for trucks that fail a day
    with the shared park (repair loop in ScenarioBuilder._apply_charging_park). Cost at the level's
    2025 cost, the stage's investment scaled by capex_factor like the shared classes. The energy
    of the shared trucks stays as simulated."""
    if count <= 0:
        return park
    lvl = levels[int(round(level_kw))]
    n = dict(park.n)
    n[float(level_kw)] = n.get(float(level_kw), 0) + int(count)
    return StagePark(
        n=n,
        p_nom_kw=max([p for p, c in n.items() if c > 0] or [0.0]),
        capex_eur=park.capex_eur + count * float(lvl["capex_eur"]) * capex_factor,
        capex_2025_eur=park.capex_2025_eur + count * float(lvl["capex_eur"]),
        mntex_eur_per_year=park.mntex_eur_per_year + count * float(lvl["mntex_eur_per_year"]),
        need_kwh=park.need_kwh,
        unserved_kwh=park.unserved_kwh,
        penalty_eur_per_kwh=park.penalty_eur_per_kwh,
        k=park.k,
        n_bet=park.n_bet + count,
        windows=park.windows,
        windows_failed=park.windows_failed,
        evaluations=park.evaluations,
        energy=park.energy,
    )


def handover_shares(park: StagePark, dt_h: float) -> np.ndarray:
    """atbase_share' per step and truck: delivered energy / (P_nom x step), in [0, 1]."""
    if park.p_nom_kw <= 0:
        return np.zeros_like(park.energy)
    return np.clip(park.energy / (park.p_nom_kw * dt_h), 0.0, 1.0)


def write_handover(stage_log_path: Path, vehicle_ids: Sequence[str], shares_by_time: pd.DataFrame) -> None:
    """Overwrite atbase_share of the stage log with the park's shares. Steps outside the frame
    (outside the simulated window) get 0. atbase, atac/atdc and their shares stay as they are."""
    raw = pd.read_csv(stage_log_path, header=[0, 1])
    t = pd.to_datetime(raw.iloc[:, 0], utc=True)
    aligned = shares_by_time.copy()
    aligned.index = aligned.index.tz_convert("UTC")
    aligned = aligned.reindex(pd.DatetimeIndex(t)).fillna(0.0)
    for vid in vehicle_ids:
        col = (vid, "atbase_share")
        if col not in raw.columns:
            raise ValueError(f"charging park: stage log has no {col} column (needs bev_log_availability 'share')")
        original = raw[col].to_numpy(float)
        new = aligned[vid].to_numpy(float)
        if (new > original + 1e-9).any():
            raise AssertionError(f"charging park: share of {vid} above its availability")
        raw[col] = new
    raw.to_csv(stage_log_path, index=False)
