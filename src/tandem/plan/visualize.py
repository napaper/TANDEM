"""
Paper-grade visualizations for TANDEM multi-stage results.

House style (one system across all figures): serif, uniform type hierarchy,
single y-axis per panel (never dual-axis), legend below-centre and frameless,
recessive dotted y-grid, thin marks, selective direct labels / end-value boxes.
Matches the EVS reference plots. Palette from theme.py (validated).
"""

import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tandem.plan.theme import COLORS, FIG_WIDTH_FULL, FIG_WIDTH_NARROW, apply_theme
from tandem.plan.utils import shown_path as _shown

apply_theme()

# --- palette aliases (from the validated theme) ---
BLUE = COLORS["ess"]  # #0052A3 base / depot / storage
GREEN = COLORS["fleet"]  # #6AA84F fleet / core
ORANGE = COLORS["pv"]  # #C45A00 PV / cost accent
OLIVE = COLORS["low"]  # #8B9A00 favourable scenario
HIGH = COLORS["high"]  # #C45A00 unfavourable scenario
NAVY = COLORS["npv"]  # #1F3864 totals
INK = COLORS.get("ink", "#1A1A1A")
MUTE = COLORS.get("muted", "#5F6B7A")
REF = COLORS.get("ref", "#9AA0A6")
FS_ANN = 8.5
_BARW = 0.62


def load_results(output_dir: Path):
    """Read investment_timeline.csv and multi_stage_results.json of a run output folder."""
    output_dir = Path(output_dir)
    timeline = pd.read_csv(output_dir / "investment_timeline.csv")
    with open(output_dir / "multi_stage_results.json") as f:
        results = json.load(f)
    return timeline, results


# ---------------- house-style helpers ----------------
def _years(results) -> List[int]:
    return sorted(int(y) for y in results)


def _series(results, field, scale=1.0):
    return [None if results[str(y)].get(field) is None else results[str(y)][field] / scale for y in _years(results)]


def _finalize(ax, years, title=None, ylabel=None, xlabel="Year"):
    if title:
        ax.set_title(title, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_xticks(years)
    ax.tick_params(length=3, colors="#444")
    ax.margins(x=0.04)


def _endbox(ax, x, y, text, color, filled=False):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=FS_ANN,
        clip_on=False,
        color=("white" if filled else color),
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc=(color if filled else "white"), ec=color, lw=1.0),
    )


def _legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, y),
        handlelength=1.6,
        columnspacing=1.8,
    )


def _barvals(ax, xs, ys, color, fmt="{:,.0f}"):
    for x, y in zip(xs, ys):
        if y is None:
            continue
        ax.annotate(
            fmt.format(y),
            xy=(x, y),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=FS_ANN,
            color=color,
        )


def _bar(ax, xs, ys, color, dx):
    ys = [0 if v is None else v for v in ys]
    return ax.bar(xs, ys, width=dx * _BARW, color=color, edgecolor="white", linewidth=0.6)


# ---------------- figures ----------------
def plot_electrification_pathway(results: Dict[str, Any], output_path: Optional[Path] = None):
    """Headline: coupled fleet and depot electrification pathway (four small multiples)."""
    years = _years(results)
    fleet = [results[str(y)].get("fleet_electrified") for y in years]
    total = next((results[str(y)].get("fleet_size") for y in years if results[str(y)].get("fleet_size")), None)
    ceiling = max((v for v in fleet if v is not None), default=None)
    panels = [
        ("Fleet electrified / trucks", fleet, GREEN),
        ("PV installed / kWp", _series(results, "pv_size_total", 1000), ORANGE),
        ("Storage installed / kWh", _series(results, "ess_size_total", 1000), BLUE),
        ("Grid connection / kW", _series(results, "grid_size_g2s", 1000), NAVY),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_FULL, 4.6), sharex=True)
    axes = axes.ravel()
    for ax, (title, vals, color) in zip(axes, panels):
        xs = [y for y, v in zip(years, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        if title.startswith("Fleet") and ys:
            # ICET->BET: the electrified share fills in green as it grows, matching
            # the presentation target-vision slide (see reporting/target_vision.py).
            ax.fill_between(xs, 0, ys, color=color, alpha=0.15, zorder=1)
        ax.plot(
            xs,
            ys,
            marker="o",
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            clip_on=False,
            zorder=3,
        )
        if ys:
            _endbox(ax, xs[-1], ys[-1], f"{ys[-1]:,.0f}", color)
        if title.startswith("Fleet"):
            if ceiling is not None:
                ax.axhline(ceiling, ls="--", lw=0.9, color=REF)
                ax.annotate(
                    f"depot-chargeable ({ceiling:.0f})",
                    xy=(years[0], ceiling),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=FS_ANN,
                    color=MUTE,
                )
            if total:
                ax.axhline(total, ls=":", lw=0.9, color=REF)
                ax.annotate(
                    f"fleet ({total:.0f})",
                    xy=(years[0], total),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=FS_ANN,
                    color=MUTE,
                )
                ax.set_ylim(0, total * 1.12)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.set_xticks(years)
        ax.tick_params(length=3, colors="#444")
        ax.margins(x=0.04)
    for ax in axes[2:]:
        ax.set_xlabel("Year")
    fig.suptitle("Coupled fleet and depot electrification pathway", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, axes


def plot_investment_timeline(timeline: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot new PV and storage capacity per stage, save if output_path is given, return figure and axes."""
    years = timeline["year"].tolist()
    pv = timeline["pv_new_kw"].tolist()
    ess = timeline["ess_new_kwh"].tolist()
    dx = years[1] - years[0] if len(years) > 1 else 5
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_FULL, 3.0))
    _bar(axes[0], years, pv, ORANGE, dx)
    _barvals(axes[0], years, pv, ORANGE)
    _finalize(axes[0], years, "New PV per stage", "Added capacity / kWp")
    _bar(axes[1], years, ess, BLUE, dx)
    _barvals(axes[1], years, ess, BLUE)
    _finalize(axes[1], years, "New storage per stage", "Added capacity / kWh")
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.suptitle("Capacity added per stage", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, axes


def plot_cumulative_capacity(timeline: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot installed PV and storage capacity over the horizon, save if output_path is given."""
    years = timeline["year"].tolist()
    pv = timeline["pv_total_kw"].tolist()
    ess = timeline["ess_total_kwh"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_FULL, 3.0))
    axes[0].plot(years, pv, marker="o", color=ORANGE, mec="white", mew=0.8, clip_on=False)
    _endbox(axes[0], years[-1], pv[-1], f"{pv[-1]:,.0f}", ORANGE)
    _finalize(axes[0], years, "PV installed (cumulative)", "Installed capacity / kWp")
    axes[1].plot(years, ess, marker="o", color=BLUE, mec="white", mew=0.8, clip_on=False)
    _endbox(axes[1], years[-1], ess[-1], f"{ess[-1]:,.0f}", BLUE)
    _finalize(axes[1], years, "Storage installed (cumulative)", "Installed capacity / kWh")
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.suptitle("Installed capacity over the horizon", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, axes


def plot_cost_breakdown(timeline: pd.DataFrame, results: Dict[str, Any], output_path: Optional[Path] = None):
    """Plot depot CAPEX, fleet CAPEX and OPEX per stage as stacked bars in million EUR."""
    years = _years(results)
    depot = [(v or 0) / 1e6 for v in _series(results, "capex_prj_depot")]
    fleet = [(v or 0) / 1e6 for v in _series(results, "capex_prj_fleet")]
    opex = [(v or 0) / 1e6 for v in _series(results, "opex_prj")]
    dx = years[1] - years[0] if len(years) > 1 else 5
    w = dx * _BARW
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.4))
    b1 = ax.bar(years, depot, width=w, color=BLUE, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(years, fleet, width=w, bottom=depot, color=GREEN, edgecolor="white", linewidth=0.6, hatch="///")
    b3 = ax.bar(
        years,
        opex,
        width=w,
        bottom=[d + f for d, f in zip(depot, fleet)],
        color=ORANGE,
        edgecolor="white",
        linewidth=0.6,
        hatch="...",
    )
    tot = [d + f + o for d, f, o in zip(depot, fleet, opex)]
    for x, t in zip(years, tot):
        ax.annotate(
            f"{t:,.1f}", xy=(x, t), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=FS_ANN, color=INK
        )
    _finalize(ax, years, "Cost per stage (depot, fleet, OPEX)", "Cost / M€")
    ax.set_ylim(bottom=0)
    _legend_below(fig, [b1, b2, b3], ["CAPEX depot", "CAPEX fleet", "OPEX"], 3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, ax


def plot_npv_waterfall(timeline: pd.DataFrame, results: Dict[str, Any], output_path: Optional[Path] = None):
    """Plot the discounted NPV of each stage as a waterfall in million EUR."""
    years = _years(results)
    steps = [(v or 0) / 1e6 for v in _series(results, "npv_discounted")]
    dx = years[1] - years[0] if len(years) > 1 else 5
    w = dx * _BARW
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    cum = 0
    for i, (x, s) in enumerate(zip(years, steps)):
        if i > 0:
            ax.plot([years[i - 1] + w / 2, x - w / 2], [cum, cum], color=REF, lw=0.7, zorder=1)
        ax.bar(x, s, bottom=cum, width=w, color=BLUE, edgecolor="white", linewidth=0.6, zorder=2)
        ax.annotate(
            f"{s:,.1f}",
            xy=(x, cum + s / 2),
            ha="center",
            va="center",
            fontsize=FS_ANN,
            color="white",
            fontweight="bold",
        )
        cum += s
    tot = years[-1] + dx
    ax.plot([years[-1] + w / 2, tot - w / 2], [cum, cum], color=REF, lw=0.7, zorder=1)
    ax.bar(tot, cum, width=w, color=NAVY, edgecolor="white", linewidth=0.6, zorder=2)
    ax.annotate(
        f"{cum:,.1f}", xy=(tot, cum / 2), ha="center", va="center", fontsize=FS_ANN, color="white", fontweight="bold"
    )
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(years + [tot])
    ax.set_xticklabels([str(y) for y in years] + ["Total"])
    ax.set_title("Discounted NPV contribution per stage", loc="left")
    ax.set_ylabel("Discounted NPV / M€")
    ax.set_xlabel("Year")
    ax.tick_params(length=3, colors="#444")
    ax.margins(x=0.04)
    ax.set_ylim(cum * 1.10, 0.3)
    fig.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, ax


def plot_co2_compliance(results: Dict[str, Any], output_path: Optional[Path] = None):
    """Plot realized CO2 per stage in t next to the stage limit where one is set."""
    years = _years(results)
    act = [(v or 0) / 1000 for v in _series(results, "co2_sim_kg")]
    lim = [None if v is None else v / 1000 for v in _series(results, "co2_limit_kg")]
    dx = years[1] - years[0] if len(years) > 1 else 5
    w = dx * 0.36
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.4))
    b1 = ax.bar([y - w / 2 for y in years], act, width=w, color=INK, edgecolor="white", linewidth=0.6)
    xs = [y + w / 2 for y, limit in zip(years, lim) if limit is not None]
    ls = [limit for limit in lim if limit is not None]
    b2 = ax.bar(xs, ls, width=w, facecolor="none", edgecolor=OLIVE, linewidth=1.4)
    _finalize(ax, years, "CO₂ against the stage limit", "CO₂ per period / t")
    ax.set_ylim(bottom=0)
    _legend_below(fig, [b1, b2], ["Realised", "Stage limit"], 2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, ax


def plot_technology_cost_decline(years: List[int], output_path: Optional[Path] = None):
    """Plot an illustrative PV and storage cost decline over the given years."""
    years = sorted(int(y) for y in years)
    y0 = years[0]
    pv = [1.0 * (0.972 ** (y - y0)) for y in years]
    ess = [0.5 * (0.975 ** (y - y0)) for y in years]
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.4))
    (l1,) = ax.plot(years, pv, marker="o", color=ORANGE, mec="white", mew=0.8, clip_on=False)
    (l2,) = ax.plot(years, ess, marker="s", color=BLUE, mec="white", mew=0.8, clip_on=False)
    ax.text(
        0.985,
        0.94,
        "illustrative shape — values TODO(param)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FS_ANN,
        color=MUTE,
        style="italic",
    )
    _finalize(ax, years, "Assumed technology cost decline (input)", "Specific cost / (€/W, €/Wh)")
    ax.set_ylim(bottom=0)
    _legend_below(fig, [l1, l2], ["PV (€/W)", "Storage (€/Wh)"], 2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, ax


def plot_fleet_growth(results: Dict[str, Any], output_path: Optional[Path] = None):
    """Plot electrified trucks per stage, with the highest count and the fleet size as reference lines."""
    years = _years(results)
    bet = [results[str(y)].get("fleet_electrified") for y in years]
    total = next((results[str(y)].get("fleet_size") for y in years if results[str(y)].get("fleet_size")), None)
    ceiling = max((v for v in bet if v is not None), default=None)
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.2))
    ax.plot(years, bet, marker="o", color=GREEN, mec="white", mew=0.8, clip_on=False, zorder=3)
    if bet and bet[-1] is not None:
        _endbox(ax, years[-1], bet[-1], f"{bet[-1]}", GREEN, filled=True)
    if ceiling is not None:
        ax.axhline(ceiling, ls="--", lw=0.9, color=REF)
        ax.annotate(
            f"depot-chargeable ({ceiling})",
            xy=(years[0], ceiling),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=FS_ANN,
            color=MUTE,
        )
    if total:
        ax.axhline(total, ls=":", lw=0.9, color=REF)
        ax.annotate(
            f"fleet ({total})",
            xy=(years[0], total),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=FS_ANN,
            color=MUTE,
        )
        ax.set_ylim(0, total * 1.12)
    _finalize(ax, years, "Fleet electrification", "Fleet electrified / trucks")
    fig.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {_shown(output_path)}")
    return fig, ax


# ---------------- sensitivity trajectory grid ----------------
SENS_ROWS = ["Grid Tariff", "PV Capex", "ESS Capex", "WACC"]
SENS_UNIT = {"Grid Tariff": "€/MWh", "PV Capex": "€/kWp", "ESS Capex": "€/kWh", "WACC": "%/a"}
SENS_TOKENS = {"grid_tariff": "Grid Tariff", "pv_capex": "PV Capex", "ess_capex": "ESS Capex", "wacc": "WACC"}
COMP_COLS = ["Grid", "ESS", "PV"]
COMP_TITLE = {"Grid": "Grid / kW", "ESS": "ESS / kWh", "PV": "PV / kWp"}
COMP_FIELD = {"Grid": "grid_size_g2s", "ESS": "ess_size_total", "PV": "pv_size_total"}
SCEN_COLOR = {"low": OLIVE, "base": BLUE, "high": HIGH}
SENS_VARIANTS = ["low_no", "low_co", "base_no", "base_co", "high_no", "high_co"]
YEARS_REF = [2025, 2030, 2035, 2040, 2045, 2050]
_SKIP_RUN = ("prototype", "regression", "smoke", "backup", "search", "timing", "detached", "_logs")


def _variant_style(v):
    scen = v.split("_")[0]
    co = v.endswith("_co")
    return SCEN_COLOR[scen], (":" if co else "-"), ("s" if co else "o"), (not co)


def collect_sensitivity_data(runs_dir) -> dict:
    """Scan a runs/ directory and bin each run into the sensitivity grid by name and
    CO2 status. A base run (no sweep token) is placed in every row; sweep runs go to
    their row. Missing variants stay absent so the panel renders empty."""
    runs_dir = Path(runs_dir)
    data = {s: {c: {} for c in COMP_COLS} for s in SENS_ROWS}
    if not runs_dir.is_dir():
        return data
    for rd in sorted(runs_dir.iterdir()):
        if not rd.is_dir():
            continue
        name = rd.name.lower()
        if any(tok in name for tok in _SKIP_RUN):
            continue
        jf = rd / "multi_stage_results.json"
        if not jf.exists():
            continue
        try:
            res = json.load(open(jf))
        except Exception:
            continue
        yrs = sorted(int(y) for y in res)
        if "noco2" in name or "no_co2" in name:
            co = "no"
        elif "co2" in name:
            co = "co"
        else:
            co = "co" if any(res[str(y)].get("co2_limit_kg") is not None for y in yrs) else "no"
        scen = "low" if "low" in name else "high" if "high" in name else "base"
        sens = next((SENS_TOKENS[t] for t in SENS_TOKENS if t in name), None)
        variant = f"{scen}_{co}"
        rows = SENS_ROWS if sens is None else [sens]
        for comp in COMP_COLS:
            series = [
                None if res.get(str(y), {}).get(COMP_FIELD[comp]) is None else res[str(y)][COMP_FIELD[comp]] / 1000
                for y in YEARS_REF
            ]
            if all(v is None for v in series):
                continue
            for row in rows:
                data[row][comp].setdefault(variant, series)
    return data


def plot_sensitivity_trajectories(data: dict, output_path: Optional[Path] = None):
    """4x3 grid: rows = swept parameter, columns = component. Empty-safe: panels with
    no data show 'awaiting runs'. Solid = without CO2, dotted = with CO2."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(SENS_ROWS), len(COMP_COLS), figsize=(7.4, 8.6), sharex=True)
    for r, sens in enumerate(SENS_ROWS):
        for c, comp in enumerate(COMP_COLS):
            ax = axes[r][c]
            panel = (data.get(sens, {}) or {}).get(comp, {}) or {}
            ends = []
            for v in SENS_VARIANTS:
                ys = panel.get(v)
                if not ys or all(y is None for y in ys):
                    continue
                color, ls, mk, filled = _variant_style(v)
                xs = [y for y, val in zip(YEARS_REF, ys) if val is not None]
                yy = [val for val in ys if val is not None]
                ax.plot(
                    xs, yy, color=color, ls=ls, lw=1.6, marker=mk, ms=4, mec="white", mew=0.6, clip_on=False, zorder=3
                )
                ends.append((yy[-1], color, filled))
            ax.set_xlim(2023, 2058)
            if ends:
                ymin, ymax = ax.get_ylim()
                span = (ymax - ymin) or 1
                gap = span * 0.11
                last = -1e9
                for yval, color, filled in sorted(ends, key=lambda e: e[0]):
                    ty = max(yval, last + gap)
                    last = ty
                    ax.annotate(
                        f"{yval:,.0f}",
                        xy=(2050, yval),
                        xytext=(2052.5, ty),
                        textcoords="data",
                        fontsize=7.5,
                        ha="left",
                        va="center",
                        color=("white" if filled else color),
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.22", fc=(color if filled else "white"), ec=color, lw=0.9),
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.5, shrinkA=0, shrinkB=1),
                        zorder=4,
                        annotation_clip=False,
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "awaiting runs",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=REF,
                    style="italic",
                )
            ax.set_ylim(bottom=0)
            ax.set_xticks(YEARS_REF)
            ax.tick_params(length=3, labelsize=7, colors="#444", labelrotation=30)
            ax.grid(True, axis="both", ls=":", lw=0.5, color="#E6E6E6")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(COMP_TITLE[comp], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{sens} / ({SENS_UNIT[sens]})", fontsize=9)
            if r == len(SENS_ROWS) - 1:
                ax.set_xlabel("Year", fontsize=9)
    ls_h = [
        Line2D([0], [0], color="#444", ls="-", marker="o", ms=4, mec="white", label="without CO₂"),
        Line2D([0], [0], color="#444", ls=":", marker="s", ms=4, mec="white", label="with CO₂"),
    ]
    sc_h = [
        Patch(facecolor=OLIVE, label="Low"),
        Patch(facecolor=BLUE, label="Base"),
        Patch(facecolor=HIGH, label="High"),
    ]
    leg1 = fig.legend(
        handles=ls_h,
        loc="lower center",
        bbox_to_anchor=(0.30, -0.02),
        ncol=2,
        frameon=False,
        title="Line style",
        title_fontsize=9,
    )
    fig.legend(
        handles=sc_h,
        loc="lower center",
        bbox_to_anchor=(0.70, -0.02),
        ncol=3,
        frameon=False,
        title="Scenario",
        title_fontsize=9,
    )
    fig.add_artist(leg1)
    fig.suptitle(
        "Sensitivity of component sizing (rows = swept parameter, columns = component)",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
        print(f"Saved: {_shown(output_path)}")
    return fig, axes


# ---------------- driver ----------------
def generate_all_plots(
    output_dir: Path,
    plot_dir: Optional[Path] = None,
    png: bool = False,
    pdf: bool = True,
    latex: bool = False,
    svg: bool = True,
):
    """Write all run figures of an output folder in the chosen formats, SVG if none is chosen.

    Also tries the cross-run sensitivity grid and prints a note when it cannot be built.
    """
    output_dir = Path(output_dir)
    timeline, results = load_results(output_dir)
    if plot_dir is None:
        plot_dir = output_dir / "figures"
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(exist_ok=True)
    formats = []
    if svg:
        formats.append("svg")
    if pdf:
        formats.append("pdf")
    if png:
        formats.append("png")
    if not formats:
        formats = ["svg"]
    years = _years(results)

    plot_specs = [
        ("electrification_pathway", lambda p: plot_electrification_pathway(results, p)),
        ("investment_timeline", lambda p: plot_investment_timeline(timeline, p)),
        ("cumulative_capacity", lambda p: plot_cumulative_capacity(timeline, p)),
        ("cost_breakdown", lambda p: plot_cost_breakdown(timeline, results, p)),
        ("npv_waterfall", lambda p: plot_npv_waterfall(timeline, results, p)),
        ("co2_compliance", lambda p: plot_co2_compliance(results, p)),
        ("cost_decline", lambda p: plot_technology_cost_decline(years, p)),
        ("fleet_growth", lambda p: plot_fleet_growth(results, p)),
    ]
    print(f"Generating plots in: {_shown(plot_dir)}\nFormats: {', '.join(formats)}")
    count = 0
    for name, fn in plot_specs:
        for fmt in formats:
            fn(plot_dir / f"{name}.{fmt}")
            plt.close("all")
            count += 1
    # cross-run sensitivity grid (fills as sweep runs complete)
    try:
        sdata = collect_sensitivity_data(output_dir.parent)
        for fmt in formats:
            plot_sensitivity_trajectories(sdata, plot_dir / f"sensitivity_trajectories.{fmt}")
            plt.close("all")
            count += 1
    except Exception as exc:  # noqa: BLE001
        print(f"  ⚠️  sensitivity grid not generated: {exc}")
    print(f"\n✅ Generated {count} plots in {_shown(plot_dir)}")


def main():
    """Command line entry point: write the figures of one run output folder."""
    ap = argparse.ArgumentParser(description="Generate TANDEM paper-grade figures")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--plot-dir", type=Path, default=None)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--svg", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not any([args.png, args.pdf, args.svg, args.all]):
        args.svg = args.pdf = True
    if args.all:
        args.png = args.pdf = args.svg = True
    generate_all_plots(args.output_dir, args.plot_dir, png=args.png, pdf=args.pdf, svg=args.svg)


if __name__ == "__main__":
    main()
