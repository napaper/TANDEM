"""
Run comparison visualizations for TANDEM multi-stage optimization.

Generates thesis-quality plots comparing:
- Base case vs sensitivity pairs (pairwise)
- All runs overview (tornado, summary)
- Investment trajectory comparisons

Usage:
    python -m tandem.plan.compare runs/depot_b/base runs/depot_b/sensitivity -o runs/depot_b/comparison
    python -m tandem.plan.compare runs/depot_b/base runs/depot_b/sensitivity/co2_low \\
        runs/depot_b/sensitivity/co2_high --pair
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse

from tandem.plan.theme import (
    COLORS,
    PARAM_COLORS,
    PARAM_DISPLAY,
    SCENARIO_COLORS,
    FIG_WIDTH_FULL,
    FIG_WIDTH_NARROW,
    apply_theme,
    save_fig,
)

apply_theme()


def load_run_results(run_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """Load results from a single run directory."""
    timeline_path = run_dir / "investment_timeline.csv"
    results_path = run_dir / "multi_stage_results.json"

    if not timeline_path.exists() or not results_path.exists():
        raise FileNotFoundError(f"Results not found in {run_dir}")

    timeline = pd.read_csv(timeline_path)
    with open(results_path) as f:
        results = json.load(f)

    return timeline, results


def load_all_sensitivity_runs(
    base_dir: Path, sensitivity_dir: Path, prefix: str = ""
) -> Dict[str, Tuple[pd.DataFrame, Dict]]:
    """Load base case and all sensitivity runs.

    Args:
        prefix: Strip this prefix from directory names (e.g. 'depot_b_').
                If empty, auto-detected from base_dir name.
    """
    runs = {}
    base_dir = base_dir.resolve()

    # Auto-detect prefix: if base_dir is "depot_b_base", prefix is "depot_b_"
    if not prefix:
        base_name = base_dir.name
        if base_name.endswith("_base"):
            prefix = base_name[:-4]  # "depot_b_base" -> "depot_b_"

    # Load base case
    runs["base"] = load_run_results(base_dir)

    # Load sensitivity runs
    for case_dir in sensitivity_dir.iterdir():
        if not case_dir.is_dir() or case_dir.name.startswith("."):
            continue
        if case_dir.resolve() == base_dir:
            continue

        name = case_dir.name
        if prefix and name.startswith(prefix):
            name = name[len(prefix) :]
        if not name or name == "base":
            continue

        try:
            runs[name] = load_run_results(case_dir)
        except FileNotFoundError:
            print(f"  Skipping {case_dir.name} (no results)")

    return runs


def extract_summary_metrics(timeline: pd.DataFrame, results: Dict) -> Dict:
    """Extract key summary metrics from run results."""
    years = sorted([int(y) for y in results.keys()])
    final_year = str(max(years))

    return {
        "npv_total": sum(results[str(y)].get("npv", 0) for y in years),
        "capex_total": sum(results[str(y)].get("capex_prj", 0) for y in years),
        "opex_total": sum(results[str(y)].get("opex_prj", 0) for y in years),
        "pv_final_kw": results[final_year].get("pv_size_total", 0) / 1000,
        "ess_final_kwh": results[final_year].get("ess_size_total", 0) / 1000,
        "grid_final_kw": results[final_year].get("grid_size_total", 0) / 1000,
        "co2_total_kg": sum(results[str(y)].get("co2_sim_kg", 0) or 0 for y in years),
        "fleet_electrified_final": results[final_year].get("fleet_electrified", 0),
        "years": years,
    }


# =============================================================================
# TORNADO DIAGRAMS
# =============================================================================


def plot_tornado_npv(runs: Dict, output_path: Optional[Path] = None):
    """
    Tornado diagram showing NPV sensitivity to each parameter.

    Horizontal bars showing deviation from base case NPV.
    Sorted by total swing (most impactful at top).
    """
    base_timeline, base_results = runs["base"]
    base_metrics = extract_summary_metrics(base_timeline, base_results)
    base_npv = base_metrics["npv_total"]

    # Group sensitivity runs by parameter
    params = {}
    for name, (timeline, results) in runs.items():
        if name == "base":
            continue
        # Parse parameter name: e.g., 'co2_low' -> param='co2', variant='low'
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in ("low", "high"):
            param, variant = parts
            if param not in params:
                params[param] = {}
            metrics = extract_summary_metrics(timeline, results)
            params[param][variant] = metrics["npv_total"]

    # Calculate deviations and sort by swing
    data = []
    for param, variants in params.items():
        low_npv = variants.get("low", base_npv)
        high_npv = variants.get("high", base_npv)
        swing = abs(high_npv - low_npv)
        data.append(
            {
                "param": param,
                "display": PARAM_DISPLAY.get(param, param),
                "low_dev": (low_npv - base_npv) / 1e6,
                "high_dev": (high_npv - base_npv) / 1e6,
                "swing": swing / 1e6,
            }
        )

    df = pd.DataFrame(data).sort_values("swing", ascending=True)  # Ascending for bottom-to-top

    # Plot
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 0.8 * len(df) + 1.5))

    y_pos = np.arange(len(df))

    ax.barh(y_pos - 0.15, df["low_dev"], height=0.3, label="Low", color=COLORS["low"], edgecolor="white", linewidth=0.5)
    ax.barh(
        y_pos + 0.15, df["high_dev"], height=0.3, label="High", color=COLORS["high"], edgecolor="white", linewidth=0.5
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["display"])
    ax.set_xlabel("Change in Total NPV from Base Case (M€)")
    # title removed — LaTeX caption provides the title
    ax.axvline(x=0, color="black", linewidth=1)
    ax.legend(loc="lower right", framealpha=0.9)

    # Value labels
    for i, row in df.reset_index(drop=True).iterrows():
        if abs(row["low_dev"]) > 0.01:
            ha = "right" if row["low_dev"] < 0 else "left"
            offset = -5 if row["low_dev"] < 0 else 5
            ax.annotate(
                f"{row['low_dev']:+.2f}",
                (row["low_dev"], i - 0.15),
                ha=ha,
                va="center",
                fontsize=9,
                xytext=(offset, 0),
                textcoords="offset points",
            )
        if abs(row["high_dev"]) > 0.01:
            ha = "right" if row["high_dev"] < 0 else "left"
            offset = -5 if row["high_dev"] < 0 else 5
            ax.annotate(
                f"{row['high_dev']:+.2f}",
                (row["high_dev"], i + 0.15),
                ha=ha,
                va="center",
                fontsize=9,
                xytext=(offset, 0),
                textcoords="offset points",
            )

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    return fig, ax


def plot_tornado_capex(runs: Dict, output_path: Optional[Path] = None):
    """Tornado diagram for total CAPEX sensitivity."""
    base_timeline, base_results = runs["base"]
    base_metrics = extract_summary_metrics(base_timeline, base_results)
    base_capex = base_metrics["capex_total"]

    params = {}
    for name, (timeline, results) in runs.items():
        if name == "base":
            continue
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in ("low", "high"):
            param, variant = parts
            if param not in params:
                params[param] = {}
            metrics = extract_summary_metrics(timeline, results)
            params[param][variant] = metrics["capex_total"]

    data = []
    for param, variants in params.items():
        low_val = variants.get("low", base_capex)
        high_val = variants.get("high", base_capex)
        swing = abs(high_val - low_val)
        data.append(
            {
                "param": param,
                "display": PARAM_DISPLAY.get(param, param),
                "low_dev": (low_val - base_capex) / 1e6,
                "high_dev": (high_val - base_capex) / 1e6,
                "swing": swing / 1e6,
            }
        )

    df = pd.DataFrame(data).sort_values("swing", ascending=True)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 0.8 * len(df) + 1.5))

    y_pos = np.arange(len(df))

    ax.barh(y_pos - 0.15, df["low_dev"], height=0.3, label="Low", color=COLORS["low"], edgecolor="white", linewidth=0.5)
    ax.barh(
        y_pos + 0.15, df["high_dev"], height=0.3, label="High", color=COLORS["high"], edgecolor="white", linewidth=0.5
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["display"])
    ax.set_xlabel("Change in Total CAPEX from Base Case (M€)")
    # title removed — LaTeX caption provides the title
    ax.axvline(x=0, color="black", linewidth=1)
    ax.legend(loc="lower right", framealpha=0.9)

    # Value labels inside bars
    for i, row in df.reset_index(drop=True).iterrows():
        for val, y_off in [(row["low_dev"], -0.15), (row["high_dev"], 0.15)]:
            if abs(val) > 0.005:
                ha = "right" if val < 0 else "left"
                offset = -4 if val < 0 else 4
                ax.annotate(
                    f"{val:+.2f}",
                    (val, i + y_off),
                    ha=ha,
                    va="center",
                    fontsize=9,
                    xytext=(offset, 0),
                    textcoords="offset points",
                )

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    return fig, ax


# =============================================================================
# INVESTMENT TRAJECTORY COMPARISONS
# =============================================================================


def _sensitivity_sort_key(name: str) -> Tuple[int, str, int]:
    """Sort key for sensitivity runs: base first, then by parameter (high before low)."""
    if name == "base":
        return (0, "", 0)
    parts = name.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in ("low", "high"):
        param = parts[0]
        variant_order = 0 if parts[1] == "high" else 1
        return (1, param, variant_order)
    return (2, name, 0)


def _annotate_final_values(ax, lines_data: List[Tuple[float, float, str]], unit: str, fontsize: int = 9):
    """Annotate final-stage values, offsetting to reduce overlap.

    When more than 5 labels would overlap, only the base, min, and max
    values are annotated to keep the plot readable.

    Args:
        lines_data: list of (x_final, y_final, formatted_label) tuples.
        unit: unit string appended to label.
    """
    if not lines_data:
        return

    # Sort by y to detect overlaps and offset
    sorted_pts = sorted(lines_data, key=lambda t: t[1])
    y_range = ax.get_ylim()
    x_range = ax.get_xlim()

    # If many labels would crowd (>5), keep only base + min + max
    if len(sorted_pts) > 5:
        y_vals = [t[1] for t in sorted_pts]
        spread = max(y_vals) - min(y_vals)
        per_label = spread / (len(sorted_pts) - 1) if len(sorted_pts) > 1 else spread
        min_gap_needed = (y_range[1] - y_range[0]) * 0.045
        if per_label < min_gap_needed:
            # Keep min, max, and any entry whose label starts with a digit (base)
            keep = {0, len(sorted_pts) - 1}  # min and max by y
            # Find base entry (try numeric-only labels or 'Base')
            for i, (_, _, lbl) in enumerate(sorted_pts):
                # base typically has no parenthetical like "(high)"/"(low)"
                if "(" not in lbl:
                    keep.add(i)
                    break
            sorted_pts = [sorted_pts[i] for i in sorted(keep)]

    min_gap = (y_range[1] - y_range[0]) * 0.045  # 4.5% of axis range
    x_offset = (x_range[1] - x_range[0]) * 0.02

    placed_y = []
    for x, y, label in sorted_pts:
        adjusted_y = y
        for py in placed_y:
            if abs(adjusted_y - py) < min_gap:
                adjusted_y = py + min_gap
        placed_y.append(adjusted_y)
        txt = f"{label} {unit}"
        ax.annotate(
            txt,
            xy=(x, y),
            xytext=(x + x_offset, adjusted_y),
            textcoords="data",
            fontsize=fontsize,
            va="center",
            ha="left",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.4, alpha=0.6)
            if abs(adjusted_y - y) > min_gap * 0.2
            else None,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )


def plot_trajectory_comparison(runs: Dict, metric: str, output_path: Optional[Path] = None, absolute: bool = True):
    """
    Line plot comparing investment trajectories across all runs.

    Each parameter gets a unique color. High = solid, Low = dashed.
    Legend sorted: base first, then grouped by parameter (high before low).
    Final-stage values annotated on the plot.
    """
    metric_cols = {
        "pv": ("pv_total_kw", "PV Capacity", "kWp"),
        "ess": ("ess_total_kwh", "ESS Capacity", "kWh"),
        "grid": ("grid_total_kw", "Grid Capacity", "kW"),
    }

    col, title, unit = metric_cols[metric]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 4))

    base_timeline, base_results = runs["base"]
    years = base_timeline["year"].values
    base_values = get_trajectory_values(base_timeline, base_results, col)
    base_final = base_values[-1] if base_values[-1] != 0 else 1

    # Sort runs for consistent legend order
    sorted_names = sorted(runs.keys(), key=_sensitivity_sort_key)

    # Collect (handle, label) for sorted legend and final-value annotations
    handles_labels = []
    annotations = []  # (x, y, formatted_value)

    for name in sorted_names:
        timeline, results = runs[name]
        values = get_trajectory_values(timeline, results, col)
        # Skip runs with mismatched stage count (e.g. single-stage runs)
        if len(values) != len(years):
            continue
        plot_values = values if absolute else values / base_final * 100

        if name == "base":
            (line,) = ax.plot(
                years, plot_values, "o-", color=COLORS["base"], linewidth=2.5, markersize=7, label="Base", zorder=10
            )
            handles_labels.append((line, "Base"))
            final_val = plot_values[-1]
            fmt_val = f"{final_val:.0f}" if absolute else f"{final_val:.1f}"
            annotations.append((years[-1], final_val, fmt_val))
        else:
            parts = name.rsplit("_", 1)
            param = parts[0] if len(parts) == 2 and parts[1] in ("low", "high") else name
            variant = parts[1] if len(parts) == 2 and parts[1] in ("low", "high") else ""

            color = PARAM_COLORS.get(param, COLORS["gray"])
            linestyle = "-" if variant == "high" else "--"
            marker = "o" if variant == "high" else "s"

            display = PARAM_DISPLAY.get(param, param)
            label = f"{display} ({variant})" if variant else display

            (line,) = ax.plot(
                years,
                plot_values,
                marker=marker,
                linestyle=linestyle,
                color=color,
                linewidth=1.8,
                markersize=5,
                label=label,
            )
            handles_labels.append((line, label))

            final_val = plot_values[-1]
            fmt_val = f"{final_val:.0f}" if absolute else f"{final_val:.1f}"
            annotations.append((years[-1], final_val, fmt_val))

    ax.set_xlabel("Year")
    if absolute:
        ax.set_ylabel(f"{title} ({unit})")
    else:
        ax.set_ylabel(f"{title} (% of Base 2050)")
    # title removed — LaTeX caption provides the title
    ax.set_ylim(bottom=0)
    ax.set_xticks(years)

    # Sorted legend
    ax.legend(
        [h for h, _ in handles_labels],
        [label for _, label in handles_labels],
        loc="upper left",
        framealpha=0.9,
        fontsize=9,
    )

    # Final-stage annotations — extend x-axis so labels have room
    x_span = years[-1] - years[0]
    ax.set_xlim(years[0] - x_span * 0.02, years[-1] + x_span * 0.22)
    _annotate_final_values(ax, annotations, unit if absolute else "%")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    return fig, ax


def get_trajectory_values(timeline: pd.DataFrame, results: Dict, col: str) -> np.ndarray:
    """Extract trajectory values, falling back to results JSON if column missing from timeline."""
    if col in timeline.columns:
        return timeline[col].values

    # Fallback: extract from results JSON (values stored in W/Wh, convert to kW/kWh)
    years = sorted([int(y) for y in results.keys()])
    json_key_map = {
        "pv_total_kw": "pv_size_total",
        "ess_total_kwh": "ess_size_total",
        "grid_total_kw": "grid_size_total",
    }
    json_key = json_key_map.get(col, col)
    raw = np.array([results[str(y)].get(json_key, 0) or 0 for y in years])
    # JSON stores W/Wh; column names expect kW/kWh
    if col.endswith(("_kw", "_kwh")):
        raw = raw / 1000.0
    return raw


def plot_pairwise_trajectory(
    base_run: Tuple, low_run: Tuple, high_run: Tuple, param_name: str, output_path: Optional[Path] = None
):
    """
    Three-line plot: Base vs Low vs High for a single sensitivity parameter.
    Shows PV, ESS, Grid in subplots.
    """
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_FULL, 3.5))

    metrics = [
        ("pv_total_kw", "PV Capacity (kWp)", COLORS["pv"]),
        ("ess_total_kwh", "ESS Capacity (kWh)", COLORS["ess"]),
        ("grid_total_kw", "Grid Capacity (kW)", COLORS["grid"]),
    ]

    base_timeline, base_results = base_run
    low_timeline, low_results = low_run
    high_timeline, high_results = high_run
    years = base_timeline["year"].values

    units = ["kWp", "kWh", "kW"]
    for ax, (col, ylabel, _), u in zip(axes, metrics, units):
        base_vals = get_trajectory_values(base_timeline, base_results, col)
        low_vals = get_trajectory_values(low_timeline, low_results, col)
        high_vals = get_trajectory_values(high_timeline, high_results, col)

        ax.plot(years, base_vals, "o-", color=COLORS["base"], linewidth=2, markersize=7, label="Base")
        ax.plot(years, low_vals, "s--", color=COLORS["low"], linewidth=1.5, markersize=5, label="Low")
        ax.plot(years, high_vals, "^--", color=COLORS["high"], linewidth=1.5, markersize=5, label="High")

        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_xticks(years)
        ax.legend(loc="upper left", fontsize=9)

        # Extend x-axis for label room
        x_span = years[-1] - years[0]
        ax.set_xlim(years[0] - x_span * 0.02, years[-1] + x_span * 0.22)

        # Final-stage annotations
        _annotate_final_values(
            ax,
            [
                (years[-1], base_vals[-1], f"{base_vals[-1]:.0f}"),
                (years[-1], low_vals[-1], f"{low_vals[-1]:.0f}"),
                (years[-1], high_vals[-1], f"{high_vals[-1]:.0f}"),
            ],
            u,
        )

    # No suptitle: the LaTeX caption gives the title.

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    return fig, axes


def plot_pairwise_trajectory_percent(
    base_run: Tuple, low_run: Tuple, high_run: Tuple, param_name: str, output_path: Optional[Path] = None
):
    """Same as pairwise_trajectory but showing % of base final value."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_FULL, 3.5))

    metrics = [
        ("pv_total_kw", "PV (% of Base 2050)", COLORS["pv"]),
        ("ess_total_kwh", "ESS (% of Base 2050)", COLORS["ess"]),
        ("grid_total_kw", "Grid (% of Base 2050)", COLORS["grid"]),
    ]

    base_timeline, base_results = base_run
    low_timeline, low_results = low_run
    high_timeline, high_results = high_run
    years = base_timeline["year"].values

    for ax, (col, ylabel, _) in zip(axes, metrics):
        base_vals = get_trajectory_values(base_timeline, base_results, col)
        low_vals = get_trajectory_values(low_timeline, low_results, col)
        high_vals = get_trajectory_values(high_timeline, high_results, col)

        base_final = base_vals[-1] if base_vals[-1] != 0 else 1

        bv = base_vals / base_final * 100
        lv = low_vals / base_final * 100
        hv = high_vals / base_final * 100

        ax.plot(years, bv, "o-", color=COLORS["base"], linewidth=2, markersize=7, label="Base")
        ax.plot(years, lv, "s--", color=COLORS["low"], linewidth=1.5, markersize=5, label="Low")
        ax.plot(years, hv, "^--", color=COLORS["high"], linewidth=1.5, markersize=5, label="High")

        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_xticks(years)
        ax.axhline(y=100, color="gray", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=9)

        # Extend x-axis for label room
        x_span = years[-1] - years[0]
        ax.set_xlim(years[0] - x_span * 0.02, years[-1] + x_span * 0.22)

        # Final-stage annotations
        _annotate_final_values(
            ax,
            [
                (years[-1], bv[-1], f"{bv[-1]:.1f}"),
                (years[-1], lv[-1], f"{lv[-1]:.1f}"),
                (years[-1], hv[-1], f"{hv[-1]:.1f}"),
            ],
            "%",
        )

    # No suptitle: the LaTeX caption gives the title.

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Saved: {output_path}")
    return fig, axes


# =============================================================================
# SUMMARY TABLE
# =============================================================================


def generate_summary_table(runs: Dict, output_path: Optional[Path] = None) -> pd.DataFrame:
    """Generate summary table of all runs."""
    rows = []

    for name, (timeline, results) in runs.items():
        metrics = extract_summary_metrics(timeline, results)
        rows.append(
            {
                "Run": name,
                "NPV Total (M€)": metrics["npv_total"] / 1e6,
                "CAPEX Total (M€)": metrics["capex_total"] / 1e6,
                "PV 2050 (kWp)": metrics["pv_final_kw"],
                "ESS 2050 (kWh)": metrics["ess_final_kwh"],
                "Grid 2050 (kW)": metrics["grid_final_kw"],
                "CO₂ Total (t)": metrics["co2_total_kg"] / 1000,
            }
        )

    df = pd.DataFrame(rows)

    if output_path:
        df.to_csv(output_path, index=False, float_format="%.2f")
        print(f"Saved: {output_path}")

    return df


# =============================================================================
# MULTI-METRIC TORNADO (2×2)
# =============================================================================


def _tornado_subplot(ax, runs: Dict, metric_extractor, label: str, unit: str):
    """Render a single tornado subplot for a given metric."""
    base_timeline, base_results = runs["base"]
    base_metrics = extract_summary_metrics(base_timeline, base_results)
    base_val = metric_extractor(base_metrics)

    params = {}
    for name, (timeline, results) in runs.items():
        if name == "base":
            continue
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in ("low", "high"):
            param, variant = parts
            if param not in params:
                params[param] = {}
            metrics = extract_summary_metrics(timeline, results)
            params[param][variant] = metric_extractor(metrics)

    data = []
    for param, variants in params.items():
        low_val = variants.get("low", base_val)
        high_val = variants.get("high", base_val)
        swing = abs(high_val - low_val)
        data.append(
            {
                "display": PARAM_DISPLAY.get(param, param),
                "low_dev": low_val - base_val,
                "high_dev": high_val - base_val,
                "swing": swing,
            }
        )

    if not data:
        # title removed — LaTeX caption provides the title
        return

    df = pd.DataFrame(data).sort_values("swing", ascending=True)
    y_pos = np.arange(len(df))

    ax.barh(y_pos - 0.15, df["low_dev"], height=0.3, label="Low", color=COLORS["low"], edgecolor="white", linewidth=0.5)
    ax.barh(
        y_pos + 0.15, df["high_dev"], height=0.3, label="High", color=COLORS["high"], edgecolor="white", linewidth=0.5
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["display"])
    ax.set_xlabel(f"Δ {unit} (base: {base_val:.1f} {unit})")
    ax.axvline(x=0, color="black", linewidth=0.8)

    for i, row in df.reset_index(drop=True).iterrows():
        for val, y_off in [(row["low_dev"], -0.15), (row["high_dev"], 0.15)]:
            if abs(val) > 0.01:
                ha = "right" if val < 0 else "left"
                offset = -4 if val < 0 else 4
                ax.annotate(
                    f"{val:+.1f}",
                    (val, i + y_off),
                    ha=ha,
                    va="center",
                    fontsize=9,
                    xytext=(offset, 0),
                    textcoords="offset points",
                )


def plot_tornado_multi(runs: Dict, output_path: Optional[Path] = None):
    """2×2 tornado diagram: NPV, CAPEX, PV 2050, CO₂ total."""
    specs = [
        (lambda m: m["npv_total"] / 1e6, "NPV Total", "M€"),
        (lambda m: m["capex_total"] / 1e6, "CAPEX Total", "M€"),
        (lambda m: m["pv_final_kw"], "PV Capacity 2050", "kW"),
        (lambda m: m["co2_total_kg"] / 1000, "CO₂ Total", "t"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_FULL, 5.5))
    for ax, (extractor, label, unit) in zip(axes.flat, specs):
        _tornado_subplot(ax, runs, extractor, label, unit)

    axes[0, 1].legend(loc="lower right", fontsize=9, framealpha=0.9)
    # suptitle removed — LaTeX caption provides the title
    plt.tight_layout()

    if output_path:
        save_fig(fig, output_path)
    return fig, axes


def plot_tornado_dual(runs_co2: Dict, runs_noco2: Dict, output_path: Optional[Path] = None):
    """Side-by-side NPV tornado: CO₂-constrained vs unconstrained.

    Key thesis figure showing how CO₂ regulation masks economic sensitivities.
    Uses sharey=True so both panels share the same parameter axis.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH_NARROW, 4), sharey=True)

    _tornado_subplot(ax1, runs_co2, lambda m: m["npv_total"] / 1e6, "NPV — With CO₂ Constraint", "M€")
    _tornado_subplot(ax2, runs_noco2, lambda m: m["npv_total"] / 1e6, "NPV — Without CO₂ Constraint", "M€")

    # Legend below the plot to avoid overlapping bars
    handles, labels = ax1.get_legend_handles_labels()
    ax1.get_legend().remove() if ax1.get_legend() else None
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

    # suptitle removed — LaTeX caption provides the title
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    if output_path:
        save_fig(fig, output_path)
    return fig, (ax1, ax2)


def _tornado_row(ax, runs_noco2: Dict, runs_co2: Optional[Dict], metric_extractor, unit: str):
    """One tornado subplot, both CO₂ conditions in the same row per parameter.

    Solid fill = without a CO₂ limit, hollow dashed outline = with one. Low is
    always olive, High always orange (validated palette, COLORS['low']/['high']).
    Each bar reports its delta against its own condition's base — the two
    conditions are not assumed to share a base value. A parameter or metric
    with no matching sweep runs is left out rather than invented; a row with
    nothing at all renders "awaiting runs".
    """

    def _base_and_params(runs):
        if not runs or "base" not in runs:
            return None, {}
        base_timeline, base_results = runs["base"]
        base_val = metric_extractor(extract_summary_metrics(base_timeline, base_results))
        params = {}
        for name, (timeline, results) in runs.items():
            if name == "base":
                continue
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in ("low", "high"):
                param, variant = parts
                metrics = extract_summary_metrics(timeline, results)
                params.setdefault(param, {})[variant] = metric_extractor(metrics)
        return base_val, params

    base_no, params_no = _base_and_params(runs_noco2)
    base_co, params_co = _base_and_params(runs_co2)
    all_params = sorted(set(params_no) | set(params_co))

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    if not all_params:
        ax.text(
            0.5,
            0.5,
            "awaiting runs",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color=COLORS.get("ref", "#9AA0A6"),
            style="italic",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    def swing(p):
        vals = []
        for params, base in ((params_no, base_no), (params_co, base_co)):
            v = params.get(p, {})
            if base is not None and "low" in v and "high" in v:
                vals.append(abs(v["high"] - v["low"]))
        return max(vals) if vals else 0

    all_params = sorted(all_params, key=swing)

    y = np.arange(len(all_params))
    h = 0.18
    offsets = {"low_no": -0.27, "high_no": -0.09, "low_co": 0.09, "high_co": 0.27}

    def draw(i, key, val, color):
        yo = offsets[key]
        if key.endswith("_co"):
            ax.barh(y[i] + yo, val, height=h, facecolor="none", edgecolor=color, linewidth=1.3, linestyle="--")
        else:
            ax.barh(y[i] + yo, val, height=h, color=color, edgecolor="white", linewidth=0.5)
        if abs(val) > 1e-6:
            ha = "right" if val < 0 else "left"
            off = -4 if val < 0 else 4
            ax.annotate(
                f"{val:+.1f}",
                (val, y[i] + yo),
                ha=ha,
                va="center",
                fontsize=7.5,
                xytext=(off, 0),
                textcoords="offset points",
                color=color,
            )

    for i, p in enumerate(all_params):
        if base_no is not None:
            v = params_no.get(p, {})
            if "low" in v:
                draw(i, "low_no", v["low"] - base_no, COLORS["low"])
            if "high" in v:
                draw(i, "high_no", v["high"] - base_no, COLORS["high"])
        if base_co is not None:
            v = params_co.get(p, {})
            if "low" in v:
                draw(i, "low_co", v["low"] - base_co, COLORS["low"])
            if "high" in v:
                draw(i, "high_co", v["high"] - base_co, COLORS["high"])

    ax.set_yticks(y)
    ax.set_yticklabels([PARAM_DISPLAY.get(p, p) for p in all_params])
    base_bits = []
    if base_no is not None:
        base_bits.append(f"no CO₂ {base_no:.1f}")
    if base_co is not None:
        base_bits.append(f"CO₂ {base_co:.1f}")
    ax.set_xlabel(f"Δ {unit} (base: {', '.join(base_bits)})")
    ax.axvline(x=0, color="black", linewidth=0.8)


def plot_tornado(runs_noco2: Dict, runs_co2: Optional[Dict] = None, output_path: Optional[Path] = None):
    """Unified 2×2 tornado in house style: NPV total, CAPEX total, fleet
    electrified in the final stage, CO₂ total.

    `runs_noco2` and `runs_co2` are each a 'base' plus '<param>_low'/'<param>_high'
    dict as returned by `load_all_sensitivity_runs`. `runs_co2` is optional —
    without it, every row falls back to the without-CO₂ bars only, still
    leer-tauglich when no sweep runs exist yet at all.
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    specs = [
        (lambda m: m["npv_total"] / 1e6, "NPV total", "M€"),
        (lambda m: m["capex_total"] / 1e6, "CAPEX total", "M€"),
        (lambda m: m["fleet_electrified_final"], "Fleet electrified, final stage", "trucks"),
        (lambda m: m["co2_total_kg"] / 1000, "CO₂ total", "t"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_FULL, 6.2))
    for ax, (extractor, label, unit) in zip(axes.flat, specs):
        ax.set_title(label, fontsize=10, fontweight="bold", loc="left")
        _tornado_row(ax, runs_noco2, runs_co2, extractor, unit)

    handles = [
        Patch(facecolor=COLORS["low"], edgecolor="white", label="Low"),
        Patch(facecolor=COLORS["high"], edgecolor="white", label="High"),
        Line2D([0], [0], color="#444", lw=1.3, label="without CO₂"),
        Line2D([0], [0], color="#444", lw=1.3, ls="--", label="with CO₂"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.06, 1, 1))

    if output_path:
        save_fig(fig, output_path)
    return fig, axes


# =============================================================================
# SCENARIO OVERLAY (2×2)
# =============================================================================


def plot_scenario_overlay(named_runs: Dict[str, Tuple[pd.DataFrame, Dict]], output_path: Optional[Path] = None):
    """
    2×2 subplot comparing multiple scenario runs.
    Subplots: PV capacity, ESS capacity, CO₂ emissions, cumulative NPV.
    """
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_FULL, 5.5))
    ax_pv, ax_ess, ax_co2, ax_cost = axes.flat

    for idx, (name, (timeline, results)) in enumerate(named_runs.items()):
        color = SCENARIO_COLORS[idx % len(SCENARIO_COLORS)]
        years = sorted([int(y) for y in results.keys()])

        # PV capacity (kW)
        pv = [results[str(y)].get("pv_size_total", 0) / 1000 for y in years]
        ax_pv.plot(years, pv, "o-", color=color, linewidth=2, markersize=6, label=name)

        # ESS capacity (kWh)
        ess = [results[str(y)].get("ess_size_total", 0) / 1000 for y in years]
        ax_ess.plot(years, ess, "s-", color=color, linewidth=2, markersize=6, label=name)

        # CO₂ emissions (tons)
        co2 = [((results[str(y)].get("co2_sim_kg", 0) or 0) / 1000) for y in years]
        ax_co2.plot(years, co2, "^-", color=color, linewidth=2, markersize=6, label=name)

        # CO₂ limit (dashed, per-run color — each scenario has its own auto-baseline)
        co2_lim = [(results[str(y)].get("co2_limit_kg") or 0) / 1000 for y in years]
        if any(v > 0 for v in co2_lim):
            ax_co2.plot(years, co2_lim, "--", color=color, linewidth=1.2, alpha=0.6, label=f"{name} (limit)", zorder=0)

        # Cumulative discounted NPV (M€)
        npv_cum = np.cumsum([results[str(y)].get("npv", 0) / 1e6 for y in years])
        ax_cost.plot(years, npv_cum, "D-", color=color, linewidth=2, markersize=6, label=name)

    # Collect final values per subplot for annotations
    scenario_annots = {ax_pv: [], ax_ess: [], ax_co2: [], ax_cost: []}
    for idx, (name, (timeline, results)) in enumerate(named_runs.items()):
        years = sorted([int(y) for y in results.keys()])
        pv_f = results[str(years[-1])].get("pv_size_total", 0) / 1000
        ess_f = results[str(years[-1])].get("ess_size_total", 0) / 1000
        co2_f = (results[str(years[-1])].get("co2_sim_kg", 0) or 0) / 1000
        npv_cum_f = sum(results[str(y)].get("npv", 0) / 1e6 for y in years)
        scenario_annots[ax_pv].append((years[-1], pv_f, f"{pv_f:.0f}"))
        scenario_annots[ax_ess].append((years[-1], ess_f, f"{ess_f:.0f}"))
        scenario_annots[ax_co2].append((years[-1], co2_f, f"{co2_f:.0f}"))
        scenario_annots[ax_cost].append((years[-1], npv_cum_f, f"{npv_cum_f:.1f}"))

    for ax, title, ylabel, u in [
        (ax_pv, "PV Capacity", "kW", "kW"),
        (ax_ess, "ESS Capacity", "kWh", "kWh"),
        (ax_co2, "CO₂ Emissions", "tons", "t"),
        (ax_cost, "Cumulative NPV", "M€", "M€"),
    ]:
        # title removed — LaTeX caption provides the title
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        if ax is not ax_cost:  # NPV can be negative
            ax.set_ylim(bottom=0)
        # Extend x-axis for annotation labels
        xlim = ax.get_xlim()
        x_span = xlim[1] - xlim[0]
        ax.set_xlim(xlim[0], xlim[1] + x_span * 0.18)
        _annotate_final_values(ax, scenario_annots[ax], u)
        # CO2 subplot has 6 legend entries (actual+limit); skip per-subplot legend
        if ax is not ax_co2:
            ax.legend(fontsize=8, framealpha=0.9)

    # CO2 legend below entire figure (actual + limit lines)
    handles, labels = ax_co2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.06))

    # suptitle removed — LaTeX caption provides the title
    plt.tight_layout(rect=[0, 0.08, 1, 1])

    if output_path:
        save_fig(fig, output_path)
    return fig, axes


def plot_scenario_overlay_investment(
    named_runs: Dict[str, Tuple[pd.DataFrame, Dict]], output_path: Optional[Path] = None
):
    """1×2 subplot: PV capacity (left) and ESS capacity (right)."""
    fig, (ax_pv, ax_ess) = plt.subplots(1, 2, figsize=(FIG_WIDTH_FULL, 3.5))

    annots_pv, annots_ess = [], []
    for idx, (name, (timeline, results)) in enumerate(named_runs.items()):
        color = SCENARIO_COLORS[idx % len(SCENARIO_COLORS)]
        years = sorted([int(y) for y in results.keys()])
        pv = [results[str(y)].get("pv_size_total", 0) / 1000 for y in years]
        ess = [results[str(y)].get("ess_size_total", 0) / 1000 for y in years]
        ax_pv.plot(years, pv, "o-", color=color, linewidth=2, markersize=6, label=name)
        ax_ess.plot(years, ess, "s-", color=color, linewidth=2, markersize=6, label=name)
        annots_pv.append((years[-1], pv[-1], f"{pv[-1]:.0f}"))
        annots_ess.append((years[-1], ess[-1], f"{ess[-1]:.0f}"))

    for ax, ylabel, u, annots in [
        (ax_pv, "PV Capacity (kWp)", "kWp", annots_pv),
        (ax_ess, "ESS Capacity (kWh)", "kWh", annots_ess),
    ]:
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        xlim = ax.get_xlim()
        x_span = xlim[1] - xlim[0]
        ax.set_xlim(xlim[0], xlim[1] + x_span * 0.18)
        _annotate_final_values(ax, annots, u)

    # Shared legend below both subplots
    handles, labels = ax_pv.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(handles), fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02)
    )
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    if output_path:
        save_fig(fig, output_path)
    return fig, (ax_pv, ax_ess)


def plot_scenario_overlay_outcomes(
    named_runs: Dict[str, Tuple[pd.DataFrame, Dict]], output_path: Optional[Path] = None
):
    """1×2 subplot: CO₂ emissions (left) and cumulative NPV (right)."""
    fig, (ax_co2, ax_cost) = plt.subplots(1, 2, figsize=(FIG_WIDTH_FULL, 3.5))

    annots_co2, annots_cost = [], []
    for idx, (name, (timeline, results)) in enumerate(named_runs.items()):
        color = SCENARIO_COLORS[idx % len(SCENARIO_COLORS)]
        years = sorted([int(y) for y in results.keys()])
        co2 = [((results[str(y)].get("co2_sim_kg", 0) or 0) / 1000) for y in years]
        ax_co2.plot(years, co2, "^-", color=color, linewidth=2, markersize=6, label=name)
        co2_lim = [(results[str(y)].get("co2_limit_kg") or 0) / 1000 for y in years]
        if any(v > 0 for v in co2_lim):
            ax_co2.plot(years, co2_lim, "--", color=color, linewidth=1.2, alpha=0.6, label=f"{name} (limit)", zorder=0)
        npv_cum = np.cumsum([results[str(y)].get("npv", 0) / 1e6 for y in years])
        ax_cost.plot(years, npv_cum, "D-", color=color, linewidth=2, markersize=6, label=name)
        annots_co2.append((years[-1], co2[-1], f"{co2[-1]:.0f}"))
        annots_cost.append((years[-1], npv_cum[-1], f"{npv_cum[-1]:.1f}"))

    for ax, ylabel, u in [(ax_co2, "CO₂ Emissions (t)", "t"), (ax_cost, "Cumulative NPV (M€)", "M€")]:
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        xlim = ax.get_xlim()
        x_span = xlim[1] - xlim[0]
        ax.set_xlim(xlim[0], xlim[1] + x_span * 0.18)
        annots = annots_co2 if ax is ax_co2 else annots_cost
        _annotate_final_values(ax, annots, u)
    ax_co2.set_ylim(bottom=0)
    # Single shared legend below both subplots (CO2 has actual + limit lines)
    handles, labels = ax_co2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    if output_path:
        save_fig(fig, output_path)
    return fig, (ax_co2, ax_cost)


# =============================================================================
# CO₂ COMPLIANCE COMPARISON
# =============================================================================


def plot_co2_comparison(runs: Dict, output_path: Optional[Path] = None):
    """Grouped bar chart comparing CO₂ actual vs limit across runs."""
    base_key = "base" if "base" in runs else next(iter(runs))
    base_timeline, base_results = runs[base_key]
    years = sorted([int(y) for y in base_results.keys()])

    run_names = list(runs.keys())
    n_runs = len(run_names)
    n_years = len(years)
    width = 0.8 / n_runs
    x = np.arange(n_years)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.8))

    for i, name in enumerate(run_names):
        _, results = runs[name]
        co2_actual = np.array([(results[str(y)].get("co2_sim_kg", 0) or 0) / 1000 for y in years])
        offset = (i - n_runs / 2 + 0.5) * width
        color = SCENARIO_COLORS[i % len(SCENARIO_COLORS)]

        ax.bar(x + offset, co2_actual, width * 0.9, label=name, color=color, edgecolor="white", linewidth=0.5)

    # Overlay per-run CO₂ limit (each scenario has its own auto-baseline)
    for i, name in enumerate(run_names):
        _, results = runs[name]
        co2_lim = np.array([(results[str(y)].get("co2_limit_kg") or 0) / 1000 for y in years])
        if any(co2_lim > 0):
            color = SCENARIO_COLORS[i % len(SCENARIO_COLORS)]
            ax.step(
                x,
                co2_lim,
                where="mid",
                color=color,
                linewidth=1.5,
                linestyle="--",
                label=f"{name} (limit)",
                zorder=10,
                alpha=0.7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_xlabel("Year")
    ax.set_ylabel("CO₂ Emissions (tons)")
    ax.set_ylim(bottom=0)
    # Legend below plot to avoid overlapping bars
    ax.legend(fontsize=8, framealpha=0.9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)

    plt.tight_layout(rect=[0, 0.22, 1, 1])
    if output_path:
        save_fig(fig, output_path)
    return fig, ax


# =============================================================================
# LATEX SUMMARY TABLE
# =============================================================================


def generate_latex_table(runs: Dict, output_path: Optional[Path] = None) -> str:
    """Generate booktabs LaTeX table with TUM-colored delta cells."""
    base_key = "base" if "base" in runs else next(iter(runs))
    base_timeline, base_results = runs[base_key]
    base_m = extract_summary_metrics(base_timeline, base_results)

    columns = [
        ("ΔNPV (M€)", lambda m: (m["npv_total"] - base_m["npv_total"]) / 1e6),
        ("ΔCAPEX (M€)", lambda m: (m["capex_total"] - base_m["capex_total"]) / 1e6),
        ("ΔPV₂₀₅₀ (kW)", lambda m: m["pv_final_kw"] - base_m["pv_final_kw"]),
        ("ΔESS₂₀₅₀ (kWh)", lambda m: m["ess_final_kwh"] - base_m["ess_final_kwh"]),
        ("ΔCO₂ (t)", lambda m: (m["co2_total_kg"] - base_m["co2_total_kg"]) / 1000),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Sensitivity analysis: deviations from base case}",
        r"\label{tab:sensitivity_deltas}",
        r"\begin{tabular}{l" + "r" * len(columns) + r"}",
        r"\toprule",
        "Parameter & " + " & ".join(c[0] for c in columns) + r" \\",
        r"\midrule",
    ]

    sorted_names = sorted([n for n in runs if n != base_key], key=_sensitivity_sort_key)

    for name in sorted_names:
        timeline, results = runs[name]
        metrics = extract_summary_metrics(timeline, results)
        display = PARAM_DISPLAY.get(name.rsplit("_", 1)[0], name)
        suffix = name.rsplit("_", 1)[-1] if name.rsplit("_", 1)[-1] in ("low", "high") else ""
        if suffix:
            display = f"{display} ({suffix})"

        cells = []
        for _, extractor in columns:
            delta = extractor(metrics)
            if abs(delta) < 0.005:
                cells.append("--")
            elif delta < 0:
                cells.append(r"\cellcolor{TUMAccentGreen!20}" + f"{delta:+.1f}")
            else:
                cells.append(r"\cellcolor{TUMAccentOrange!20}" + f"{delta:+.1f}")
        lines.append(f"{display} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex = "\n".join(lines)
    if output_path:
        output_path = Path(output_path).with_suffix(".tex")
        output_path.write_text(tex)
        print(f"Saved: {output_path}")
    return tex


# =============================================================================
# COST DECOMPOSITION
# =============================================================================


def _cost_sort_key(name: str) -> Tuple[int, str, int]:
    """Sort key for cost decomposition (same logic as _sensitivity_sort_key)."""
    return _sensitivity_sort_key(name)


def plot_cost_decomposition(runs: Dict, output_path: Optional[Path] = None):
    """Stacked bar: CAPEX + OPEX per run, grouped by parameter."""
    data = []
    for name, (timeline, results) in runs.items():
        metrics = extract_summary_metrics(timeline, results)
        data.append(
            {
                "name": name,
                "capex": metrics["capex_total"] / 1e6,
                "opex": metrics["opex_total"] / 1e6,
                "total": (metrics["capex_total"] + metrics["opex_total"]) / 1e6,
            }
        )

    df = pd.DataFrame(data)
    df["sort_key"] = df["name"].apply(_cost_sort_key)
    # Reverse so Base is at top when rendered (barh plots bottom-to-top)
    df = df.sort_values("sort_key", ascending=False).reset_index(drop=True)
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_NARROW, 3.8))
    ax.barh(x, df["capex"], height=0.6, label="CAPEX", color=COLORS["capex"], edgecolor="white", linewidth=0.5)
    ax.barh(
        x,
        df["opex"],
        height=0.6,
        left=df["capex"],
        label="OPEX",
        color=COLORS["opex"],
        edgecolor="white",
        linewidth=0.5,
    )

    # Build display labels from raw names
    display_labels = []
    for name in df["name"]:
        if name == "base":
            display_labels.append("Base")
        else:
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in ("low", "high"):
                param, variant = parts
                display_labels.append(f"{PARAM_DISPLAY.get(param, param)} ({variant})")
            else:
                display_labels.append(PARAM_DISPLAY.get(name, name))

    ax.set_yticks(x)
    ax.set_yticklabels(display_labels)
    ax.set_xlabel("Total Cost (M€, undiscounted)")
    # title removed — LaTeX caption provides the title
    ax.legend(loc="lower right", framealpha=0.9)

    for i, row in df.reset_index(drop=True).iterrows():
        # CAPEX annotation at end of orange bar
        ax.annotate(
            f"{row['capex']:.2f}",
            (row["capex"], i),
            ha="right",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
            xytext=(-4, 0),
            textcoords="offset points",
        )
        # Total annotation at end of stacked bar
        ax.annotate(
            f"{row['total']:.1f}",
            (row["total"], i),
            ha="left",
            va="center",
            fontsize=9,
            xytext=(4, 0),
            textcoords="offset points",
        )

    plt.tight_layout()
    if output_path:
        save_fig(fig, output_path)
    return fig, ax


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def generate_all_comparisons(
    base_dir: Path, sensitivity_dir: Path, output_dir: Path, formats: List[str] = ["png", "pdf"]
):
    """Generate all comparison visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading runs...")
    print(f"  Base: {base_dir}")
    print(f"  Sensitivity: {sensitivity_dir}")

    runs = load_all_sensitivity_runs(base_dir, sensitivity_dir)
    print(f"  Loaded {len(runs)} runs: {list(runs.keys())}")

    if len(runs) < 2:
        print("Error: Need at least base case + 1 sensitivity run")
        return

    count = 0

    # Tornado diagrams
    print("\nGenerating tornado diagrams...")
    for fmt in formats:
        plot_tornado_npv(runs, output_dir / f"tornado_npv.{fmt}")
        plot_tornado_capex(runs, output_dir / f"tornado_capex.{fmt}")
        plt.close("all")
        count += 2

    # All-runs trajectory comparison
    print("Generating trajectory comparisons (all runs)...")
    for metric in ["pv", "ess", "grid"]:
        for fmt in formats:
            plot_trajectory_comparison(runs, metric, output_dir / f"trajectory_{metric}_all.{fmt}", absolute=True)
            plot_trajectory_comparison(runs, metric, output_dir / f"trajectory_{metric}_all_pct.{fmt}", absolute=False)
            plt.close("all")
            count += 2

    # Pairwise comparisons
    print("Generating pairwise comparisons...")
    params_found = set()
    for name in runs.keys():
        if name != "base" and name.endswith(("_low", "_high")):
            param = name.rsplit("_", 1)[0]
            params_found.add(param)

    for param in params_found:
        low_name = f"{param}_low"
        high_name = f"{param}_high"

        if low_name in runs and high_name in runs:
            for fmt in formats:
                plot_pairwise_trajectory(
                    runs["base"], runs[low_name], runs[high_name], param, output_dir / f"trajectory_{param}.{fmt}"
                )
                plot_pairwise_trajectory_percent(
                    runs["base"], runs[low_name], runs[high_name], param, output_dir / f"trajectory_{param}_pct.{fmt}"
                )
                plt.close("all")
                count += 2

    # Multi-metric tornado (house style: no CO₂-condition split available here,
    # so every bar falls back to the without-CO₂ styling)
    print("Generating multi-metric tornado...")
    plot_tornado(runs, None, output_dir / "tornado_multi")
    plt.close("all")
    count += len(formats)

    # Cost decomposition
    print("Generating cost decomposition...")
    plot_cost_decomposition(runs, output_dir / "cost_decomposition")
    plt.close("all")
    count += len(formats)

    # CO₂ comparison
    print("Generating CO₂ comparison...")
    plot_co2_comparison(runs, output_dir / "co2_comparison")
    plt.close("all")
    count += len(formats)

    # Summary table
    print("Generating summary table...")
    generate_summary_table(runs, output_dir / "summary_table.csv")
    count += 1

    # LaTeX table
    print("Generating LaTeX table...")
    generate_latex_table(runs, output_dir / "sensitivity_deltas.tex")
    count += 1

    print(f"\n✅ Generated {count} files in {output_dir}")


def generate_pairwise_comparison(
    base_dir: Path,
    low_dir: Path,
    high_dir: Path,
    param_name: str,
    output_dir: Path,
    formats: List[str] = ["png", "pdf"],
):
    """Generate comparison plots for a single sensitivity parameter."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading runs for {param_name} comparison...")
    print(f"  Base: {base_dir}")
    print(f"  Low:  {low_dir}")
    print(f"  High: {high_dir}")

    try:
        base_run = load_run_results(base_dir)
        low_run = load_run_results(low_dir)
        high_run = load_run_results(high_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    count = 0

    # Pairwise trajectory plots
    for fmt in formats:
        plot_pairwise_trajectory(base_run, low_run, high_run, param_name, output_dir / f"trajectory_{param_name}.{fmt}")
        plot_pairwise_trajectory_percent(
            base_run, low_run, high_run, param_name, output_dir / f"trajectory_{param_name}_pct.{fmt}"
        )
        plt.close("all")
        count += 2

    # Summary table for just these 3 runs
    runs = {
        "base": base_run,
        f"{param_name}_low": low_run,
        f"{param_name}_high": high_run,
    }
    generate_summary_table(runs, output_dir / f"summary_{param_name}.csv")
    count += 1

    print(f"\n✅ Generated {count} files in {output_dir}")


def main():
    """Command line entry point: compare run folders and write the comparison figures."""
    parser = argparse.ArgumentParser(
        description="Compare TANDEM optimization runs and generate visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare base vs all sensitivity runs
  python -m tandem.plan.compare runs/depot_b/base runs/depot_b/sensitivity -o runs/depot_b/comparison

  # Compare single parameter (pairwise: base vs low vs high)
  python -m tandem.plan.compare runs/depot_b/base runs/depot_b/sensitivity/co2_low \
runs/depot_b/sensitivity/co2_high --pair co2 -o runs/depot_b/comparison

  # Generate only PDF (for LaTeX)
  python -m tandem.plan.compare runs/depot_b/base runs/depot_b/sensitivity -o runs/depot_b/comparison --pdf-only
        """,
    )
    parser.add_argument("base_dir", type=Path, nargs="?", default=None, help="Path to base case run directory")
    parser.add_argument(
        "sensitivity_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Path to sensitivity runs directory (or low_dir if --pair)",
    )
    parser.add_argument(
        "high_dir", type=Path, nargs="?", default=None, help="Path to high sensitivity run (only with --pair)"
    )
    parser.add_argument(
        "--pair",
        type=str,
        metavar="PARAM_NAME",
        help="Single parameter comparison mode. Provide param name (e.g., co2, pv_capex)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory for comparison plots")
    parser.add_argument("--pdf-only", action="store_true", help="Generate only PDF (vector)")
    parser.add_argument("--png-only", action="store_true", help="Generate only PNG (raster)")
    parser.add_argument(
        "--scenario",
        type=Path,
        nargs="+",
        metavar="RUN_DIR",
        help="Scenario overlay mode: compare named run directories",
    )
    parser.add_argument(
        "--dual",
        type=Path,
        nargs=4,
        metavar=("CO2_BASE", "CO2_SENS", "NOCO2_BASE", "NOCO2_SENS"),
        help="Dual tornado: 4 dirs — co2 base, co2 sensitivity, noco2 base, noco2 sensitivity",
    )
    parser.add_argument("--latex-table", action="store_true", help="Generate LaTeX summary table (.tex)")

    args = parser.parse_args()

    formats = ["png", "pdf"]
    if args.pdf_only:
        formats = ["pdf"]
    elif args.png_only:
        formats = ["png"]

    if args.dual:
        co2_base, co2_sens, noco2_base, noco2_sens = args.dual
        output_dir = args.output or Path("analysis/dual")
        output_dir.mkdir(parents=True, exist_ok=True)

        print("Loading CO₂-constrained runs...")
        runs_co2 = load_all_sensitivity_runs(co2_base, co2_sens)
        print(f"  Loaded {len(runs_co2)} runs: {list(runs_co2.keys())}")

        print("Loading unconstrained runs...")
        runs_noco2 = load_all_sensitivity_runs(noco2_base, noco2_sens)
        print(f"  Loaded {len(runs_noco2)} runs: {list(runs_noco2.keys())}")

        plot_tornado_dual(runs_co2, runs_noco2, output_dir / "tornado_dual")
        plt.close("all")
        plot_tornado(runs_noco2, runs_co2, output_dir / "tornado")
        plt.close("all")
        print(f"\n✅ Dual tornado saved to {output_dir}")
        return

    if args.scenario:
        # Scenario overlay mode (no base_dir/sensitivity_dir needed)
        output_dir = args.output or Path("analysis/scenario_comparison")
        output_dir.mkdir(parents=True, exist_ok=True)
        named_runs = {}
        for run_dir in args.scenario:
            try:
                named_runs[run_dir.name] = load_run_results(run_dir)
                print(f"  Loaded: {run_dir.name}")
            except FileNotFoundError:
                print(f"  Skipping {run_dir} (no results)")
        if len(named_runs) < 2:
            print("Error: Need at least 2 scenario runs")
            return
        plot_scenario_overlay(named_runs, output_dir / "scenario_overlay")
        plt.close("all")
        plot_scenario_overlay_investment(named_runs, output_dir / "scenario_overlay_investment")
        plt.close("all")
        plot_scenario_overlay_outcomes(named_runs, output_dir / "scenario_overlay_outcomes")
        plt.close("all")
        plot_co2_comparison(named_runs, output_dir / "co2_comparison")
        plt.close("all")
        plot_cost_decomposition(named_runs, output_dir / "cost_decomposition")
        plt.close("all")
        if args.latex_table:
            generate_latex_table(named_runs, output_dir / "scenario_deltas.tex")
        generate_summary_table(named_runs, output_dir / "scenario_summary.csv")
        print(f"\n✅ Scenario comparison saved to {output_dir}")
        return

    # Non-scenario modes require base_dir and sensitivity_dir
    if not args.base_dir or not args.sensitivity_dir:
        parser.error("base_dir and sensitivity_dir are required (unless using --scenario or --dual)")

    if args.pair:
        # Pairwise mode: base_dir, low_dir, high_dir
        if args.high_dir is None:
            parser.error("--pair requires 3 directories: base_dir low_dir high_dir")

        output_dir = args.output or args.base_dir.parent / "comparison"
        generate_pairwise_comparison(
            args.base_dir,
            args.sensitivity_dir,  # This is low_dir in pair mode
            args.high_dir,
            args.pair,
            output_dir,
            formats,
        )
    elif args.latex_table:
        # LaTeX table only
        output_dir = args.output or args.sensitivity_dir / "comparison"
        output_dir.mkdir(parents=True, exist_ok=True)
        runs = load_all_sensitivity_runs(args.base_dir, args.sensitivity_dir)
        generate_latex_table(runs, output_dir / "sensitivity_deltas.tex")
    else:
        # Full comparison mode
        output_dir = args.output or args.sensitivity_dir / "comparison"
        generate_all_comparisons(args.base_dir, args.sensitivity_dir, output_dir, formats)


if __name__ == "__main__":
    main()
