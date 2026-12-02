"""
Shared theme constants for TANDEM visualizations.

TUM Corporate Design colors, matplotlib rcParams, and display name mappings.
"""

import matplotlib.pyplot as plt
from pathlib import Path
from typing import List

# TUM Corporate Design colors
TUM_COLORS = {
    'TUMBlue': '#0065BD',
    'TUMAccentOrange': '#E37222',
    'TUMAccentGreen': '#A2AD00',
    'TUMSecondaryBlue2': '#003359',
    'TUMDarkGray': '#333333',
    'TUMAccentLightBlue': '#98C6EA',
    'TUMGray': '#808080',
}

# Semantic color mapping for plots
COLORS = {
    # Scenario triple (validated, matches the EVS reference plots)
    'base': '#0052A3',       # blue   — base case / depot energy system
    'low': '#8B9A00',        # olive  — favorable scenario
    'high': '#C45A00',       # orange — unfavorable scenario
    # Core contribution
    'fleet': '#6AA84F',      # green  — fleet electrification (reserved for the core, per FIGURE_STYLE_GUIDE)
    'core': '#6AA84F',
    # Technology / depot components
    'pv': '#C45A00',         # orange — solar
    'ess': '#0052A3',        # blue   — storage
    'grid': '#1F3864',       # navy   — grid connection
    # Financial
    'capex': '#C45A00',
    'opex': '#0052A3',
    'npv': '#1F3864',
    # Emissions
    'co2_actual': '#4D4D4D',
    'co2_limit': '#9AA0A6',
    # Neutral
    'gray': '#808080',
    'ref': '#9AA0A6',        # reference / ceiling lines
    'ink': '#1A1A1A',
    'muted': '#666666',
}

# Scenario overlay colors (distinct per scenario)
SCENARIO_COLORS = [
    '#0065BD',   # TUMBlue
    '#E37222',   # TUMAccentOrange
    '#A2AD00',   # TUMAccentGreen
    '#003359',   # TUMSecondaryBlue2
    '#98C6EA',   # TUMAccentLightBlue
    '#333333',   # TUMDarkGray
]

# Per-parameter colors for trajectory "all" plots
# Each parameter gets a unique color; high=solid, low=dashed
PARAM_COLORS = {
    'pv': '#E37222',       # TUMAccentOrange — solar
    'pv_capex': '#E37222',
    'ess': '#0065BD',      # TUMBlue — storage
    'ess_capex': '#0065BD',
    'wacc': '#A2AD00',     # TUMAccentGreen — financial
    'grid_tariff': '#003359',  # TUMSecondaryBlue2 — infrastructure
}

# Display names for sensitivity parameters
PARAM_DISPLAY = {
    'co2': 'CO₂ Limit',
    'co2_pathway': 'CO₂ Pathway',
    'co2_pathway_none': 'No CO₂ Limit',
    'pv': 'PV CAPEX',
    'pv_capex': 'PV CAPEX',
    'ess': 'ESS CAPEX',
    'ess_capex': 'ESS CAPEX',
    'wacc': 'WACC',
    'grid_tariff': 'Grid Tariff',
    'fleet_growth': 'Fleet Growth',
}

# Matplotlib rcParams for publication-quality plots
RCPARAMS = {
    'font.family': 'serif',
    'font.size': 8.5,
    'axes.labelsize': 9.5,
    'axes.titlesize': 10.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#666666',
    'axes.linewidth': 0.8,
    'axes.titleweight': 'regular',
    'axes.axisbelow': True,
    'axes.grid': True,
    'axes.grid.axis': 'y',
    'grid.alpha': 1.0,
    'grid.color': '#E6E6E6',
    'grid.linewidth': 0.6,
    'grid.linestyle': ':',
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
    'legend.frameon': False,
    'hatch.linewidth': 0.6,
}


# Figure widths matching LaTeX display sizes (scrbook A4 11pt one-sided)
# textwidth ≈ 168mm ≈ 6.6". Use these so matplotlib 11pt ≈ 11pt in PDF.
FIG_WIDTH_FULL = 6.6       # for \textwidth figures (compare.py multi-panel)
FIG_WIDTH_NARROW = 5.6     # for 0.85\textwidth figures (visualize.py single-panel)


def apply_theme():
    """Apply TUM publication-quality theme to matplotlib."""
    plt.rcParams.update(RCPARAMS)


def save_fig(fig, path: Path, formats: List[str] = ['png', 'pdf']):
    """Save figure in multiple formats."""
    path = Path(path)
    for fmt in formats:
        out = path.with_suffix(f'.{fmt}')
        fig.savefig(out)
        print(f"Saved: {out}")
