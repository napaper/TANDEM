"""Static figure style of the stage commands (analyze, rank): white background, black text and axes, no grey
hairlines or grey labels, no title inside the figure, sans-serif. Colours are the TUM colours of the manuscript
figures (analysis/figure_style.py), which cannot be imported from the installed package. Every figure is written as
SVG and PNG.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

INK = "#000000"
BLUE = "#0065BD"  # TUM blue (figure_style.TUM_BLUE)
ORANGE = "#E37222"  # TUM orange (figure_style.TUM_ORANGE)
GREEN = "#A2AD00"  # TUM green (figure_style.TUM_GREEN)
LIGHT = "#98C6EA"  # TUM light blue (figure_style.TUM_LIGHT)
LW_DATA = 1.2
LW_THIN = 0.6
LW_AXIS = 0.5
FONT_PT = 9
WIDTH_IN = 5.5
HEIGHT_IN = 3.4

_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_PT,
    "axes.labelsize": FONT_PT,
    "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT,
    "legend.fontsize": FONT_PT,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": LW_AXIS,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": LW_AXIS,
    "ytick.major.width": LW_AXIS,
    "text.color": INK,
    "legend.edgecolor": INK,
    "svg.fonttype": "none",
}


def pyplot():
    """matplotlib.pyplot on the non-interactive Agg backend with the style applied."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(_RC)
    return plt


def figure(width_in: float = WIDTH_IN, height_in: float = HEIGHT_IN):
    """Create a figure with one axes in the house style, size in inches, constrained layout. Returns (fig, ax)."""
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(width_in, height_in), layout="constrained")
    return fig, ax


def save(fig, stem: Path) -> List[Path]:
    """Write `stem`.svg and `stem`.png (200 dpi)."""
    stem = Path(stem)
    out = [stem.with_suffix(".svg"), stem.with_suffix(".png")]
    fig.savefig(out[0])
    fig.savefig(out[1], dpi=200)
    return out


def json_clean(obj):
    """Copy of `obj` with NaN and infinite floats as None and numpy scalars as Python numbers (strict JSON)."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj
