"""wevj_style.py: shared figure style of the article figures (Nature conventions, TUM colours, one type size).

Typography. Every figure uses the Palatino clone TeX Gyre Pagella, the typeface of the article body, at one size,
FONT_PT, for axis labels, tick labels, legends, annotations, headings and panel letters. Headings and panel letters
are bold, not larger.

Widths. Every figure is built at its final print width and is included in LaTeX without scaling. Three widths:
FULL_MM is the text width of the article for single and simple figures, NARROW_MM is 0.7 of it, and WIDE_MM is the
extended width for multi-column and multi-panel figures. The figure size is fixed and nothing is cropped (no tight
bounding box), so the PDF width equals the design width.

Colour encodes the nation only (TUM blue for Germany, TUM orange for the United Kingdom), references and frames are
black, with no grey text. The only light grey lines are the gridlines on the value axis, behind the data (GRID). Panel
letters are bold lowercase letters outside at the top left of
the panel, level with the panel heading (Nature convention).

Every figure script imports this module, calls apply() once, builds the figure with grid() and ends with save().
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

MM = 1 / 25.4
FULL_MM = 138.61  # measured \linewidth of the manuscript (394.355 pt)
NARROW_MM = 97.0  # 0.7 \linewidth, second width of the manuscript
WIDE_MM = 184.70  # measured \linewidth inside adjustwidth{-\extralength}{0cm} (525.522 pt), third width (D130)
FULL_WIDTH_MM = FULL_MM
SINGLE_WIDTH_MM = NARROW_MM

# TUM corporate colours (Anna 2026-11-03): blue for Germany, orange for the United Kingdom, the blue
# shades for ordered categories such as charging power levels.
TUM_BLUE = "#0065BD"
TUM_DARK = "#005293"
TUM_MID = "#64A0C8"
TUM_LIGHT = "#98C6EA"
TUM_ORANGE = "#E37222"
TUM_ORANGE_LIGHT = "#F4B890"
TUM_GREEN = "#A2AD00"
DE = TUM_BLUE  # Germany
UK = TUM_ORANGE  # United Kingdom
INK = "#000000"
DIESEL = "#E6E6E6"  # light fill for the diesel state of a truck (fill, not a line or a label)
NATION = {"DE": DE, "UK": UK}

# One type size for all text. Weights and widths are shared as well.
FONT_PT = 9
SMALL_PT = FONT_PT  # kept for old imports, there is no smaller size any more
PANEL_PT = FONT_PT
LW_DATA = 1.2  # data lines and bar outlines of references
LW_THIN = 0.6  # dashed references, whiskers, zero lines
LW_AXIS = 0.5  # spines and ticks
MS = 3.0  # marker size
TITLE_PAD_PT = 3.0  # distance of headings and panel letters above the axes
# Light gridlines on the value axis (Anna 2026-12-01), behind every data mark. WEVJ_GRID=0 renders without them.
GRID = os.environ.get("WEVJ_GRID", "1") == "1"
GRID_COLOR = "#DADADA"
LW_GRID = 0.4

_FONT = "TeX Gyre Pagella"
_FONT_SRC = Path(os.path.expanduser("~/AppData/Local/Programs/MiKTeX/fonts/opentype/public/tex-gyre"))
_FONT_CACHE = Path(__file__).resolve().parent / "_out" / "fonts"


def _otf_to_ttf(src: Path, dst: Path) -> None:
    """TrueType copy of an OpenType CFF font so that matplotlib embeds it as a clean TrueType subset."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    f = TTFont(str(src))
    gs, order = f.getGlyphSet(), f.getGlyphOrder()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyphs[name] = pen.glyph()
    f["loca"] = newTable("loca")
    t = f["glyf"] = newTable("glyf")
    t.glyphOrder, t.glyphs = order, glyphs
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    m = f["maxp"] = newTable("maxp")
    m.tableVersion = 0x00010000
    for a in (
        "maxZones maxTwilightPoints maxStorage maxFunctionDefs maxInstructionDefs maxStackElements "
        "maxSizeOfInstructions maxComponentElements maxPoints maxContours maxCompositePoints "
        "maxCompositeContours maxComponentDepth"
    ).split():
        setattr(m, a, 0)
    m.numGlyphs, m.maxZones = len(order), 1
    f["head"].glyphDataFormat = 0
    f["post"].formatType, f["post"].extraNames, f["post"].mapping, f["post"].glyphOrder = 2.0, [], {}, order
    f.sfntVersion = "\x00\x01\x00\x00"
    f.save(str(dst))


def _register_font() -> str:
    """Register TeX Gyre Pagella (Palatino clone, the MiKTeX copy) and return the family name.
    Falls back to Palatino Linotype, then to DejaVu Serif, with a printed warning."""
    _FONT_CACHE.mkdir(parents=True, exist_ok=True)
    for style in ("regular", "bold", "italic", "bolditalic"):
        dst = _FONT_CACHE / f"pagella-{style}.ttf"
        src = _FONT_SRC / f"texgyrepagella-{style}.otf"
        if not dst.exists() and src.exists():
            _otf_to_ttf(src, dst)
        if dst.exists():
            fm.fontManager.addfont(str(dst))
    names = {f.name for f in fm.fontManager.ttflist}
    for fam in (_FONT, "Palatino Linotype", "DejaVu Serif"):
        if fam in names:
            if fam != _FONT:
                print(f"wevj_style: WARNING, {_FONT} not found, using {fam}")
            return fam
    return "serif"


def apply() -> None:
    """Register the article font and set the matplotlib rcParams of the shared figure style.

    Adds light horizontal grid lines when GRID is set.
    """
    fam = _register_font()
    mpl.rcParams.update(
        {
            "font.family": fam,
            "font.size": FONT_PT,
            "mathtext.fontset": "custom",
            "mathtext.rm": fam,
            "mathtext.it": f"{fam}:italic",
            "mathtext.bf": f"{fam}:bold",
            "mathtext.sf": fam,
            "mathtext.default": "regular",
            "axes.labelsize": FONT_PT,
            "axes.titlesize": FONT_PT,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "legend.fontsize": FONT_PT,
            "legend.title_fontsize": FONT_PT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.linewidth": LW_AXIS,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.labelpad": 2.0,
            "axes.titlepad": TITLE_PAD_PT,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "xtick.major.width": LW_AXIS,
            "ytick.major.width": LW_AXIS,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.width": LW_AXIS,
            "xtick.minor.size": 1.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": LW_DATA,
            "lines.markersize": MS,
            "lines.solid_capstyle": "butt",
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "legend.borderaxespad": 0.0,
            "legend.borderpad": 0.0,
            "legend.labelspacing": 0.25,
            "patch.linewidth": LW_AXIS,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "figure.dpi": 150,
        }
    )
    if GRID:
        mpl.rcParams.update(
            {
                "axes.grid": True,
                "axes.grid.axis": "y",
                "axes.axisbelow": True,
                "grid.color": GRID_COLOR,
                "grid.linewidth": LW_GRID,
                "grid.linestyle": "-",
            }
        )


def value_grid(ax, axis: str = "x") -> None:
    """Gridlines on the value axis only. The default rcParams draw them along y, panels with horizontal bars or a
    value axis in x call this with axis="x"."""
    if not GRID:
        return
    ax.grid(False, axis="both")
    ax.grid(True, axis=axis, color=GRID_COLOR, linewidth=LW_GRID)
    ax.set_axisbelow(True)


def _grid_to_spines(fig) -> None:
    """Gridlines end where the perpendicular axis ends: when a spine is trimmed with set_bounds (for example a stage
    axis that stops at 2050 while end labels sit further right), the grid along the other axis is redrawn as lines
    over the trimmed range only (Anna 2026-12-02)."""
    for ax in fig.axes:
        for axis, spine in (("y", "bottom"), ("x", "left")):
            obj = ax.yaxis if axis == "y" else ax.xaxis
            if not obj._major_tick_kw.get("gridOn"):
                continue
            sp = ax.spines[spine]
            bounds = sp.get_bounds() if sp.get_visible() else None
            if bounds is None:
                continue
            lo, hi = sorted(bounds)
            vlo, vhi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
            ticks = [t for t in (ax.get_yticks() if axis == "y" else ax.get_xticks()) if vlo - 1e-9 <= t <= vhi + 1e-9]
            xl, yl = ax.get_xlim(), ax.get_ylim()
            ax.grid(False, axis=axis)
            ax._wevj_grid = True
            kw = dict(color=GRID_COLOR, linewidth=LW_GRID, zorder=0.5)
            if axis == "y":  # from the y axis on the left to the end of the trimmed x axis
                ax.hlines(ticks, min(xl), hi, **kw)
            else:
                ax.vlines(ticks, min(yl), hi, **kw)
            ax.set_xlim(xl)
            ax.set_ylim(yl)


def _grid_halos(fig) -> None:
    """White ground under the free text inside the axes, drawn just above the gridlines and below every data mark,
    so gridlines stop at a label without masking data (a white copy of the text with a white box, no frame)."""
    from matplotlib.text import Annotation

    for ax in fig.axes:
        if not (
            getattr(ax, "_wevj_grid", False)
            or ax.xaxis._major_tick_kw.get("gridOn")
            or ax.yaxis._major_tick_kw.get("gridOn")
        ):
            continue
        for t in list(ax.texts):
            if (
                isinstance(t, Annotation)
                or t.get_bbox_patch() is not None
                or not t.get_text().strip()
                or not t.get_visible()
            ):
                continue
            h = ax.text(
                *t.get_position(),
                t.get_text(),
                transform=t.get_transform(),
                ha=t.get_ha(),
                va=t.get_va(),
                fontsize=t.get_fontsize(),
                fontweight=t.get_fontweight(),
                fontstyle=t.get_fontstyle(),
                linespacing=t._linespacing,
                rotation=t.get_rotation(),
                color="white",
                zorder=0.6,
                clip_on=False,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
            )
            if t._multialignment:
                h.set_multialignment(t._multialignment)


def grid(
    width_mm: float,
    height_mm: float,
    nrows: int,
    ncols: int,
    *,
    left: float,
    right: float = 2.0,
    top: float = 4.0,
    bottom: float = 10.0,
    wspace: float = 4.0,
    hspace: float = 4.0,
    **kw,
):
    """Figure of fixed size with margins and gaps in mm (left of the first column, right of the last one, above the
    first row, below the last row, between columns, between rows). Returns (fig, axes) like plt.subplots.
    Margins are measured from the axes box, tick labels and axis labels have to fit inside them."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    aw = (width_mm - left - right - wspace * (ncols - 1)) / ncols
    ah = (height_mm - top - bottom - hspace * (nrows - 1)) / nrows
    gs = fig.add_gridspec(
        nrows,
        ncols,
        left=left / width_mm,
        right=1 - right / width_mm,
        top=1 - top / height_mm,
        bottom=bottom / height_mm,
        wspace=wspace / aw,
        hspace=hspace / ah,
        width_ratios=kw.pop("width_ratios", None),
        height_ratios=kw.pop("height_ratios", None),
    )
    sharex, sharey = kw.pop("sharex", False), kw.pop("sharey", False)
    axes = [[None] * ncols for _ in range(nrows)]
    for r in range(nrows):
        for c in range(ncols):
            axes[r][c] = fig.add_subplot(
                gs[r, c], sharex=axes[0][c] if sharex and r else None, sharey=axes[r][0] if sharey and c else None
            )
    import numpy as np

    out = np.array(axes, dtype=object)
    if sharex:
        for r in range(nrows - 1):
            for c in range(ncols):
                axes[r][c].tick_params(labelbottom=False)
    if sharey:
        for r in range(nrows):
            for c in range(1, ncols):
                axes[r][c].tick_params(labelleft=False)
    return fig, (out[0, 0] if out.size == 1 else out.squeeze())


def trim_y(ax, top: float, integer: bool = False, nbins: int = 4) -> None:
    """Y ticks and the left spine from the bottom up to the first tick at or above top, so the axis covers every data
    mark below top (Anna 2026-11-18). The headroom above carries annotations only. Pass the true data maximum as top."""
    from matplotlib.ticker import MaxNLocator

    lo = ax.get_ylim()[0]
    cand = sorted(
        t for t in MaxNLocator(nbins=nbins, integer=integer, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, top) if t >= lo
    )
    ticks = [t for t in cand if t <= top * 1.001]
    above = [t for t in cand if t > top * 1.001]
    if above:
        ticks.append(above[0])
    ax.set_yticks(ticks)
    ax.spines["left"].set_bounds(lo, max(ticks))
    if ax.get_ylim()[1] < max(ticks):
        ax.set_ylim(lo, max(ticks))


def axes_mm(fig, x_mm: float, top_mm: float, w_mm: float, h_mm: float, **kw):
    """Axes box in mm: x from the left edge, top_mm from the top edge of the figure, width and height."""
    W, H = (v / MM for v in fig.get_size_inches())
    return fig.add_axes([x_mm / W, 1 - (top_mm + h_mm) / H, w_mm / W, h_mm / H], **kw)


def heading(ax, lines, color: str = INK, pad: float = TITLE_PAD_PT) -> None:
    """Bold heading above the axes, left aligned, in the colour of its nation. lines: str or list of str."""
    text = lines if isinstance(lines, str) else "\n".join(lines)
    ax.set_title(text, loc="left", fontsize=FONT_PT, fontweight="bold", color=color, pad=pad, linespacing=1.1)


def depot_heading(ax, depot: str, extra: str = "") -> None:
    """Two-line heading: Depot X, then the nation (and an optional word such as provisional)."""
    nation = "Germany" if depot in "AB" else "UK"
    heading(ax, [f"Depot {depot}", nation + (f", {extra}" if extra else "")], DE if depot in "AB" else UK)


def panel_label(ax, letter: str, inline: bool = False, **_ignored) -> None:
    """Register a bold lowercase panel letter. It is drawn by save(), outside the axes at the left edge of the
    y axis labels, level with the heading. inline=True puts it directly left of the axes box instead, for panels
    with long category labels where the left edge of the labels lies far from the panel (Fig. 7, Anna 2026-11-18).
    The old offset arguments are ignored on purpose."""
    fig = ax.figure
    if not hasattr(fig, "_wevj_panels"):
        fig._wevj_panels = []
    fig._wevj_panels.append((ax, letter, inline))


def note(ax, text: str, xy=(0.04, 0.96), ha: str = "left", va: str = "top", box: bool = False, **kw):
    """Annotation inside the axes at the common type size, optionally in a white box with a thin black frame."""
    kwargs = dict(transform=ax.transAxes, ha=ha, va=va, fontsize=FONT_PT, linespacing=1.15, zorder=6)
    if box:
        kwargs["bbox"] = dict(boxstyle="square,pad=0.3", fc="white", ec=INK, lw=LW_AXIS)
    kwargs.update(kw)
    return ax.text(xy[0], xy[1], text, **kwargs)


def _place_panel_letters(fig) -> None:
    if GRID:
        fig.canvas.draw()
        _grid_to_spines(fig)
        _grid_halos(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi
    for ax, letter, inline in getattr(fig, "_wevj_panels", []):
        box = ax.get_window_extent(r)
        yb = ax.yaxis.get_tightbbox(r) if ax.yaxis.get_visible() and not inline else None
        x0 = min(box.x0, yb.x0) if yb is not None else box.x0 - 4 * fig.dpi / 25.4
        left = ax._left_title
        if left.get_text():
            tb = left.get_window_extent(r)
            y, va = tb.y1, "top"
        else:
            y, va = box.y1 + TITLE_PAD_PT * fig.dpi / 72, "bottom"
        fig.text(x0 / fw, y / fh, letter, fontsize=FONT_PT, fontweight="bold", ha="left", va=va)


PNG_DIR = Path(__file__).resolve().parent / "_out" / "wevj_png"


def _preview(fig, stem) -> None:
    """PNG only into WEVJ_PREVIEW_DIR, for style comparisons that must not touch the figure folder of the manuscript."""
    d = Path(os.environ["WEVJ_PREVIEW_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{Path(str(stem)).name}.png", dpi=200)
    plt.close(fig)


def save(fig, path_stem) -> None:
    """PDF at the design size goes to the figure folder of the manuscript (no tight bbox, the width stays the design
    width), the PNG preview to analysis/_out/wevj_png (not in Git)."""
    _place_panel_letters(fig)
    if os.environ.get("WEVJ_PREVIEW_DIR"):
        _preview(fig, path_stem)
        return
    fig.savefig(f"{path_stem}.pdf")
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_DIR / f"{Path(str(path_stem)).name}.png", dpi=200)
    plt.close(fig)


def save_pair(fig, stem) -> None:
    """PDF and PNG next to each other at the design size (figures that write to a given folder)."""
    _place_panel_letters(fig)
    if os.environ.get("WEVJ_PREVIEW_DIR"):
        _preview(fig, stem)
        return
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
