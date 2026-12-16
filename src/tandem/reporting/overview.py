"""Run overview: the one page a reader opens after a plan run (D187, redesign 2026-12-03).

Three questions, top to bottom, each answered by one figure:

1. What does the electrification path cost against the diesel fleet?  (cumulative discounted cost, both pathways)
2. Who switches when?                                                     (fleet strip per stage, truck table)
3. What does the depot build, and when?                                   (PV, storage, grid, charging points)

Everything else (stage reports of prepare to rank, plausibility checks in full, methodology, REVOL-E-TION output)
stays in the technical report ``report.html`` next to this page, written by ``dashboard.build_html``.

Self-contained: inline CSS, inline SVG, a few lines of inline JavaScript for the hover layer, no network, no
Plotly. Reads only files the run and the stage commands wrote, never recomputes a model result. A value the run
did not write is shown as "n/a". Light and dark mode follow the viewer's system setting.

Colours follow the paper figures (``analysis/figure_style.py``): battery electric in TUM blue, diesel in neutral gray,
toll in TUM orange, GHG quota revenue in TUM green. The order of the cost stack keeps orange and green apart, the
palette passes the colour-vision checks of the dataviz method in both modes (gray is neutral on purpose).
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .checks import run_all_checks, summarise

ACCENT = "#0065BD"
MINUS = "\u2212"

CSS = """
.ov{color-scheme:light;--bg:#f6f7f9;--card:#ffffff;--ink:#16191d;--ink2:#5b6470;--line:#e3e6ea;--grid:#eceef1;
--bet:#0065BD;--diesel:#8C8C8C;--toll:#E37222;--quota:#A2AD00;--good:#1f7a3a;--bad:#b42318;--warn:#9a6700;
--soft:#e8f1fa;}
@media (prefers-color-scheme:dark){.ov{color-scheme:dark;--bg:#111315;--card:#191b1e;--ink:#eceef1;--ink2:#9aa3ad;
--line:#2c3035;--grid:#24272b;--bet:#3D8FE0;--diesel:#6E6E6E;--toll:#E07A30;--quota:#97A300;--good:#5cc27a;
--bad:#f07a6e;--warn:#e0b341;--soft:#1d2a38;}}
*{box-sizing:border-box}
body{margin:0}
.ov{background:var(--bg);color:var(--ink);font:15px/1.5 "Helvetica Neue",Arial,system-ui,sans-serif;
font-variant-numeric:tabular-nums;min-height:100vh;padding:40px 24px 64px}
.wrap{max-width:1080px;margin:0 auto}
.over{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin:0 0 6px}
h1{font-size:30px;line-height:1.2;margin:0 0 6px;font-weight:600;letter-spacing:-.01em}
.meta{color:var(--ink2);font-size:13px;margin:0 0 18px}
.meta code{font:12px ui-monospace,Consolas,monospace;color:var(--ink2)}
.pills{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 22px}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:13px;padding:4px 10px;border-radius:999px;
border:1px solid var(--line);background:var(--card)}
.pill b{font-weight:600}
.pill .ok{color:var(--good)} .pill .no{color:var(--bad)} .pill .mid{color:var(--warn)}
.note{background:var(--soft);border-radius:10px;padding:10px 14px;font-size:13.5px;margin:0 0 22px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.kpi .l{font-size:12.5px;color:var(--ink2);margin:0 0 6px}
.kpi .v{font-size:28px;font-weight:600;letter-spacing:-.01em;line-height:1.15}
.kpi .v small{font-size:15px;font-weight:500;color:var(--ink2);margin-left:4px}
.kpi .s{font-size:12.5px;color:var(--ink2);margin-top:4px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin:0 0 18px}
.card h2{font-size:17px;margin:0 0 2px;font-weight:600}
.card .q{color:var(--ink2);font-size:13.5px;margin:0 0 14px}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:18px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.mini h3{font-size:13px;font-weight:600;margin:0}
.mini .u{font-size:12px;color:var(--ink2);margin:0 0 4px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--ink2);font-size:11px}
svg .lab{fill:var(--ink);font-size:12px}
svg .strong{fill:var(--ink);font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin:8px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{font-weight:500;color:var(--ink2);text-align:right;padding:6px 8px;border-bottom:1px solid var(--line);
font-size:12.5px}
td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left}
.cls{display:inline-block;min-width:22px;text-align:center;border-radius:6px;padding:0 6px;font-size:12px;
border:1px solid var(--line)}
.bar{display:inline-block;height:8px;border-radius:4px;vertical-align:middle}
details{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 22px;margin:0 0 12px}
summary{cursor:pointer;font-weight:600;font-size:15px}
details p,details li{font-size:13.5px;color:var(--ink2)}
details ul{padding-left:18px;margin:10px 0 0}
a{color:var(--bet)}
.foot{color:var(--ink2);font-size:12.5px;margin-top:22px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);font-size:12.5px;padding:6px 9px;
border-radius:8px;opacity:0;transition:opacity .08s;white-space:pre;z-index:9;max-width:320px}
[data-tip]{cursor:default}
@media (max-width:860px){.kpis{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}
.grid4{grid-template-columns:repeat(2,1fr)}}
"""

JS = """
(function(){var t=document.getElementById('tip');
document.addEventListener('mousemove',function(e){var el=e.target.closest('[data-tip]');
if(!el){t.style.opacity=0;return}t.textContent=el.getAttribute('data-tip');t.style.opacity=1;
var x=e.clientX+14,y=e.clientY+14,w=t.offsetWidth,h=t.offsetHeight;
if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+h>innerHeight-8)y=e.clientY-h-14;t.style.left=x+'px';t.style.top=y+'px';});
})();
"""


# --------------------------------------------------------------------------- formatting
def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _f(value: Optional[float], digits: int = 0) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.{digits}f}"


def _fs(value: Optional[float], digits: int = 0) -> str:
    return "n/a" if value is None else _f(value, digits).replace("-", MINUS)


def _meur(value: Optional[float], digits: int = 2) -> str:
    return "n/a" if value is None else f"{value / 1e6:,.{digits}f}"


def _signed_meur(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return ("+" if value > 0 else "−" if value < 0 else "") + f"{abs(value) / 1e6:,.2f}"


# --------------------------------------------------------------------------- data
def _read_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def stage_costs(stage: Dict) -> Dict[str, Optional[float]]:
    """Discounted cost of one stage split for the cost stack, costs positive, revenue negative. The parts add up
    to the stage TCO the run reports (``npv_discounted_tco``)."""
    lp = _num(stage.get("npv_discounted"))
    d_opex = _num(stage.get("diesel_opex_discounted_eur")) or 0.0
    d_cap = _num(stage.get("icet_capex_discounted_eur")) or 0.0
    toll = _num(stage.get("toll_discounted_eur")) or 0.0
    quota = _num(stage.get("ghg_quota_revenue_discounted_eur")) or 0.0
    tco = _num(stage.get("npv_discounted_tco"))
    return {
        "system": None if lp is None else -lp,
        "diesel": d_opex + d_cap,
        "toll": toll,
        "quota": -quota,
        "tco": None if tco is None else -tco,
    }


def find_diesel_twin(run_dir: Path, manifest: Dict) -> Optional[Path]:
    """The all-diesel counterpart of a run if it sits next to it (``<x>_base`` -> ``<x>_diesel_only``)."""
    name = ((manifest.get("run") or {}).get("name")) or run_dir.name
    if "diesel_only" in name:
        return None
    candidates = [name.replace("_base", "_diesel_only"), name + "_diesel_only"]
    for cand in dict.fromkeys(candidates):
        path = run_dir.parent / cand
        if cand != name and (path / "multi_stage_results.json").is_file():
            return path
    return None


def _charging_points(run_dir: Path, year: int) -> Optional[int]:
    data = _read_json(run_dir / "stages" / f"charging_park_{year}.json")
    value = data.get("points_total")
    return int(value) if value is not None else None


def truck_rows(stages: Dict[str, Dict], years: List[int], outputs_dir: Optional[Path]) -> List[Dict]:
    """One row per truck: class, annual km, kWh/km, screening cost difference, switching year."""
    last = stages[str(years[-1])]
    ranking = {r.get("truck"): r for r in _read_csv(outputs_dir / "rank" / "ranking.csv")} if outputs_dir else {}
    energy = (
        (
            _read_json(outputs_dir / "electrify" / "electrify_report.json")
            .get("energy", {})
            .get("per_vehicle_kwh_per_km", {})
        )
        if outputs_dir
        else {}
    )
    rows = []
    for v in last.get("vehicles", []) or []:
        tid = v.get("id")
        switch = None
        for y in years:
            match = [x for x in stages[str(y)].get("vehicles", []) or [] if x.get("id") == tid]
            if match and match[0].get("powertrain") == "bet":
                switch = y
                break
        r = ranking.get(tid, {})
        vid = r.get("vehicle_id") or ""
        rows.append(
            {
                "id": tid,
                "vehicle": vid,
                "class": v.get("class"),
                "in_scope": v.get("in_scope"),
                "km": _num(v.get("annual_km")),
                "kwh_km": _num(energy.get(str(vid))) if vid else None,
                "dcost": _num(r.get("cost_difference_eur_per_year")),
                "switch": switch,
            }
        )
    rows.sort(key=lambda r: (r["switch"] is None, r["switch"] or 0, r["class"] or 9, str(r["id"])))
    return rows


# --------------------------------------------------------------------------- svg helpers
def _scale(d0: float, d1: float, r0: float, r1: float):
    span = (d1 - d0) or 1.0
    return lambda v: r0 + (v - d0) / span * (r1 - r0)


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    import math

    exp = 10 ** math.floor(math.log10(value))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * exp >= value:
            return m * exp
    return 10 * exp


def _nice_step(span: float, target: int = 4) -> float:
    import math

    raw = span / max(target, 1)
    exp = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        if m * exp >= raw:
            return m * exp
    return 10 * exp


def _axis(vmin: float, vmax: float, target: int = 4) -> Tuple[float, float, List[float]]:
    """Rounded axis limits and ticks on steps of 1, 2, 2.5 or 5 times a power of ten."""
    import math

    step = _nice_step((vmax - min(vmin, 0.0)) or 1.0, target)
    hi = math.ceil(vmax / step) * step
    lo = min(vmin, 0.0) * 1.25 if vmin > -step else math.floor(vmin / step) * step
    ticks, v = [], (0.0 if vmin > -step else lo)
    while v <= hi + step * 1e-9:
        ticks.append(round(v, 10))
        v += step
    return lo, hi, ticks


def _tick(v: float) -> str:
    return f"{v:g}".replace("-", MINUS)


def svg_cumulative(years: List[int], bet: List[Optional[float]], diesel: Optional[List[Optional[float]]]) -> str:
    """Cumulative discounted cost after each stage, electrification path against the diesel fleet."""
    W, H, L, R, T, B = 640, 300, 40, 150, 28, 30
    cum_b, acc = [], 0.0
    for v in bet:
        acc += v or 0.0
        cum_b.append(acc)
    cum_d = None
    if diesel:
        cum_d, acc = [], 0.0
        for v in diesel:
            acc += v or 0.0
            cum_d.append(acc)
    _, vmax, ticks = _axis(0.0, max(cum_b + (cum_d or [])) / 1e6)
    x = _scale(0, len(years) - 1, L + 10, W - R)
    y = _scale(0, vmax, H - B, T)
    out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Cumulative discounted cost'>"]
    for tv in ticks:
        out.append(f"<line x1='{L}' x2='{W - R}' y1='{y(tv):.1f}' y2='{y(tv):.1f}' stroke='var(--grid)'/>")
        out.append(f"<text x='{L - 8}' y='{y(tv) + 4:.1f}' text-anchor='end'>{_tick(tv)}</text>")
    for i, yr in enumerate(years):
        out.append(f"<text x='{x(i):.1f}' y='{H - 8}' text-anchor='middle'>{yr}</text>")

    def path(vals, color, dash=""):
        pts = " ".join(f"{x(i):.1f},{y(v / 1e6):.1f}" for i, v in enumerate(vals))
        return (
            f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.5' "
            f"stroke-linejoin='round' stroke-linecap='round' {dash}/>"
        )

    if cum_d:
        top = [f"{x(i):.1f},{y(v / 1e6):.1f}" for i, v in enumerate(cum_d)]
        bot = [f"{x(i):.1f},{y(v / 1e6):.1f}" for i, v in reversed(list(enumerate(cum_b)))]
        out.append(f"<polygon points='{' '.join(top + bot)}' fill='var(--bet)' opacity='0.08'/>")
        out.append(path(cum_d, "var(--diesel)", "stroke-dasharray='6 5'"))
    out.append(path(cum_b, "var(--bet)"))
    for i, yr in enumerate(years):
        tip = f"after stage {yr}\nElectrification path {cum_b[i] / 1e6:,.2f} M EUR"
        if cum_d:
            tip += f"\nDiesel fleet {cum_d[i] / 1e6:,.2f} M EUR"
        out.append(
            f"<rect x='{x(i) - 22:.1f}' y='{T}' width='44' height='{H - B - T}' fill='transparent' "
            f"data-tip='{_e(tip)}'/>"
        )
        out.append(
            f"<circle cx='{x(i):.1f}' cy='{y(cum_b[i] / 1e6):.1f}' r='4' fill='var(--bet)' "
            f"stroke='var(--card)' stroke-width='2' pointer-events='none'/>"
        )
        if cum_d:
            out.append(
                f"<circle cx='{x(i):.1f}' cy='{y(cum_d[i] / 1e6):.1f}' r='4' fill='var(--diesel)' "
                f"stroke='var(--card)' stroke-width='2' pointer-events='none'/>"
            )
    xe = x(len(years) - 1) + 12
    yb = y(cum_b[-1] / 1e6)
    if cum_d:
        yd = y(cum_d[-1] / 1e6)
        if abs(yd - yb) < 30:
            yd, yb = (yd - 15, yb + 15) if yd < yb else (yd + 15, yb - 15)
        out.append(f"<text x='{xe:.1f}' y='{yd - 2:.1f}' class='lab'>Diesel fleet</text>")
        out.append(f"<text x='{xe:.1f}' y='{yd + 13:.1f}' class='strong'>{cum_d[-1] / 1e6:,.2f} M EUR</text>")
    out.append(f"<text x='{xe:.1f}' y='{yb - 2:.1f}' class='lab'>Electrification path</text>")
    out.append(f"<text x='{xe:.1f}' y='{yb + 13:.1f}' class='strong'>{cum_b[-1] / 1e6:,.2f} M EUR</text>")
    out.append("<text x='0' y='12'>M EUR</text>")
    out.append("</svg>")
    return "".join(out)


def svg_fleet(years: List[int], fleets: List[List[str]]) -> str:
    """Fleet per stage: one square per truck (blue battery electric, gray diesel), or a stacked bar for large
    fleets."""
    n = max((len(f) for f in fleets), default=0)
    W = 380
    if n == 0:
        return "<p class='q'>No vehicle records in this run.</p>"
    if n <= 40:
        col_w = (W - 10) / len(years)
        cell = 14.0 if n <= 12 else 9.0
        cols = max(1, int((col_w * 0.8) // (cell * 1.25)))
        rows = -(-n // cols)
        H = rows * cell * 1.25 + 30
        out = [f"<svg viewBox='0 0 {W} {H:.0f}' role='img' aria-label='Fleet per stage'>"]
        for i, (yr, fl) in enumerate(zip(years, fleets)):
            bet = sum(1 for p in fl if p == "bet")
            x0 = 10 + i * col_w + (col_w - (cols * cell * 1.25 - cell * 0.25)) / 2
            for k, p in enumerate(sorted(fl, key=lambda p: p != "bet")):
                r, c = divmod(k, cols)
                yy = (rows - 1 - r) * cell * 1.25
                color = "var(--bet)" if p == "bet" else "var(--diesel)"
                out.append(
                    f"<rect x='{x0 + c * cell * 1.25:.1f}' y='{yy:.1f}' width='{cell:.1f}' height='{cell:.1f}' "
                    f"rx='3' fill='{color}' opacity='{1 if p == 'bet' else 0.55}'/>"
                )
            out.append(
                f"<rect x='{10 + i * col_w:.1f}' y='0' width='{col_w:.1f}' height='{H - 22:.0f}' "
                f"fill='transparent' data-tip='{_e(f'{yr}: {bet} of {len(fl)} battery electric')}'/>"
            )
            out.append(f"<text x='{10 + (i + 0.5) * col_w:.1f}' y='{H - 6:.0f}' text-anchor='middle'>{yr}</text>")
        out.append("</svg>")
        return "".join(out)
    H, top, bot = 200, 10, 24
    col_w = (W - 50) / len(years)
    y = _scale(0, n, H - bot, top)
    out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Fleet per stage'>"]
    for i, (yr, fl) in enumerate(zip(years, fleets)):
        bet = sum(1 for p in fl if p == "bet")
        x0 = 50 + i * col_w + col_w * 0.2
        w = col_w * 0.6
        out.append(
            f"<rect x='{x0:.1f}' y='{y(len(fl)):.1f}' width='{w:.1f}' height='{y(bet) - y(len(fl)) - 2:.1f}' "
            f"rx='4' fill='var(--diesel)' opacity='0.55'/>"
        )
        out.append(
            f"<rect x='{x0:.1f}' y='{y(bet):.1f}' width='{w:.1f}' height='{y(0) - y(bet):.1f}' rx='4' "
            f"fill='var(--bet)' data-tip='{_e(f'{yr}: {bet} of {len(fl)} battery electric')}'/>"
        )
        out.append(f"<text x='{x0 + w / 2:.1f}' y='{H - 6}' text-anchor='middle'>{yr}</text>")
    out.append(f"<text x='0' y='{y(n) + 10:.0f}' class='lab'>{n}</text></svg>")
    return "".join(out)


def svg_mini_bars(years: List[int], values: List[Optional[float]], unit: str, digits: int = 0) -> str:
    """One small bar chart of an installed size per stage, darker where the stage adds capacity."""
    W, H, B = 220, 96, 18
    vals = [v or 0.0 for v in values]
    vmax = _nice_max(max(vals) if vals else 0.0)
    y = _scale(0, vmax, H - B, 14)
    bw = W / len(years)
    out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{_e(unit)} per stage'>"]
    out.append(f"<line x1='0' x2='{W}' y1='{H - B}' y2='{H - B}' stroke='var(--line)'/>")
    prev = 0.0
    for i, (yr, v) in enumerate(zip(years, vals)):
        added = v > prev + 1e-9
        h = max(y(0) - y(v), 0.0)
        x0 = i * bw + bw * 0.18
        w = bw * 0.64
        tip = f"{yr}: {_f(v, digits)} {unit}" + (f"\nadded {_f(v - prev, digits)} {unit}" if added and i > 0 else "")
        if h > 0:
            out.append(
                f"<path d='M{x0:.1f},{y(0):.1f} v{-max(h - 3, 0):.1f} q0,-3 3,-3 h{w - 6:.1f} q3,0 3,3 "
                f"v{max(h - 3, 0):.1f} z' fill='var(--bet)' opacity='{1 if (added or i == 0) else 0.45}'/>"
            )
        out.append(
            f"<rect x='{i * bw:.1f}' y='0' width='{bw:.1f}' height='{H - B}' fill='transparent' data-tip='{_e(tip)}'/>"
        )
        if i in (0, len(years) - 1):
            out.append(f"<text x='{x0 + w / 2:.1f}' y='{H - 4}' text-anchor='middle'>{yr}</text>")
        prev = v
    out.append(f"<text x='{W}' y='10' text-anchor='end' class='strong'>{_f(vals[-1], digits)}</text></svg>")
    return "".join(out)


def svg_cost_stack(years: List[int], costs: List[Dict[str, Optional[float]]]) -> str:
    """Discounted cost per stage: energy system and battery electric trucks, diesel trucks, toll above zero, GHG
    quota revenue below zero."""
    W, H, L, T, B = 960, 270, 40, 30, 28
    tops = [(c["system"] or 0) + c["diesel"] + c["toll"] for c in costs]
    lows = [c["quota"] for c in costs]
    vmin, vmax, ticks = _axis(min(lows) / 1e6, max(tops) / 1e6)
    y = _scale(vmin, vmax, H - B, T)
    bw = (W - L) / len(years)
    out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Cost per stage'>"]
    for tv in ticks:
        out.append(f"<line x1='{L}' x2='{W}' y1='{y(tv):.1f}' y2='{y(tv):.1f}' stroke='var(--grid)'/>")
        out.append(f"<text x='{L - 8}' y='{y(tv) + 4:.1f}' text-anchor='end'>{_tick(tv)}</text>")
    out.append(f"<line x1='{L}' x2='{W}' y1='{y(0):.1f}' y2='{y(0):.1f}' stroke='var(--ink2)' stroke-width='1'/>")
    parts = [
        ("system", "var(--bet)", "Energy system and battery electric trucks"),
        ("diesel", "var(--diesel)", "Diesel trucks"),
        ("toll", "var(--toll)", "Toll"),
    ]
    for i, (yr, c) in enumerate(zip(years, costs)):
        x0 = L + i * bw + bw * 0.3
        w = bw * 0.4
        base = 0.0
        tip = [f"Stage {yr}, discounted"]
        for key, color, label in parts:
            v = (c[key] or 0.0) / 1e6
            if v > 0:
                h = y(base) - y(base + v)
                out.append(
                    f"<rect x='{x0:.1f}' y='{y(base + v) + 1:.1f}' width='{w:.1f}' "
                    f"height='{max(h - 2, 0.5):.1f}' "
                    f"rx='3' fill='{color}'/>"
                )
            tip.append(f"{label} {v:,.2f}")
            base += v
        q = c["quota"] / 1e6
        if q < 0:
            out.append(
                f"<rect x='{x0:.1f}' y='{y(0) + 1:.1f}' width='{w:.1f}' "
                f"height='{max(y(q) - y(0) - 1, 0.5):.1f}' "
                f"rx='3' fill='var(--quota)'/>"
            )
        tip.append(f"GHG quota revenue {q:,.2f}")
        tip.append(f"Stage total {(c['tco'] or 0) / 1e6:,.2f} M EUR")
        out.append(
            f"<rect x='{L + i * bw:.1f}' y='{T}' width='{bw:.1f}' height='{H - B - T}' fill='transparent' "
            f"data-tip='{_e(chr(10).join(tip))}'/>"
        )
        out.append(
            f"<text x='{x0 + w / 2:.1f}' y='{y(base) - 6:.1f}' text-anchor='middle' class='lab'>"
            f"{(c['tco'] or 0) / 1e6:,.2f}</text>"
        )
        out.append(f"<text x='{x0 + w / 2:.1f}' y='{H - 8}' text-anchor='middle'>{yr}</text>")
    out.append("<text x='0' y='12'>M EUR</text></svg>")
    return "".join(out)


def _legend(items: Sequence[Tuple[str, str]]) -> str:
    return (
        "<div class='legend'>"
        + "".join(f"<span><i style='background:{c}'></i>{_e(t)}</span>" for c, t in items)
        + "</div>"
    )


# --------------------------------------------------------------------------- page
def build_overview(
    run_dir: Path,
    depot: Optional[str] = None,
    label: Optional[str] = None,
    outputs_root: Optional[Path] = None,
    report_name: str = "report.html",
) -> str:
    """Return the HTML of the run overview page of `run_dir`, with the stage outputs of the depot.

    The depot is derived from the run when not given. Stage outputs are read below `outputs_root/<depot>`,
    by default outputs/ of the repository.
    """
    from tandem.depots import ROOT

    from . import stages as stage_sections
    from .dashboard import load_run

    run_dir = Path(run_dir)
    manifest, stages = load_run(run_dir)
    depot = depot or stage_sections.depot_for_run(run_dir, manifest)
    shown = stage_sections.depot_label(depot, label)
    outputs_root = Path(outputs_root) if outputs_root is not None else ROOT / "outputs"
    outputs_dir = outputs_root / depot if depot else None
    run_id = manifest.get("run_id") or run_dir.name
    variant = (manifest.get("run") or {}).get("name") or run_dir.name
    illustrative = "illustrative" in str(run_id)
    solver = manifest.get("solver") or "n/a"
    runtime = _num(manifest.get("runtime_s"))
    years = sorted(int(y) for y in stages) if stages else []

    head = (
        f"<p class='over'>TANDEM run overview</p><h1>{_e(shown)}</h1>"
        f"<p class='meta'>Variant <b>{_e(variant)}</b>, run <code>{_e(run_id)}</code>, solver {_e(solver)}"
        + (f", {runtime / 60:.1f} min" if runtime else "")
        + "</p>"
    )
    note = (
        (
            "<div class='note'><b>Synthetic example.</b> The trucks, the site and the building load are invented "
            "and the simulated period is four weeks. The page shows how TANDEM works, its numbers are no results."
            "</div>"
        )
        if illustrative or depot == "example"
        else ""
    )
    if not years:
        return _page(
            shown,
            head + note + "<div class='card'><h2>No stage results in this run</h2>"
            f"<p class='q'>See <a href='{_e(report_name)}'>the technical report</a>.</p></div>",
        )

    configured = (manifest.get("parameters", {}) or {}).get("stages")
    totals = summarise(run_all_checks(stages, configured))
    solved = sum(1 for y in years if stages[str(y)].get("status") == "successful")
    pill_ok = "<span class='ok'>&#10003;</span>"
    pill_no = "<span class='no'>&#10007;</span>"
    pills = (
        "<div class='pills'>"
        f"<span class='pill'>{pill_ok if solved == len(years) else pill_no}<b>{solved} of {len(years)}</b> "
        "stages solved</span>"
        f"<span class='pill'>{pill_ok if totals.get('fail', 0) == 0 else pill_no}<b>{totals.get('pass', 0)}</b> "
        f"checks passed, <b>{totals.get('fail', 0)}</b> failed, {totals.get('skip', 0)} not evaluable</span>"
        f"<span class='pill'>{years[0]} to {years[-1] + 4}, six five-year stages</span></div>"
    )

    costs = [stage_costs(stages[str(y)]) for y in years]
    tco = sum((c["tco"] or 0.0) for c in costs)
    twin_dir = find_diesel_twin(run_dir, manifest)
    twin_costs = None
    twin_tco = None
    twin_manifest: Dict = {}
    if twin_dir is not None:
        twin_manifest, twin_stages = load_run(twin_dir)
        if all(str(y) in twin_stages for y in years):
            twin_costs = [stage_costs(twin_stages[str(y)])["tco"] or 0.0 for y in years]
            twin_tco = sum(twin_costs)
    last = stages[str(years[-1])]
    fleets = [[v.get("powertrain") for v in stages[str(y)].get("vehicles", []) or []] for y in years]
    n_bet_end = last.get("fleet_electrified")
    n_fleet = last.get("fleet_size")
    first_switch = next((y for y, fl in zip(years, fleets) if "bet" in fl), None)

    gap_txt, gap_sub = "n/a", f"Diesel twin not found. Run <code>{_e(variant.replace('_base', '_diesel_only'))}</code>."
    if twin_tco:
        gap = tco - twin_tco
        gap_txt = f"{_signed_meur(gap)}<small>M EUR</small>"
        gap_sub = f"{100 * gap / twin_tco:+.1f} % of the diesel fleet's cost, ".replace("-", MINUS) + (
            "electrification is cheaper" if gap < 0 else "electrification is dearer"
        )
    kp = manifest.get("kpis") or {}
    co2_b = _num(kp.get("co2_ttw_grid_project_t"))
    co2_d = _num((twin_manifest.get("kpis") or {}).get("co2_ttw_grid_project_t")) if twin_manifest else None
    if co2_b is not None and co2_d is not None:
        co2_txt = f"{(co2_d - co2_b) / 1e3:,.1f}<small>kt CO2</small>"
        co2_sub = (
            f"avoided over the horizon, {100 * (co2_d - co2_b) / co2_d:.0f} % of the diesel fleet's "
            "tailpipe and grid CO2"
        )
    else:
        co2_txt = f"{_f(co2_b / 1e3 if co2_b else None, 1)}<small>kt CO2</small>"
        co2_sub = "tailpipe and grid over the horizon, no diesel twin to compare"
    kpis = (
        "<div class='kpis'>"
        "<div class='kpi'><p class='l'>Total cost of ownership</p>"
        f"<div class='v'>{_meur(tco)}<small>M EUR</small></div>"
        f"<div class='s'>discounted to {years[0]}, electrification path</div></div>"
        f"<div class='kpi'><p class='l'>Against the diesel fleet</p><div class='v'>{gap_txt}</div>"
        f"<div class='s'>{gap_sub}</div></div>"
        f"<div class='kpi'><p class='l'>Battery electric in {years[-1]}</p><div class='v'>{_f(n_bet_end)}"
        f"<small>of {_f(n_fleet)} trucks</small></div><div class='s'>"
        + (f"first switch in the {first_switch} stage" if first_switch else "no truck switches")
        + "</div></div>"
        f"<div class='kpi'><p class='l'>CO2 avoided</p><div class='v'>{co2_txt}</div>"
        f"<div class='s'>{co2_sub}</div></div>"
        "</div>"
    )

    added, prev_n = [], 0
    for y, fl in zip(years, fleets):
        n_b = sum(1 for p in fl if p == "bet")
        if n_b > prev_n:
            added.append(f"<tr><td>{y}</td><td>+{n_b - prev_n}</td><td>{n_b} of {len(fl)}</td></tr>")
        prev_n = n_b
    switch_txt = (
        (
            "<table style='margin-top:14px'><thead><tr><th>Stage</th><th>Switch</th><th>Battery electric</th>"
            f"</tr></thead><tbody>{''.join(added)}</tbody></table>"
        )
        if added
        else ""
    )
    legend_path = [("var(--bet)", "Electrification path")] + ([("var(--diesel)", "Diesel fleet")] if twin_costs else [])
    path_card = (
        "<div class='card'><div class='grid2'><div><h2>Cost over time</h2>"
        "<p class='q'>Cumulative discounted cost after each stage. The shaded gap is the saving.</p>"
        + svg_cumulative(years, [c["tco"] for c in costs], twin_costs)
        + _legend(legend_path)
        + "</div><div><h2>Who switches when</h2><p class='q'>"
        + f"{_f(n_fleet)} trucks. Each square is one truck, blue once it runs "
        "battery electric.</p>"
        + svg_fleet(years, fleets)
        + _legend([("var(--bet)", "battery electric"), ("var(--diesel)", "diesel")])
        + switch_txt
        + "</div></div></div>"
    )

    sizes = [
        ("Photovoltaics", "kWp installed", [_num(stages[str(y)].get("pv_size_total")) for y in years], 1e3, 0),
        ("Stationary storage", "kWh installed", [_num(stages[str(y)].get("ess_size_total")) for y in years], 1e3, 0),
        ("Grid connection", "kW import", [_num(stages[str(y)].get("grid_size_g2s")) for y in years], 1e3, 0),
        ("Charging points", "points at the depot", [_charging_points(run_dir, y) for y in years], 1.0, 0),
    ]
    minis = "".join(
        f"<div class='mini'><h3>{_e(t)}</h3><p class='u'>{_e(u)}</p>"
        + svg_mini_bars(years, [None if v is None else v / s for v in vals], u.split()[0], d)
        + "</div>"
        for t, u, vals, s, d in sizes
    )
    depot_card = (
        "<div class='card'><h2>What the depot builds</h2><p class='q'>Installed size at the end of each "
        "stage. Capacity carries over and never shrinks, darker bars mark stages that add to it.</p>"
        f"<div class='grid4'>{minis}</div></div>"
    )

    cost_card = (
        "<div class='card'><h2>Where the money goes</h2><p class='q'>Discounted cost per stage of the "
        "electrification path. Quota revenue counts below zero, the label is the stage total in M EUR.</p>"
        + svg_cost_stack(years, costs)
        + _legend(
            [
                ("var(--bet)", "Energy system and battery electric trucks"),
                ("var(--diesel)", "Diesel trucks"),
                ("var(--toll)", "Toll"),
                ("var(--quota)", "GHG quota revenue"),
            ]
        )
        + "</div>"
    )

    rows = truck_rows(stages, years, outputs_dir)
    dmax = max((abs(r["dcost"]) for r in rows if r["dcost"] is not None), default=0.0) or 1.0
    body = []
    for r in rows:
        bar = ""
        if r["dcost"] is not None:
            w = 60 * abs(r["dcost"]) / dmax
            color = "var(--bet)" if r["dcost"] < 0 else "var(--diesel)"
            bar = f"<span class='bar' style='width:{w:.0f}px;background:{color};margin-left:8px'></span>"
        cls = r["class"] if r["in_scope"] is not False else f"{r['class']} (out)"
        vid = f" <span style=color:var(--ink2)>({_e(r['vehicle'])})</span>" if r["vehicle"] else ""
        body.append(
            f"<tr><td>{_e(r['id'])}{vid}</td>"
            f"<td><span class='cls'>{_e(cls)}</span></td><td>{_f(r['km'])}</td>"
            f"<td>{_f(r['kwh_km'], 2)}</td><td>{_fs(r['dcost'])}{bar}</td>"
            f"<td><b>{r['switch'] or 'stays diesel'}</b></td></tr>"
        )
    truck_card = (
        "<div class='card'><h2>The trucks</h2><p class='q'>Class 1 charges at the depot alone, class 2 needs "
        "public charging on the way, class 3 stays diesel. The cost difference is the screening of "
        "<code>tandem rank</code> (battery electric minus diesel per year, negative is cheaper), the "
        "switching stage comes from this run.</p><table><thead><tr><th>Truck</th><th>Class</th>"
        "<th>km per year</th><th>kWh per km</th><th>Cost difference, EUR per year</th>"
        f"<th>Switches in</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )

    more = (
        f"<details><summary>Data, checks and method</summary><ul>"
        f"<li><a href='{_e(report_name)}'>Technical report</a>: stages 1 to 4 of this depot in detail, all "
        f"plausibility checks, methodology and the REVOL-E-TION output.</li>"
        "<li><code>manifest.yaml</code>: run ID, commit, solver, input hashes and KPIs. <code>RUN.md</code>: "
        "configs as run and every assumption that is not fully sourced.</li>"
        "<li><code>multi_stage_results.json</code> and <code>stages/</code>: all numbers of this page, "
        "per stage.</li>"
        "<li>Costs are real EUR, discounted to the first stage. The diesel fleet is the run "
        f"<code>{_e(twin_dir.name if twin_dir else variant.replace('_base', '_diesel_only'))}</code> under the "
        "same assumptions.</li></ul></details>"
    )
    foot = "<p class='foot'>TANDEM, Trucks AND Energy systems, Multi-stage. Built from the run's own files.</p>"
    return _page(shown, head + pills + note + kpis + path_card + cost_card + depot_card + truck_card + more + foot)


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}, TANDEM run overview</title><style>{CSS}</style></head>"
        f"<body><div class='ov'><div class='wrap'>{body}</div></div><div id='tip'></div>"
        f"<script>{JS}</script></body></html>"
    )


def write_overview(
    run_dir: Path, depot: Optional[str] = None, label: Optional[str] = None, outputs_root: Optional[Path] = None
) -> Path:
    """Write the overview page as dashboard.html into the run folder and return its path."""
    run_dir = Path(run_dir)
    out = run_dir / "dashboard.html"
    out.write_text(build_overview(run_dir, depot=depot, label=label, outputs_root=outputs_root), encoding="utf-8")
    return out


def refresh_base_twin(run_dir: Path, outputs_root: Optional[Path] = None) -> Optional[Path]:
    """After a diesel-only run, rewrite the overview of its electrification run if that one already exists.

    The quickstart and most series run the base variant before its diesel twin, so the overview of the base run is
    written while the twin is still missing. ``<x>_diesel_only`` refreshes ``<x>_base`` (or ``<x>``). Returns the
    rewritten page, or None."""
    run_dir = Path(run_dir)
    name = run_dir.name
    if "_diesel_only" not in name:
        return None
    for cand in dict.fromkeys([name.replace("_diesel_only", "_base"), name.replace("_diesel_only", "")]):
        base = run_dir.parent / cand
        if cand != name and (base / "multi_stage_results.json").is_file():
            return write_overview(base, outputs_root=outputs_root)
    return None
