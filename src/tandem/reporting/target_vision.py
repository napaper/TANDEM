"""Draw the target-vision schematic of a run: the depot timeline as self-contained inline SVG,
populated with the run's real numbers.

One function, target_vision_svg(stages), where `stages` is the multi_stage_results
mapping {year -> fields}. No external assets, no matplotlib: the dashboard embeds
the returned string directly.
"""

from __future__ import annotations
import html
from typing import Dict, Any

C_BLUE, C_BLUE_L = "#005293", "#7FB2E0"
C_ORANGE = "#E37222"
C_GREEN, C_GREEN_L = "#6AA84F", "#DCEBD1"
C_GREY = "#B9BDC2"
C_INK, C_MUTE = "#1F3864", "#6B7280"


def _truck(x: float, y: float, fill: str, stroke: str) -> str:
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<rect x="0" y="2" width="13" height="7" rx="1.5" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>'
        f'<rect x="11.5" y="0" width="6.5" height="9" rx="1.2" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>'
        f'<circle cx="4" cy="10.2" r="1.7" fill="{stroke}"/><circle cx="15" cy="10.2" r="1.7" fill="{stroke}"/></g>'
    )


def _fleet(cx: float, top: float, bet: int, ceiling: int, per_row: int) -> str:
    s, dx, dy = [], 21, 15
    x0 = cx - (per_row * dx) / 2 + 2
    for i in range(per_row):  # row 1: depot-chargeable
        x = x0 + i * dx
        if i < bet:
            s.append(_truck(x, top, C_GREEN, "#3F6B30"))
        else:
            s.append(_truck(x, top, C_GREEN_L, C_GREEN))
    for i in range(per_row):  # row 2: non-chargeable (stay diesel)
        s.append(_truck(x0 + i * dx, top + dy, "#EDEFF1", C_GREY))
    return "".join(s)


def _charger(x: float, y: float) -> str:
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<rect x="0" y="0" width="14" height="20" rx="2" fill="#fff" stroke="{C_BLUE}" stroke-width="1.4"/>'
        f'<rect x="3" y="3" width="8" height="6" rx="1" fill="{C_BLUE_L}"/>'
        f'<path d="M7 10 l-2 4 h3 l-2 4" fill="none" stroke="{C_BLUE}" stroke-width="1.3"/>'
        f'<path d="M14 5 q5 0 5 5 v3" fill="none" stroke="{C_BLUE}" stroke-width="1.2"/>'
        f'<circle cx="19" cy="13" r="1.6" fill="{C_BLUE}"/></g>'
    )


def _ess(cx: float, y: float, frac: float) -> str:
    h = 26 + max(0.0, min(1.0, frac)) * 30
    w, x = 46, cx - 23
    cells = "".join(
        f'<line x1="{x + 8 + i * 9:.1f}" y1="{y + 4:.1f}" x2="{x + 8 + i * 9:.1f}" y2="{y + h - 4:.1f}" '
        f'stroke="{C_ORANGE}" stroke-width="1"/>'
        for i in range(4)
    )
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h:.1f}" rx="3" fill="#FBEADF" stroke="{C_ORANGE}" '
        f'stroke-width="1.6"/>'
        + cells
        + f'<path d="M{cx - 4:.1f} {y + h / 2 - 5:.1f} l-3 6 h4 l-3 6" fill="none" stroke="{C_ORANGE}" '
        f'stroke-width="1.4"/>'
    )


def _pv(cx: float, y: float) -> str:
    w, h, x = 52, 22, cx - 26
    panel = (
        f'<polygon points="{x},{y + h} {x + 12},{y} {x + w},{y} {x + w - 12},{y + h}" fill="#FBEADF" '
        f'stroke="{C_ORANGE}" stroke-width="1.6"/>'
    )
    grid = "".join(
        f'<line x1="{x + 12 + i * 10:.1f}" y1="{y}" x2="{x + i * 10:.1f}" y2="{y + h}" stroke="{C_ORANGE}" '
        f'stroke-width="0.8"/>'
        for i in range(1, 5)
    )
    mid = (
        f'<line x1="{x + 6:.1f}" y1="{y + h / 2:.1f}" x2="{x + w - 6:.1f}" y2="{y + h / 2:.1f}" '
        f'stroke="{C_ORANGE}" stroke-width="0.8"/>'
    )
    return panel + grid + mid


def _trafo(cx: float, y: float) -> str:
    x = cx - 20
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<rect x="0" y="0" width="40" height="24" rx="3" fill="#EAF1F8" stroke="{C_BLUE}" stroke-width="1.6"/>'
        f'<circle cx="14" cy="12" r="6" fill="none" stroke="{C_BLUE}" stroke-width="1.4"/>'
        f'<circle cx="24" cy="12" r="6" fill="none" stroke="{C_BLUE}" stroke-width="1.4"/>'
        f'<path d="M32 7 l-3 6 h3 l-3 6" fill="none" stroke="{C_BLUE}" stroke-width="1.3"/></g>'
    )


def _lbl(cx: float, y: float, text: str, color: str, size: float = 12, weight: str = "700") -> str:
    return (
        f'<text x="{cx:.1f}" y="{y:.1f}" text-anchor="middle" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}">{html.escape(text)}</text>'
    )


def target_vision_svg(stages: Dict[str, Any]) -> str:
    """Return the target-vision schematic as an inline SVG string, or an n/a note."""
    years = sorted(int(y) for y in stages) if stages else []
    if len(years) < 2:
        return "<p class='na'>Target vision needs at least two stages of results.</p>"

    def val(y, field, scale=1.0):
        v = stages[str(y)].get(field)
        return None if v is None else v / scale

    bet = {y: (stages[str(y)].get("fleet_electrified") or 0) for y in years}
    total = next((stages[str(y)].get("fleet_size") for y in years if stages[str(y)].get("fleet_size")), None)
    ceiling = max(bet.values()) if bet else 0
    per_row = int(total) if (total and total <= 12) else max(ceiling, 6)
    two_rows = bool(total and total > ceiling)
    ess_vals = [val(y, "ess_size_total", 1000) or 0 for y in years]
    e_lo, e_hi = min(ess_vals), max(ess_vals)

    snaps = [years[0], years[len(years) // 2], years[-1]]
    snaps = sorted(set(snaps))

    X0, X1 = 360, 1180

    def xy(y):
        return X0 + (y - years[0]) / (years[-1] - years[0]) * (X1 - X0)

    Y_FLEET, Y_CHG, Y_ESS, Y_PV, Y_TRAFO, Y_AXIS = 92, 168, 220, 300, 372, 452

    p = []
    for yr in snaps:
        cx = xy(yr)
        p.append(
            f'<line x1="{cx:.1f}" y1="78" x2="{cx:.1f}" y2="{Y_AXIS}" stroke="#E7EAEE" stroke-width="22" '
            f'stroke-linecap="round"/>'
        )

    p.append(f'''<g>
 <rect x="24" y="86" width="150" height="86" rx="4" fill="#EAF1F8" stroke="{C_BLUE}" stroke-width="1.8"/>
 <polygon points="24,86 99,58 174,86" fill="#EAF1F8" stroke="{C_BLUE}" stroke-width="1.8"/>
 <rect x="40" y="112" width="30" height="30" fill="#fff" stroke="{C_BLUE}" stroke-width="1.3"/>
 <rect x="80" y="112" width="30" height="30" fill="#fff" stroke="{C_BLUE}" stroke-width="1.3"/>
 <circle cx="140" cy="110" r="10" fill="#fff" stroke="{C_BLUE}" stroke-width="1.3"/>
 <path d="M130 140 q10 -16 20 0 z" fill="#fff" stroke="{C_BLUE}" stroke-width="1.2"/>
 <text x="99" y="190" text-anchor="middle" font-size="11" font-weight="600" fill="{C_BLUE}">Logistics depot</text>
</g>''')

    def arrow(y, w, color, text, tcol):
        return (
            f'<g><path d="M24 {y} h{w} l16 14 l-16 14 h-{w} z" fill="{color}"/>'
            f'<text x="{24 + w / 2:.1f}" y="{y + 18:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
            f'fill="{tcol}">{text}</text></g>'
        )

    p.append(arrow(232, 150, C_BLUE_L, "Telemetry / driving", "#08375f"))
    p.append(arrow(286, 150, C_BLUE, "Historical load", "#ffffff"))

    p.append(
        f'<path d="M99 74 H{X1 + 8}" stroke="{C_BLUE}" stroke-width="1" stroke-dasharray="3 4" fill="none" '
        f'opacity="0.5"/>'
    )

    for yr in snaps:
        cx = xy(yr)
        p.append(
            _fleet(cx, Y_FLEET, int(bet[yr]), ceiling, per_row)
            if two_rows
            else "".join(
                _truck(
                    cx - per_row * 21 / 2 + 2 + i * 21,
                    Y_FLEET,
                    C_GREEN if i < bet[yr] else C_GREEN_L,
                    "#3F6B30" if i < bet[yr] else C_GREEN,
                )
                for i in range(per_row)
            )
        )
        tot_txt = f" / {int(total)}" if total else ""
        p.append(_lbl(cx, Y_FLEET + 42, f"{int(bet[yr])} BET{tot_txt}", C_GREEN, 11.5))
        _inv = val(yr, "capex_prj", 1e6)
        if _inv is not None:
            p.append(_lbl(cx, Y_FLEET + 56, f"invest {_inv:.2f} M\u20ac", C_MUTE, 9))
        p.append(_charger(cx - 26, Y_CHG))
        p.append(_charger(cx + 6, Y_CHG))
        ev = val(yr, "ess_size_total", 1000) or 0
        frac = 0.5 if e_hi == e_lo else (ev - e_lo) / (e_hi - e_lo)
        p.append(_ess(cx, Y_ESS, frac))
        p.append(_lbl(cx, Y_ESS - 6, f"{ev:,.0f} kWh", C_ORANGE, 12))
        pvv = val(yr, "pv_size_total", 1000)
        p.append(_pv(cx, Y_PV))
        p.append(_lbl(cx, Y_PV - 6, f"{pvv:,.0f} kWp" if pvv is not None else "n/a", C_ORANGE, 12))
        gv = val(yr, "grid_size_g2s", 1000)
        p.append(_trafo(cx, Y_TRAFO))
        p.append(_lbl(cx, Y_TRAFO - 6, f"{gv:,.0f} kW" if gv is not None else "n/a", C_BLUE, 12))

    p.append(f'<line x1="300" y1="{Y_AXIS}" x2="{X1 + 20}" y2="{Y_AXIS}" stroke="{C_INK}" stroke-width="1.6"/>')
    p.append(f'<path d="M{X1 + 20} {Y_AXIS - 5} l10 5 l-10 5" fill="{C_INK}"/>')
    for yr in years:
        cx = xy(yr)
        p.append(
            f'<text x="{cx:.1f}" y="{Y_AXIS + 2:.1f}" text-anchor="middle" font-size="14" font-weight="800" '
            f'fill="{C_GREEN}">&#215;</text>'
        )
        p.append(_lbl(cx, Y_AXIS + 20, str(yr), C_INK, 12, "600"))
        if yr in snaps:
            p.append(
                f'<line x1="{cx:.1f}" y1="{Y_TRAFO + 30:.1f}" x2="{cx:.1f}" y2="{Y_AXIS - 8:.1f}" stroke="{C_MUTE}" '
                f'stroke-width="1" stroke-dasharray="3 4" opacity="0.6"/>'
            )
    p.append(_lbl(X1 + 40, Y_AXIS + 20, "Year", C_INK, 12, "700"))
    ly = 500
    p.append(f'<rect x="360" y="{ly - 9}" width="12" height="12" rx="2" fill="{C_GREEN}"/>')
    p.append(f'<text x="377" y="{ly + 1}" font-size="10.5" fill="{C_MUTE}">battery-electric</text>')
    p.append(f'<rect x="470" y="{ly - 9}" width="12" height="12" rx="2" fill="#EDEFF1" stroke="{C_GREY}"/>')
    p.append(f'<text x="487" y="{ly + 1}" font-size="10.5" fill="{C_MUTE}">diesel / non-chargeable</text>')
    p.append(
        f'<text x="24" y="{ly + 22}" font-size="10.5" fill="{C_MUTE}">Note: PV and the grid connection stay flat while '
        f"existing capacity covers the load; PV is added only in 2050 as the CO&#8322; limit tightens. Storage grows "
        f"each stage with charging demand.</text>"
    )
    for yy, txt in [
        (Y_FLEET + 8, "Fleet"),
        (Y_CHG + 10, "Charging"),
        (Y_ESS + 18, "Storage"),
        (Y_PV + 10, "PV"),
        (Y_TRAFO + 14, "Grid"),
    ]:
        p.append(f'<text x="300" y="{yy}" text-anchor="end" font-size="10.5" fill="{C_MUTE}">{txt}</text>')

    _n = len(years)
    _sim = None
    for _y in years:
        if stages[str(_y)].get("sim_duration_days"):
            _sim = int(stages[str(_y)]["sim_duration_days"])
            break
    _summary = (
        f"{int(total) if total else '?'} trucks ({ceiling} depot-chargeable), "
        f"{_n} stages {years[0]} to {years[-1]}"
        + (f", {_sim}-day representative period" if _sim else "")
        + ", capacity carried forward between stages"
    )
    body = "".join(p)
    return (
        f'<svg viewBox="0 0 1240 545" xmlns="http://www.w3.org/2000/svg" '
        f'font-family="Arial, Helvetica, sans-serif" style="width:100%;height:auto">'
        f'<rect width="1240" height="545" fill="#ffffff"/>'
        f'<text x="24" y="50" font-size="12" fill="{C_MUTE}">Optimised sizing per stage. '
        f"Green trucks = battery-electric; the lower row are non-chargeable trucks (stay diesel).</text>"
        f'<text x="24" y="66" font-size="11" fill="{C_MUTE}">Input: {_summary}</text>'
        f"{body}</svg>"
    )
