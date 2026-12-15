"""Draw the TANDEM card and logo as SVG.

The artwork shows electric trucks charging at a depot with PV roof, storage and grid, above a six-stage bar
from 2025 to 2050. The card is 1200x720 without tagline, the logo is 640x150. Run as a script, the module
writes only images/tandem-logo.svg. PNG exports for upload use headless Chrome, see images/src/README.md.
"""

from pathlib import Path

NAVY, DARK, BLUE, MID, LIGHT, PALE, ORANGE, GREY = (
    "#072140",
    "#005293",
    "#0065BD",
    "#64A0C8",
    "#98C6EA",
    "#E8F1FA",
    "#E37222",
    "#4A5560",
)
FONT = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'
TAGLINE = "Flottenumstellung, Depot-Energiesystem, Kostenpfade &amp; Hochrechnung"
SUBTITLE = "Trucks AND Energy systems, Multi-stage"
OUT = Path(__file__).resolve().parents[1]


def defs():
    """Return the SVG <defs> block with the gradients for trailers, cabs, glass, PV panels, wall and shadow."""
    return (
        "<defs>"
        f'<linearGradient id="trailer" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2F86D6"/>'
        f'<stop offset="1" stop-color="{BLUE}"/></linearGradient>'
        f'<linearGradient id="trailerB" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#B9D6EE"/>'
        f'<stop offset="1" stop-color="{LIGHT}"/></linearGradient>'
        f'<linearGradient id="cab" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0B63B0"/>'
        f'<stop offset="1" stop-color="{DARK}"/></linearGradient>'
        f'<linearGradient id="cabB" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8DB8DB"/>'
        f'<stop offset="1" stop-color="{MID}"/></linearGradient>'
        '<linearGradient id="glass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#EAF4FC"/>'
        f'<stop offset="1" stop-color="{LIGHT}"/></linearGradient>'
        f'<linearGradient id="pv" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1D4F86"/>'
        f'<stop offset="1" stop-color="{NAVY}"/></linearGradient>'
        '<linearGradient id="wall" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset="1" stop-color="#EEF2F6"/></linearGradient>'
        '<radialGradient id="shadow"><stop offset="0" stop-color="#072140" stop-opacity="0.22"/>'
        '<stop offset="1" stop-color="#072140" stop-opacity="0"/></radialGradient>'
        "</defs>"
    )


def wheel(cx, cy, r):
    """Return SVG circles for one wheel with tire, rim and hub, centered at (cx, cy) with radius r."""
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#1B1F24"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{r * 0.48:.1f}" fill="#AEB7C0"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{r * 0.16:.1f}" fill="#1B1F24"/>'
    )


def truck(x, y, s, back=False):
    """Electric tractor-trailer facing right, local length 416, wheels touch local y=160."""
    t, c = ("trailerB", "cabB") if back else ("trailer", "cab")
    g = [f'<g transform="translate({x},{y}) scale({s})">']
    g.append('<ellipse cx="210" cy="162" rx="225" ry="14" fill="url(#shadow)"/>')
    g.append(f'<rect x="0" y="8" width="292" height="120" rx="9" fill="url(#{t})"/>')
    g.append('<rect x="0" y="8" width="292" height="10" rx="5" fill="#FFFFFF" fill-opacity="0.25"/>')
    for k in range(1, 6):
        g.append(
            f'<line x1="{k * 48.7:.1f}" y1="22" x2="{k * 48.7:.1f}" y2="118" '
            'stroke="#FFFFFF" stroke-opacity="0.12" stroke-width="2"/>'
        )
    g.append('<path d="M156 30 L128 76 L146 76 L134 112 L170 62 L151 62 L163 30 Z" fill="#FFFFFF"/>')
    g.append(f'<rect x="-4" y="128" width="306" height="10" rx="3" fill="{NAVY}"/>')
    g.append(
        '<path d="M300 140 L300 40 Q300 20 320 20 L366 20 Q386 20 394 40 L412 92 Q416 102 416 114 L416 140 Z" '
        f'fill="url(#{c})"/>'
    )
    g.append('<path d="M330 32 L368 32 Q378 32 382 42 L396 82 L330 82 Z" fill="url(#glass)"/>')
    g.append('<path d="M338 38 L352 38 L340 76 L334 76 Z" fill="#FFFFFF" fill-opacity="0.55"/>')
    g.append(f'<line x1="326" y1="90" x2="326" y2="132" stroke="{NAVY}" stroke-opacity="0.35" stroke-width="2"/>')
    g.append(f'<rect x="334" y="96" width="14" height="4" rx="2" fill="{NAVY}" fill-opacity="0.45"/>')
    g.append('<rect x="404" y="104" width="12" height="9" rx="2" fill="#FFE08A"/>')
    g.append(f'<rect x="282" y="136" width="136" height="8" rx="3" fill="{NAVY}"/>')
    for cx in (44, 92, 322, 384):
        g.append(wheel(cx, 140, 20))
    g.append("</g>")
    return "".join(g)


def depot():
    """Return the SVG markup of the depot with grid pylon, PV hall, battery storage, chargers and sun."""
    g = []
    # grid pylon with lines into the hall
    g.append(
        f'<g stroke="{GREY}" stroke-width="4" fill="none" stroke-linejoin="round" stroke-linecap="round">'
        '<path d="M52 470 L76 214 L100 470 M60 386 L92 386 M66 314 L86 314 M58 252 L94 252 M48 232 L104 232 '
        'M60 386 L86 314 M92 386 L66 314"/>'
        "</g>"
    )
    g.append(f'<path d="M104 232 Q150 240 190 300" fill="none" stroke="{GREY}" stroke-width="2.5"/>')
    g.append(f'<path d="M48 232 Q30 250 20 268" fill="none" stroke="{GREY}" stroke-width="2.5"/>')
    # hall with saw-tooth PV roof
    g.append(
        f'<path d="M126 470 L126 330 L190 290 L190 330 L254 290 L254 330 L318 290 L318 330 L346 330 L346 470 Z" '
        f'fill="url(#wall)" stroke="{NAVY}" stroke-width="4" stroke-linejoin="round"/>'
    )
    for x0 in (126, 190, 254):
        g.append(f'<path d="M{x0 + 4} 327 L{x0 + 60} 292 L{x0 + 60} 304 L{x0 + 4} 339 Z" fill="url(#pv)"/>')
        for k in (1, 2, 3):
            xa = x0 + 4 + 14 * k
            g.append(
                f'<line x1="{xa}" y1="{327 - 35 * 14 * k / 56:.1f}" x2="{xa}" y2="{339 - 35 * 14 * k / 56:.1f}" '
                f'stroke="{LIGHT}" stroke-width="1.2"/>'
            )
        g.append(f'<line x1="{x0 + 4}" y1="333" x2="{x0 + 60}" y2="298" stroke="{LIGHT}" stroke-width="1.2"/>')
    # roller door
    g.append(f'<rect x="232" y="380" width="96" height="90" rx="3" fill="#DCE5EE" stroke="{NAVY}" stroke-width="3"/>')
    for yy in range(394, 470, 14):
        g.append(f'<line x1="236" y1="{yy}" x2="324" y2="{yy}" stroke="{MID}" stroke-width="2"/>')
    # battery storage container
    g.append(f'<rect x="142" y="404" width="72" height="66" rx="6" fill="{MID}"/>')
    g.append('<rect x="142" y="404" width="72" height="9" rx="4" fill="#FFFFFF" fill-opacity="0.25"/>')
    g.append('<rect x="166" y="420" width="24" height="38" rx="3" fill="none" stroke="#FFFFFF" stroke-width="3"/>')
    g.append('<rect x="173" y="415" width="10" height="6" rx="1.5" fill="#FFFFFF"/>')
    g.append('<rect x="170" y="440" width="16" height="14" rx="1" fill="#FFFFFF"/>')
    # two chargers with cables to the trucks
    for x0, y0, x1, y1 in ((360, 404, 452, 378), (384, 418, 640, 404)):
        g.append(f'<rect x="{x0}" y="{y0}" width="20" height="{470 - y0}" rx="4" fill="{DARK}"/>')
        g.append(f'<rect x="{x0 + 4}" y="{y0 + 7}" width="12" height="12" rx="2" fill="#7FE0A0"/>')
    g.append(
        f'<path d="M380 424 C 400 424, 420 404, 446 404" fill="none" stroke="{NAVY}" '
        'stroke-width="3.5" stroke-linecap="round"/>'
    )
    # sun
    g.append(f'<circle cx="268" cy="172" r="30" fill="{ORANGE}"/>')
    for k in range(8):
        import math

        a = k * math.pi / 4
        g.append(
            f'<line x1="{268 + 40 * math.cos(a):.1f}" y1="{172 + 40 * math.sin(a):.1f}" '
            f'x2="{268 + 54 * math.cos(a):.1f}" '
            f'y2="{172 + 54 * math.sin(a):.1f}" stroke="{ORANGE}" stroke-width="5" stroke-linecap="round"/>'
        )
    return "".join(g)


def fancy_defs():
    """Return the SVG <defs> block with background, halo, glow, dot pattern and drop shadow definitions."""
    return (
        "<defs>"
        '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset="1" stop-color="#E6F0FA"/></linearGradient>'
        '<radialGradient id="halo" cx="0.5" cy="0.5" r="0.5">'
        f'<stop offset="0" stop-color="{LIGHT}" stop-opacity="0.45"/>'
        f'<stop offset="1" stop-color="{LIGHT}" stop-opacity="0"/></radialGradient>'
        f'<radialGradient id="sunglow" cx="0.5" cy="0.5" r="0.5">'
        '<stop offset="0" stop-color="#FFB36B" stop-opacity="0.75"/>'
        '<stop offset="1" stop-color="#FFB36B" stop-opacity="0"/></radialGradient>'
        f'<linearGradient id="word" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{NAVY}"/>'
        f'<stop offset="1" stop-color="{BLUE}"/></linearGradient>'
        f'<linearGradient id="stage" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{PALE}"/>'
        f'<stop offset="0.5" stop-color="{MID}"/><stop offset="1" stop-color="{DARK}"/></linearGradient>'
        '<pattern id="dots" width="26" height="26" patternUnits="userSpaceOnUse">'
        f'<circle cx="2" cy="2" r="1.6" fill="{MID}" fill-opacity="0.22"/></pattern>'
        '<filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3.5" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
        '<filter id="soft" x="-10%" y="-10%" width="120%" height="140%"><feDropShadow dx="0" dy="6" stdDeviation="8" '
        f'flood-color="{NAVY}" flood-opacity="0.18"/></filter>'
        "</defs>"
    )


def flow(d, color, dur="1.6s", width=4):
    """Glowing dashed energy flow, animated where the viewer supports SMIL (static in PNG)."""
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
        f'stroke-dasharray="2 12" filter="url(#glow)"><animate attributeName="stroke-dashoffset" '
        f'from="28" to="0" dur="{dur}" repeatCount="indefinite"/></path>'
    )


def stages(x0, y0, w):
    """Return the SVG markup of the six rising stage bars from 2025 to 2050 with an arrow and year labels.

    The bars start at x0, have their baseline near y0 + 44 and span the width w in SVG user units.
    """
    g = []
    seg = (w - 5 * 8) / 6
    g.append('<clipPath id="stclip">')
    for k in range(6):
        x = x0 + k * (seg + 8)
        h = 14 + 7 * k
        g.append(f'<rect x="{x:.1f}" y="{y0 + 44 - h}" width="{seg:.1f}" height="{h}" rx="5"/>')
    g.append("</clipPath>")
    g.append(f'<rect x="{x0}" y="{y0 - 10}" width="{w}" height="60" fill="url(#stage)" clip-path="url(#stclip)"/>')
    # rising arrow over the bars
    g.append(
        f'<path d="M{x0 + 10} {y0 + 14} Q{x0 + w * 0.55:.0f} {y0 + 4} {x0 + w - 14} {y0 - 26}" '
        f'fill="none" stroke="{ORANGE}" '
        'stroke-width="4" stroke-linecap="round" filter="url(#glow)"/>'
    )
    g.append(
        f'<path d="M{x0 + w - 30} {y0 - 30} L{x0 + w - 8} {y0 - 30} L{x0 + w - 14} {y0 - 10}" '
        f'fill="none" stroke="{ORANGE}" '
        'stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    for k, yr in enumerate(range(2025, 2051, 5)):
        x = x0 + k * (seg + 8)
        g.append(
            f'<text x="{x + seg / 2:.1f}" y="{y0 + 74}" {FONT} font-size="22" font-weight="600" '
            f'fill="{GREY}" text-anchor="middle">{yr}</text>'
        )
    return "".join(g)


def scene():
    """Return the full depot scene: ground, sun glow, depot, one truck, charging cable and animated energy flows."""
    return (
        f'<ellipse cx="400" cy="472" rx="390" ry="16" fill="{LIGHT}" fill-opacity="0.55"/>'
        f'<rect x="20" y="468" width="760" height="6" rx="3" fill="{LIGHT}"/>'
        f'<circle cx="268" cy="172" r="78" fill="url(#sunglow)"/>'
        + depot()
        + truck(438, 356, 0.74)
        + (
            f'<path d="M404 440 C 420 452, 428 430, 440 426" fill="none" stroke="{NAVY}" '
            'stroke-width="4" stroke-linecap="round"/>'
        )
        + flow("M246 212 Q236 250 226 290", ORANGE)
        + flow("M108 236 Q150 244 186 296", "#F5B700", "1.3s", 3.5)
        + flow("M384 422 C 402 422, 420 404, 446 404", "#3FCF7A", "1.1s", 3.5)
    )


def card():
    """Return the complete 1200x720 SVG card with scene, stage bars, the name TANDEM and the subtitle."""
    W, H = 1200, 720
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'role="img" aria-labelledby="t d">'
        '<title id="t">TANDEM</title>'
        '<desc id="d">An electric tractor-trailer charging at a depot with photovoltaic roof, '
        "battery storage, chargers and "
        "grid connection, with energy flows from sun, grid and charger, "
        "above a rising six-stage bar from 2025 to 2050, "
        "next to the name TANDEM.</desc>"
        + defs()
        + fancy_defs()
        + f'<rect width="{W}" height="{H}" fill="url(#bg)"/>'
        + f'<rect width="{W}" height="{H}" fill="url(#dots)"/>'
        + '<circle cx="360" cy="368" r="330" fill="url(#halo)"/>'
        + f'<g transform="translate(14,20) scale(0.95)" filter="url(#soft)">{scene()}</g>'
        + f'<g transform="translate(14,20) scale(0.95)">{stages(60, 536, 640)}</g>'
        + (
            f'<text x="762" y="340" {FONT} font-size="80" font-weight="800" letter-spacing="1" '
            'fill="url(#word)">TANDEM</text>'
        )
        + f'<rect x="766" y="364" width="90" height="8" rx="4" fill="{ORANGE}"/>'
        + f'<text x="766" y="406" {FONT} font-size="20" fill="{DARK}">{SUBTITLE}</text>'
        + "</svg>"
    )


def logo():
    """Return the complete 640x150 SVG logo with a scaled scene, the word TANDEM and the subtitle."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 150" width="640" height="150" '
        'role="img" aria-labelledby="t d">'
        '<title id="t">TANDEM logo</title>'
        '<desc id="d">An electric tractor-trailer charging at a depot with photovoltaic roof, '
        "battery storage, chargers and "
        "grid connection, next to the word TANDEM.</desc>"
        + defs()
        + fancy_defs()
        + '<rect width="640" height="150" rx="18" fill="#FFFFFF"/>'
        + f'<g transform="translate(4,-44) scale(0.37)">{scene()}</g>'
        + f'<text x="312" y="86" {FONT} font-size="60" font-weight="800" letter-spacing="2" fill="{NAVY}">TANDEM</text>'
        + f'<rect x="314" y="98" width="56" height="4" rx="2" fill="{ORANGE}"/>'
        + f'<text x="314" y="126" {FONT} font-size="17" fill="{DARK}">{SUBTITLE}</text>'
        + "</svg>"
    )


if __name__ == "__main__":
    # the repo tile comes from make_card3d.py since 2026-11-20 (3D style), this script writes only the small logo
    (OUT / "tandem-logo.svg").write_text(logo(), encoding="utf-8")
    print("wrote", OUT / "tandem-logo.svg")
