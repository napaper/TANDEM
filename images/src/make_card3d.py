"""TANDEM tile in 3D style, written to images/tandem-card.svg.

Depot with PV roof, battery storage, charger and an electric tractor-trailer in oblique view, a grid pylon
behind, a rising six-stage bar, next to an extruded TANDEM word mark. Transparent background (cut out).
PNG export: images/src/README.md.
"""

import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
NAVY, DARK, BLUE, MID, LIGHT, ORANGE = "#072140", "#005293", "#0065BD", "#64A0C8", "#98C6EA", "#E37222"
FONT = 'font-family="Arial Black, Helvetica Neue, Arial, sans-serif"'
FONT2 = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'

# oblique projection: X along the truck (to the back, right and up), Y up, Z across (to the far side, left and up)
KX, KZX, KZY = 0.20, 0.55, 0.32


def P(X, Y, Z):
    """Project a 3D point (X along the truck, Y up, Z across) to SVG coordinates with the oblique projection."""
    return (X - KZX * Z, -Y - KX * X - KZY * Z)


def poly(pts, fill, extra=""):
    """SVG polygon element through the 2D points `pts`, with fill and optional extra attributes."""
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polygon points="{d}" fill="{fill}" {extra}/>'


def side(z0=0.0):  # local (x = X, y = -Y) on the plane Z = z0
    """SVG transform matrix that maps local drawing coordinates onto the side plane Z = z0."""
    ox, oy = -KZX * z0, -KZY * z0
    return f"matrix(1,{-KX},0,1,{ox:.2f},{oy:.2f})"


def front(x0):  # local (u = Z, v = -Y) on the plane X = x0
    """SVG transform matrix that maps local drawing coordinates onto the front plane X = x0."""
    return f"matrix({-KZX},{-KZY},0,1,{x0:.2f},{-KX * x0:.2f})"


def top(y0):  # local (a = X, b = Z) on the plane Y = y0
    """SVG transform matrix that maps local drawing coordinates onto the horizontal plane Y = y0."""
    return f"matrix(1,{-KX},{-KZX},{-KZY},0,{-y0:.2f})"


def box(x0, x1, y0, y1, w, c_top, c_front, c_side, stroke=""):
    """Cuboid from x0 to x1 and y0 to y1 with depth w as SVG: top, front and side faces plus white edge highlights."""
    s = []
    s.append(poly([P(x0, y1, 0), P(x1, y1, 0), P(x1, y1, w), P(x0, y1, w)], c_top, stroke))
    s.append(poly([P(x0, y0, 0), P(x0, y1, 0), P(x0, y1, w), P(x0, y0, w)], c_front, stroke))
    s.append(poly([P(x0, y0, 0), P(x1, y0, 0), P(x1, y1, 0), P(x0, y1, 0)], c_side, stroke))
    s.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in [P(x0, y1, 0), P(x1, y1, 0)])}" fill="none" '
        f'stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.2"/>'
    )
    s.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in [P(x0, y0, 0), P(x0, y1, 0), P(x0, y1, w)])}" '
        f'fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="1.2"/>'
    )
    return "".join(s)


def defs():
    """SVG defs block with the gradients and filters the drawing refers to."""
    return (
        "<defs>"
        # blue truck
        '<linearGradient id="bSide" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3A93E0"/>'
        f'<stop offset="0.55" stop-color="{BLUE}"/><stop offset="1" stop-color="#004A8C"/></linearGradient>'
        '<linearGradient id="bFront" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5AA8EA"/>'
        '<stop offset="1" stop-color="#1F78C8"/></linearGradient>'
        '<linearGradient id="bTop" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#A9D0F0"/>'
        '<stop offset="1" stop-color="#7DB6E6"/></linearGradient>'
        '<linearGradient id="bCab" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1C74C4"/>'
        '<stop offset="1" stop-color="#003D78"/></linearGradient>'
        # white truck
        '<linearGradient id="wSide" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset="1" stop-color="#C9D3DD"/></linearGradient>'
        '<linearGradient id="wFront" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset="1" stop-color="#DCE3EA"/></linearGradient>'
        '<linearGradient id="wTop" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset="1" stop-color="#EEF2F6"/></linearGradient>'
        '<linearGradient id="wCab" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F4F7FA"/>'
        '<stop offset="1" stop-color="#AEBBC8"/></linearGradient>'
        # shared
        '<linearGradient id="glass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#EAF6FF"/>'
        '<stop offset="0.5" stop-color="#9FCBEE"/><stop offset="1" stop-color="#3C6E99"/></linearGradient>'
        '<radialGradient id="rim"><stop offset="0" stop-color="#F2F5F8"/><stop offset="1" stop-color="#8994A0"/>'
        "</radialGradient>"
        '<radialGradient id="shadow"><stop offset="0" stop-color="#0B1A2B" stop-opacity="0.35"/>'
        '<stop offset="1" stop-color="#0B1A2B" stop-opacity="0"/></radialGradient>'
        '<linearGradient id="pv" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2D6AA8"/>'
        f'<stop offset="1" stop-color="{NAVY}"/></linearGradient>'
        f'<linearGradient id="word" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1A5FA8"/>'
        f'<stop offset="1" stop-color="{NAVY}"/></linearGradient>'
        '<linearGradient id="steel" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#8C97A3"/>'
        '<stop offset="1" stop-color="#5A6571"/></linearGradient>'
        '<filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
        '<linearGradient id="wallS" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/><stop '
        'offset="1" stop-color="#D5DEE7"/></linearGradient>'
        '<linearGradient id="wallF" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#EEF3F8"/><stop '
        'offset="1" stop-color="#C3CFDA"/></linearGradient>'
        '<radialGradient id="sunglow"><stop offset="0" stop-color="#FFB36B" stop-opacity="0.7"/><stop offset="1" '
        'stop-color="#FFB36B" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="sunball" cx="0.35" cy="0.35"><stop offset="0" stop-color="#FFC27A"/><stop offset="1" '
        'stop-color="#E37222"/></radialGradient>'
        '<filter id="blur8" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="8"/></filter>'
        '<filter id="blur3" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3"/></filter>'
        '<filter id="feather" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="12"/></filter>'
        '<radialGradient id="pad"><stop offset="0" stop-color="#D6E0EA"/><stop offset="0.7" stop-color="#E4EBF2"/>'
        '<stop offset="1" stop-color="#F4F7FA" stop-opacity="0"/></radialGradient>'
        '<linearGradient id="pack" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6B7784"/><stop offset="1" '
        'stop-color="#2F3943"/></linearGradient>'
        '<linearGradient id="slabTop" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F3F6F9"/><stop '
        'offset="1" stop-color="#DCE4EC"/></linearGradient>'
        '<linearGradient id="yard" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#D3DCE5"/><stop offset="1" '
        'stop-color="#E3E9EF"/></linearGradient>'
        "</defs>"
    )


def wheel(x, y, r=23):
    """Wheel at (x, y) with radius r as SVG circles: tire, rim, hub and six bolts."""
    return (
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="#15191E"/>'
        f'<circle cx="{x}" cy="{y}" r="{r * 0.56:.1f}" fill="url(#rim)"/>'
        f'<circle cx="{x}" cy="{y}" r="{r * 0.2:.1f}" fill="#3B444E"/>'
        + "".join(
            f'<circle cx="{x + r * 0.38 * math.cos(k * math.pi / 3):.1f}" '
            f'cy="{y + r * 0.38 * math.sin(k * math.pi / 3):.1f}" '
            f'r="1.8" fill="#3B444E"/>'
            for k in range(6)
        )
    )


def truck(tx, ty, s, white=False):
    """Tractor-trailer in oblique view as an SVG group at (tx, ty) scaled by s, blue or white paint."""
    p = "w" if white else "b"
    W, LC, HC, T0, T1, HT = 100, 108, 140, 114, 452, 172
    g = [f'<g transform="translate({tx},{ty}) scale({s})">']
    # ground shadow in the ground plane
    g.append(
        f'<g transform="{top(0)}"><ellipse cx="268" cy="14" rx="280" ry="84" fill="url(#shadow)" filter="url(#blur8)"/>'
        f'<rect x="-6" y="-4" width="{T1 + 8}" height="{W + 8}" rx="10" fill="#0B1A2B" fill-opacity="0.16" '
        f'filter="url(#blur3)"/></g>'
    )
    # trailer: front face above the cab, top, side
    g.append(box(T0, T1, 34, HT, W, f"url(#{p}Top)", f"url(#{p}Front)", f"url(#{p}Side)"))
    g.append(f'<g transform="{side()}">')
    g.append(f'<rect x="{T0}" y="{-HT}" width="{T1 - T0}" height="8" fill="#FFFFFF" fill-opacity="0.35"/>')
    for k in range(1, 7):
        xx = T0 + k * (T1 - T0) / 7
        g.append(
            f'<line x1="{xx:.1f}" y1="{-HT + 12}" x2="{xx:.1f}" y2="-40" stroke="#FFFFFF" stroke-opacity="0.13" '
            f'stroke-width="2"/>'
        )
    bolt = "#FFFFFF" if not white else BLUE
    g.append(f'<path d="M300 -150 L268 -98 L290 -98 L276 -54 L318 -114 L294 -114 L310 -150 Z" fill="{bolt}"/>')
    g.append(f'<rect x="{T0 + 18}" y="-62" width="120" height="6" rx="3" fill="{ORANGE}"/>')
    g.append("</g>")
    # chassis
    g.append(box(0, T1 - 6, 18, 34, W - 12, "#2A323B", "#20262D", "#14181D"))
    # cab: top, front, side
    g.append(box(0, LC, 34, HC, W, f"url(#{p}Top)", f"url(#{p}Front)", f"url(#{p}Cab)"))
    # roof fairing between cab and trailer
    g.append(poly([P(18, HC, 0), P(LC, HC, 0), P(LC, HT - 2, 0)], f"url(#{p}Cab)"))
    g.append(poly([P(18, HC, 0), P(LC, HT - 2, 0), P(LC, HT - 2, W), P(18, HC, W)], f"url(#{p}Top)"))
    g.append(
        f'<line x1="{P(18, HC, 0)[0]:.1f}" y1="{P(18, HC, 0)[1]:.1f}" x2="{P(LC, HT - 2, 0)[0]:.1f}" '
        f'y2="{P(LC, HT - 2, 0)[1]:.1f}" stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.2"/>'
    )
    # front face details
    g.append(f'<g transform="{front(0)}">')
    g.append(f'<rect x="8" y="{-HC + 8}" width="{W - 16}" height="44" rx="6" fill="url(#glass)"/>')
    g.append(
        f'<path d="M14 {-HC + 12} L40 {-HC + 12} L22 {-HC + 48} L14 {-HC + 48} Z" fill="#FFFFFF" fill-opacity="0.45"/>'
    )
    g.append(f'<rect x="22" y="-86" width="{W - 44}" height="34" rx="4" fill="#1B232C"/>')
    for yy in range(-80, -54, 7):
        g.append(f'<line x1="26" y1="{yy}" x2="{W - 26}" y2="{yy}" stroke="#4A5866" stroke-width="2"/>')
    g.append('<rect x="6" y="-62" width="14" height="9" rx="2" fill="#FFF3C4"/>')
    g.append(f'<rect x="{W - 20}" y="-62" width="14" height="9" rx="2" fill="#FFF3C4"/>')
    g.append(f'<rect x="2" y="-46" width="{W - 4}" height="12" rx="3" fill="#2A323B"/>')
    g.append("</g>")
    # cab side details
    g.append(f'<g transform="{side()}">')
    g.append(f'<path d="M50 {-HC + 10} L{LC - 8} {-HC + 10} L{LC - 8} -100 L50 -100 Z" fill="url(#glass)"/>')
    g.append(f'<path d="M56 {-HC + 14} L70 {-HC + 14} L60 -104 L56 -104 Z" fill="#FFFFFF" fill-opacity="0.5"/>')
    g.append(f'<line x1="44" y1="{-HC + 8}" x2="44" y2="-38" stroke="#000" stroke-opacity="0.18" stroke-width="2"/>')
    g.append('<rect x="54" y="-90" width="14" height="4" rx="2" fill="#000" fill-opacity="0.3"/>')
    g.append('<rect x="2" y="-46" width="40" height="10" rx="3" fill="#2A323B"/>')
    for x in (44, 338, 386, 432):
        g.append(wheel(x, -22))
    g.append("</g>")
    g.append("</g>")
    return "".join(g)


def charger(tx, ty, s=1.0):
    """Charging column with display and status ring as an SVG group at (tx, ty) scaled by s."""
    g = [f'<g transform="translate({tx},{ty}) scale({s})">']
    g.append(
        f'<g transform="{top(0)}"><ellipse cx="38" cy="-8" rx="46" ry="28" fill="url(#shadow)" filter="url(#blur8)"/>'
        '<rect x="-3" y="-3" width="32" height="32" rx="4" fill="#0B1A2B" fill-opacity="0.18" filter="url(#blur3)"/>'
        "</g>"
    )
    g.append(box(0, 26, 0, 120, 26, "#3A93E0", "#1F78C8", DARK))
    g.append(
        f'<g transform="{side()}"><rect x="4" y="-108" width="18" height="22" rx="3" fill="#BFE9FF"/>'
        '<circle cx="13" cy="-62" r="7" fill="none" stroke="#3FCF7A" stroke-width="3" filter="url(#glow)"/></g>'
    )
    g.append("</g>")
    return "".join(g)


def pylon(x, y, h=330):
    """Grid pylon of height h with lattice, cross arms and cables as SVG, base at (x, y)."""
    g = ['<g stroke="#A3ADB8" stroke-width="2.6" fill="none" stroke-linejoin="round" stroke-linecap="round">']
    b, t = 46, 10
    g.append(f'<path d="M{x - b} {y} L{x - t} {y - h} L{x + t} {y - h} L{x + b} {y}"/>')
    for k in range(1, 6):
        yy = y - h * k / 6
        ww = b - (b - t) * k / 6
        g.append(f'<line x1="{x - ww:.1f}" y1="{yy:.1f}" x2="{x + ww:.1f}" y2="{yy:.1f}" stroke-width="1.6"/>')
        yp = y - h * (k - 1) / 6
        wp = b - (b - t) * (k - 1) / 6
        g.append(
            f'<path d="M{x - wp:.1f} {yp:.1f} L{x + ww:.1f} {yy:.1f} M{x + wp:.1f} {yp:.1f} L{x - ww:.1f} {yy:.1f}" '
            f'stroke-width="1.3"/>'
        )
    for yy, ww in ((y - h + 30, 70), (y - h + 75, 56)):
        g.append(f'<line x1="{x - ww}" y1="{yy}" x2="{x + ww}" y2="{yy}" stroke-width="2.6"/>')
    g.append("</g>")
    for yy, ww in ((y - h + 30, 70), (y - h + 75, 56)):
        g.append(f'<path d="M{x + ww} {yy + 6} q120 30 250 14" fill="none" stroke="#A3ADB8" stroke-width="1.2"/>')
    g.append(
        f'<path d="M{x - 56} {y - h + 81} Q{x - 120} {y - h + 96} {x - 192} {y - h + 94}" fill="none" stroke="#A3ADB8" '
        f'stroke-width="1.2"/>'
    )
    return "".join(g)


def pv_array(tx, ty, s=1.0):
    """Ground-mounted PV array of two rows of four tilted modules as an SVG group at (tx, ty) scaled by s."""
    g = [f'<g transform="translate({tx},{ty}) scale({s})">']
    # tilted modules: rows along X, tilted towards the viewer
    for r in range(2):
        for c in range(4):
            x0, z0 = c * 46, r * 40
            pts = [
                P(x0, 40 + z0 * 0.5, z0),
                P(x0 + 42, 40 + z0 * 0.5, z0),
                P(x0 + 42, 58 + z0 * 0.5, z0 + 34),
                P(x0, 58 + z0 * 0.5, z0 + 34),
            ]
            g.append(poly(pts, "url(#pv)", 'stroke="#BFD9F0" stroke-width="1.5"'))
    for x0 in (4, 180):
        a, b = P(x0, 0, 10), P(x0, 46, 10)
        g.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#5A6571" stroke-width="4"/>'
        )
    g.append("</g>")
    return "".join(g)


def hall(tx, ty):
    """Depot hall with PV roof, roller doors and window band as an SVG group at (tx, ty)."""
    L, H, D = 250, 120, 170
    g = [f'<g transform="translate({tx},{ty})">']
    g.append(
        f'<g transform="{top(0)}"><ellipse cx="{L / 2 + 40}" cy="{D / 2 - 40}" rx="{L * 0.8}" ry="{D * 0.85}" '
        f'fill="url(#shadow)" filter="url(#blur8)"/>'
        f'<rect x="-4" y="-4" width="{L + 8}" height="{D + 8}" rx="6" fill="#0B1A2B" fill-opacity="0.14" '
        f'filter="url(#blur3)"/></g>'
    )
    g.append(box(0, L, 0, H, D, "#DDE5EC", "url(#wallF)", "url(#wallS)"))
    # PV roof: modules on the flat roof
    g.append(f'<g transform="{top(H)}">')
    for c in range(6):
        for r in range(4):
            g.append(
                f'<rect x="{8 + c * 40}" y="{8 + r * 40}" width="36" height="36" fill="url(#pv)" stroke="#BFD9F0" '
                f'stroke-width="1.2"/>'
            )
    g.append("</g>")
    # parapet edge
    g.append(poly([P(0, H, 0), P(L, H, 0), P(L, H + 6, 0), P(0, H + 6, 0)], DARK))
    g.append(poly([P(0, H, 0), P(0, H + 6, 0), P(0, H + 6, D), P(0, H, D)], "#1F78C8"))
    # side face: roller doors and window band
    g.append(f'<g transform="{side()}">')
    for x0 in (120, 186):
        g.append(f'<rect x="{x0}" y="-86" width="54" height="86" fill="#C9D4DE" stroke="#8C99A6" stroke-width="1.5"/>')
        for yy in range(-80, 0, 9):
            g.append(f'<line x1="{x0 + 2}" y1="{yy}" x2="{x0 + 52}" y2="{yy}" stroke="#A7B4C1" stroke-width="1.5"/>')
    g.append('<rect x="14" y="-104" width="90" height="16" rx="2" fill="url(#glass)"/>')
    g.append(f'<rect x="0" y="-{H}" width="{L}" height="7" fill="{BLUE}"/>')
    g.append("</g>")
    g.append(
        f'<g transform="{front(0)}"><rect x="60" y="-70" width="34" height="70" fill="#C9D4DE" stroke="#8C99A6" '
        f'stroke-width="1.5"/></g>'
    )
    g.append("</g>")
    return "".join(g)


def battery(tx, ty):
    """Battery storage cabinet with a battery symbol as an SVG group at (tx, ty)."""
    L, H, D = 80, 62, 54
    g = [f'<g transform="translate({tx},{ty})">']
    g.append(
        f'<g transform="{top(0)}"><ellipse cx="{L / 2 + 26}" cy="{D / 2 - 26}" rx="{L * 0.85}" ry="{D}" '
        f'fill="url(#shadow)" filter="url(#blur8)"/>'
        f'<rect x="-3" y="-3" width="{L + 6}" height="{D + 6}" rx="5" fill="#0B1A2B" fill-opacity="0.16" '
        f'filter="url(#blur3)"/></g>'
    )
    g.append(box(0, L, 0, H, D, "#A9D0F0", "#3A93E0", "url(#bSide)"))
    g.append(
        f'<g transform="{side()}"><rect x="28" y="-50" width="24" height="38" rx="3" fill="none" stroke="#FFFFFF" '
        f'stroke-width="3"/>'
        '<rect x="35" y="-55" width="10" height="5" rx="1.5" fill="#FFFFFF"/>'
        '<rect x="32" y="-32" width="16" height="16" rx="1" fill="#7FE0A0"/></g>'
    )
    g.append("</g>")
    return "".join(g)


def sun(x, y):
    """Sun with a soft glow at (x, y) as SVG circles."""
    return (
        f'<circle cx="{x}" cy="{y}" r="64" fill="url(#sunglow)"/>'
        f'<circle cx="{x}" cy="{y}" r="24" fill="url(#sunball)"/>'
    )


def stages3d(tx, ty):
    """Six bars of rising height for the stages 2025 to 2050 with year labels, as an SVG group at (tx, ty)."""
    cols = ("#D6E8F7", "#A9D0F0", "#7DB6E6", "#3A93E0", BLUE, DARK)
    g = [f'<g transform="translate({tx},{ty})">']
    for k, (col, yr) in enumerate(zip(cols, range(2025, 2051, 5))):
        x0, h = k * 50, 10 + 8 * k
        dx, dy = 6, -4  # shallow depth offset
        g.append(
            f'<path d="M{x0} {-h} l{dx} {dy} h36 l{-dx} {-dy} Z" fill="#FFFFFF" fill-opacity="0.85" stroke="{col}" '
            f'stroke-width="1"/>'
        )
        g.append(f'<path d="M{x0 + 36} {-h} l{dx} {dy} v{h} l{-dx} {-dy} Z" fill="{col}" fill-opacity="0.65"/>')
        g.append(f'<rect x="{x0}" y="{-h}" width="36" height="{h}" fill="{col}"/>')
        g.append(
            f'<text x="{x0 + 18}" y="20" {FONT2} font-size="13" font-weight="500" letter-spacing="0.5" fill="#8A96A3" '
            f'text-anchor="middle">{yr}</text>'
        )
    g.append("</g>")
    return "".join(g)


def hall_c(tx, ty, L=200, H=96, D=130):
    """Compact hall for the emblem: flat PV roof, one roller door, window band."""
    g = [f'<g transform="translate({tx:.1f},{ty:.1f})">']
    g.append(
        f'<g transform="{top(0)}"><rect x="-3" y="-3" width="{L + 6}" height="{D + 6}" rx="5" fill="#0B1A2B" '
        f'fill-opacity="0.16" filter="url(#blur3)"/></g>'
    )
    g.append(box(0, L, 0, H, D, "#DDE5EC", "url(#wallF)", "url(#wallS)"))
    g.append(f'<g transform="{top(H)}">')
    nc, nr = 5, 3
    cw, rh = (L - 16) / nc, (D - 16) / nr
    for c in range(nc):
        for r in range(nr):
            g.append(
                f'<rect x="{8 + c * cw:.1f}" y="{8 + r * rh:.1f}" width="{cw - 4:.1f}" height="{rh - 4:.1f}" rx="1.5" '
                f'fill="url(#pv)"/>'
            )
    g.append("</g>")
    g.append(poly([P(0, H, 0), P(L, H, 0), P(L, H + 5, 0), P(0, H + 5, 0)], DARK))
    g.append(poly([P(0, H, 0), P(0, H + 5, 0), P(0, H + 5, D), P(0, H, D)], "#1F78C8"))
    g.append(f'<g transform="{side()}">')
    g.append(f'<rect x="{L - 82}" y="-70" width="62" height="70" fill="#CBD5DF"/>')
    for yy in range(-62, 0, 10):
        g.append(f'<line x1="{L - 80}" y1="{yy}" x2="{L - 22}" y2="{yy}" stroke="#AEBAC6" stroke-width="1.4"/>')
    g.append('<rect x="16" y="-80" width="82" height="13" rx="2" fill="url(#glass)"/>')
    g.append("</g>")
    g.append("</g>")
    return "".join(g)


def battery_c(tx, ty, L=58, H=46, D=46):
    """Compact battery storage cabinet for the emblem as an SVG group at (tx, ty)."""
    g = [f'<g transform="translate({tx:.1f},{ty:.1f})">']
    g.append(
        f'<g transform="{top(0)}"><rect x="-3" y="-3" width="{L + 6}" height="{D + 6}" rx="4" fill="#0B1A2B" '
        f'fill-opacity="0.18" filter="url(#blur3)"/></g>'
    )
    g.append(box(0, L, 0, H, D, "#A9D0F0", "#3A93E0", "url(#bSide)"))
    g.append(
        f'<g transform="{side()}"><rect x="21" y="-37" width="16" height="27" rx="2.5" fill="none" stroke="#FFFFFF" '
        f'stroke-width="2.5"/>'
        '<rect x="26" y="-41" width="6" height="4" rx="1" fill="#FFFFFF"/><rect x="24" y="-24" width="10" height="11" '
        'rx="1" fill="#7FE0A0"/></g>'
    )
    g.append("</g>")
    return "".join(g)


def slab(a0, a1, b0, b1, t=22):
    """Yard slab with visible edge, the front edge carries the six stages 2025 to 2050."""
    g = []
    g.append(poly([P(a0, 0, b0), P(a1, 0, b0), P(a1, -t, b0), P(a0, -t, b0)], "#C7D2DC"))  # front long edge
    g.append(poly([P(a0, 0, b0), P(a0, 0, b1), P(a0, -t, b1), P(a0, -t, b0)], "#B3C0CC"))  # left short edge
    cols = ("#D6E8F7", "#A9D0F0", "#7DB6E6", "#3A93E0", BLUE, DARK)
    seg = (a1 - a0) / 6
    for k, col in enumerate(cols):  # stage band in the front edge
        x0 = a0 + k * seg
        g.append(poly([P(x0 + 3, -6, b0), P(x0 + seg - 3, -6, b0), P(x0 + seg - 3, -16, b0), P(x0 + 3, -16, b0)], col))
    g.append(poly([P(a0, 0, b0), P(a1, 0, b0), P(a1, 0, b1), P(a0, 0, b1)], "url(#slabTop)"))
    g.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in [P(a0, 0, b1), P(a0, 0, b0), P(a1, 0, b0)])}" '
        'fill="none" stroke="#FFFFFF" stroke-width="2" stroke-opacity="0.9"/>'
    )
    # truck bay markings
    for a in (-60, 250):
        p0, p1 = P(a, 0, b0 + 12), P(a, 0, b0 + 92)
        g.append(
            f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="#FFFFFF" '
            f'stroke-width="3"/>'
        )
    return "".join(g)


def prism(profile, w, fill_seg, fill_side):
    """Extrude a counterclockwise side profile [(X, Y), ...] across Z = 0..w. Draws the faces that look to the
    front or up, then the near side face."""
    g = []
    n = len(profile)
    for i in range(n):
        (x0, y0), (x1, y1) = profile[i], profile[(i + 1) % n]
        nx, ny = (y1 - y0), -(x1 - x0)
        if not (nx < -1e-6 or ny > 1e-6):
            continue
        fill = fill_seg(i, nx, ny) if callable(fill_seg) else fill_seg
        g.append(poly([P(x0, y0, 0), P(x1, y1, 0), P(x1, y1, w), P(x0, y0, w)], fill))
    g.append(poly([P(x, y, 0) for x, y in profile], fill_side))
    return "".join(g)


def truck_r(tx, ty, s):
    """Battery electric tractor (two axles, battery packs between them) with a 13.6 m box semi-trailer
    (three axles). About 34.5 units per meter. Cab front at X = 0, trailer from X = 100 to 570."""
    W, TW = 86, 88
    g = [f'<g transform="translate({tx:.1f},{ty:.1f}) scale({s})">']
    g.append(
        f'<g transform="{top(0)}"><ellipse cx="320" cy="10" rx="330" ry="70" fill="url(#shadow)" filter="url(#blur8)"/>'
        '<rect x="-4" y="-2" width="580" height="92" rx="12" fill="#0B1A2B" fill-opacity="0.18" filter="url(#blur3)"/>'
        "</g>"
    )
    g.append(f'<g transform="{side(TW)}">' + "".join(wheel(x, -17, 17) for x in (30, 158, 415, 460, 505)) + "</g>")
    # trailer box
    g.append(box(100, 570, 42, 140, TW, "url(#bTop)", "url(#bFront)", "url(#bSide)"))
    g.append(f'<g transform="{side()}">')
    g.append('<rect x="100" y="-140" width="470" height="5" fill="#FFFFFF" fill-opacity="0.45"/>')
    g.append(
        '<rect x="100" y="-140" width="5" height="98" fill="#004A8C" fill-opacity="0.5"/>'
        '<rect x="565" y="-140" width="5" height="98" fill="#004A8C" fill-opacity="0.5"/>'
    )
    for k in range(1, 10):
        g.append(
            f'<line x1="{100 + k * 47}" y1="-134" x2="{100 + k * 47}" y2="-46" stroke="#FFFFFF" stroke-opacity="0.08" '
            f'stroke-width="1.5"/>'
        )
    g.append('<path d="M352 -128 L326 -88 L344 -88 L333 -54 L367 -101 L348 -101 L360 -128 Z" fill="#FFFFFF"/>')
    g.append('<rect x="100" y="-44" width="470" height="6" fill="#2A323B"/>')
    g.append(
        '<rect x="176" y="-40" width="5" height="30" fill="#3B444E"/><rect x="172" y="-12" width="13" height="4" '
        'rx="1" fill="#3B444E"/>'
    )
    g.append(
        '<rect x="200" y="-38" width="186" height="22" rx="3" fill="#D5DEE7"/>'
        '<rect x="200" y="-38" width="186" height="4" fill="#FFFFFF" fill-opacity="0.6"/>'
    )
    g.append('<rect x="556" y="-24" width="14" height="6" rx="1" fill="#2A323B"/>')
    for x in (415, 460, 505):
        g.append(wheel(x, -17, 17))
    g.append("</g>")
    # tractor chassis
    g.append(box(0, 175, 16, 30, W - 14, "#2A323B", "#20262D", "#14181D"))
    # battery packs between the axles, slightly proud of the frame
    off = P(0, 0, -5)
    g.append(
        f'<g transform="translate({off[0]:.2f},{off[1]:.2f})">'
        + box(50, 136, 12, 46, 8, "#5B6773", "#3F4954", "url(#pack)")
        + f'<g transform="{side()}"><rect x="54" y="-42" width="78" height="3" rx="1.5" fill="#3A93E0"/>'
        '<rect x="54" y="-24" width="78" height="1.5" fill="#FFFFFF" fill-opacity="0.25"/>'
        '<path d="M90 -38 L84 -29 L89 -29 L86 -21 L95 -32 L90 -32 L93 -38 Z" fill="#7FC4FF"/></g></g>'
    )
    # cab with raked windscreen and roof deflector
    cab = [(0, 20), (80, 20), (80, 116), (14, 116), (9, 112), (3, 70), (0, 62)]

    def shade(i, nx, ny):
        return "url(#bTop)" if ny > abs(nx) else "url(#bFront)"

    g.append(prism(cab, W, shade, "url(#bCab)"))
    g.append(prism([(14, 116), (80, 116), (80, 140), (34, 131)], W, "url(#bTop)", "url(#bCab)"))
    p0, p1, p2, p3 = P(3.4, 73, 6), P(8.4, 109, 6), P(8.4, 109, W - 6), P(3.4, 73, W - 6)
    g.append(poly([p0, p1, p2, p3], "url(#glass)"))
    g.append(poly([p0, P(5.4, 87, 6), P(4.6, 81, 26), P(3.4, 73, 16)], "#FFFFFF", 'fill-opacity="0.35"'))
    # front: closed grille, LED headlights, bumper
    g.append(f'<g transform="{front(0)}">')
    g.append(f'<rect x="20" y="-60" width="{W - 40}" height="22" rx="3" fill="#1C4E80"/>')
    for yy in (-55, -49, -43):
        g.append(f'<line x1="24" y1="{yy}" x2="{W - 24}" y2="{yy}" stroke="#2F6CA8" stroke-width="1.4"/>')
    g.append('<rect x="4" y="-46" width="15" height="4" rx="2" fill="#F4FBFF" filter="url(#glow)"/>')
    g.append(f'<rect x="{W - 19}" y="-46" width="15" height="4" rx="2" fill="#F4FBFF" filter="url(#glow)"/>')
    g.append(f'<rect x="1" y="-34" width="{W - 2}" height="12" rx="3" fill="#1E252D"/>')
    g.append("</g>")
    # cab side: window, door, step, wheel arches, charging flap
    g.append(f'<g transform="{side()}">')
    g.append('<path d="M14 -108 L60 -108 L60 -80 L10 -80 Z" fill="url(#glass)"/>')
    g.append('<path d="M18 -105 L30 -105 L22 -83 L13 -83 Z" fill="#FFFFFF" fill-opacity="0.45"/>')
    g.append(
        '<path d="M10 -112 L64 -112 L64 -28 L8 -28" fill="none" stroke="#000" stroke-opacity="0.22" '
        'stroke-width="1.4"/>'
    )
    g.append('<rect x="50" y="-70" width="10" height="3" rx="1.5" fill="#000" fill-opacity="0.35"/>')
    g.append('<rect x="18" y="-26" width="34" height="5" rx="1.5" fill="#1E252D"/>')
    g.append('<rect x="68" y="-60" width="9" height="12" rx="2" fill="#0B2D52" stroke="#7FC4FF" stroke-width="0.8"/>')
    for x in (30, 158):
        g.append(f'<path d="M{x - 23} -20 A23 23 0 0 1 {x + 23} -20" fill="#14181D"/>')
        g.append(wheel(x, -17, 17.5))
    g.append("</g>")
    a, b = P(4, 100, 0), P(-10, 98, -8)
    g.append(
        f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#1E252D" stroke-width="2.5" '
        f'stroke-linecap="round"/>'
    )
    g.append(f'<rect x="{b[0] - 3:.1f}" y="{b[1] - 6:.1f}" width="5" height="12" rx="1.5" fill="#1E252D"/>')
    g.append("</g>")
    return "".join(g)


def emblem():
    """Emblem as SVG: yard slab with pylon, hall, battery storage, truck, charger and charging cable."""

    def T(a, b):
        return P(a, 0, b)

    g = []
    # soft shadow under the whole slab
    g.append(
        f'<g transform="{top(-24)}"><rect x="-150" y="-260" width="470" height="440" rx="30" fill="#0B1A2B" '
        f'fill-opacity="0.18" filter="url(#feather)"/></g>'
    )
    g.append(slab(-140, 300, -240, 170))
    x, y = T(236, 96)
    g.append(pylon_c(x, y))
    x, y = T(10, 0)
    g.append(hall_c(x, y))
    x, y = T(-118, 30)
    g.append(battery_c(x, y))
    x, y = T(-50, -212)
    g.append(truck_r(x, y, 0.55))
    x, y = T(-108, -190)
    g.append(charger(x, y, 0.62))
    c0 = T(-108, -190)
    t0 = T(-50, -212)
    e = P(4, 46, 2)
    c1 = (t0[0] + 0.55 * e[0], t0[1] + 0.55 * e[1])
    g.append(
        f'<path d="M{c0[0] + 4:.1f} {c0[1] - 50:.1f} C {c0[0] + 18:.1f} {c0[1] - 10:.1f}, {c1[0] - 22:.1f} '
        f'{c1[1] + 12:.1f}, {c1[0]:.1f} {c1[1]:.1f}" '
        'fill="none" stroke="#1B232C" stroke-width="3.5" stroke-linecap="round"/>'
    )
    return "".join(g)


def pylon_c(x, y, h=150):
    """Compact grid pylon for the emblem, height h, base at (x, y), with one cable."""
    g = ['<g stroke="#9AA6B2" stroke-width="2.2" fill="none" stroke-linejoin="round" stroke-linecap="round">']
    b, t = 18, 4
    g.append(f'<path d="M{x - b} {y} L{x - t} {y - h} L{x + t} {y - h} L{x + b} {y}"/>')
    for k in range(1, 5):
        yy, yp = y - h * k / 5, y - h * (k - 1) / 5
        ww, wp = b - (b - t) * k / 5, b - (b - t) * (k - 1) / 5
        g.append(
            f'<path d="M{x - wp:.1f} {yp:.1f} L{x + ww:.1f} {yy:.1f} M{x + wp:.1f} {yp:.1f} L{x - ww:.1f} {yy:.1f}" '
            f'stroke-width="1.2"/>'
        )
    g.append(
        f'<line x1="{x - 30}" y1="{y - h + 14}" x2="{x + 30}" y2="{y - h + 14}"/><line x1="{x - 22}" y1="{y - h + 36}" '
        f'x2="{x + 22}" y2="{y - h + 36}"/>'
    )
    g.append("</g>")
    g.append(
        f'<path d="M{x - 30} {y - h + 18} Q{x - 80} {y - h + 40} {x - 118} {y - h + 60}" fill="none" stroke="#9AA6B2" '
        f'stroke-width="1.2"/>'
    )
    return "".join(g)


def card():
    """Complete SVG document of the card: emblem next to the TANDEM word mark, 1200 x 720 px."""
    W, H = 1200, 720
    word = (
        f'<text x="782" y="376" {FONT} font-size="76" font-weight="900" font-style="italic" letter-spacing="2" '
        f'fill="url(#word)">TANDEM</text>'
        f'<rect x="787" y="400" width="56" height="5" rx="2.5" fill="{ORANGE}"/>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-labelledby="t d">'
        '<title id="t">TANDEM</title>'
        '<desc id="d">Emblem: a yard slab in 3D view carrying a depot with photovoltaic roof, battery storage, '
        "charger, "
        "grid pylon and an electric tractor-trailer, the slab edge shows six stages from light to dark blue, next to "
        "the word TANDEM.</desc>"
        + defs()
        + f'<g transform="translate(290,412) scale(1.08)">{emblem()}</g>'
        + word
        + "</svg>"
    )


if __name__ == "__main__":
    (OUT / "tandem-card.svg").write_text(card(), encoding="utf-8")
    print("wrote", OUT / "tandem-card.svg")
