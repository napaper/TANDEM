"""Generate images/tandem-banner.svg (illustrative, no model data)."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from make_logo import mark  # noqa: E402  (sibling script, path set above)

W, H = 1280, 400
BLUE, DARK, MID, LIGHT, ORANGE, GREY = "#0065BD", "#005293", "#64A0C8", "#98C6EA", "#E37222", "#D9D9D9"
F = 'font-family="Helvetica, Arial, sans-serif"'
o = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
    f'aria-labelledby="t d">',
    '<title id="t">TANDEM banner</title>',
    '<desc id="d">Six planning stages from 2025 to 2050. Diesel trucks (grey) switch to battery electric trucks (blue) '
    "stage by stage, "
    "while the depot adds charging points, photovoltaics and storage. Illustrative, not model results.</desc>",
    f'<rect width="{W}" height="{H}" rx="22" fill="#ffffff"/>',
    f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="22" fill="none" stroke="{LIGHT}" stroke-width="2"/>',
]
# logo mark (same geometry as tandem-logo.svg), scaled
o.append(f'<g transform="translate(52,46) scale(1.42)">{mark()}</g>')
o.append(f'<text x="58" y="290" {F} font-size="64" font-weight="700" letter-spacing="4" fill="#000">TANDEM</text>')
o.append(f'<text x="60" y="324" {F} font-size="20" fill="{DARK}">Trucks AND Energy systems, Multi-stage</text>')
o.append(
    f'<text x="60" y="354" {F} font-size="16" fill="#000">Fleet and depot electrification, planned together</text>'
)
# six stages
years = [2025, 2030, 2035, 2040, 2045, 2050]
bet = [1, 2, 4, 5, 6, 6]
pv = [0, 1, 2, 3, 3, 4]
ess = [0, 0, 1, 1, 2, 2]
cp = [1, 2, 3, 4, 4, 4]
x0, dx, base = 590, 112, 300
o.append(f'<line x1="{x0 - 14}" y1="{base}" x2="{x0 + dx * 6 - 14}" y2="{base}" stroke="#000" stroke-width="2"/>')
o.append(
    f'<path d="M{x0 + dx * 6 - 14} {base - 6} L{x0 + dx * 6 - 2} {base} L{x0 + dx * 6 - 14} {base + 6} Z" fill="#000"/>'
)
for i, y in enumerate(years):
    x = x0 + i * dx
    # depot hall
    o.append(
        f'<path d="M{x} {base} L{x} {base - 70} L{x + 46} {base - 96} L{x + 92} {base - 70} L{x + 92} {base} Z" '
        f'fill="#fff" stroke="#000" stroke-width="2"/>'
    )
    # PV modules on the roof
    for k in range(pv[i]):  # modules along the left roof slope (26 up over 46 across)
        t0, t1 = 0.08 + k * 0.22, 0.08 + k * 0.22 + 0.18
        ax_, ay_ = x + 46 * t0, base - 70 - 26 * t0
        bx_, by_ = x + 46 * t1, base - 70 - 26 * t1
        o.append(
            f'<path d="M{ax_:.1f} {ay_ - 3:.1f} L{bx_:.1f} {by_ - 3:.1f} L{bx_:.1f} {by_ - 11:.1f} L{ax_:.1f} '
            f'{ay_ - 11:.1f} Z" fill="{ORANGE}"/>'
        )
    # storage blocks
    for k in range(ess[i]):
        o.append(f'<rect x="{x + 70}" y="{base - 20 - k * 16}" width="16" height="13" fill="{MID}"/>')
    # charging points
    for k in range(cp[i]):
        o.append(f'<rect x="{x + 8 + k * 14}" y="{base - 34}" width="8" height="26" rx="2" fill="{DARK}"/>')
    # fleet: six trucks below the axis
    for k in range(6):
        col = BLUE if k < bet[i] else GREY
        tx, ty = x + (k % 3) * 31, base + 14 + (k // 3) * 22
        o.append(
            f'<rect x="{tx}" y="{ty}" width="18" height="12" rx="2" fill="{col}"/>'
            f'<rect x="{tx + 19}" y="{ty + 3}" width="8" height="9" rx="2" fill="{col}"/>'
        )
    o.append(
        f'<text x="{x + 46}" y="{base + 80}" text-anchor="middle" {F} font-size="17" font-weight="700" fill="#000">'
        f"{y}</text>"
    )
# legend
lx, ly = 590, 52
items = [
    (GREY, "diesel truck"),
    (BLUE, "battery electric truck"),
    (DARK, "charging point"),
    (ORANGE, "photovoltaics"),
    (MID, "storage"),
]
for k, (c, label) in enumerate(items):
    xx = lx + [0, 128, 318, 454, 578][k]
    o.append(
        f'<rect x="{xx}" y="{ly - 12}" width="14" height="14" rx="2" fill="{c}"/><text x="{xx + 20}" y="{ly}" {F} '
        f'font-size="15" fill="#000">{label}</text>'
    )
o.append(
    f'<text x="{lx}" y="{ly + 30}" {F} font-size="15" fill="{DARK}">Which truck switches in which five-year stage, and '
    f"which depot it needs. Illustrative.</text>"
)
o.append("</svg>")
open("images/tandem-banner.svg", "w", encoding="utf-8", newline="\n").write("\n".join(o) + "\n")
