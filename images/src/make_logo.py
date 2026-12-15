"""Provide mark(), the banner pictogram of an electric truck charging at a depot, as SVG markup."""

# Banner mark (used by make_banner.py): an electric truck coupled by a charging cable to a depot with PV roof, storage
# and grid.
BLUE, DARK, MID, LIGHT, ORANGE = "#0065BD", "#005293", "#64A0C8", "#98C6EA", "#E37222"


def mark():
    """Return the SVG elements of the banner mark as one string."""
    g = []
    # ground
    g.append(f'<line x1="2" y1="118" x2="258" y2="118" stroke="{LIGHT}" stroke-width="4" stroke-linecap="round"/>')
    # grid pylon (left)
    g.append(
        '<path d="M14 116 L22 52 L30 116 M17 92 L27 92 M19 74 L25 74 M12 60 L32 60 M14 52 L30 52" fill="none" '
        'stroke="#000" stroke-width="3" stroke-linejoin="round"/>'
    )
    g.append('<path d="M30 56 Q44 50 52 62" fill="none" stroke="#000" stroke-width="2"/>')
    # depot hall with PV roof
    g.append(
        '<path d="M50 116 L50 70 L92 46 L134 70 L134 116 Z" fill="#fff" stroke="#000" stroke-width="4" '
        'stroke-linejoin="round"/>'
    )
    for k in range(3):  # PV modules on the left roof slope (slope 24 over 42)
        x0 = 54 + k * 12.5
        y0 = 65.5 - k * 7.14
        g.append(
            f'<path d="M{x0} {y0} L{x0 + 11.5} {y0 - 6.57} L{x0 + 11.5} {y0 - 16.57} L{x0} {y0 - 10} Z" '
            f'fill="{ORANGE}" stroke="#fff" stroke-width="0.8"/>'
        )
    # storage battery inside the hall
    g.append(
        f'<rect x="60" y="88" width="20" height="26" rx="3" fill="{MID}"/><rect x="66" y="84" width="8" height="5" '
        f'rx="1" fill="{MID}"/>'
    )
    g.append(
        '<line x1="64" y1="97" x2="76" y2="97" stroke="#fff" stroke-width="2.5"/><line x1="64" y1="105" x2="76" '
        'y2="105" stroke="#fff" stroke-width="2.5"/>'
    )
    # charger at the hall
    g.append(
        f'<rect x="108" y="82" width="16" height="32" rx="3" fill="{DARK}"/><rect x="111" y="86" width="10" height="8" '
        'rx="1" fill="#fff"/>'
    )
    # charging cable to the truck (the coupling)
    g.append(
        f'<path d="M124 100 C 142 100, 140 74, 160 76" fill="none" stroke="{DARK}" stroke-width="4" '
        'stroke-linecap="round"/>'
    )
    # electric tractor-trailer
    g.append(f'<rect x="150" y="58" width="74" height="40" rx="4" fill="{BLUE}"/>')  # trailer
    g.append('<path d="M193 64 L180 81 L188 81 L183 94 L198 75 L190 75 L196 64 Z" fill="#fff"/>')  # bolt on trailer
    g.append(
        f'<path d="M226 98 L226 66 Q226 60 232 60 L246 60 Q252 60 254 68 L258 84 L258 98 Z" fill="{DARK}"/>'
    )  # cab
    g.append(f'<path d="M234 66 L247 66 L251 80 L234 80 Z" fill="{LIGHT}"/>')  # window
    g.append('<rect x="150" y="98" width="108" height="6" fill="#000"/>')  # chassis
    for cx in (166, 184, 236, 250):
        g.append(f'<circle cx="{cx}" cy="108" r="8" fill="#000"/><circle cx="{cx}" cy="108" r="3" fill="#fff"/>')
    return "".join(g)


if __name__ == "__main__":
    # tandem-logo.svg now comes from make_card.py (2026-11-20). This module only provides mark() for the banner.
    print("images/tandem-logo.svg is written by images/src/make_card.py")
