"""Write the workflow and architecture diagrams of the README as SVG files into images/.

Run from the repository root. Writes images/tandem-workflow.svg and images/tandem-architecture.svg.
"""

BLUE, DARK, MID, LIGHT, ORANGE = "#0065BD", "#005293", "#64A0C8", "#98C6EA", "#E37222"
F = 'font-family="Helvetica, Arial, sans-serif"'


def svg(w, h, title, desc, body):
    """Wrap an SVG body of width w and height h with title, description, white background and arrow marker."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        'aria-labelledby="t d">'
        f'<title id="t">{title}</title><desc id="d">{desc}</desc><rect width="{w}" height="{h}" rx="16" '
        'fill="#ffffff"/>'
        '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse">'
        '<path d="M0 0 L10 5 L0 10 Z" fill="#000"/></marker></defs>' + body + "</svg>\n"
    )


def box(x, y, w, h, head, lines, fill="#fff", stroke=DARK, hc="#000"):
    """Return the SVG of a rounded box with a bold heading and one centered text line per entry of lines."""
    t = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
        f'<text x="{x + w / 2}" y="{y + 26}" text-anchor="middle" {F} font-size="16" font-weight="700" '
        f'fill="{hc}">{head}</text>',
    ]
    for i, line in enumerate(lines):
        t.append(
            f'<text x="{x + w / 2}" y="{y + 50 + i * 19}" text-anchor="middle" {F} font-size="13" '
            f'fill="#000">{line}</text>'
        )
    return "".join(t)


def arrow(x1, y1, x2, y2):
    """Return the SVG of a straight arrow from (x1, y1) to (x2, y2)."""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#000" stroke-width="2" marker-end="url(#a)"/>'


# workflow: the six stages of the method (D160, D185), each one command and one subpackage
st = [
    ("1 Prepare", ["raw telematics", "to trips per truck", "and stop classes"], "prepare"),
    ("2 Analyze", ["daily distance,", "dwell windows, stops", "per truck and day"], "analyze"),
    ("3 Electrify", ["longitudinal dynamics:", "energy per trip of the", "existing diesel tours"], "electrify"),
    ("4 Rank", ["which truck can switch,", "and which pays off", "first (screening)"], "rank"),
    ("5 Plan", ["six linked stage LPs,", "depot energy system and", "switching year per truck"], "plan"),
    ("6 Scale", ["national fleets of", "Germany and the UK,", "with uncertainty bands"], "scale"),
]
w, h, gap, y = 180, 124, 22, 30
body = []
for i, (hd, ls, cmd) in enumerate(st):
    x = 24 + i * (w + gap)
    fill = "#EAF2FA" if i == 4 else "#fff"
    body.append(box(x, y, w, h, hd, ls, fill=fill))
    body.append(f'<rect x="{x + w / 2 - 64}" y="{y + h - 1}" width="128" height="20" rx="10" fill="{BLUE}"/>')
    body.append(
        f'<text x="{x + w / 2}" y="{y + h + 13}" text-anchor="middle" font-family="Consolas, Menlo, monospace" '
        f'font-size="12" font-weight="700" fill="#fff">tandem {cmd}</text>'
    )
    body.append(
        f'<text x="{x + w / 2}" y="{y + h + 44}" text-anchor="middle" font-family="Consolas, Menlo, monospace" '
        f'font-size="12" fill="{DARK}">src/tandem/{cmd}/</text>'
    )
    if i < 5:
        body.append(arrow(x + w + 2, y + h / 2, x + w + gap - 2, y + h / 2))
W = 24 + 6 * w + 5 * gap + 24
open("images/tandem-workflow.svg", "w", encoding="utf-8", newline=chr(10)).write(
    svg(
        W,
        214,
        "TANDEM pipeline",
        "Six stages: prepare, analyze, electrify, rank, plan and scale, each with its command and its package.",
        "".join(body),
    )
)

# architecture
b = []
b.append(
    box(24, 30, 250, 120, "Configuration", ["configs/ stacked YAML", "base, country, depot,", "scenario, sensitivity"])
)
b.append(box(24, 170, 250, 100, "Parameters", ["docs/parameters_matrix.csv", "with source per value"]))
b.append(box(24, 290, 250, 100, "Depot inputs", ["stages 1 to 4, tandem electrify", "timeseries/bev_log.csv"]))
b.append(arrow(150, 170, 150, 152))
# stage chain
b.append(f'<rect x="320" y="30" width="520" height="360" rx="14" fill="#EAF2FA" stroke="{DARK}" stroke-width="2"/>')
b.append(
    f'<text x="580" y="58" text-anchor="middle" {F} font-size="17" font-weight="700" fill="#000">TANDEM stage chain, '
    "src/tandem/plan/</text>"
)
b.append(box(345, 78, 220, 92, "Fleet state", ["fleet_state.py", "replacement by age and rule"]))
b.append(box(595, 78, 220, 92, "Scenario builder", ["scenario_builder.py", "stock carried over, chargers"]))
b.append(
    box(
        345,
        196,
        470,
        76,
        "Stage LP: REVOL-E-TION (oemof-solph)",
        ["src/revoletion/, one depot energy system per stage, Gurobi or HiGHS"],
        fill="#fff",
    )
)
b.append(box(345, 296, 220, 80, "Chain and costs", ["sequential_optimizer.py", "discounting, residual values"]))
b.append(box(595, 296, 220, 80, "Timing (ADP)", ["timing/", "switching year per truck"]))
b.append(arrow(565, 124, 593, 124))
b.append(arrow(705, 170, 640, 194))
b.append(arrow(580, 272, 455, 294))
b.append(
    f'<path d="M345 352 L333 352 L333 124 L343 124" fill="none" stroke="{MID}" stroke-width="2.5" stroke-dasharray="6 '
    '5" marker-end="url(#a)"/>'
)
b.append(
    f'<text x="580" y="412" text-anchor="middle" {F} font-size="13" fill="{DARK}">dashed: installed capacity passes to '
    "the next stage, six stages from 2025 to 2050</text>"
)
b.append(arrow(565, 336, 593, 336))
for yy in (90, 340):
    b.append(arrow(276, yy, 318, yy))
b.append(
    box(
        886, 30, 250, 110, "Run folder", ["runs/&lt;variant&gt;/", "manifest.yaml, RUN.md,", "multi_stage_results.json"]
    )
)
b.append(box(886, 165, 250, 110, "Dashboard", ["dashboard.html per run,", "all six stages, offline"]))
b.append(box(886, 300, 250, 90, "Scale", ["tandem scale", "national fleets DE and UK"]))
b.append(arrow(842, 90, 884, 90))
b.append(arrow(1011, 140, 1011, 163))
b.append(arrow(1011, 275, 1011, 298))
open("images/tandem-architecture.svg", "w", encoding="utf-8", newline="\n").write(
    svg(
        1160,
        430,
        "TANDEM architecture",
        "Configuration, evidence and year profiles feed the stage chain. Each stage builds the fleet state and the "
        "scenario, solves the depot LP with REVOL-E-TION and passes installed capacity to the next stage. Results go "
        "to a run folder with its dashboard and feed the national scale-up.",
        "".join(b),
    )
)
print("ok")
