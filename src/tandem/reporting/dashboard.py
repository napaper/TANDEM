"""
Post-run status dashboard: one self-contained HTML page per run, showing the whole chain of its depot (D187).

The page has one section per method stage in order 1 to 6: prepare, analyze, electrify and rank from
``outputs/<depot>/<stage>/`` (``stages.py``), plan from this run folder, scale as a note. A stage without outputs
shows the command that writes them. The depot comes from the run (scenario template in the manifest, else the
variant name), ``--depot`` overrides it.

Why. After a run there are a manifest, an aggregated results JSON, six stage
directories and a pile of CSVs. Answering "did that run go right" means opening
several of them and remembering which sign convention applies where. This builds
one page that answers it, from the run's own artefacts and nothing else.

Self-contained on purpose: inline styles, inline SVG, no network and no sibling
files. The page can be attached to a mail or dropped in a shared folder and still
render. Anything the run did not write is shown as "n/a" rather than guessed.

Usage:
    python -m tandem.reporting.dashboard --run example_base
    python -m tandem.reporting.dashboard --run runs/example_base --depot example
    make dashboard RUN=depot_a_base
"""

import argparse
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from . import stages as stage_sections
from .checks import Status, run_all_checks, summarise
from .target_vision import target_vision_svg
from .interactive import interactive_charts_html

# Timestamp REVOL-E-TION writes at the head of each log line.
_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def load_run(run_dir: Path) -> Tuple[Dict, Dict]:
    """Manifest and aggregated stage results. Either may be absent."""
    manifest: Dict = {}
    manifest_path = run_dir / "manifest.yaml"
    if manifest_path.exists():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}

    results: Dict = {}
    results_path = run_dir / "multi_stage_results.json"
    if results_path.exists():
        raw = json.loads(results_path.read_text(encoding="utf-8"))
        results = raw.get("stages", raw)
    return manifest, results


def stage_wall_seconds(run_dir: Path) -> Dict[int, Optional[float]]:
    """Wall time per stage, derived from the first and last timestamp of that
    stage's own REVOL-E-TION log.

    This is a derived number, not a recorded one: nothing in the pipeline writes
    a solver time. It is labelled as derived wherever it is shown, because a
    figure that looks recorded but is inferred is the kind of thing that later
    gets quoted as measured.
    """
    out: Dict[int, Optional[float]] = {}
    revoletion_dir = run_dir / "revoletion"
    if not revoletion_dir.is_dir():
        return out
    for stage_dir in revoletion_dir.iterdir():
        match = re.search(r"stage_(\d{4})", stage_dir.name)
        if not (stage_dir.is_dir() and match):
            continue
        year = int(match.group(1))
        logs = list(stage_dir.glob("*_log.log"))
        if not logs:
            out[year] = None
            continue
        stamps = []
        for line in logs[0].read_text(encoding="utf-8", errors="replace").splitlines():
            m = _LOG_TS.match(line)
            if m:
                stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        out[year] = (stamps[-1] - stamps[0]).total_seconds() if len(stamps) >= 2 else None
    return out


def find_revoletion_html(run_dir: Path) -> List[Path]:
    """Any HTML REVOL-E-TION wrote for this run.

    There are usually none: sequential_optimizer passes --largescalemode True,
    which suppresses plots and system graphs. When plotting is enabled,
    REVOL-E-TION writes one result figure per scenario (scenario.py, write_html).
    """
    revoletion_dir = run_dir / "revoletion"
    return sorted(revoletion_dir.rglob("*.html")) if revoletion_dir.is_dir() else []


def _fmt(value: Optional[float], unit: str = "", scale: float = 1.0, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    return f"{value / scale:,.{digits}f}{(' ' + unit) if unit else ''}"


def _svg_bar_chart(
    title: str,
    years: Sequence[int],
    series: Sequence[Tuple[str, Sequence[Optional[float]]]],
    ylabel: str,
) -> str:
    """One grouped bar chart as an inline SVG string.

    matplotlib is already a dependency and writes SVG as text, which keeps the
    page self-contained without base64 blobs.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return "<p class='na'>matplotlib unavailable, chart omitted</p>"

    usable = [(label, [v for v in values]) for label, values in series if any(v is not None for v in values)]
    if not usable:
        return "<p class='na'>no data for this chart</p>"

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    width = 0.8 / len(usable)
    for i, (label, values) in enumerate(usable):
        xs = [x + i * width - 0.4 + width / 2 for x in range(len(years))]
        ax.bar(xs, [0 if v is None else v for v in values], width=width, label=label)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    if len(usable) > 1:
        ax.legend(frameon=False, fontsize=8, ncol=len(usable))
    fig.tight_layout()

    buffer = io.StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    svg = buffer.getvalue()
    return svg[svg.index("<svg") :]


def _status_badge(status: Status) -> str:
    return {
        Status.PASS: "<span class='badge pass'>pass</span>",
        Status.FAIL: "<span class='badge fail'>FAIL</span>",
        Status.SKIP: "<span class='badge skip'>n/a</span>",
    }[status]


def _metadata_rows(manifest: Dict, run_dir: Path, wall: Dict[int, Optional[float]]) -> List[Tuple[str, str]]:
    run = manifest.get("run", {}) or {}
    git = manifest.get("git", {}) or {}
    env = manifest.get("environment", {}) or {}
    params = manifest.get("parameters", {}) or {}
    configs = (manifest.get("inputs", {}) or {}).get("configs") or []

    config_hashes = ", ".join(
        f"{Path(str(c.get('path', '?'))).name}: {c.get('sha256', 'n/a')}" for c in configs
    ) or "n/a"
    scenario = (manifest.get("inputs", {}) or {}).get("scenario") or {}
    total = sum(v for v in wall.values() if v) if wall else 0

    dirty = git.get("dirty")
    dirty_text = "n/a" if dirty is None else ("yes, working tree was modified" if dirty else "no")

    return [
        ("Run", run.get("name") or run_dir.name),
        ("Type", run.get("type") or "n/a"),
        ("Timestamp", run.get("timestamp") or "n/a"),
        ("Branch", git.get("branch") or "n/a"),
        ("Commit", git.get("commit_full") or git.get("commit") or "n/a"),
        ("Working tree dirty", dirty_text),
        ("Config hashes", config_hashes),
        ("Scenario hash", scenario.get("sha256") or "n/a"),
        ("Stages configured", str(params.get("stages") or "n/a")),
        ("Stage duration", _fmt(params.get("stage_duration_years"), "years")),
        ("WACC", _fmt(params.get("wacc"), "", 1.0, 4)),
        ("Solver", f"Gurobi {env.get('gurobi', 'n/a')}, oemof.solph {env.get('oemof_solph', 'n/a')}"),
        ("Python / platform", f"{env.get('python', 'n/a')} on {env.get('platform', 'n/a')}"),
        ("Wall time, all stages (derived from logs)", _fmt(total, "s") if total else "n/a"),
        ("Command", run.get("command") or "n/a"),
    ]


FIGURE_EXPLAIN = {
    "electrification_pathway": {
        "read": "Depot A operates 18 trucks; the electrification score marks only 9 as "
                "depot-chargeable (dashed line), against the full fleet of 18 (dotted). The "
                "battery-electric count reaches those 9 by 2030 and holds. PV stays near "
                "1,260&nbsp;kWp until a late step to about 1,540&nbsp;kWp in 2050, storage grows "
                "steadily to roughly 1,020&nbsp;kWh, and the grid connection stays flat at "
                "630&nbsp;kW across every stage.",
        "plausible": "Consistent with the model as defined. C3 forces 100% of the depot-chargeable "
                "subset, so the fleet tracks that schedule and correctly caps at 9/18 rather than "
                "electrifying the 9 non-chargeable trucks. D10 explains the timing: diesel trucks "
                "carry no cost in the objective, so nothing pulls electrification earlier than the "
                "forced schedule (run a3_timing_force). The flat 630&nbsp;kW grid implies the "
                "first-stage connection already covers peak charging &mdash; confirm against "
                "Depot A's real connection. The 2050 PV/storage step lands in the last stage; once "
                "the CO2 path (TODO(param)) is sourced, verify it is driven by the tightening limit "
                "rather than an end-of-horizon artefact.",
    },
    "investment_timeline": {
        "read": "New PV and storage added in each stage (not cumulative). Most additions fall in "
                "the later stages.",
        "plausible": "Matches the pathway. Under a positive real WACC (3.5%) discounting rewards "
                "delay, so late-loaded investment is expected only if a constraint forces it "
                "&mdash; consistent with the CO2 limit doing the forcing.",
    },
    "cumulative_capacity": {
        "read": "The running total of installed PV and storage across stages.",
        "plausible": "Monotonic by construction (capacity carries forward); endpoints match the "
                "pathway figure.",
    },
    "cost_breakdown": {
        "read": "CAPEX split into depot and fleet, plus OPEX, per stage.",
        "plausible": "Fleet CAPEX dominates (about 6.4&nbsp;M&euro; fleet vs 1.6&nbsp;M&euro; depot "
                "over the run), as expected when 9 trucks are replaced by battery-electric ones "
                "&mdash; vehicle purchase, not depot hardware, is Depot A's cost driver.",
    },
    "npv_waterfall": {
        "read": "Each stage's discounted contribution to the total net present cost.",
        "plausible": "Total discounted NPV is -8.60&nbsp;M&euro; (manifest). Later stages contribute "
                "less in discounted terms at 3.5% real WACC &mdash; expected.",
    },
    "co2_compliance": {
        "read": "Realised grid-import emissions per stage against that stage's CO2 limit.",
        "plausible": "Only grid-import emissions are counted; the remaining diesel trucks are "
                "outside the model (D10). Whether the limit binds depends on the CO2 path and grid "
                "emission factor, both still TODO(param) &mdash; treat the limit line as provisional.",
    },
    "cost_decline": {
        "read": "The assumed decline of PV and storage CAPEX over the horizon &mdash; an input, not "
                "a result.",
        "plausible": "Assumptions from the npj cost manuscript; the exact values are still "
                "TODO(param) in parameters.md, so read the shape, not the levels.",
    },
    "fleet_growth": {
        "read": "The battery-electric truck count per stage &mdash; the same series as the "
                "headline's fleet panel, shown on its own.",
        "plausible": "See the pathway figure; capped at the 9 depot-chargeable trucks.",
    },
    "sensitivity_trajectories": {
        "read": "Rows are the swept parameter (grid tariff, PV/ESS CAPEX, WACC), columns the "
                "component (grid, storage, PV). Each panel plots the Low/Base/High trajectories, "
                "solid without and dotted with the CO2 limit; boxes mark 2050.",
        "plausible": "Only the Base run exists so far, so it is drawn in every panel (dashed = "
                "CO2-constrained) while the Low/High and no-CO2 variants read 'awaiting runs'. "
                "They fill automatically as the sensitivity suite completes (blocked by compute-vm4/Gurobi). "
                "Base is identical across rows by construction; rows diverge only in their swept parameter.",
    },
}



def _md_to_html(md: str) -> str:
    """Minimal, self-contained Markdown to HTML for docs/parameters_matrix.csv: strips YAML
    frontmatter, renders #/##/### headings, pipe tables, blockquotes, **bold**, `code`."""
    import re as _re
    lines = md.splitlines()
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        if end is not None:
            lines = lines[end + 1:]
    def inline(t):
        t = (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        t = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = _re.sub(r"`(.+?)`", r"<code>\1</code>", t)
        return t
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.strip().startswith("|"):
            tbl = []
            while i < n and lines[i].strip().startswith("|"):
                tbl.append(lines[i]); i += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in tbl]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            if rows:
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>")
                for r in rows[1:]:
                    out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
                out.append("</tbody></table>")
            continue
        st = ln.strip()
        if not st:
            i += 1; continue
        if st.startswith("### "): out.append(f"<h5>{inline(st[4:])}</h5>")
        elif st.startswith("## "): out.append(f"<h4>{inline(st[3:])}</h4>")
        elif st.startswith("# "): out.append(f"<h3>{inline(st[2:])}</h3>")
        elif st == "---": out.append("<hr>")
        elif st.startswith("> "): out.append(f"<blockquote>{inline(st[2:])}</blockquote>")
        elif st.startswith("- "): out.append(f"<p style='margin-left:1em'>&bull; {inline(st[2:])}</p>")
        else: out.append(f"<p>{inline(st)}</p>")
        i += 1
    return "\n".join(out)


def _sim_period_text(run_dir: Path) -> str:
    """'a 365-day simulation period (8760 hourly steps)' from the run's own
    sim_duration_days, or a neutral phrase when the run does not record it (D29: the
    period is configured, it moved from 180 to 365 days)."""
    _, stages = load_run(run_dir)
    for stage in (stages or {}).values():
        days = stage.get("sim_duration_days") if isinstance(stage, dict) else None
        if days:
            days = float(days)
            label = f"{int(days)}" if days.is_integer() else f"{days:g}"
            return f"a {label}-day simulation period ({int(round(days * 24))} hourly steps)"
    return "the configured simulation period"


def _methodology_html(run_dir: Path, embed_parameters: bool = True) -> str:
    method = (
        "TANDEM couples a single-period depot-sizing optimisation with a multi-period "
        "fleet-replacement decision over six five-year stages (2025&ndash;2050). Each stage sizes the "
        "depot energy system (PV, storage, grid connection) with a linear program over "
        f"{_sim_period_text(run_dir)}, solved by REVOL-E-TION. A rule-based outer loop "
        "advances the fleet between stages: vehicles are replaced at end of service life and the "
        "depot-chargeable subset is electrified (decision D8: the greedy rule is retained as the "
        "production method). Installed capacity carries forward between stages. All stage costs are "
        "discounted to the base year at a constant real WACC; the reported objective is the total "
        "discounted net present cost (NPC)."
    )
    eqs = [
        ("Discount factor (Invariant 4)", "df<sub>s</sub> = (1 + w)<sup>&minus;(t<sub>s</sub> &minus; t<sub>0</sub>)</sup>"),
        ("Discounted stage NPV", "NPV<sub>s</sub><sup>disc</sup> = NPV<sub>s</sub> &middot; df<sub>s</sub>"),
        ("Total NPC (Eq. 3)", "NPC<sub>total</sub> = &Sigma;<sub>s</sub> NPC<sub>s</sub> &middot; df<sub>s</sub>"),
        ("Project CO&#8322;", "CO&#8322;<sub>proj</sub> = CO&#8322;<sub>sim</sub> &middot; f<sub>extrap</sub>"),
    ]
    eq_html = "".join(f"<div class='eq'>{e}</div><p class='eqg'>{g}</p>" for g, e in eqs)
    eq_html += ("<p class='eqg'>w = real WACC, t<sub>s</sub> = stage year, t<sub>0</sub> = base year (first stage), "
                "s = stage. A residual credit is applied at the horizon for each asset's unused service life "
                "(Invariant 3). Metric names are contracted in <code>docs/manifest.schema.json</code>.</p>")
    params_md = ""
    if not embed_parameters:
        configs = sorted(p.name for p in Path(run_dir).glob("config_*.yaml"))
        listed = ", ".join(f"<code>{html.escape(c)}</code>" for c in configs) or "n/a"
        params_md = (f"<p>The parameters of this run are its config chain, copied into the run folder: {listed}, "
                     "and the scenario template <code>scenario_template.csv</code>.</p>")
    try:
        pf = Path(run_dir).resolve().parent.parent / "docs" / "parameters.md"
        if embed_parameters and pf.exists():
            params_md = _md_to_html(pf.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        params_md = f"<p class='na'>parameters.md not read: {html.escape(str(exc))}</p>"
    if not params_md:
        params_md = "<p class='na'>docs/parameters_matrix.csv not found next to this run.</p>"
    return (
        f"<details open><summary>Method</summary><p>{method}</p></details>"
        f"<details><summary>Key equations</summary>{eq_html}</details>"
        f"<details><summary>Parameters (all inputs, from docs/parameters_matrix.csv)</summary>"
        f"<p class='eqg'>Source of truth is <code>params/&lt;topic&gt;/NOTES.md</code> (R5); this is the "
        f"curated overview. <code>TODO(param)</code> marks values not yet sourced.</p>{params_md}</details>"
    )


def build_html(run_dir: Path, depot: Optional[str] = None, label: Optional[str] = None,
               outputs_root: Optional[Path] = None) -> str:
    """The depot dashboard of one plan run.

    `depot` defaults to the depot of the run (``stages.depot_for_run``), `label` to the depot name as given (the
    example depot has a fixed label), `outputs_root` to ``outputs/`` of the repository.
    """
    from tandem.depots import ROOT

    run_dir = Path(run_dir)
    manifest, stages = load_run(run_dir)
    depot = depot or stage_sections.depot_for_run(run_dir, manifest)
    shown_label = stage_sections.depot_label(depot, label)
    outputs_root = Path(outputs_root) if outputs_root is not None else ROOT / "outputs"
    # The reading notes and the parameter overview were written for the paper depots. They name a forwarder and
    # quote numbers of one run, so they appear only on runs of the depot they describe.
    narrative = depot == "depot_a"
    embed_parameters = depot != "example"
    wall = stage_wall_seconds(run_dir)
    configured = (manifest.get("parameters", {}) or {}).get("stages")
    checks = run_all_checks(stages, configured) if stages else []
    totals = summarise(checks)
    years = sorted(int(y) for y in stages) if stages else []
    # Headline KPIs from reliable aggregates only (no re-derivation of numbers).
    results_meta = manifest.get("results", {}) or {}
    total_wall_s = sum(v for v in wall.values() if v is not None)
    final_year = years[-1] if years else None
    final_elec = final_total = None
    if final_year is not None:
        _st = stages[str(final_year)]
        final_elec = _st.get("fleet_electrified")
        final_total = _st.get("fleet_size")
    def _card(label: str, value: str) -> str:
        return f"<div class='kpi'><div class='kv'>{html.escape(value)}</div><div class='kl'>{html.escape(label)}</div></div>"
    _cards = []
    if results_meta.get("total_npv") is not None:
        _cards.append(_card("Total NPV (discounted) / €", _fmt(results_meta.get("total_npv"), digits=0)))
    if results_meta.get("total_capex") is not None:
        _cards.append(_card("Total CAPEX / €", _fmt(results_meta.get("total_capex"), digits=0)))
    _sc = results_meta.get("stages_completed")
    _cards.append(_card("Stages completed", str(int(_sc)) if _sc is not None else str(len(years))))
    if final_elec is not None:
        _tot = f"/{int(final_total)}" if final_total else ""
        _cards.append(_card(f"BET in fleet ({final_year})", f"{int(final_elec)}{_tot}"))
    if total_wall_s:
        _cards.append(_card("Solver wall time (sum, derived) / s", _fmt(total_wall_s, digits=0)))
    kpi_strip = ("<div class='kpis'>" + "".join(_cards) + "</div>") if _cards else ""
    tv_svg = target_vision_svg(stages)
    methodology = _methodology_html(run_dir, embed_parameters=embed_parameters)
    if years:
        interactive = interactive_charts_html(stages, run_dir, include_js=False, depot=depot, narrative=narrative)
    else:
        interactive = ("<h2>Result charts</h2><p class='na'>No stage results in this run "
                       "(<code>multi_stage_results.json</code> missing or empty).</p>")

    def col(field: str, scale: float = 1.0) -> List[Optional[float]]:
        out = []
        for y in years:
            v = stages[str(y)].get(field)
            out.append(None if v is None else v / scale)
        return out

    kpi_header = "".join(f"<th>{y}</th>" for y in years)
    kpi_rows = [
        ("PV installed / kWp", [_fmt(v, "", 1.0, 1) for v in col("pv_size_total", 1000)]),
        ("Storage installed / kWh", [_fmt(v, "", 1.0, 1) for v in col("ess_size_total", 1000)]),
        ("Grid connection / kW", [_fmt(v, "", 1.0, 1) for v in col("grid_size_g2s", 1000)]),
        ("NPC / €", [_fmt(v, "", 1.0, 0) for v in col("npc")]),
        ("NPC discounted / €", [_fmt(None if v is None else -v, "", 1.0, 0) for v in col("npv_discounted")]),
        ("CAPEX total / €", [_fmt(v, "", 1.0, 0) for v in col("capex_prj")]),
        ("CAPEX depot / €", [_fmt(v, "", 1.0, 0) for v in col("capex_prj_depot")]),
        ("CAPEX fleet / €", [_fmt(v, "", 1.0, 0) for v in col("capex_prj_fleet")]),
        ("OPEX / €", [_fmt(v, "", 1.0, 0) for v in col("opex_prj")]),
        ("CO₂ simulated / t", [_fmt(v, "", 1.0, 1) for v in col("co2_sim_kg", 1000)]),
        ("CO₂ limit / t", [_fmt(v, "", 1.0, 1) for v in col("co2_limit_kg", 1000)]),
        ("BET in fleet", [_fmt(v, "", 1.0, 0) for v in col("fleet_electrified")]),
        ("Wall time (derived) / s", [_fmt(wall.get(y), "", 1.0, 0) for y in years]),
    ]
    kpi_body = "".join(
        "<tr><th scope='row'>" + html.escape(label) + "</th>" + "".join(f"<td>{html.escape(v)}</td>" for v in values) + "</tr>"
        for label, values in kpi_rows
    )

    check_body = "".join(
        f"<tr><td>{_status_badge(c.status)}</td><th scope='row'>{html.escape(c.name)}</th>"
        f"<td class='detail'>{html.escape(c.detail)}</td></tr>"
        for c in checks
    ) or "<tr><td colspan='3' class='na'>no results to check</td></tr>"

    charts = ""
    if years:
        charts += _svg_bar_chart(
            "Installed capacity per stage",
            years,
            [("PV, kWp", col("pv_size_total", 1000)), ("Storage, kWh", col("ess_size_total", 1000)), ("Grid, kW", col("grid_size_g2s", 1000))],
            "capacity",
        )
        charts += _svg_bar_chart(
            "Cost per stage, EUR",
            years,
            [("CAPEX depot", col("capex_prj_depot")), ("CAPEX fleet", col("capex_prj_fleet")), ("OPEX", col("opex_prj"))],
            "EUR",
        )
        charts += _svg_bar_chart(
            "CO2 per stage against the stage limit, t",
            years,
            [("realised", col("co2_sim_kg", 1000)), ("limit", col("co2_limit_kg", 1000))],
            "t",
        )
        charts += _svg_bar_chart(
            "Fleet electrification per stage (BET count)",
            years,
            [("BET in fleet", col("fleet_electrified"))],
            "vehicles",
        )

    html_files = find_revoletion_html(run_dir)
    if html_files:
        embedded = "".join(
            f"<details><summary>{html.escape(p.relative_to(run_dir).as_posix())} "
            f"({p.stat().st_size / 1024:,.0f} kB)</summary>"
            f"<iframe sandbox='allow-scripts' srcdoc=\"{html.escape(p.read_text(encoding='utf-8', errors='replace'), quote=True)}\"></iframe>"
            f"</details>"
            for p in html_files
        )
    else:
        embedded = (
            "<p class='na'>No REVOL-E-TION HTML in this run. The pipeline passes "
            "<code>--largescalemode True</code> (sequential_optimizer.py:373), which suppresses plots "
            "and system graphs, so none is written. With plotting enabled REVOL-E-TION writes one "
            "result figure per scenario (scenario.py, <code>write_html</code>), not three. "
            "See the internal decision log D-T2.</p>"
        )

    def _inline_svg(fp: Path) -> str:
        t = fp.read_text(encoding="utf-8", errors="replace")
        return t[t.index("<svg"):] if "<svg" in t else ""

    def _txt(e: dict) -> str:
        parts = []
        if e.get("read"):
            parts.append(f"<p><span class='lead'>Reading.</span> {e['read']}</p>")
        if e.get("plausible"):
            parts.append(f"<p><span class='lead'>Plausibility.</span> {e['plausible']}</p>")
        return "".join(parts)

    _order = ["electrification_pathway", "investment_timeline", "cumulative_capacity",
              "cost_breakdown", "npv_waterfall", "co2_compliance", "cost_decline", "fleet_growth",
              "sensitivity_trajectories"]
    _titles = {
        "electrification_pathway": "Electrification pathway (headline)",
        "investment_timeline": "New investment per stage",
        "cumulative_capacity": "Cumulative installed capacity",
        "cost_breakdown": "Cost breakdown per stage",
        "npv_waterfall": "NPV contribution per stage",
        "co2_compliance": "CO2 against the stage limit",
        "cost_decline": "Assumed technology cost decline",
        "fleet_growth": "Fleet electrification",
        "sensitivity_trajectories": "Sensitivity of component sizing (fills as runs complete)",
    }
    _fig_dir = run_dir / "figures"
    _present = {fp.stem: fp for fp in _fig_dir.glob("*.svg")} if _fig_dir.is_dir() else {}
    if _present:
        _blocks = []
        for stem in _order + [k for k in _present if k not in _order]:
            fp = _present.get(stem)
            if fp is None:
                continue
            e = FIGURE_EXPLAIN.get(stem, {}) if narrative else {}
            title = _titles.get(stem, stem.replace("_", " ").title())
            if stem in ("electrification_pathway", "sensitivity_trajectories"):
                cls = "figwide headline" if stem == "electrification_pathway" else "figwide"
                _blocks.append(
                    f"<div class='{cls}'><div class='fig'>{_inline_svg(fp)}</div>"
                    f"<div class='txt'><h3>{html.escape(title)}</h3>{_txt(e)}</div></div>"
                )
            else:
                _blocks.append(
                    f"<div class='figrow'><div class='fig'>{_inline_svg(fp)}</div>"
                    f"<div class='txt'><h3>{html.escape(title)}</h3>{_txt(e)}</div></div>"
                )
        figures_html = "".join(_blocks)
    else:
        figures_html = ("<p class='na'>No vector figures in this run. The pipeline writes them to "
                        "<code>figures/</code>; or run <code>python -m tandem.plan.visualize &lt;run&gt; --svg</code>.</p>")
    meta_body = "".join(
        f"<tr><th scope='row'>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in _metadata_rows(manifest, run_dir, wall)
    )

    banner = "ok" if totals.get("fail", 0) == 0 else "bad"
    banner_text = (
        f"{totals.get('pass', 0)} pass, {totals.get('fail', 0)} fail, {totals.get('skip', 0)} not evaluable"
    )

    from .interactive import _plotly_js

    status = stage_sections.stage_status(outputs_root, depot if depot else None)
    status["plan"] = bool(years)
    bodies = stage_sections.stage_sections(outputs_root, depot, ROOT)
    bodies["scale"] = stage_sections.section_scale()
    nav = "".join(
        f"<a href='#stage-{key}' class='{'done' if status.get(key) else 'todo'}'>"
        f"<span class='num'>{num}</span> {name}</a>"
        for num, key, name in stage_sections.STAGE_ORDER
    )

    def _stage_head(num: int, key: str, name: str) -> str:
        return (f"<div class='stagehead'><h2>{num} {name}</h2><code>tandem {key}</code></div>"
                f"<p class='question'>{html.escape(stage_sections.QUESTIONS[key])}</p>")

    def _section(num: int, key: str, name: str) -> str:
        return f"<section class='stage' id='stage-{key}'>{_stage_head(num, key, name)}{bodies[key]}</section>"

    sections_before = "".join(_section(n, k, nm) for n, k, nm in stage_sections.STAGE_ORDER[:4])
    section_after = _section(*stage_sections.STAGE_ORDER[5])
    plan_head = _stage_head(*stage_sections.STAGE_ORDER[4])
    run_name = html.escape(run_dir.name)
    label_html = html.escape(shown_label)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>TANDEM: {label_html}, run {run_name}</title>
<style>
 :root {{ --ink:#1a1a1a; --muted:#666; --line:#e3e3e3; --ok:#1a7f37; --bad:#b42318; --skip:#8a6d1f; }}
 body {{ font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; color:var(--ink); margin:0; padding:28px 32px; background:#fafafa; }}
 h1 {{ font-size:20px; margin:0 0 2px; }} h2 {{ font-size:15px; margin:28px 0 8px; }}
 .sub {{ color:var(--muted); margin-bottom:18px; }}
 table {{ border-collapse:collapse; width:100%; background:#fff; margin-bottom:6px; }}
 th,td {{ border:1px solid var(--line); padding:5px 8px; text-align:right; font-variant-numeric:tabular-nums; }}
 th[scope=row] {{ text-align:left; font-weight:500; background:#fbfbfb; white-space:nowrap; }}
 thead th {{ background:#f2f2f2; }}
 td.detail {{ text-align:left; color:var(--muted); }}
 .badge {{ display:inline-block; padding:1px 7px; border-radius:9px; font-size:11px; font-weight:600; color:#fff; }}
 .pass {{ background:var(--ok); }} .fail {{ background:var(--bad); }} .skip {{ background:var(--skip); }}
 .banner {{ padding:9px 13px; border-radius:5px; font-weight:600; margin-bottom:16px; }}
 .banner.ok {{ background:#e8f5ec; color:var(--ok); }} .banner.bad {{ background:#fdeceb; color:var(--bad); }}
 .na {{ color:var(--muted); font-style:italic; }}
 svg {{ max-width:100%; }}
 details {{ background:#fff; border:1px solid var(--line); padding:7px 10px; margin-bottom:6px; }}
 iframe {{ width:100%; height:640px; border:0; margin-top:8px; }}
 code {{ background:#f0f0f0; padding:1px 4px; }}
 .kpis {{ display:flex; flex-wrap:wrap; gap:10px; margin:4px 0 8px; }}
 .kpi {{ flex:1 1 150px; background:#fff; border:1px solid var(--line); border-radius:6px; padding:10px 12px; }}
 .kpi .kv {{ font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; }}
 .kpi .kl {{ color:var(--muted); font-size:12px; margin-top:2px; }}
 figure {{ margin:0 0 12px; background:#fff; border:1px solid var(--line); padding:10px; }}
 figcaption {{ color:var(--muted); font-size:12px; margin-bottom:6px; }}
 figure svg {{ border:0; margin:0; }}
 .figrow {{ display:flex; gap:16px; align-items:flex-start; background:#fff; border:1px solid var(--line); padding:12px 14px; margin-bottom:12px; }}
 .figrow .fig {{ flex:1 1 58%; min-width:0; }}
 .figrow .fig svg {{ width:100%; height:auto; }}
 .figrow .txt {{ flex:1 1 42%; min-width:0; }}
 .figrow.headline {{ border-color:#6AA84F; border-width:2px; }}
 .figrow h3 {{ font-size:14px; margin:0 0 6px; }}
 .figrow .txt p {{ margin:0 0 8px; color:#333; text-align:left; }}
 .lead {{ font-weight:600; color:var(--ink); }}
 @media (max-width:760px) {{ .figrow {{ flex-direction:column; }} }}
 .tv {{ background:#fff; border:2px solid #6AA84F; border-radius:6px; padding:10px 12px; margin-bottom:14px; overflow-x:auto; }}
 .tvhead {{ display:flex; align-items:center; justify-content:space-between; margin:24px 0 8px; }}
 .scen {{ font:13px Georgia,serif; padding:4px 8px; border:1px solid var(--line); border-radius:5px; background:#fff; }}
 .figwide {{ background:#fff; border:1px solid var(--line); padding:12px 14px; margin-bottom:12px; }}
 .figwide.headline {{ border:2px solid #6AA84F; }}
 .figwide .fig svg {{ width:100%; height:auto; }}
 .figwide .txt {{ margin-top:8px; }}
 .figwide h3 {{ font-size:14px; margin:0 0 6px; }}
 .figwide .txt p {{ margin:0 0 8px; color:#333; text-align:left; }}
 .sub {{ color:var(--muted); font-size:12px; margin:2px 0 12px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(430px,1fr)); gap:12px; margin-bottom:12px; }}
 .card {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:8px 10px; }}
 .card.full {{ grid-column:1/-1; margin-bottom:12px; }}
 .plot {{ width:100%; height:300px; }}
 .plot.tall {{ height:440px; }}
 .plot.grid12 {{ height:920px; }}
 .cnote {{ color:#333; font-size:12px; margin:6px 2px 2px; text-align:left; }}
 h3 {{ font-size:13px; margin:16px 0 6px; }}
 .method {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:2px 14px 8px; margin-bottom:14px; }}
 .method > details {{ border-top:1px solid var(--line); padding:8px 0; }}
 .method > details:first-child {{ border-top:0; }}
 .method summary {{ cursor:pointer; font-weight:600; font-size:13px; color:var(--ink); }}
 .method p {{ text-align:left; color:#333; }}
 .method .eq {{ font-family:"Cambria Math",Georgia,serif; font-size:14px; background:#f5f7fa; border-left:3px solid #0052A3; padding:6px 10px; margin:8px 0 2px; }}
 .method .eqg {{ font-size:12px; color:var(--muted); margin:0 0 8px; }}
 .method table {{ font-size:12px; margin:6px 0; }}
 .method h3,.method h4,.method h5 {{ margin:10px 0 4px; }}
 .method blockquote {{ border-left:3px solid #6AA84F; margin:6px 0; padding:2px 10px; color:#444; background:#f6faf3; }}
 footer {{ color:var(--muted); margin-top:26px; font-size:12px; }}
 nav.stages {{ position:sticky; top:0; z-index:10; display:flex; flex-wrap:wrap; gap:6px; background:#fff; border-bottom:1px solid #000; padding:8px 0; margin:0 0 6px; }}
 nav.stages a {{ text-decoration:none; color:#000; border:1px solid #000; border-radius:4px; padding:4px 10px; font-weight:600; font-size:13px; }}
 nav.stages a.done {{ background:#0065BD; border-color:#0065BD; color:#fff; }}
 nav.stages a .num {{ display:inline-block; min-width:1em; }}
 .navkey {{ font-size:12px; margin:0 0 10px; }}
 section.stage {{ border-top:2px solid #000; margin-top:26px; padding-top:4px; scroll-margin-top:52px; }}
 .stagehead {{ display:flex; align-items:baseline; gap:12px; }}
 .stagehead h2 {{ font-size:18px; margin:10px 0 2px; }}
 .question {{ margin:0 0 12px; font-size:14px; }}
 .hint {{ background:#fff; border:1px dashed #000; padding:10px 12px; margin:6px 0; }}
 .src {{ font-size:12px; margin:4px 0 8px; }}
 .note {{ font-size:13px; margin:6px 0 10px; }}
 .disclaimer {{ background:#fff7f0; border:2px solid #E37222; padding:9px 12px; margin:6px 0 12px; }}
 table.stbl {{ font-size:12px; margin:6px 0 10px; }}
 table.stbl thead th {{ text-align:right; }}
 table.stbl thead th:first-child {{ text-align:left; }}
 table.stbl.kv td.l {{ text-align:left; }}
 ul.approx {{ background:#fff; border:1px solid var(--line); padding:8px 12px 8px 30px; font-size:13px; }}
 ul.approx li {{ margin-bottom:4px; }}
</style></head><body>
{_plotly_js()}
{stage_sections.style_js()}
<h1>TANDEM: {label_html}</h1>
<p class="sub">Run <code>{run_name}</code>, depot <code>{html.escape(depot or 'not identified')}</code>. Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} from the stage outputs of this depot and this run's own artefacts. Anything a stage did not write is shown as n/a or as the command that writes it.</p>
<nav class="stages">{nav}</nav>
<p class="navkey">Method stages in order. Filled: outputs found for this depot. Open: not run yet.</p>
{sections_before}
<section class="stage" id="stage-plan">{plan_head}
<div class="banner {banner}">Plausibility: {banner_text}</div>
{kpi_strip}

<div class="tvhead"><h2 style="margin:0">Target vision (result)</h2><select class="scen" title="Scenario switching activates once the sensitivity sweep runs exist"><option>Base: {run_name}</option><option disabled>Low, awaiting runs</option><option disabled>High, awaiting runs</option></select></div>
<div class="tv">{tv_svg}</div>
<p class="sub">Scenario selector is a scaffold: discrete Low, Base and High switch on once the sweep runs exist. A continuous slider between scenarios is planned.</p>

<h2>Methodological background</h2>
<div class="method">{methodology}</div>

<h2>Plausibility</h2>
<table><tbody>{check_body}</tbody></table>

<h2>Key figures per stage</h2>
<table><thead><tr><th scope="col">Metric</th>{kpi_header}</tr></thead><tbody>{kpi_body}</tbody></table>

{interactive}

<h2>Run metadata</h2>
<table><tbody>{meta_body}</tbody></table>

<h2>REVOL-E-TION output</h2>
{embedded}
</section>
{section_after}

<footer>NPC is the discounted sum of costs apportioned over each asset's service life, not a cash flow
(the internal methods notes). CO2 is grid-import emissions only; the remaining diesel vehicles are not
in the model. Wall times are derived from log timestamps, not recorded by the pipeline.</footer>
</body></html>"""


def write_dashboard(run_dir: Path, depot: Optional[str] = None, label: Optional[str] = None,
                    outputs_root: Optional[Path] = None) -> Path:
    """Write the run overview `dashboard.html` (``overview.py``) and the technical report `report.html` (this
    module, every stage in detail) into the run directory. Returns the overview."""
    from .overview import refresh_base_twin, write_overview

    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    (run_dir / "report.html").write_text(build_html(run_dir, depot=depot, label=label, outputs_root=outputs_root),
                                         encoding="utf-8")
    page = write_overview(run_dir, depot=depot, label=label, outputs_root=outputs_root)
    refresh_base_twin(run_dir, outputs_root=outputs_root)   # the base run now sees its diesel twin
    return page


def resolve_run_dir(run: str) -> Path:
    """A run folder from a path, a name under ./runs, or a name under runs/ of the repository."""
    from tandem.depots import ROOT

    for candidate in (Path(run), Path.cwd() / "runs" / run, ROOT / "runs" / run):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"run directory not found: {run} (looked in ./runs and {ROOT / 'runs'})")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build or rebuild the depot dashboard of an existing plan run.")
    parser.add_argument("--run", required=True, help="run name under runs/, or a path to a run directory")
    parser.add_argument("--depot", default=None,
                        help="depot whose stage outputs to show (default: derived from the run)")
    parser.add_argument("--label", default=None,
                        help="depot label shown on the page (default: the depot name, fixed label for the example)")
    parser.add_argument("--outputs", default=None, help="root of the stage outputs (default: outputs/ of the repo)")
    args = parser.parse_args(argv)

    run_dir = resolve_run_dir(args.run)
    output = write_dashboard(run_dir, depot=args.depot, label=args.label,
                             outputs_root=Path(args.outputs) if args.outputs else None)
    print(f"dashboard written: {output} ({output.stat().st_size / 1e3:.0f} kB), technical report: {output.parent / 'report.html'}")


if __name__ == "__main__":
    main()
