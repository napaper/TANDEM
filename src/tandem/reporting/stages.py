"""Sections of the depot dashboard for the method stages around the plan (D187).

The run dashboard (``dashboard.py``) shows stage 5, the plan run. This module adds the other stages of the same
depot, read from what the stage commands wrote to ``outputs/<depot>/<stage>/``:

    1 prepare    prepare_report.json
    2 analyze    summary.json, per_truck.csv, per_day.csv
    3 electrify  electrify_report.json, trip_energy.csv
    4 rank       rank_summary.json, ranking.csv
    6 scale      no per-depot content, a note only

Every section reads only files and never recomputes a stage. A stage without outputs shows the command that
produces them, a file that cannot be read shows the error, and neither stops the page from being built. No maps
and no positions (D160): the stage outputs used here hold none.

Plots use the vendored Plotly bundle that ``interactive.py`` already inlines. Figure style as in
``tandem.figstyle``: white background, black text and axes, no grid lines, no titles inside the plot, sans-serif.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional

from tandem import figstyle

EXAMPLE_LABEL = "Example depot (synthetic, not citable)"

STAGE_ORDER = (
    (1, "prepare", "Prepare"),
    (2, "analyze", "Analyze"),
    (3, "electrify", "Electrify"),
    (4, "rank", "Rank"),
    (5, "plan", "Plan"),
    (6, "scale", "Scale"),
)

QUESTIONS = {
    "prepare": "What did the trucks do? Raw telematics become one row per trip, stops are classed by site.",
    "analyze": "How does the fleet operate: daily distance, departure and arrival times, time at the depot?",
    "electrify": "How much traction energy would each trip need as a battery-electric truck?",
    "rank": "Which truck can switch, and which pays off first? A screening, the plan stage decides.",
    "plan": "When does each truck switch, and how do PV, storage, grid connection and charging grow with the fleet?",
    "scale": "What do depot results imply for a national fleet?",
}

# Plot colours of the stage commands (tandem.figstyle), passed to the page once.
PALETTE = {
    "ink": figstyle.INK,
    "blue": figstyle.BLUE,
    "orange": figstyle.ORANGE,
    "green": figstyle.GREEN,
    "light": figstyle.LIGHT,
}


# --------------------------------------------------------------------------- which depot a run belongs to


def _parts(path_text: str) -> List[str]:
    """Path components of a Windows or POSIX path string, whichever machine wrote it."""
    return [p for p in PurePosixPath(str(path_text).replace("\\", "/")).parts if p not in ("/", "")]


def depot_from_scenario_path(path_text: Optional[str]) -> Optional[str]:
    """Depot name from the path of a scenario template.

    ``.../data/processed/inputs/<name>/scenarios/...`` gives ``<name>``, the folder of a known depot
    (``examples/example_depot`` for ``example``) gives its name.
    """
    if not path_text:
        return None
    from tandem.depots import KNOWN

    parts = _parts(path_text)
    for name, folder in KNOWN.items():
        tail = [folder.parent.name, folder.name]
        for i in range(len(parts) - 1):
            if parts[i : i + 2] == tail:
                return name
    for i in range(1, len(parts) - 1):
        if parts[i] == "inputs" and parts[i - 1] == "processed":
            return parts[i + 1]
    return None


def depot_for_run(run_dir: Path, manifest: Optional[Dict] = None) -> Optional[str]:
    """Depot of a plan run: the scenario template in the manifest, else the variant of the run folder name.

    Returns None when neither says it. The caller then asks for ``--depot``.
    """
    manifest = manifest or {}
    scenario = (manifest.get("inputs") or {}).get("scenario") or {}
    name = depot_from_scenario_path(scenario.get("path") if isinstance(scenario, dict) else None)
    if name:
        return name
    run_name = Path(run_dir).name
    try:
        from tandem.variants import variants

        spec = variants().get(run_name)
    except Exception:  # noqa: BLE001  variants live in scripts/, absent outside a clone
        spec = None
    if spec and spec.get("scenario"):
        name = depot_from_scenario_path(spec["scenario"])
        if name:
            return name
    from tandem.depots import DATA_INPUTS, KNOWN

    candidates = list(KNOWN)
    if DATA_INPUTS.is_dir():
        candidates += [p.name for p in DATA_INPUTS.iterdir() if p.is_dir()]
    for cand in sorted(candidates, key=len, reverse=True):
        if run_name == cand or run_name.startswith(cand + "_"):
            return cand
    return None


def depot_label(depot: Optional[str], label: Optional[str] = None) -> str:
    """Label shown on the page: the example's fixed label, an explicit label, or the depot name as passed."""
    if label:
        return label
    if depot == "example":
        return EXAMPLE_LABEL
    return depot or "depot not identified"


# --------------------------------------------------------------------------- small helpers


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _num(value: Any, digits: int = 0, unit: str = "") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    text = f"{v:,.{digits}f}"
    return f"{text} {unit}" if unit else text


def _pct(value: Any, digits: int = 1) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{100 * v:.{digits}f} %" if math.isfinite(v) else "n/a"


def _hours_hhmm(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    minutes = int(round(v * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _cards(items: List[tuple]) -> str:
    cells = "".join(
        f"<div class='kpi'><div class='kv'>{_esc(v)}</div><div class='kl'>{_esc(k)}</div></div>" for k, v in items
    )
    return f"<div class='kpis'>{cells}</div>"


def _table(header: List[str], rows: List[List[Any]], first_col_left: bool = True) -> str:
    head = "".join(f"<th scope='col'>{_esc(h)}</th>" for h in header)
    body = []
    for row in rows:
        cells = []
        for i, cell in enumerate(row):
            if i == 0 and first_col_left:
                cells.append(f"<th scope='row'>{_esc(cell)}</th>")
            else:
                cells.append(f"<td>{_esc(cell)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table class='stbl'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _kv_table(rows: List[tuple]) -> str:
    body = "".join(f"<tr><th scope='row'>{_esc(k)}</th><td class='l'>{_esc(v)}</td></tr>" for k, v in rows)
    return f"<table class='stbl kv'><tbody>{body}</tbody></table>"


def _plot_div(div_id: str, cls: str = "plot") -> str:
    return f"<div class='card'><div id='{div_id}' class='{cls}'></div></div>"


def _script(payload: Dict, body: str) -> str:
    """One plot script. The payload is strict JSON (NaN and infinities as null)."""
    data = json.dumps(figstyle.json_clean(payload), allow_nan=False)
    return f"<script>(function(){{if(typeof Plotly==='undefined'){{return;}}const D={data};{body}}})();</script>"


def _read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _hint(stage: str, depot: Optional[str], missing: List[str]) -> str:
    if depot:
        cmd = f"tandem {stage} --depot {depot}"
        text = f"Not run yet: <code>{_esc(cmd)}</code>"
    else:
        text = (
            "Depot of this run not identified, so the stage outputs cannot be found. Rebuild with "
            "<code>python -m tandem.reporting.dashboard --run &lt;run&gt; --depot &lt;name&gt;</code>"
        )
    files = ", ".join(f"<code>{_esc(m)}</code>" for m in missing)
    return f"<p class='hint'>{text}</p><p class='src'>Expected: {files}</p>"


def _unreadable(stage: str, exc: Exception) -> str:
    return (
        f"<p class='hint'>The outputs of <code>tandem {_esc(stage)}</code> could not be read: "
        f"{_esc(type(exc).__name__)}: {_esc(exc)}</p>"
    )


# Shared JavaScript: the figure style of tandem.figstyle on Plotly. Defined once per page.
STYLE_JS = r"""
<script>
window.TSTYLE=(function(){
 const P=__PALETTE__;
 const AX={showgrid:false,zeroline:false,showline:true,linecolor:'#000',linewidth:1,ticks:'outside',
  tickcolor:'#000',tickfont:{color:'#000'},automargin:true};
 function axis(title,extra){return Object.assign({},AX,{title:{text:title,font:{color:'#000'}}},extra||{});}
 function layout(xt,yt,o){o=o||{};return Object.assign({
  font:{family:'Arial, Helvetica, sans-serif',size:12,color:'#000'},paper_bgcolor:'#fff',plot_bgcolor:'#fff',
  margin:{l:66,r:16,t:o.legend?34:12,b:52},showlegend:!!o.legend,
  legend:{orientation:'h',x:0,y:1.02,yanchor:'bottom',traceorder:'normal',font:{color:'#000'}},
  xaxis:axis(xt,o.x),yaxis:axis(yt,o.y),bargap:0.15},o.lay||{});}
 const CFG={responsive:true,displaylogo:false,modeBarButtonsToRemove:['select2d','lasso2d','autoScale2d']};
 return {P:P,layout:layout,CFG:CFG};
})();
</script>
"""


def style_js() -> str:
    """Return the shared plot style script with the color palette filled in."""
    return STYLE_JS.replace("__PALETTE__", json.dumps(PALETTE))


# --------------------------------------------------------------------------- stage 1: prepare


def section_prepare(stage_dir: Path, depot: Optional[str], root: Path) -> str:
    """Return stage 1 (prepare) of the depot from prepare_report.json.

    The section is returned as an HTML section, a hint with the command to run if its outputs are missing,
    or an error note if they cannot be read.
    """
    path = stage_dir / "prepare_report.json"
    if not path.is_file():
        return _hint("prepare", depot, [_rel(path, root)])
    try:
        rep = _read_json(path)
        window = rep.get("observed_window") or {}
        sampling = rep.get("sampling") or {}
        gaps = rep.get("gaps_in_trips") or {}
        per_truck = rep.get("per_truck") or {}
        stop_classes: List[str] = []
        sources: List[str] = []
        for t in per_truck.values():
            for k in t.get("stops_by_class") or {}:
                if k not in stop_classes:
                    stop_classes.append(k)
            for k in t.get("km_source") or {}:
                if k not in sources:
                    sources.append(k)
        stops_total = {
            c: sum(int((t.get("stops_by_class") or {}).get(c) or 0) for t in per_truck.values()) for c in stop_classes
        }
        src_total = {s: sum(int((t.get("km_source") or {}).get(s) or 0) for t in per_truck.values()) for s in sources}

        start = str(window.get("start") or "n/a")[:10]
        end = str(window.get("end_exclusive") or "n/a")[:10]
        cards = _cards(
            [
                ("Trucks", _num(rep.get("trucks"))),
                ("Trips", _num(rep.get("trips"))),
                ("Distance / km", _num(rep.get("km"))),
                ("Whole observed weeks", _num(window.get("whole_weeks"))),
                ("Median sampling interval / s", _num(sampling.get("median_s"), 1)),
                ("Trips with a gap", f"{_num(gaps.get('trips_with_gap'))} of {_num(gaps.get('trips'))}"),
            ]
        )
        facts = _kv_table(
            [
                ("Observed window", f"{start} to {end} (end exclusive), source: {window.get('source', 'n/a')}"),
                (
                    "Sampling interval p5, median, p95 / s",
                    f"{_num(sampling.get('p5_s'), 1)}, {_num(sampling.get('median_s'), 1)}, "
                    f"{_num(sampling.get('p95_s'), 1)}",
                ),
                (
                    f"Share of intervals above {_num(sampling.get('max_gap_s'))} s",
                    _pct(sampling.get("share_above_max_gap"), 3),
                ),
                ("Share of trip time in gaps", _pct(gaps.get("time_share_in_gaps"), 3)),
                ("Stops by class, all trucks", ", ".join(f"{c}: {n}" for c, n in stops_total.items()) or "n/a"),
                ("Trips by distance source", ", ".join(f"{s}: {n}" for s, n in src_total.items()) or "n/a"),
            ]
        )
        ids = list(per_truck)
        rows = []
        for vid in ids:
            t = per_truck[vid]
            rows.append(
                [
                    vid,
                    _num(t.get("samples")),
                    _num(t.get("days_with_samples")),
                    _num(t.get("calendar_weeks_with_samples")),
                    _num(t.get("trips")),
                    _num(t.get("km"), 1),
                ]
                + [_num((t.get("km_source") or {}).get(s)) for s in sources]
                + [_num((t.get("stops_by_class") or {}).get(c)) for c in stop_classes]
            )
        table = _table(
            ["Vehicle", "Samples", "Days", "Weeks", "Trips", "Distance / km"]
            + [f"Trips, {s}" for s in sources]
            + [f"Stops, {c}" for c in stop_classes],
            rows,
        )
        payload = {
            "ids": ids,
            "km": [t.get("km") for t in per_truck.values()],
            "classes": stop_classes,
            "stops": {c: [(t.get("stops_by_class") or {}).get(c, 0) for t in per_truck.values()] for c in stop_classes},
        }
        js = r"""
const S=window.TSTYLE,P=S.P,cols=[P.blue,P.orange,P.green,P.light,P.ink];
Plotly.newPlot('st1_km',[{x:D.ids,y:D.km,type:'bar',marker:{color:P.blue},
 hovertemplate:'Vehicle %{x}: %{y:,.0f} km<extra></extra>'}],
 S.layout('Vehicle','Distance in the observed window / km',{x:{type:'category'}}),S.CFG);
Plotly.newPlot('st1_stops',D.classes.map(function(c,i){return {x:D.ids,y:D.stops[c],type:'bar',name:c,
 marker:{color:cols[i%cols.length]},hovertemplate:'Vehicle %{x}: %{y} stops<extra>'+c+'</extra>'};}),
 S.layout('Vehicle','Stops / count',{legend:true,x:{type:'category'},lay:{barmode:'stack'}}),S.CFG);
"""
        plots = f"<div class='grid'>{_plot_div('st1_km')}{_plot_div('st1_stops')}</div>"
        return (
            cards
            + facts
            + plots
            + "<h3>Per vehicle</h3>"
            + table
            + f"<p class='src'>Source: <code>{_esc(_rel(path, root))}</code></p>"
            + _script(payload, js)
        )
    except Exception as exc:  # noqa: BLE001
        return _unreadable("prepare", exc)


# --------------------------------------------------------------------------- stage 2: analyze


def section_analyze(stage_dir: Path, depot: Optional[str], root: Path) -> str:
    """Return stage 2 (analyze) of the depot from summary.json, per_truck.csv and per_day.csv.

    The section is returned as an HTML section, a hint with the command to run if its outputs are missing,
    or an error note if they cannot be read.
    """
    summary_path = stage_dir / "summary.json"
    truck_path = stage_dir / "per_truck.csv"
    day_path = stage_dir / "per_day.csv"
    if not summary_path.is_file():
        return _hint("analyze", depot, [_rel(p, root) for p in (summary_path, truck_path, day_path)])
    try:
        import pandas as pd

        summary = _read_json(summary_path)
        meta = summary.get("meta") or {}
        fleet = summary.get("fleet") or {}
        cards = _cards(
            [
                ("Trucks", _num(fleet.get("trucks"))),
                ("Daily distance, mean / km", _num(fleet.get("daily_km_mean"), 1)),
                ("Daily distance, p90 / km", _num(fleet.get("daily_km_p90"), 1)),
                ("Annual distance, mean / km", _num(fleet.get("annual_km_mean"))),
                ("Energy intensity / kWh/km", _num(fleet.get("kwh_per_km"), 3)),
                ("Depot dwell per active day / h", _num(fleet.get("depot_dwell_h_per_active_day_mean"), 1)),
            ]
        )
        facts = _kv_table(
            [
                (
                    ("Observed window" if meta.get("trips") else "Vehicle log"),
                    f"{meta.get('period_start', 'n/a')} to {meta.get('period_end', 'n/a')}, "
                    f"{_num(meta.get('log_days'))} days"
                    + ("" if meta.get("step_h") is None else f", step {_num(meta.get('step_h'), 2)} h")
                    + (
                        ", energy from stage 3"
                        if meta.get("energy")
                        else (", no energy yet (run tandem electrify)" if meta.get("trips") else "")
                    ),
                ),
                ("Active days per truck and year, mean", _num(fleet.get("active_days_per_year_mean"), 1)),
                (
                    "Annual distance, min to max / km",
                    f"{_num(fleet.get('annual_km_min'))} to {_num(fleet.get('annual_km_max'))}",
                ),
                (
                    "Daily energy at the vehicle, mean, p90 / kWh",
                    f"{_num(fleet.get('daily_kwh_mean'), 1)}, {_num(fleet.get('daily_kwh_p90'), 1)}",
                ),
                (
                    "First departure, p25, median, p75",
                    f"{fleet.get('first_departure_p25', 'n/a')}, "
                    f"{fleet.get('first_departure_median', 'n/a')}, {fleet.get('first_departure_p75', 'n/a')}",
                ),
                (
                    "Last arrival, p25, median, p75",
                    f"{fleet.get('last_arrival_p25', 'n/a')}, "
                    f"{fleet.get('last_arrival_median', 'n/a')}, {fleet.get('last_arrival_p75', 'n/a')}",
                ),
                (
                    "Stops away of 15 min or more per active day, mean",
                    _num(fleet.get("stops_away_15min_per_active_day_mean"), 2),
                ),
                ("Tolled share of distance, mean", _pct(fleet.get("tolled_share_mean"))),
            ]
        )
        note = meta.get("note") or "Descriptive statistics of the vehicle log, no model result."
        parts = [f"<p class='note'>{_esc(note)}</p>", cards, facts]
        payload: Dict[str, Any] = {}
        plots = []
        table = ""
        if truck_path.is_file():
            pt = pd.read_csv(truck_path)
            payload["trucks"] = pt["truck"].astype(str).tolist()
            payload["annual_km"] = pt["annual_km"].round(0).tolist()
            plots.append(_plot_div("st2_annual"))
            rows = [
                [
                    r.truck,
                    "" if pd.isna(r.vehicle_id) else r.vehicle_id,
                    _num(r.active_days),
                    _num(r.annual_km),
                    _num(r.daily_km_mean, 1),
                    _num(r.daily_km_p90, 1),
                    _num(r.kwh_per_km, 3),
                    _hours_hhmm(r.first_departure_median_h),
                    _hours_hhmm(r.last_arrival_median_h),
                    _num(r.depot_dwell_h_mean, 1),
                    "n/a" if pd.isna(r.tolled_share) else _pct(r.tolled_share, 0),
                ]
                for r in pt.itertuples(index=False)
            ]
            table = "<h3>Per truck</h3>" + _table(
                [
                    "Truck",
                    "Vehicle",
                    "Active days in log",
                    "Annual distance / km",
                    "Daily distance, mean / km",
                    "Daily distance, p90 / km",
                    "Energy intensity / kWh/km",
                    "First departure, median",
                    "Last arrival, median",
                    "Depot dwell, mean / h",
                    "Tolled share",
                ],
                rows,
            )
        if day_path.is_file():
            pdy = pd.read_csv(day_path)
            active = pdy[pdy["active"].astype(str).str.lower() == "true"]
            payload["daily_km"] = active["km"].round(1).tolist()
            payload["dep"] = active["first_departure_h"].dropna().round(2).tolist()
            payload["arr"] = active["last_arrival_h"].dropna().round(2).tolist()
            plots.append(_plot_div("st2_daily"))
            plots.append(_plot_div("st2_times"))
        js = r"""
const S=window.TSTYLE,P=S.P;
if(D.trucks){Plotly.newPlot('st2_annual',[{x:D.trucks,y:D.annual_km,type:'bar',marker:{color:P.blue},
 hovertemplate:'%{x}: %{y:,.0f} km/a<extra></extra>'}],S.layout('Truck','Annual distance / km',{x:{type:'category'}}),
  S.CFG);}
if(D.daily_km){Plotly.newPlot('st2_daily',[{x:D.daily_km,type:'histogram',marker:{color:P.blue,line:{color:'#fff',
 width:1}},
 hovertemplate:'%{x} km: %{y} truck-days<extra></extra>'}],S.layout('Distance per active truck-day / km',
  'Truck-days / count'),S.CFG);
 Plotly.newPlot('st2_times',[
  {x:D.dep,type:'histogram',name:'First departure',xbins:{size:0.5},marker:{color:P.blue},opacity:0.85},
  {x:D.arr,type:'histogram',name:'Last arrival',xbins:{size:0.5},marker:{color:P.orange},opacity:0.85}],
  S.layout('Hour of day / h','Truck-days / count',{legend:true,x:{range:[0,24],dtick:3},lay:{barmode:'overlay'}}),
   S.CFG);}
"""
        if plots:
            parts.append("<div class='grid'>" + "".join(plots) + "</div>")
        parts.append(table)
        srcs = ", ".join(
            f"<code>{_esc(_rel(p, root))}</code>" for p in (summary_path, truck_path, day_path) if p.is_file()
        )
        parts.append(f"<p class='src'>Source: {srcs}</p>")
        parts.append(_script(payload, js))
        return "".join(parts)
    except Exception as exc:  # noqa: BLE001
        return _unreadable("analyze", exc)


# --------------------------------------------------------------------------- stage 3: electrify


def section_electrify(stage_dir: Path, depot: Optional[str], root: Path) -> str:
    """Return stage 3 (electrify) of the depot from electrify_report.json and trip_energy.csv.

    The section is returned as an HTML section, a hint with the command to run if its outputs are missing,
    or an error note if they cannot be read.
    """
    report_path = stage_dir / "electrify_report.json"
    trips_path = stage_dir / "trip_energy.csv"
    if not report_path.is_file():
        return _hint("electrify", depot, [_rel(report_path, root), _rel(trips_path, root)])
    try:
        import pandas as pd

        rep = _read_json(report_path)
        energy = rep.get("energy") or {}
        period = rep.get("period") or {}
        reasons = energy.get("fallback_reasons") or {}
        cards = _cards(
            [
                ("Trips", _num(energy.get("trips"))),
                ("Trips with the vehicle model", _num(energy.get("trips_model"))),
                ("Trips with the fleet fallback", _num(energy.get("trips_fallback"))),
                ("Model share of distance", _pct(energy.get("model_share_km"))),
                ("Fleet energy intensity / kWh/km", _num(energy.get("fleet_kwh_per_km"), 3)),
                ("Fallback energy intensity / kWh/km", _num(energy.get("fallback_kwh_per_km"), 3)),
            ]
        )
        facts = _kv_table(
            [
                ("Gap handling", energy.get("gap_handling", "n/a")),
                ("Fallback reasons", ", ".join(f"{k}: {v}" for k, v in reasons.items()) or "none"),
                ("Model share of trips", _pct(energy.get("model_share_trips"))),
                (
                    "Observed window",
                    f"{str(period.get('observed_start', 'n/a'))[:10]} to "
                    f"{str(period.get('observed_end', 'n/a'))[:10]} (end exclusive)",
                ),
                (
                    "Vehicle log for the plan",
                    f"{_num(period.get('sim_days'))} days from {str(period.get('sim_start', 'n/a'))[:10]}",
                ),
            ]
        )
        per_vehicle = energy.get("per_vehicle_kwh_per_km") or {}
        payload: Dict[str, Any] = {
            "ids": list(per_vehicle),
            "kwhkm": list(per_vehicle.values()),
            "fleet": energy.get("fleet_kwh_per_km"),
        }
        plots = [_plot_div("st3_vehicle")]
        table = ""
        if trips_path.is_file():
            te = pd.read_csv(trips_path)
            te["vehicle_id"] = te["vehicle_id"].astype(str)
            groups = {}
            for method, sub in te.groupby("method"):
                groups[str(method)] = {
                    "km": sub["km"].round(2).tolist(),
                    "kwhkm": sub["kwh_per_km"].round(4).tolist(),
                    "veh": sub["vehicle_id"].tolist(),
                    "reason": sub["reason"].fillna("").astype(str).tolist(),
                }
            payload["trips"] = groups
            plots.append(_plot_div("st3_trips"))
            rows = []
            for vid, sub in te.groupby("vehicle_id", sort=False):
                n_model = int((sub["method"] == "model").sum())
                km = float(sub["km"].sum())
                kwh = float(sub["kwh"].sum())
                rows.append(
                    [
                        vid,
                        _num(len(sub)),
                        _num(n_model),
                        _num(len(sub) - n_model),
                        _num(km, 1),
                        _num(kwh, 1),
                        _num(kwh / km if km else None, 3),
                    ]
                )
            table = "<h3>Per vehicle</h3>" + _table(
                ["Vehicle", "Trips", "Model", "Fallback", "Distance / km", "Energy / kWh", "Energy intensity / kWh/km"],
                rows,
            )
        js = r"""
const S=window.TSTYLE,P=S.P;
var L=S.layout('Vehicle','Energy intensity / kWh/km',{x:{type:'category'},y:{rangemode:'tozero'}});
if(D.fleet!==null&&D.ids.length){L.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:D.fleet,y1:D.fleet,line:{color:P.ink,
 dash:'dash',width:1}}];
 L.annotations=[{xref:'paper',x:1,y:D.fleet,text:'fleet '+D.fleet.toFixed(3),showarrow:false,xanchor:'right',yshift:9,
  font:{color:'#000',size:11}}];}
Plotly.newPlot('st3_vehicle',[{x:D.ids,y:D.kwhkm,type:'bar',marker:{color:P.blue},
 hovertemplate:'Vehicle %{x}: %{y:.3f} kWh/km<extra></extra>'}],L,S.CFG);
if(D.trips){var C={model:P.blue,fallback:P.orange},tr=[];
 Object.keys(D.trips).forEach(function(m){var g=D.trips[m];tr.push({x:g.km,y:g.kwhkm,mode:'markers',type:'scatter',
  name:m,
  customdata:g.veh.map(function(v,i){return [v,g.reason[i]];}),
  marker:{color:C[m]||P.green,size:7,symbol:m==='fallback'?'diamond':'circle',line:{color:'#fff',width:0.5}},
  hovertemplate:'Vehicle %{customdata[0]}: %{x:,.1f} km, %{y:.3f} kWh/km %{customdata[1]}<extra>'+m+'</extra>'});});
 Plotly.newPlot('st3_trips',tr,S.layout('Trip distance / km','Energy intensity / kWh/km',{legend:true,
  y:{rangemode:'tozero'}}),S.CFG);}
"""
        srcs = ", ".join(f"<code>{_esc(_rel(p, root))}</code>" for p in (report_path, trips_path) if p.is_file())
        return (
            cards
            + facts
            + "<div class='grid'>"
            + "".join(plots)
            + "</div>"
            + table
            + f"<p class='src'>Source: {srcs}</p>"
            + _script(payload, js)
        )
    except Exception as exc:  # noqa: BLE001
        return _unreadable("electrify", exc)


# --------------------------------------------------------------------------- stage 4: rank


def section_rank(stage_dir: Path, depot: Optional[str], root: Path) -> str:
    """Return the rank stage of the depot from rank_summary.json and ranking.csv.

    The section is returned as an HTML section, a hint with the command to run if its outputs are missing,
    or an error note if they cannot be read.
    """
    summary_path = stage_dir / "rank_summary.json"
    ranking_path = stage_dir / "ranking.csv"
    if not summary_path.is_file() or not ranking_path.is_file():
        return _hint("rank", depot, [_rel(ranking_path, root), _rel(summary_path, root)])
    try:
        import pandas as pd

        summ = _read_json(summary_path)
        meta = summ.get("meta") or {}
        line = summ.get("fleet_mean_line") or {}
        rk = pd.read_csv(ranking_path)
        disclaimer = summ.get("disclaimer") or (
            "Screening only. The plan stage (tandem plan) decides which truck switches when."
        )
        approx = summ.get("approximations") or {}
        approx_html = "".join(f"<li><strong>{_esc(k.split('_')[0])}</strong> {_esc(v)}</li>" for k, v in approx.items())
        classes = summ.get("class_counts") or {}
        cards = _cards(
            [
                ("Stage screened", str(meta.get("stage", "n/a"))),
                ("Trucks in scope", f"{_num(summ.get('in_scope'))} of {_num(summ.get('trucks'))}"),
                ("Trucks by class", ", ".join(f"class {k}: {v}" for k, v in classes.items()) or "n/a"),
                ("BET cheaper (screening)", _num(len(summ.get("trucks_bet_cheaper") or []))),
                ("Fleet break-even / km/a", _num(line.get("break_even_km"))),
                ("Cost difference, all trucks / EUR/a", _num(summ.get("cost_difference_eur_per_year_total"))),
            ]
        )
        facts = _kv_table(
            [
                (
                    "Parameters from",
                    f"variant {meta.get('variant', 'n/a')}, year {meta.get('year', 'n/a')}, "
                    f"WACC {_num(meta.get('wacc'), 4)}",
                ),
                (
                    "Electrification scope, priority",
                    f"{meta.get('electrification_scope', 'n/a')}, {meta.get('priority', 'n/a')}",
                ),
                (
                    "Classes",
                    "1: depot charging suffices within the tolerated share of failed days, "
                    "2: needs public DC stops, 3: fails on some days even with public DC",
                ),
                ("Rank order", ", ".join(map(str, summ.get("rank_order") or [])) or "n/a"),
                ("Plan order of the stage", ", ".join(map(str, summ.get("plan_order") or [])) or "n/a"),
            ]
        )

        def cell(v, digits=0):
            return "n/a" if pd.isna(v) else _num(v, digits)

        rows = [
            [
                int(r.rank),
                r.truck,
                int(r.electrification_class),
                "yes" if str(r.in_scope).lower() == "true" else "no",
                cell(r.annual_km),
                cell(r.cost_difference_eur_per_year),
                cell(r.cost_difference_eur_per_km, 3),
                cell(r.break_even_km),
                "n/a" if pd.isna(r.plan_order) else int(r.plan_order),
            ]
            for r in rk.itertuples(index=False)
        ]
        table = _table(
            [
                "Rank",
                "Truck",
                "Class",
                "In scope",
                "Annual distance / km",
                "Cost difference BET minus diesel / EUR/a",
                "Slope / EUR/km",
                "Break-even / km/a",
                "Plan order",
            ],
            rows,
        )
        payload = {
            "by_class": {
                str(int(c)): {
                    "km": sub["annual_km"].round(0).tolist(),
                    "diff": sub["cost_difference_eur_per_year"].round(0).tolist(),
                    "truck": sub["truck"].astype(str).tolist(),
                    "rank": sub["rank"].astype(int).tolist(),
                }
                for c, sub in rk.groupby("electrification_class")
            },
            "line": {
                "a": line.get("intercept_eur_per_year"),
                "b": line.get("slope_eur_per_km"),
                "kmax": float(rk["annual_km"].max()) * 1.1 if len(rk) else None,
            },
            "ranked": {
                "truck": rk["truck"].astype(str).tolist(),
                "diff": rk["cost_difference_eur_per_year"].round(0).tolist(),
                "cls": rk["electrification_class"].astype(int).astype(str).tolist(),
            },
        }
        js = r"""
const S=window.TSTYLE,P=S.P,C={'1':P.blue,'2':P.orange,'3':P.green},M={'1':'circle','2':'diamond','3':'square'};
var tr=Object.keys(D.by_class).map(function(c){var g=D.by_class[c];return {x:g.km,y:g.diff,mode:'markers',
 type:'scatter',
 name:'class '+c,customdata:g.truck.map(function(t,i){return [t,g.rank[i]];}),
 marker:{color:C[c]||P.ink,symbol:M[c]||'circle',size:9,line:{color:'#fff',width:0.5}},
 hovertemplate:'%{customdata[0]}, rank %{customdata[1]}: %{x:,.0f} km/a, %{y:,.0f} EUR/a<extra>class '+c+'</extra>'};});
if(D.line.a!==null&&D.line.b!==null&&D.line.kmax){tr.push({x:[0,D.line.kmax],y:[D.line.a,D.line.a+D.line.b*D.line.kmax],
 mode:'lines',name:'fleet mean line',line:{color:P.ink,dash:'dash',width:1},hoverinfo:'skip'});}
var L=S.layout('Annual distance / km','Cost difference BET minus diesel / EUR/a',{legend:true,x:{rangemode:'tozero',
 tickformat:',d'},y:{tickformat:',d'}});
L.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:0,y1:0,line:{color:'#000',width:1}}];
Plotly.newPlot('st4_scatter',tr,L,S.CFG);
Plotly.newPlot('st4_bar',[{x:D.ranked.truck,y:D.ranked.diff,type:'bar',
 marker:{color:D.ranked.cls.map(function(c){return C[c]||P.ink;})},customdata:D.ranked.cls,
 hovertemplate:'%{x}, class %{customdata}: %{y:,.0f} EUR/a<extra></extra>'}],
 S.layout('Truck, in rank order','Cost difference BET minus diesel / EUR/a',{x:{type:'category'},y:{tickformat:',d'}}),
  S.CFG);
"""
        plots = f"<div class='grid'>{_plot_div('st4_scatter')}{_plot_div('st4_bar')}</div>"
        lead = "Screening only."
        if disclaimer.startswith(lead):
            disclaimer = disclaimer[len(lead) :].strip()
        return (
            f"<div class='disclaimer'><strong>{lead}</strong> {_esc(disclaimer)}</div>"
            + cards
            + facts
            + plots
            + "<p class='note'>Negative values: the battery-electric truck is cheaper. Equivalent annual values of "
            "the screened stage in real EUR of its start year. Colors mark the electrification class.</p>"
            + "<h3>Ranking</h3>"
            + table
            + f"<h3>Approximations of the screening</h3><ul class='approx'>{approx_html}</ul>"
            + f"<p class='src'>Source: <code>{_esc(_rel(ranking_path, root))}</code>, "
            f"<code>{_esc(_rel(summary_path, root))}</code></p>" + _script(payload, js)
        )
    except Exception as exc:  # noqa: BLE001
        return _unreadable("rank", exc)


def section_scale() -> str:
    """Return the note that the scale stage has no per-depot result."""
    return (
        "<p class='note'>Scale works on several depots and on national fleet statistics, not on one depot, so "
        "this page shows no result for it. Run <code>tandem scale</code> once the depots of interest have plan "
        "runs.</p>"
    )


SECTION_BUILDERS: Dict[str, Callable[[Path, Optional[str], Path], str]] = {
    "prepare": section_prepare,
    "analyze": section_analyze,
    "electrify": section_electrify,
    "rank": section_rank,
}


def stage_status(outputs_root: Optional[Path], depot: Optional[str]) -> Dict[str, bool]:
    """Whether each of stages 1 to 4 wrote its main file for the depot."""
    main_file = {
        "prepare": "prepare_report.json",
        "analyze": "summary.json",
        "electrify": "electrify_report.json",
        "rank": "rank_summary.json",
    }
    if not (outputs_root and depot):
        return {k: False for k in main_file}
    return {k: (outputs_root / depot / k / f).is_file() for k, f in main_file.items()}


def stage_sections(outputs_root: Optional[Path], depot: Optional[str], root: Path) -> Dict[str, str]:
    """HTML body of the sections of stages 1 to 4 for one depot."""
    out = {}
    for stage, builder in SECTION_BUILDERS.items():
        stage_dir = (outputs_root / depot / stage) if (outputs_root and depot) else Path("__no_depot__") / stage
        out[stage] = builder(stage_dir, depot, root)
    return out
