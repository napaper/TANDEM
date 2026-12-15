"""Interactive Plotly cockpit charts for the run dashboard.

Returns a self-contained HTML block (Plotly inlined from the vendored asset, so it
works offline). The static vector figures in tandem.plan/visualize.py are untouched;
they remain the paper deliverable. This module powers the on-screen, hoverable,
zoomable cockpit only.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Optional

SENS = ["Grid Tariff", "PV Capex", "ESS Capex", "WACC"]
SENS_UNIT = {"Grid Tariff": "€/MWh", "PV Capex": "€/kWp", "ESS Capex": "€/kWh", "WACC": "%/a"}
SENS_TOKENS = {"grid_tariff": "Grid Tariff", "pv_capex": "PV Capex", "ess_capex": "ESS Capex", "wacc": "WACC"}
COMP = ["Grid", "ESS", "PV"]
COMP_UNIT = {"Grid": "kW", "ESS": "kWh", "PV": "kWp"}
COMP_FIELD = {"Grid": "grid_size_g2s", "ESS": "ess_size_total", "PV": "pv_size_total"}
YEARS_REF = [2025, 2030, 2035, 2040, 2045, 2050]
_SKIP = ("prototype", "regression", "smoke", "backup", "search", "timing", "detached", "_logs")

NOTES = {
    "pathway": "The coupled result: 9 of 18 trucks are depot-chargeable and electrify by 2030 "
    "(C3 forces the chargeable subset; D10 shows nothing pulls it earlier). Storage grows "
    "to ~1,020 kWh, PV steps up only in 2050, the grid stays at 630 kW.",
    "cost": "Fleet CAPEX (~6.4 M€) dominates depot CAPEX (~1.6 M€) — vehicle purchase is Depot A's "
    "cost driver, as expected for 9 battery-electric replacements.",
    "co2": "Only grid-import emissions count; remaining diesel trucks are outside the model. The limit "
    "binds mainly late; its path and the grid factor are still TODO(param).",
    "fleet": "Capped at the 9 depot-chargeable trucks; the 9 non-chargeable stay diesel.",
    "sens": "Rows = swept parameter, columns = component. Only the Base run exists so far (drawn in "
    "every panel, dashed = CO₂-constrained); Low/High and no-CO₂ variants fill in as the "
    "sensitivity suite completes.",
}


NEUTRAL_SENS_NOTE = (
    "Rows are the swept parameter, columns the component. Panels without a matching run of "
    "this depot read awaiting runs."
)


def _collect_sens(runs_dir: Path, depot: Optional[str] = None) -> dict:
    """Sensitivity trajectories from the run folders next to this run.

    With `depot` given, only run folders of that depot count (name ``<depot>`` or ``<depot>_...``), so a run of
    one depot never draws another depot's sizing.
    """
    data = {s: {c: {} for c in COMP} for s in SENS}
    if not runs_dir.is_dir():
        return data
    for rd in sorted(runs_dir.iterdir()):
        if not rd.is_dir() or any(t in rd.name.lower() for t in _SKIP):
            continue
        if depot and not (rd.name == depot or rd.name.startswith(depot + "_")):
            continue
        jf = rd / "multi_stage_results.json"
        if not jf.exists():
            continue
        try:
            with open(jf, encoding="utf-8") as fh:
                res = json.load(fh)
        except Exception:
            continue
        res = res.get("stages", res) if isinstance(res, dict) else {}  # both shapes, as dashboard.load_run
        res = {k: v for k, v in res.items() if str(k).isdigit() and isinstance(v, dict)}
        yrs = sorted(int(y) for y in res)
        name = rd.name.lower()
        if "noco2" in name or "no_co2" in name:
            co = "no"
        elif "co2" in name:
            co = "co"
        else:
            co = "co" if any(res[str(y)].get("co2_limit_kg") is not None for y in yrs) else "no"
        scen = "low" if "low" in name else "high" if "high" in name else "base"
        sens = next((SENS_TOKENS[t] for t in SENS_TOKENS if t in name), None)
        variant = f"{scen}_{co}"
        rows = SENS if sens is None else [sens]
        for comp in COMP:
            series = [
                None if res.get(str(y), {}).get(COMP_FIELD[comp]) is None else res[str(y)][COMP_FIELD[comp]] / 1000
                for y in YEARS_REF
            ]
            if all(v is None for v in series):
                continue
            for row in rows:
                data[row][comp].setdefault(variant, series)
    return data


def _plotly_js() -> str:
    asset = Path(__file__).parent / "assets" / "plotly.min.js"
    if asset.exists():
        return "<script>" + asset.read_text(encoding="utf-8") + "</script>"
    return '<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>'


def interactive_charts_html(
    stages: Dict[str, Any], run_dir: Path, include_js: bool = True, depot: Optional[str] = None, narrative: bool = True
) -> str:
    """Plotly charts of the plan run. `include_js` False leaves the Plotly bundle to the caller (the depot
    dashboard inlines it once for all stages). `depot` limits the sensitivity panels to that depot's runs.
    `narrative` False drops the run-specific reading notes, which were written for one run (depot_a_base)."""
    years = sorted(int(y) for y in stages)
    notes = dict(NOTES) if narrative else {"sens": NEUTRAL_SENS_NOTE}

    def C(f, sc=1.0):
        return [None if stages[str(y)].get(f) is None else stages[str(y)][f] / sc for y in years]

    data = {
        "years": years,
        "fleet": [stages[str(y)].get("fleet_electrified") for y in years],
        "fleet_total": next(
            (stages[str(y)].get("fleet_size") for y in years if stages[str(y)].get("fleet_size")), None
        ),
        "ceiling": max((stages[str(y)].get("fleet_electrified") or 0) for y in years),
        "pv": [None if v is None else v / 1000 for v in C("pv_size_total")],
        "ess": [None if v is None else v / 1000 for v in C("ess_size_total")],
        "grid": [None if v is None else v / 1000 for v in C("grid_size_g2s")],
        "pv_new": [None if v is None else v / 1000 for v in C("pv_size_invest")],
        "ess_new": [None if v is None else v / 1000 for v in C("ess_size_invest")],
        "depot": [None if v is None else v / 1e6 for v in C("capex_prj_depot")],
        "fleetc": [None if v is None else v / 1e6 for v in C("capex_prj_fleet")],
        "opex": [None if v is None else v / 1e6 for v in C("opex_prj")],
        "npv": [None if v is None else v / 1e6 for v in C("npv_discounted")],
        "co2": [None if v is None else v / 1000 for v in C("co2_sim_kg")],
        "co2lim": [None if v is None else v / 1000 for v in C("co2_limit_kg")],
        "sens": _collect_sens(Path(run_dir).resolve().parent, depot),
        "SENS": SENS,
        "SENS_UNIT": SENS_UNIT,
        "COMP": COMP,
        "COMP_UNIT": COMP_UNIT,
    }
    payload = json.dumps(data)

    def _note(key):
        return f"<p class='cnote'>{notes[key]}</p>" if key in notes else ""

    def card(cid, cls="plot", note_key=None):
        note = f"<p class='cnote'>{notes[note_key]}</p>" if note_key and note_key in notes else ""
        return f"<div class='card'><div id='{cid}' class='{cls}'></div>{note}</div>"

    body = (
        "<h2>Result charts</h2>"
        "<p class='sub'>Interactive: hover for values, drag to zoom, double-click to reset, "
        "the camera icon exports a PNG.</p>"
        f"<div class='card full'><div id='pathway' class='plot tall'></div>{_note('pathway')}</div>"
        "<h3>Capacity</h3><div class='grid'>"
        + card("newpv")
        + card("newess")
        + card("cumpv")
        + card("cumess")
        + "</div>"
        "<h3>Cost &amp; emissions</h3><div class='grid'>"
        + card("cost", note_key="cost")
        + card("npv")
        + card("co2", note_key="co2")
        + card("fleet", note_key="fleet")
        + "</div>"
        "<h3>Sensitivity of component sizing</h3>"
        f"<div class='card full'><div id='sens' class='plot grid12'></div>{_note('sens')}</div>"
    )

    builder = (
        r"""
const D=__PAYLOAD__;
const PAL={blue:'#0052A3',green:'#6AA84F',orange:'#C45A00',olive:'#8B9A00',navy:'#1F3864',ink:'#1a1a1a',"""
        r"""mute:'#5f6b7a',ref:'#9AA0A6'};
const FONT={family:'Georgia,"Times New Roman",serif',size:12,color:'#1a1a1a'};
const CFG={responsive:true,displaylogo:false,modeBarButtonsToRemove:['select2d','lasso2d','autoScale2d']};
function lay(title,yt,o){o=o||{};const leg=!!o.legend;return Object.assign({title:{text:title,x:0,xanchor:'left',"""
        r"""font:{size:13}},font:FONT,
 margin:{l:58,r:14,t:32,b:leg?66:40},hovermode:'x unified',showlegend:leg,
 legend:{orientation:'h',y:-0.32,x:0.5,xanchor:'center'},
 xaxis:{title:'Year',gridcolor:'#eee',zeroline:false,dtick:5},
 yaxis:{title:yt,gridcolor:'#eee',rangemode:'tozero',zeroline:false}},o.lay||{});}
function lineTrace(y,color,name){return {x:D.years,y:y,mode:'lines+markers',name:name||'',
 line:{color:color,width:2},marker:{size:6,color:color,line:{color:'white',width:1}},
 hovertemplate:'%{x}: %{y:,.0f}<extra></extra>'};}
(function(){
 const specs=[['Fleet electrified / trucks',D.fleet,PAL.green,1],['PV installed / kWp',D.pv,PAL.orange,2],
   ['Storage installed / kWh',D.ess,PAL.blue,3],['Grid connection / kW',D.grid,PAL.navy,4]];
 const traces=[],L={grid:{rows:2,columns:2,pattern:'independent'},font:FONT,margin:{l:56,r:14,t:38,b:34},"""
        r"""showlegend:false,annotations:[]};
 specs.forEach(function(sp){var t=sp[0],y=sp[1],c=sp[2],i=sp[3];
   traces.push(Object.assign(lineTrace(y,c),{xaxis:'x'+i,yaxis:'y'+i}));
   L['xaxis'+i]={gridcolor:'#eee',zeroline:false,dtick:5};L['yaxis'+i]={gridcolor:'#eee',rangemode:'tozero',"""
        r"""zeroline:false};
   L.annotations.push({text:t,xref:'x'+i+' domain',yref:'y'+i+' domain',x:0,y:1.12,showarrow:false,font:{size:12,"""
        r"""color:PAL.ink},xanchor:'left'});});
 traces.push({x:[D.years[0],D.years[D.years.length-1]],y:[D.ceiling,D.ceiling],xaxis:'x1',yaxis:'y1',mode:'lines',"""
        r"""line:{color:PAL.ref,dash:'dash',width:1},hoverinfo:'skip',showlegend:false});
 traces.push({x:[D.years[0],D.years[D.years.length-1]],y:[D.fleet_total,D.fleet_total],xaxis:'x1',yaxis:'y1',"""
        r"""mode:'lines',line:{color:PAL.ref,dash:'dot',width:1},hoverinfo:'skip',showlegend:false});
 Plotly.newPlot('pathway',traces,L,CFG);
})();
Plotly.newPlot('newpv',[{x:D.years,y:D.pv_new,type:'bar',marker:{color:PAL.orange},hovertemplate:'%{y:,.0f}"""
        r""" kWp<extra></extra>'}],lay('New PV per stage','Added capacity / kWp'),CFG);
Plotly.newPlot('newess',[{x:D.years,y:D.ess_new,type:'bar',marker:{color:PAL.blue},hovertemplate:'%{y:,.0f}"""
        r""" kWh<extra></extra>'}],lay('New storage per stage','Added capacity / kWh'),CFG);
Plotly.newPlot('cumpv',[lineTrace(D.pv,PAL.orange)],lay('PV installed (cumulative)','PV / kWp'),CFG);
Plotly.newPlot('cumess',[lineTrace(D.ess,PAL.blue)],lay('Storage installed (cumulative)','Storage / kWh'),CFG);
Plotly.newPlot('cost',[
 {x:D.years,y:D.depot,type:'bar',name:'CAPEX depot',marker:{color:PAL.blue},hovertemplate:'%{y:.2f}"""
        r""" M€<extra>Depot</extra>'},
 {x:D.years,y:D.fleetc,type:'bar',name:'CAPEX fleet',marker:{color:PAL.green,pattern:{shape:'/'}},hovertemplate:'%{"""
        r"""y:.2f} M€<extra>Fleet</extra>'},
 {x:D.years,y:D.opex,type:'bar',name:'OPEX',marker:{color:PAL.orange,pattern:{shape:'.'}},hovertemplate:'%{y:.2f}"""
        r""" M€<extra>OPEX</extra>'}
],lay('Cost per stage','Cost / M€',{legend:true,lay:{barmode:'stack'}}),CFG);
Plotly.newPlot('npv',[{type:'waterfall',x:D.years.map(String).concat(['Total']),
 measure:D.years.map(function(){return 'relative';}).concat(['total']),
 y:D.npv.concat([0]),text:D.npv.map(function(v){return v.toFixed(1);}).concat([D.npv.reduce(function(a,b){return a+b;"""
        r"""},0).toFixed(1)]),
 textposition:'inside',connector:{line:{color:PAL.ref}},decreasing:{marker:{color:PAL.blue}},increasing:{marker:{"""
        r"""color:PAL.blue}},totals:{marker:{color:PAL.navy}},
 hovertemplate:'%{y:.2f} M€<extra>%{x}</extra>'}],lay('Discounted NPV contribution','Discounted NPV / M€'),CFG);
Plotly.newPlot('co2',[
 {x:D.years,y:D.co2,type:'bar',name:'Realised',marker:{color:PAL.ink},hovertemplate:'%{y:,.1f}"""
        r""" t<extra>Realised</extra>'},
 {x:D.years,y:D.co2lim,type:'bar',name:'Stage limit',marker:{color:'rgba(0,0,0,0)',line:{color:PAL.olive,width:1.6}},"""
        r"""hovertemplate:'%{y:,.1f} t<extra>Limit</extra>'}
],lay('CO₂ against the stage limit','CO₂ per period / t',{legend:true,lay:{barmode:'group'}}),CFG);
(function(){
 var L=lay('Fleet electrification','Fleet electrified / trucks',{lay:{yaxis:{rangemode:'tozero',range:[0,"""
        r"""D.fleet_total*1.12],gridcolor:'#eee'},
  shapes:[{type:'line',x0:D.years[0],x1:D.years[D.years.length-1],y0:D.ceiling,y1:D.ceiling,line:{color:PAL.ref,"""
        r"""dash:'dash',width:1}},
          {type:'line',x0:D.years[0],x1:D.years[D.years.length-1],y0:D.fleet_total,y1:D.fleet_total,line:{"""
        r"""color:PAL.ref,dash:'dot',width:1}}],
  annotations:[{x:D.years[0],y:D.ceiling,text:'depot-chargeable ('+D.ceiling+')',showarrow:false,yshift:8,"""
        r"""xanchor:'left',font:{size:10,color:PAL.mute}},
               {x:D.years[0],y:D.fleet_total,text:'fleet ('+D.fleet_total+')',showarrow:false,yshift:8,"""
        r"""xanchor:'left',font:{size:10,color:PAL.mute}}]}});
 Plotly.newPlot('fleet',[lineTrace(D.fleet,PAL.green)],L,CFG);
})();
(function(){
 var rows=D.SENS,cols=D.COMP,traces=[],L={grid:{rows:4,columns:3,pattern:'independent'},font:FONT,margin:{l:72,r:16,"""
        r"""t:26,b:40},showlegend:false,annotations:[],height:900};
 var VAR={low_no:[PAL.olive,'solid','circle'],low_co:[PAL.olive,'dot','square'],base_no:[PAL.blue,'solid','circle'],"""
        r"""base_co:[PAL.blue,'dot','square'],high_no:[PAL.orange,'solid','circle'],high_co:[PAL.orange,'dot',"""
        r"""'square']};
 var k=0;
 rows.forEach(function(s,r){cols.forEach(function(c,cc){k++;var panel=(D.sens[s]||{})[c]||{};var has=false;
   Object.keys(VAR).forEach(function(v){if(!panel[v])return;has=true;var st=VAR[v];
     traces.push({x:D.years,y:panel[v],xaxis:'x'+k,yaxis:'y'+k,mode:'lines+markers',line:{color:st[0],dash:st[1],"""
        r"""width:1.6},marker:{symbol:st[2],size:4,color:st[0],line:{color:'white',width:0.6}},hovertemplate:'%{x}"""
        r""": %{y:,.0f}<extra>'+v+'</extra>'});});
   L['xaxis'+k]={gridcolor:'#eee',zeroline:false,dtick:5,tickangle:-30,tickfont:{size:8}};
   L['yaxis'+k]={gridcolor:'#eee',rangemode:'tozero',zeroline:false,tickfont:{size:8},title:(cc===0?{text:s+' / ("""
        r"""'+D.SENS_UNIT[s]+')',font:{size:10}}:undefined)};
   if(r===0)L.annotations.push({text:c+' / '+D.COMP_UNIT[c],xref:'x'+k+' domain',yref:'y'+k+' domain',x:0.5,y:1.18,"""
        r"""showarrow:false,font:{size:11,color:PAL.ink}});
   if(!has)L.annotations.push({text:'<i>awaiting runs</i>',xref:'x'+k+' domain',yref:'y'+k+' domain',x:0.5,y:0.5,"""
        r"""showarrow:false,font:{size:10,color:PAL.ref}});});});
 Plotly.newPlot('sens',traces,L,CFG);
})();
"""
    )
    builder = builder.replace("__PAYLOAD__", payload)
    return (_plotly_js() if include_js else "") + body + "<script>" + builder + "</script>"
