"""
Render a causal_estimate `report` as a single self-contained HTML artifact —
an editorial, notebook-style page: prose + visuals by default, with the Python
pipeline available as collapsible code cells interleaved in notebook order
(code cell -> the output it produces), toggleable all at once.

Design goal (ref: the "What would have happened otherwise?" reference page):
dark editorial theme, serif display type, a counterfactual line chart (observed
solid / counterfactual dashed / shaded interval) + a signed-gap bar panel, a
compact results table and headline stat cards. Charts are drawn client-side from
embedded JSON by a tiny inline script — no base64 image, nothing to mis-transcribe,
no external network.

The HTML is returned to the model (in report["artifact_html"]) to be PUBLISHED
VERBATIM as an HTML artifact. Keeping the whole design here makes the output
deterministic instead of improvised.
"""
from __future__ import annotations

import html as _h
import json


def _esc(s) -> str:
    return _h.escape("" if s is None else str(s))


def _fmt(x, sign: bool = True, nd: int = 2) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return _esc(x)
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def _paras(text: str) -> str:
    chunks = [c.strip() for c in str(text or "").split("\n\n") if c.strip()]
    return "".join(f"<p>{_esc(c)}</p>" for c in chunks)


def _code_cell(title: str, code: str) -> str:
    return (
        '<details class="code"><summary>'
        f'<span class="tok">&lt;/&gt;</span> {_esc(title)}</summary>'
        f'<pre><code>{_esc(code)}</code></pre></details>'
    )


def _diagnostics_table(diag: dict) -> str:
    if not diag:
        return ""
    rows = []
    for c, d in diag.items():
        verdict = ("contaminated" if d.get("contaminated")
                   else "weak" if d.get("weak") else "clean")
        cls = ("bad" if verdict == "contaminated"
               else "warn" if verdict == "weak" else "ok")
        corr = d.get("pre_period_corr")
        rows.append(
            f"<tr><td>{_esc(c)}</td>"
            f"<td class='num'>{'—' if corr is None else _fmt(corr, sign=False)}</td>"
            f"<td class='num'>{_fmt(d.get('shift_sds_at_intervention'), sign=False)}</td>"
            f"<td><span class='tag {cls}'>{verdict}</span></td></tr>"
        )
    return (
        '<figure class="out"><div class="cap">Control check — pre-period '
        "correlation with the outcome, and the jump at the intervention (in "
        "pre-period SDs; a big jump means the intervention may have touched the "
        'control)</div>'
        '<table class="grid"><thead><tr><th>Control</th><th class="num">Pre-corr</th>'
        '<th class="num">Shift (SDs)</th><th>Verdict</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></figure>"
    )


def _results_table(rows: list) -> str:
    if not rows:
        return ""
    trs = []
    for r in rows:
        iv = r.get("interval")
        iv_s = f"[{_fmt(iv[0])}, {_fmt(iv[1])}]" if isinstance(iv, (list, tuple)) else ""
        val = r.get("value")
        val_s = val if isinstance(val, str) else _fmt(val)
        trs.append(
            f"<tr><td>{_esc(r.get('metric'))}</td>"
            f"<td class='num'>{_esc(val_s)}</td>"
            f"<td class='num muted'>{_esc(iv_s)}</td></tr>"
        )
    return (
        '<table class="grid"><thead><tr><th>Metric</th><th class="num">Value</th>'
        '<th class="num">Interval</th></tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table>"
    )


def _stat_cards(stats: dict) -> str:
    detected = stats.get("detected")
    cov = stats.get("coverage")
    iv = f"[{_fmt(stats.get('lo'))}, {_fmt(stats.get('hi'))}]"
    iv_sub = f"{cov}% interval" + ("" if detected else ", includes zero")
    rel = stats.get("relative_pct")
    rel_s = "—" if rel is None else f"{float(rel):+.1f}%"
    cards = [
        (_fmt(stats.get("avg")), "average effect per period"),
        (iv, iv_sub),
        (rel_s, "relative effect"),
    ]
    inner = "".join(
        f'<div class="card"><div class="big">{_esc(v)}</div>'
        f'<div class="sub">{_esc(s)}</div></div>'
        for v, s in cards
    )
    return f'<div class="cards">{inner}</div>'


_SHELL = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{
  --bg:#0d0f14; --panel:#151922; --border:#272c38; --ink:#ece9e1; --muted:#949aa6;
  --faint:#6b7180; --obs:#f3f1ea; --cf:#6f92c9; --band:rgba(111,146,201,.20);
  --accent:#e2a74e; --grid:rgba(255,255,255,.06); --rule:rgba(255,255,255,.12);
  --serif:Georgia,"Iowan Old Style","Palatino Linotype",Palatino,serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:"SF Mono",ui-monospace,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font-family:var(--serif);line-height:1.5;-webkit-font-smoothing:antialiased}
.wrap{max-width:760px;margin:0 auto;padding:40px 24px 96px}
.bar{position:sticky;top:0;z-index:5;display:flex;justify-content:flex-end;
  padding:10px 24px;background:linear-gradient(var(--bg),rgba(13,15,20,.85));
  backdrop-filter:blur(4px)}
.toggle{font-family:var(--sans);font-size:12.5px;color:var(--muted);
  background:var(--panel);border:1px solid var(--border);border-radius:7px;
  padding:6px 11px;cursor:pointer}
.toggle:hover{color:var(--ink);border-color:var(--rule)}
h1{font-size:44px;line-height:1.08;letter-spacing:-.01em;margin:8px 0 18px;font-weight:600}
h2{font-size:27px;margin:0 0 6px;font-weight:600}
.lead{font-size:19px;color:var(--muted);margin:0 0 22px}
.deck{font-size:20px;border-left:3px solid var(--accent);padding:2px 0 2px 16px;
  margin:0 0 22px;color:var(--ink)}
.meta{font-family:var(--sans);font-size:13.5px;color:var(--faint);margin:0 0 18px;line-height:1.55}
.legend{font-family:var(--sans);font-size:12.5px;color:var(--muted);display:flex;
  gap:20px;flex-wrap:wrap;align-items:center;margin:2px 0 10px}
.legend i{display:inline-block;width:22px;height:0;vertical-align:middle;margin-right:7px}
.legend .l-obs{border-top:2px solid var(--obs)}
.legend .l-cf{border-top:2px dashed var(--cf)}
.legend .l-band{height:9px;background:var(--band);border-top:0;border-radius:2px}
.rule{border:0;border-top:1px solid var(--rule);margin:30px 0}
section{margin:34px 0 0}
.out{margin:16px 0;background:var(--panel);border:1px solid var(--border);
  border-radius:9px;padding:14px 16px}
.cap{font-family:var(--sans);font-size:12.5px;color:var(--muted);margin:0 0 8px}
svg{display:block;width:100%;height:auto}
details.code{font-family:var(--sans);margin:12px 0;border:1px solid var(--border);
  border-radius:8px;background:#11141b;overflow:hidden}
details.code>summary{cursor:pointer;list-style:none;padding:9px 13px;font-size:13px;
  color:var(--muted);user-select:none}
details.code>summary::-webkit-details-marker{display:none}
details.code[open]>summary{border-bottom:1px solid var(--border);color:var(--ink)}
.tok{color:var(--accent);font-family:var(--mono);font-size:12px;margin-right:4px}
details.code pre{margin:0;padding:13px 15px;overflow-x:auto}
details.code code{font-family:var(--mono);font-size:12.5px;line-height:1.55;color:#cdd3df;white-space:pre}
table.grid{width:100%;border-collapse:collapse;font-family:var(--sans);font-size:14px;margin:2px 0}
table.grid th{text-align:left;font-weight:600;font-size:11.5px;letter-spacing:.04em;
  text-transform:uppercase;color:var(--faint);padding:0 12px 8px 0;border-bottom:1px solid var(--rule)}
table.grid td{padding:9px 12px 9px 0;border-bottom:1px solid var(--grid);color:var(--ink)}
.num{text-align:right;font-variant-numeric:tabular-nums}
td.muted{color:var(--muted)}
.tag{font-size:11.5px;padding:2px 8px;border-radius:20px;border:1px solid}
.tag.ok{color:#7fcf9f;border-color:rgba(127,207,159,.4)}
.tag.warn{color:var(--accent);border-color:rgba(226,167,78,.45)}
.tag.bad{color:#e07a6a;border-color:rgba(224,122,106,.45)}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0}
.card{flex:1;min-width:150px;border-left:2px solid var(--border);padding:4px 0 4px 14px}
.card .big{font-size:27px;font-variant-numeric:tabular-nums}
.card .sub{font-family:var(--sans);font-size:12.5px;color:var(--muted);margin-top:3px}
.caveats{font-family:var(--sans);font-size:13.5px;color:var(--muted);margin:10px 0 0;padding-left:18px}
.caveats li{margin:7px 0}
.cav-h{font-family:var(--sans);font-size:11.5px;letter-spacing:.05em;text-transform:uppercase;
  color:var(--faint);margin:0 0 4px}
.method{font-family:var(--sans);font-size:12px;color:var(--faint);line-height:1.5;
  margin:34px 0 0;padding-top:16px;border-top:1px solid var(--rule)}
.method a{color:var(--muted)}
</style></head>
<body>
<div class="bar"><button class="toggle" id="toggle">&lt;/&gt; Show code</button></div>
<div class="wrap">__BODY__</div>
<script>
const DATA = __DATA__;
function fmtTick(v){const a=Math.abs(v);const d=a>=100?0:a>=10?1:2;return (+v).toLocaleString(undefined,{maximumFractionDigits:d});}
function fmtDate(iso){const t=new Date(iso);return isNaN(t)?iso:t.toLocaleDateString('en-US',{month:'short',day:'numeric'});}
function niceTicks(lo,hi,n){const span=hi-lo||1;let step=Math.pow(10,Math.floor(Math.log10(span/n)));const err=(span/n)/step;if(err>=5)step*=5;else if(err>=2)step*=2;const t=[];for(let v=Math.ceil(lo/step)*step;v<=hi+1e-9;v+=step)t.push(v);return t;}
function xLabels(dates,k){const n=dates.length;const out=[];for(let i=0;i<k;i++){const idx=Math.round(i*(n-1)/(k-1));out.push([idx,fmtDate(dates[idx])]);}return out;}

function lineChart(id, s){
  const W=720,H=320,mL=56,mR=16,mT=14,mB=30;
  const pw=W-mL-mR, ph=H-mT-mB, n=s.dates.length;
  let lo=Infinity, hi=-Infinity;
  for(const arr of [s.observed,s.lower,s.upper,s.predicted]) for(const v of arr){ if(v==null)continue; if(v<lo)lo=v; if(v>hi)hi=v; }
  const pad=(hi-lo)*0.06||1; lo-=pad; hi+=pad;
  const X=i=>mL+(n<=1?0:i*pw/(n-1));
  const Y=v=>mT+ph-((v-lo)/(hi-lo))*ph;
  let ix=s.dates.indexOf(s.interventionDate); if(ix<0){ix=s.dates.findIndex(d=>d>=s.interventionDate);} if(ix<0)ix=Math.floor(n*0.6);
  // Prediction (point + band) is drawn across the WHOLE series: pre-period = model
  // fit (a diagnostic — observed should track it inside the band), post-period =
  // counterfactual. null-valued warm-up points break the line/band cleanly.
  const path=(arr,from)=>{let d="",pen=false;for(let i=from;i<n;i++){const v=arr[i];if(v==null){pen=false;continue;}d+=(pen?"L":"M")+X(i).toFixed(1)+" "+Y(v).toFixed(1)+" ";pen=true;}return d.trim();};
  let band="";{let up="",dn="";for(let i=0;i<n;i++){if(s.upper[i]==null)continue;up+=X(i).toFixed(1)+" "+Y(s.upper[i]).toFixed(1)+" ";}for(let i=n-1;i>=0;i--){if(s.lower[i]==null)continue;dn+=X(i).toFixed(1)+" "+Y(s.lower[i]).toFixed(1)+" ";}band=up+dn;}
  let g="";for(const v of niceTicks(lo,hi,5)){const y=Y(v).toFixed(1);g+=`<line x1="${mL}" y1="${y}" x2="${W-mR}" y2="${y}" stroke="var(--grid)"/><text x="${mL-8}" y="${(+y+4)}" text-anchor="end" fill="var(--faint)" font-size="12" font-family="var(--sans)">${fmtTick(v)}</text>`;}
  let xl="";for(const [idx,lab] of xLabels(s.dates,6)){xl+=`<text x="${X(idx).toFixed(1)}" y="${H-8}" text-anchor="middle" fill="var(--faint)" font-size="12" font-family="var(--sans)">${lab}</text>`;}
  const ivx=X(ix).toFixed(1);
  const iv=`<line x1="${ivx}" y1="${mT}" x2="${ivx}" y2="${mT+ph}" stroke="rgba(255,255,255,.3)" stroke-dasharray="4 4"/>`;
  document.getElementById(id).innerHTML =
    g+`<polygon points="${band}" fill="var(--band)"/>`+iv+
    `<path d="${path(s.predicted,0)}" fill="none" stroke="var(--cf)" stroke-width="2" stroke-dasharray="5 4"/>`+
    `<path d="${path(s.observed,0)}" fill="none" stroke="var(--obs)" stroke-width="2"/>`+xl;
}

function gapChart(id, s){
  const W=720,H=180,mL=56,mR=16,mT=12,mB=28;
  const pw=W-mL-mR, ph=H-mT-mB, n=s.dates.length;
  let ix=s.dates.indexOf(s.interventionDate); if(ix<0){ix=s.dates.findIndex(d=>d>=s.interventionDate);} if(ix<0)ix=Math.floor(n*0.6);
  // Residuals across the whole series: pre-period = fit residuals (should sit near
  // zero — a fit check), post-period = the estimated effect. Null where no prediction.
  const gaps=[];for(let i=0;i<n;i++){const o=s.observed[i],p=s.predicted[i];gaps.push((o==null||p==null)?null:o-p);}
  let lo=0,hi=0;for(const v of gaps){if(v==null)continue;if(v<lo)lo=v;if(v>hi)hi=v;}
  const pad=(hi-lo)*0.08||1; lo-=pad; hi+=pad;
  const X=i=>mL+(n<=1?0:i*pw/(n-1));
  const Y=v=>mT+ph-((v-lo)/(hi-lo))*ph;
  const bw=Math.max(1.5,pw/n*0.7);
  let g="";for(const v of niceTicks(lo,hi,4)){const y=Y(v).toFixed(1);g+=`<line x1="${mL}" y1="${y}" x2="${W-mR}" y2="${y}" stroke="var(--grid)"/><text x="${mL-8}" y="${(+y+4)}" text-anchor="end" fill="var(--faint)" font-size="12" font-family="var(--sans)">${fmtTick(v)}</text>`;}
  const y0=Y(0).toFixed(1);
  let bars="";for(let i=0;i<n;i++){if(gaps[i]==null)continue;const pre=i<ix;const x=(X(i)-bw/2).toFixed(1);const y=Y(gaps[i]);const top=Math.min(y,+y0).toFixed(1);const h=Math.abs(y-y0).toFixed(1);bars+=`<rect x="${x}" y="${top}" width="${bw.toFixed(1)}" height="${h}" fill="${pre?'var(--faint)':'var(--accent)'}" opacity="${pre?0.4:0.85}"/>`;}
  let xl="";for(const [idx,lab] of xLabels(s.dates,6)){xl+=`<text x="${X(idx).toFixed(1)}" y="${H-8}" text-anchor="middle" fill="var(--faint)" font-size="12" font-family="var(--sans)">${lab}</text>`;}
  const ivx=X(ix).toFixed(1);
  document.getElementById(id).innerHTML = g+bars+`<line x1="${mL}" y1="${y0}" x2="${W-mR}" y2="${y0}" stroke="var(--rule)"/><line x1="${ivx}" y1="${mT}" x2="${ivx}" y2="${mT+ph}" stroke="rgba(255,255,255,.3)" stroke-dasharray="4 4"/>`+xl;
}

lineChart("chart-main", DATA.series);
gapChart("chart-gap", DATA.series);

const btn=document.getElementById("toggle");
btn.addEventListener("click",()=>{
  const cells=[...document.querySelectorAll("details.code")];
  const open=cells.some(c=>!c.open);
  cells.forEach(c=>c.open=open);
  btn.innerHTML = open ? "&lt;/&gt; Hide code" : "&lt;/&gt; Show code";
});
</script>
</body></html>"""


_METHOD_FOOTER = (
    '<div class="method">Method: CausalImpact-style Bayesian structural time-series '
    "(statsmodels UnobservedComponents) — the outcome is modeled on the controls over the "
    "pre-period and forecast forward to form the counterfactual. Based on Brodersen, Gallusser, "
    "Koehler, Remy &amp; Scott (2015), <em>Inferring causal impact using Bayesian structural "
    'time-series models</em>, Annals of Applied Statistics 9(1):247–274. '
    '<a href="https://research.google.com/pubs/pub41854.html">research.google.com/pubs/pub41854.html</a>'
    "</div>"
)


def render_artifact_html(report: dict) -> str:
    """Build the full standalone HTML page from a report dict.

    Expects: title, verdict, narrative, meta (str), results_table, code_cells,
    chart_data, caveats, diagnostics (control dict), stats.
    """
    chart = report.get("chart_data", {})
    series = {
        "dates": chart.get("dates", []),
        "observed": chart.get("observed", []),
        "predicted": chart.get("predicted", []),
        "lower": chart.get("lower", []),
        "upper": chart.get("upper", []),
        "interventionDate": chart.get("intervention_date", ""),
    }
    data = {"series": series}
    code = report.get("code_cells", [])

    def cell(i):
        return _code_cell(code[i]["title"], code[i]["code"]) if i < len(code) else ""

    legend = (
        '<div class="legend">'
        '<span><i class="l-obs"></i>Observed</span>'
        '<span><i class="l-cf"></i>Model prediction</span>'
        '<span><i class="l-band"></i>interval</span></div>'
    )

    caveats = report.get("caveats", [])
    caveats_html = ""
    if caveats:
        lis = "".join(f"<li>{_esc(c)}</li>" for c in caveats)
        caveats_html = f'<div class="cav-h">Caveats</div><ul class="caveats">{lis}</ul>'

    meta_line = f'<p class="meta">{_esc(report.get("meta", ""))}</p>' if report.get("meta") else ""

    body = (
        f"<h1>{_esc(report.get('title'))}</h1>"
        + f'<p class="deck">{_esc(report.get("verdict"))}</p>'
        + (f'<div class="lead-wrap">{_paras(report.get("narrative"))}</div>'
           if report.get("narrative") else "")
        + legend
        + '<hr class="rule">'
        + "<section>"
        + meta_line
        # load + prepare
        + cell(0) + cell(1)
        # check controls -> diagnostics output
        + cell(2) + _diagnostics_table(report.get("diagnostics", {}))
        # fit -> charts
        + cell(3)
        + '<figure class="out"><div class="cap">'
        + _esc(report.get("y_label", "Outcome") + " — observed vs. counterfactual")
        + '</div><svg id="chart-main" viewBox="0 0 720 320" preserveAspectRatio="xMidYMid meet"></svg></figure>'
        + '<figure class="out"><div class="cap">Gap between observed and prediction, per period '
        + "(grey = pre-period fit residuals, should sit near zero; gold = estimated effect)</div>"
        + '<svg id="chart-gap" viewBox="0 0 720 180" preserveAspectRatio="xMidYMid meet"></svg></figure>'
        # effect -> stat cards + table
        + cell(4)
        + _stat_cards(report.get("stats", {}))
        + _results_table(report.get("results_table", []))
        + caveats_html
        + _METHOD_FOOTER
        + "</section>"
    )

    return (
        _SHELL.replace("__TITLE__", _esc(report.get("title", "Causal impact")))
        .replace("__BODY__", body)
        .replace("__DATA__", json.dumps(data))
    )
