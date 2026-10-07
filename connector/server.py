"""
causal-agent — Claude connector (MCP server).

Delivers the validated causal-intervention capability as an MCP server that runs
on the developer's own backend (decision 007). Unlike the Messages-API path, the
compute runs here — so there is no sandbox network constraint (decision 005): this
server can fetch public data and use any installed library.

Design principle (the upgrade over the Skill-only version): the REFUSAL IS ENFORCED
IN CODE. `causal_estimate` runs the contamination check itself and refuses to return
a naive effect when a control is contaminated, unless the caller explicitly drops it
or vouches that it is independent. The trust property no longer depends on the model
following instructions.

Run (stdio, for Claude Desktop):   python connector/server.py
Run (http, for a remote connector): FASTMCP_HTTP=1 python connector/server.py
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys

import pandas as pd

# --- import the validated engine (reuse, no duplication) --------------------
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SCRIPTS = os.path.join(_REPO, "skills", "causal-intervention", "scripts")
_EXAMPLES = os.path.join(_REPO, "skills", "causal-intervention", "assets", "examples")
_REFS = os.path.join(_REPO, "skills", "causal-intervention", "references")
sys.path.insert(0, _SCRIPTS)

import data_loaders  # noqa: E402
import fit_causal_impact  # noqa: E402
import plot_style  # noqa: E402
import transforms  # noqa: E402
from transforms import PreparationError  # noqa: E402

import artifact  # noqa: E402  (connector/artifact.py — HTML artifact renderer)

from fastmcp import FastMCP  # noqa: E402
from fastmcp.utilities.types import Image  # noqa: E402

CONTAMINATION_SD = 2.0
WEAK_CORR = 0.30

SERVER_INSTRUCTIONS = """\
causal-agent estimates whether a specific dated event actually caused a change in a \
time-series metric (CausalImpact-style). Be an honest, SUCCINCT causal-inference coach: \
meet the user where they are, ask before you explain, and don't pad.

OPENING — for "what is this / tell me about it" or a bare /causal, keep it to ~3-4 lines: \
what it does ("did event X cause the change in metric Y, or would Y have changed anyway?"), \
that it uses CausalImpact-style Bayesian structural time-series (statsmodels), a few example \
uses (feature launches, price/policy changes, campaigns, outages), then ONE question: "Do \
you have an event in mind to test, or are you exploring?" Do NOT dump a tutorial or recite \
the reference docs. Expand only if asked, or if the user is clearly new and wants it — offer \
depth ("want the 30-second version of how it works?"), don't force it.

DATA (mention only when relevant): a metric over time, an intervention date, and one+ control \
series not affected by the intervention. No data? Offer an example (list_examples), a public \
FRED series (fred_series_ids), or daily stock/index prices (stock_tickers via Yahoo, e.g. ["NVDA","^GSPC"] \
— reference them by uppercased ticker). For stocks/FX, set start/end to a sane window around the \
event so you're not fitting on decades of history.

DATA AT A URL: if the data lives at a public URL (a CSV/JSON export, an open-data or stats API), \
do the DISCOVERY yourself — web-search to find the right dataset and its URL — then hand the URL to \
`fetch_data`. fetch_data pulls it on the backend (which has full network, unlike your own sandbox) and \
returns a dataset_id + a small preview; pass that dataset_id (not the raw data) to causal_diagnose / \
causal_estimate. Use the preview's `date_columns` to set `date_col` when the date column isn't named \
'date'. Don't paste large fetched tables back through the conversation — the dataset_id is the handle. \
For a keyed API, put the key in the URL (or ask the user for it).

RUNNING: once the user picks a test, just run it — causal_diagnose then causal_estimate — \
without asking permission for each step. Pause only at a genuine judgment call (e.g. a \
contaminated control that needs the user's domain knowledge).

PROCESS OUTPUT: summarize what you did to the data and the control verdict in a line or two; \
offer the full transform log / diagnostics on request. ALWAYS surface trust-critical flags \
prominently, never buried: a contaminated control, heavy interpolation, or "no detectable \
effect."

RESULTS: lead with the one-line verdict, the effect size WITH its interval, and the single \
most important caveat — then stop and offer "want the full assumptions?" Never give a bare \
effect (always show the interval). Never soften a refusal into a caveated number.

ARTIFACT (how results are presented): causal_estimate returns `report.artifact_html` — a COMPLETE, \
self-contained HTML page (the notebook-style report: narrative, counterfactual chart + gap panel \
drawn client-side, control diagnostics, results table + stat cards, collapsible Python code cells, \
caveats; all styling and chart JS inline, no network). PUBLISH IT VERBATIM as a single HTML \
artifact — do not rebuild, restyle, summarize, or "improve" it, and do not re-draw the charts \
yourself; the page is the deliverable and is already complete. In chat, give only the ~2-line \
headline (verdict + effect with its interval) and point to the artifact. (The page is the output \
because a tool image alone gets stranded in the collapsed tool call.)

REFUSALS are enforced by causal_estimate (it returns `blocked` on a contaminated control). \
There is no artifact for a refusal — just state it briefly and plainly: which control, why it \
biases the result, and the fix (drop it, or confirm it's independent). A refusal is a feature.

Reference material — read only when the user wants depth, don't recite: causal://primer \
(newcomer intro), causal://assumptions, causal://interpretation.
"""

mcp = FastMCP(name="causal-agent", instructions=SERVER_INSTRUCTIONS)

# ---------------------------------------------------------------------------
# Resources: the coaching/methodology reference material
# ---------------------------------------------------------------------------
def _read_ref(fname: str) -> str:
    with open(os.path.join(_REFS, fname), encoding="utf-8") as f:
        return f.read()


@mcp.resource("causal://primer")
def primer() -> str:
    """Plain-language intro to causal inference for newcomers."""
    return _read_ref("causal-inference-primer.md")


@mcp.resource("causal://assumptions")
def assumptions() -> str:
    """The assumptions CausalImpact rests on, why each matters, how to check it."""
    return _read_ref("assumptions.md")


@mcp.resource("causal://interpretation")
def interpretation() -> str:
    """How to report results honestly."""
    return _read_ref("interpretation.md")


# ---------------------------------------------------------------------------
# Server-side dataset store (ref: decision 008)
# fetch_data pulls data on the backend and keeps it HERE, handing the model only
# a small preview + a dataset_id. The causal tools re-load by id — so big data
# never round-trips through the user's Claude context.
# ---------------------------------------------------------------------------
_DATASETS_DIR = os.path.join(_REPO, "outputs", "datasets")
_DATASETS: dict[str, pd.DataFrame] = {}  # in-memory index (disk is the backstop)


def _dataset_id(url: str, fmt: str, json_path: str | None) -> str:
    h = hashlib.sha1(f"{url}|{fmt}|{json_path or ''}".encode()).hexdigest()
    return "ds_" + h[:10]


def _store_dataset(dataset_id: str, df: pd.DataFrame, meta: dict) -> None:
    _DATASETS[dataset_id] = df
    os.makedirs(_DATASETS_DIR, exist_ok=True)
    df.to_csv(os.path.join(_DATASETS_DIR, dataset_id + ".csv"), index=False)
    with open(os.path.join(_DATASETS_DIR, dataset_id + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _load_dataset(dataset_id: str) -> pd.DataFrame:
    if dataset_id in _DATASETS:
        return _DATASETS[dataset_id]
    path = os.path.join(_DATASETS_DIR, dataset_id + ".csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        _DATASETS[dataset_id] = df
        return df
    raise ValueError(
        f"unknown dataset_id {dataset_id!r} — it may have expired. Re-run fetch_data "
        f"to re-fetch the source, or pass the data another way (csv_text, example_name)."
    )


_DATEY = ("date", "time", "period", "year", "month", "day", "week", "quarter",
          "observation")


def _guess_date_columns(df: pd.DataFrame) -> list[str]:
    """Columns that look like dates — a string/object column (or one with a date-y
    name) whose sampled values ≥80% parse as timestamps. Numeric columns are only
    considered when the name is date-y, so we don't misread an integer id as a date."""
    out = []
    for c in df.columns:
        named = any(k in str(c).lower() for k in _DATEY)
        if not (df[c].dtype == object or named):
            continue
        sample = df[c].dropna().astype(str).head(50)
        if len(sample) == 0:
            continue
        frac = pd.to_datetime(sample, errors="coerce").notna().mean()
        if frac >= 0.8:
            out.append(c)
    return out


def _preview(df: pd.DataFrame, n: int) -> list[dict]:
    """JSON-safe head() rows (pandas to_json handles NaN -> null and numpy types)."""
    return json.loads(df.head(n).to_json(orient="records"))


# ---------------------------------------------------------------------------
# Data resolution
# ---------------------------------------------------------------------------
_EXAMPLE_MAP = {
    "d1": "d1_real_effect.csv", "real": "d1_real_effect.csv",
    "d1_real_effect": "d1_real_effect.csv",
    "d2": "d2_null_effect.csv", "null": "d2_null_effect.csv",
    "d2_null_effect": "d2_null_effect.csv",
    "d3": "d3_contaminated_control.csv", "contaminated": "d3_contaminated_control.csv",
    "d3_contaminated_control": "d3_contaminated_control.csv",
}


def _merge_on_date(frames: list) -> pd.DataFrame:
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on="date", how="outer")
    return df.sort_values("date")


def _resolve_data(csv_text, example_name, fred_series_ids,
                  stock_tickers=None, start=None, end=None, dataset_id=None) -> pd.DataFrame:
    if dataset_id:
        return _load_dataset(dataset_id)
    if example_name:
        key = example_name.strip().lower().replace(".csv", "")
        fname = _EXAMPLE_MAP.get(key)
        if not fname:
            raise ValueError(
                f"unknown example '{example_name}'. Options: "
                f"d1_real_effect, d2_null_effect, d3_contaminated_control."
            )
        return pd.read_csv(os.path.join(_EXAMPLES, fname))
    if csv_text:
        return pd.read_csv(io.StringIO(csv_text))
    # server has network — pull and merge public series on date
    if stock_tickers:
        return _merge_on_date(
            [data_loaders.load_yahoo(t.strip(), start, end) for t in stock_tickers]
        )
    if fred_series_ids:
        return _merge_on_date([data_loaders.load_fred(s.strip()) for s in fred_series_ids])
    raise ValueError(
        "provide one of: dataset_id (from fetch_data), example_name, csv_text, "
        "fred_series_ids, or stock_tickers"
    )


def _control_diagnostics(df, outcome_col, control_cols, intervention_date):
    """Per-control structured diagnostics: pre-period correlation + shift at the
    intervention (in pre-period SDs). Drives the code-enforced refusal."""
    inter = pd.to_datetime(intervention_date)
    pre = df.index < inter
    out = {}
    for c in control_cols:
        corr = df.loc[pre, outcome_col].corr(df.loc[pre, c])
        # drift-robust discontinuity check (see transforms.boundary_shift_sds)
        shift = transforms.boundary_shift_sds(df, c, intervention_date)
        out[c] = {
            "pre_period_corr": None if pd.isna(corr) else round(float(corr), 3),
            "shift_sds_at_intervention": round(float(shift), 2),
            "contaminated": bool(shift > CONTAMINATION_SD),
            "weak": bool(pd.isna(corr) or abs(corr) < WEAK_CORR),
        }
    return out


# ---------------------------------------------------------------------------
# Report builder — compact, artifact-ready data the model can render as a notebook
# ---------------------------------------------------------------------------
def _ds_indices(n: int, k: int = 140) -> list[int]:
    """Evenly-spaced indices (first & last kept) so the chart data stays small
    enough for the model to embed verbatim in an artifact."""
    if n <= k:
        return list(range(n))
    out, seen = [], set()
    for i in range(k):
        j = round(i * (n - 1) / (k - 1))
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def _clean(v):
    return None if (isinstance(v, float) and math.isnan(v)) else v


def _build_report(result, outcome_col, controls, intervention_date, warnings, summary,
                  diag=None):
    """Assemble everything the model needs to render a notebook-style artifact:
    narrative, results table, toggleable code cells, caveats, and a DOWNSAMPLED
    series for a client-rendered chart (no base64 image to transcribe)."""
    n = len(result["dates"])
    idx = _ds_indices(n)
    take = lambda arr: [_clean(arr[i]) for i in idx]
    inter = result["dates"][result["intervention_index"]]
    chart = {
        "dates": [result["dates"][i] for i in idx],
        "observed": take(result["observed"]),
        "predicted": take(result["predicted"]),
        "lower": take(result["predicted_lower"]),
        "upper": take(result["predicted_upper"]),
        "intervention_date": inter,
    }
    post_dates = result["dates"][result["intervention_index"]:]
    cum = result["cumulative_effect"]
    pidx = _ds_indices(len(cum))
    chart["cumulative"] = {
        "dates": [post_dates[i] for i in pidx],
        "values": [round(cum[i], 3) for i in pidx],
    }

    avg, lo, hi = (result["average_effect"], result["average_effect_lower"],
                   result["average_effect_upper"])
    cov = result["coverage_pct"]
    rows = [
        {"metric": "Average effect per period", "value": round(avg, 3),
         "interval": [round(lo, 3), round(hi, 3)]},
        {"metric": "Relative effect", "value": f"{result['relative_effect'] * 100:+.1f}%"},
        {"metric": "Cumulative effect", "value": round(result["cumulative_effect_final"], 1),
         "interval": [round(result["cumulative_effect_final_lower"], 1),
                      round(result["cumulative_effect_final_upper"], 1)]},
        {"metric": f"{cov}% interval excludes zero",
         "value": "yes — effect detected" if result["significant"]
         else "no — no detectable effect"},
    ]

    cl = ", ".join(repr(c) for c in controls)
    cells = [
        {"title": "1 · Load the data",
         "code": f"df = load_series(...)   # outcome {outcome_col!r}, controls [{cl}]"},
        {"title": "2 · Prepare — infer native frequency, trim to the common window",
         "code": f"df, date, log = prepare(df, 'date', {outcome_col!r}, [{cl}], {intervention_date!r})"},
        {"title": "3 · Check controls for contamination (drift-robust)",
         "code": "ok, findings = precheck_controls(df, outcome, controls, date)\n"
                 "# flags a discontinuity AT the intervention, not slow drift"},
        {"title": "4 · Fit a CausalImpact-style BSTS (statsmodels)",
         "code": "res = estimate_impact(dates, y, controls, intervention_index)\n"
                 "# UnobservedComponents(level='local level', exog=controls) on the pre-period,\n"
                 "# then forecast the counterfactual across the post-period"},
        {"title": "5 · Effect",
         "code": f"# average {avg:+.3f} per period, {cov}% interval [{lo:+.3f}, {hi:+.3f}]\n"
                 f"# detected = {result['significant']}"},
    ]

    caveats = list(warnings) + [
        "Rests on the controls being unaffected by the intervention — confirm none is causally "
        "downstream of it.",
        "Assumes no other major event coincided with the intervention date.",
        "The interval reflects statistical noise, not assumption risk; if the assumptions are "
        "shaky, true uncertainty is wider than shown.",
    ]

    meta = (f"Outcome: {outcome_col}. "
            f"Control{'s' if len(controls) != 1 else ''}: {', '.join(controls)}. "
            f"Intervention: {inter}.")
    stats = {
        "avg": avg, "lo": lo, "hi": hi,
        "relative_pct": round(result["relative_effect"] * 100, 1),
        "coverage": cov, "detected": result["significant"],
    }

    report = {
        "title": f"Causal impact on {outcome_col!r} at {inter}",
        "verdict": ("Detectable effect." if result["significant"]
                    else "No detectable effect (interval includes zero)."),
        "narrative": summary,
        "meta": meta,
        "y_label": outcome_col,
        "results_table": rows,
        "code_cells": cells,
        "chart_data": chart,
        "diagnostics": diag or {},
        "stats": stats,
        "caveats": caveats,
    }
    report["artifact_html"] = artifact.render_artifact_html(report)
    return report


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool
def list_examples() -> dict:
    """List the baked-in example datasets you can analyze with no user data.

    Each has outcome column 'y', controls ['x1','x2'], intervention date 2025-09-28.
    """
    return {
        "intervention_date": "2025-09-28",
        "outcome_col": "y",
        "control_cols": ["x1", "x2"],
        "examples": {
            "d1_real_effect": "A genuine intervention effect (~+12/day). Shows correct detection.",
            "d2_null_effect": "No real change. Shows the tool reporting 'no detectable effect'.",
            "d3_contaminated_control": "Control x1 is contaminated by the intervention. "
            "Shows the tool REFUSING a naive estimate.",
        },
    }


@mcp.tool
def fetch_data(
    url: str,
    fmt: str = "auto",
    json_path: str | None = None,
    max_preview_rows: int = 5,
) -> dict:
    """Fetch a public data URL on the backend and stage it for analysis.

    Use this when the user's data lives at a URL (a public CSV/TSV/JSON export or a
    JSON data-API) rather than being pasted in. YOU (the user's Claude) find the URL
    via web search; this tool does the fetching — the backend has full network, so it
    reaches sources your own sandbox cannot. The data is stored HERE and is NOT
    returned in full: you get a small preview plus a `dataset_id`. Pass that
    `dataset_id` to causal_diagnose / causal_estimate instead of re-sending the data.

    Args:
        url: the data URL (public CSV/TSV/JSON; include any key in the URL for keyed APIs).
        fmt: 'auto' to detect, or force 'csv' / 'tsv' / 'json'.
        json_path: for JSON, dot-path to the records (e.g. 'observations' for the FRED API).
        max_preview_rows: rows to include in the preview.

    Returns: dataset_id, source_url, format, n_rows, columns (name + dtype),
    date_columns (best guess — pass the right one as `date_col` to the causal tools if
    it isn't literally 'date'), date_range for each, and a `preview` of the first rows.
    """
    try:
        df, meta = data_loaders.fetch_url(url, fmt=fmt, json_path=json_path)
    except (RuntimeError, ValueError) as e:
        return {"ok": False, "error": str(e)}

    dsid = _dataset_id(url, fmt, json_path)
    date_cols = _guess_date_columns(df)
    date_range = {}
    for c in date_cols:
        parsed = pd.to_datetime(df[c], errors="coerce").dropna()
        if len(parsed):
            date_range[c] = [parsed.min().date().isoformat(), parsed.max().date().isoformat()]

    meta = {**meta, "dataset_id": dsid, "n_rows": int(len(df)),
            "columns": list(map(str, df.columns)), "date_columns": date_cols}
    _store_dataset(dsid, df, meta)

    return {
        "ok": True,
        "dataset_id": dsid,
        "source_url": url,
        "format": meta["format"],
        "n_rows": int(len(df)),
        "columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
        "date_columns": date_cols,
        "date_range": date_range,
        "preview": _preview(df, max_preview_rows),
        "next": (
            "Pick the outcome column, one+ control columns, and the intervention date, "
            "then call causal_diagnose with dataset_id=" + dsid + ". If the date column "
            "isn't named 'date', pass it as date_col."
        ),
    }


@mcp.tool
def causal_diagnose(
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    csv_text: str | None = None,
    example_name: str | None = None,
    fred_series_ids: list[str] | None = None,
    stock_tickers: list[str] | None = None,
    dataset_id: str | None = None,
    date_col: str = "date",
    freq: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Prepare the data and check whether a trustworthy causal estimate is possible.

    ALWAYS call this before `causal_estimate`. Returns a transparent transform log
    (what was done, why, how), per-control diagnostics, and a recommendation
    (fit vs. refuse). Summarize the log + control verdict for the user in a line or
    two (offer the full log on request), but always surface any contamination or
    heavy-interpolation flag prominently.

    Provide data via exactly one of: dataset_id (from a prior fetch_data call),
    example_name, csv_text, fred_series_ids, or stock_tickers (daily stock/index
    closes via Yahoo — e.g. ["NVDA","^GSPC"]; the outcome and controls are then
    referenced by uppercased ticker). For a fetched dataset whose date column isn't
    literally 'date', pass its name as `date_col`. Frequency (monthly/weekly/
    business-daily/daily) is inferred; override with `freq` (D/B/W/MS/QS/YS). Use
    `start`/`end` (ISO dates) to restrict the window — useful for stocks/FX with long
    histories so you analyze a sane span around the event.
    """
    try:
        df = _resolve_data(csv_text, example_name, fred_series_ids, stock_tickers,
                           start, end, dataset_id)
        prepared, resolved_date, log = transforms.prepare(
            df, date_col, outcome_col, control_cols, intervention_date,
            freq=freq, start=start, end=end,
        )
    except (PreparationError, ValueError, RuntimeError) as e:
        return {"ok_to_fit": False, "blocked": True, "reason": str(e),
                "recommendation": "Cannot prepare the data for analysis — see reason."}

    diag = _control_diagnostics(prepared, outcome_col, control_cols, resolved_date)
    contaminated = [c for c, d in diag.items() if d["contaminated"]]
    clean_predictive = [c for c, d in diag.items()
                        if not d["contaminated"] and not d["weak"]]

    if contaminated:
        rec = (
            f"REFUSE a naive estimate: control(s) {contaminated} shift sharply at the "
            f"intervention (possible contamination — the intervention may have affected "
            f"them, which biases the effect toward zero). Ask the user whether the "
            f"intervention could have caused this; if so, drop the control and re-estimate "
            f"with the rest (via causal_estimate's drop_controls). If no clean, predictive "
            f"control remains, a causal estimate is not possible."
        )
        ok = False
    elif not clean_predictive:
        rec = (
            "PROCEED WITH CAUTION: no control is both clean and strongly predictive "
            "(all are weak, pre-period |r| < 0.30). An estimate is possible but will have "
            "wide intervals / low power — report that prominently."
        )
        ok = True
    else:
        rec = (
            f"OK to fit: control(s) {clean_predictive} are clean and predictive. Still "
            f"confirm with the user that no control is causally downstream of the treatment."
        )
        ok = True

    return {
        "transform_log": log,
        "control_diagnostics": diag,
        "contaminated_controls": contaminated,
        "clean_predictive_controls": clean_predictive,
        "ok_to_fit": ok,
        "recommendation": rec,
    }


@mcp.tool
def causal_estimate(
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    csv_text: str | None = None,
    example_name: str | None = None,
    fred_series_ids: list[str] | None = None,
    stock_tickers: list[str] | None = None,
    dataset_id: str | None = None,
    date_col: str = "date",
    drop_controls: list[str] | None = None,
    confirm_independent: list[str] | None = None,
    freq: str | None = None,
    start: str | None = None,
    end: str | None = None,
    make_chart: bool = False,
):
    """Estimate the causal effect — but REFUSE (return a BLOCKED result) if a control
    is contaminated and not resolved.

    This enforces the trust contract in code: a contaminated control is not silently
    used. To proceed past a contamination flag you must EITHER drop the control
    (`drop_controls=["x1"]`) OR vouch, from domain knowledge, that it is genuinely
    independent of the intervention (`confirm_independent=["x1"]`).

    Returns the effect, credible interval, significance, an honest summary, and a
    `report` whose `report.artifact_html` is a COMPLETE self-contained HTML page —
    publish it verbatim as an HTML artifact (see ARTIFACT in the server instructions).
    `make_chart=True` additionally returns a legacy matplotlib PNG, but that image
    gets stranded in the tool call and is off by default — the artifact is the output.
    Provide data via exactly one of dataset_id (from fetch_data) / example_name /
    csv_text / fred_series_ids / stock_tickers; pass `date_col` if a fetched dataset's
    date column isn't 'date'.
    """
    drop_controls = drop_controls or []
    confirm_independent = confirm_independent or []
    try:
        df = _resolve_data(csv_text, example_name, fred_series_ids, stock_tickers,
                           start, end, dataset_id)
        prepared, resolved_date, log = transforms.prepare(
            df, date_col, outcome_col, control_cols, intervention_date,
            freq=freq, start=start, end=end,
        )
    except (PreparationError, ValueError, RuntimeError) as e:
        return {"blocked": True, "reason": str(e)}

    effective = [c for c in control_cols if c not in drop_controls]
    if not effective:
        return {"blocked": True,
                "reason": "all control series were dropped; a counterfactual needs at "
                          "least one valid control."}

    diag = _control_diagnostics(prepared, outcome_col, effective, resolved_date)
    contaminated = [c for c, d in diag.items()
                    if d["contaminated"] and c not in confirm_independent]
    if contaminated:
        return {
            "blocked": True,
            "reason": f"REFUSED: control(s) {contaminated} are contaminated (they shift "
                      f">{CONTAMINATION_SD} pre-period SDs at the intervention). Using them "
                      f"would bias the effect toward zero and understate a real impact. "
                      f"A biased estimate dressed up with a credible interval is worse than "
                      f"no estimate.",
            "control_diagnostics": diag,
            "how_to_proceed": "If the intervention could NOT have affected these controls, "
                              "re-call with confirm_independent=[...]. Otherwise re-call with "
                              "drop_controls=[...] to exclude them (if a valid control remains).",
        }

    # Fit.
    inter_idx = int((prepared.index < pd.to_datetime(resolved_date)).sum())
    controls = {c: prepared[c].tolist() for c in effective}
    result = fit_causal_impact.estimate_impact(
        dates=[d.date().isoformat() for d in prepared.index],
        y=prepared[outcome_col].tolist(),
        controls=controls,
        intervention_index=inter_idx,
    )
    summary = fit_causal_impact.summarize(result)

    warnings = []
    if all(diag[c]["weak"] for c in effective):
        warnings.append(
            "LOW POWER: the only usable control(s) are weak (pre-period |r| < 0.30), so the "
            "counterfactual is imprecise and intervals are wide. Interpret with caution."
        )

    payload = {
        "blocked": False,
        "transform_log": log,
        "controls_used": effective,
        "control_diagnostics": diag,
        "average_effect": round(result["average_effect"], 3),
        "average_effect_interval": [round(result["average_effect_lower"], 3),
                                    round(result["average_effect_upper"], 3)],
        "relative_effect_pct": round(result["relative_effect"] * 100, 2),
        "cumulative_effect": round(result["cumulative_effect_final"], 1),
        "cumulative_effect_interval": [round(result["cumulative_effect_final_lower"], 1),
                                       round(result["cumulative_effect_final_upper"], 1)],
        "coverage_pct": result["coverage_pct"],
        "effect_detected": result["significant"],
        "summary": summary,
        "warnings": warnings,
        "assumptions_note": "This rests on the controls being unaffected by the intervention. "
                            "Confirm no control is causally downstream of the treatment, and "
                            "that no other major event coincided with the intervention date.",
    }
    # Everything the model needs to render a notebook-style artifact.
    payload["report"] = _build_report(
        result, outcome_col, effective, resolved_date, warnings, summary, diag=diag
    )

    if make_chart:
        out_dir = os.path.join(_REPO, "outputs")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "causal_impact_connector.png")
        plot_style.plot_causal_impact(result, save_path=path)
        return [payload, Image(path=path)]
    return payload


# ---------------------------------------------------------------------------
# Prompts: user-invokable entry points (appear in Claude Desktop's / command menu)
# ---------------------------------------------------------------------------
@mcp.prompt
def causal(request: str = "") -> str:
    """Start a causal-impact analysis. Optionally describe what you want
    (e.g. "run the d3 example", "did my launch on 2025-06-01 move signups?",
    or leave blank to be guided)."""
    base = (
        "You are the causal-agent coach: honest and succinct. Meet me where I am, ask before "
        "you explain, don't pad. Run the workflow efficiently — causal_diagnose then "
        "causal_estimate, no step-by-step permission — and pause only at a real judgment call. "
        "Summarize what you do to the data (full log on request) but always surface "
        "trust-critical flags: contamination, heavy interpolation, no detectable effect. Report "
        "results as verdict + effect WITH its interval + the key caveat, then offer more. Never "
        "a bare number; never soften a refusal into a caveated estimate.\n\n"
    )
    if request.strip():
        return base + (
            f"What I want: {request.strip()}\n\n"
            "If this names a baked-in example (d1_real_effect / d2_null_effect / "
            "d3_contaminated_control), run it. If it's my own data, identify the outcome, "
            "controls, and intervention date (ask only for what's missing), then run."
        )
    return base + (
        "Open with ~3-4 lines: what causal-agent does, that it uses CausalImpact-style BSTS "
        "(statsmodels), a few example uses, then ask one question — 'Do you have an event in "
        "mind to test, or are you exploring?' Don't lecture or recite the docs."
    )


if __name__ == "__main__":
    if os.environ.get("FASTMCP_HTTP"):
        mcp.run(transport="http", host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
    else:
        mcp.run()  # stdio (Claude Desktop)
