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

import io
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

from fastmcp import FastMCP  # noqa: E402
from fastmcp.utilities.types import Image  # noqa: E402

CONTAMINATION_SD = 2.0
WEAK_CORR = 0.30

SERVER_INSTRUCTIONS = """\
This server estimates the causal effect of a dated intervention on a time-series \
metric (a CausalImpact-style analysis), and it is designed to be HONEST above all.

Act as a careful causal-inference coach:
- If the user is new to this, briefly explain what causal inference is and what this \
tool does (it builds a "what would have happened anyway" counterfactual from control \
series and measures the gap) before diving in. Read the `primer` resource.
- You need: an outcome metric over time, a known intervention date, and one or more \
CONTROL series that are related to the outcome but NOT affected by the intervention. \
If the user has no data, offer a baked-in example (call `list_examples`) or fetch a \
public series.

WORKFLOW: call `causal_diagnose` FIRST. Relay its transform log (what/why/how) and its \
control findings to the user. Then:
- If it reports a contaminated control, DO NOT present an effect estimate. Explain which \
control is contaminated, that it biases the effect toward zero, and ask the user whether \
the intervention could have affected that control (a domain question only they can answer). \
Offer to drop it and re-estimate with the remaining controls, if any are valid.
- Only call `causal_estimate` when assumptions hold (or the user has confirmed a flagged \
control is genuinely independent). `causal_estimate` also enforces this itself: it returns \
a BLOCKED result rather than a number when a control is contaminated.

Never present a bare effect size — always give its interval, the assumptions it rests on, \
and what it does NOT mean. Read the `assumptions` and `interpretation` resources to report \
honestly. A refusal is a feature, not a failure.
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


def _resolve_data(csv_text, example_name, fred_series_ids) -> pd.DataFrame:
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
    if fred_series_ids:
        # server has network — pull and merge public series on date
        frames = [data_loaders.load_fred(s.strip()) for s in fred_series_ids]
        df = frames[0]
        for f in frames[1:]:
            df = df.merge(f, on="date", how="outer")
        return df.sort_values("date")
    raise ValueError("provide one of: example_name, csv_text, or fred_series_ids")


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
def causal_diagnose(
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    csv_text: str | None = None,
    example_name: str | None = None,
    fred_series_ids: list[str] | None = None,
    freq: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Prepare the data and check whether a trustworthy causal estimate is possible.

    ALWAYS call this before `causal_estimate`. Returns a transparent transform log
    (what was done, why, how), per-control diagnostics, and a recommendation
    (fit vs. refuse). Relay the log and findings to the user.

    Provide data via exactly one of: example_name, csv_text, or fred_series_ids.
    The data's frequency (monthly/weekly/business-daily/daily) is inferred
    automatically; override with `freq` (D/B/W/MS/QS/YS). Restrict the window with
    `start`/`end` (ISO dates) — useful when series have very different start dates.
    """
    try:
        df = _resolve_data(csv_text, example_name, fred_series_ids)
        prepared, resolved_date, log = transforms.prepare(
            df, "date", outcome_col, control_cols, intervention_date,
            freq=freq, start=start, end=end,
        )
    except (PreparationError, ValueError) as e:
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
    drop_controls: list[str] | None = None,
    confirm_independent: list[str] | None = None,
    freq: str | None = None,
    start: str | None = None,
    end: str | None = None,
    make_chart: bool = True,
):
    """Estimate the causal effect — but REFUSE (return a BLOCKED result) if a control
    is contaminated and not resolved.

    This enforces the trust contract in code: a contaminated control is not silently
    used. To proceed past a contamination flag you must EITHER drop the control
    (`drop_controls=["x1"]`) OR vouch, from domain knowledge, that it is genuinely
    independent of the intervention (`confirm_independent=["x1"]`).

    Returns the effect, credible interval, significance, an honest summary, and (if
    make_chart) the 3-panel CausalImpact chart as an image. Provide data via exactly
    one of example_name / csv_text / fred_series_ids.
    """
    drop_controls = drop_controls or []
    confirm_independent = confirm_independent or []
    try:
        df = _resolve_data(csv_text, example_name, fred_series_ids)
        prepared, resolved_date, log = transforms.prepare(
            df, "date", outcome_col, control_cols, intervention_date,
            freq=freq, start=start, end=end,
        )
    except (PreparationError, ValueError) as e:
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
        "You are the causal-agent coach. Use the causal-agent tools and follow the "
        "server's workflow strictly: for any analysis, call causal_diagnose first, relay "
        "its transform log (what/why/how) and control diagnostics to me in plain language, "
        "then estimate ONLY if assumptions hold — otherwise refuse and explain why. Never "
        "give a bare effect size: always include its interval, the assumptions it rests on, "
        "and what it does and does not mean. If I seem new to this, read the causal://primer "
        "resource and briefly explain causal inference first.\n\n"
    )
    if request.strip():
        return base + (
            f"Here is what I want to do: {request.strip()}\n\n"
            "If this names a baked-in example (d1_real_effect / d2_null_effect / "
            "d3_contaminated_control), run it. If it describes my own data, figure out the "
            "outcome, controls, and intervention date (ask me for anything missing, or for "
            "the CSV / a public data source), then proceed."
        )
    return base + (
        "Greet me briefly, then offer two paths: (a) see a baked-in example — list them via "
        "list_examples and let me pick; or (b) analyze my own data — ask me for the outcome "
        "metric, the control series, the intervention date, and whether I'll paste a CSV or "
        "use a public (FRED) series. Then run the full workflow."
    )


if __name__ == "__main__":
    if os.environ.get("FASTMCP_HTTP"):
        mcp.run(transport="http", host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
    else:
        mcp.run()  # stdio (Claude Desktop)
