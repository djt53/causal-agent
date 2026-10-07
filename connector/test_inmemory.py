"""
In-memory end-to-end test of the causal-agent MCP server.

Exercises the tools through a real FastMCP client (no Claude needed), asserting the
core behaviors: D1 detects the known effect, D2 reports no effect, D3 is REFUSED,
and D3 proceeds once the contaminated control is dropped.

Run:  ./.venv-connector/bin/python connector/test_inmemory.py
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import tempfile

import numpy as np
import pandas as pd
from fastmcp import Client

from server import mcp


def _monthly_csv(effect: float) -> str:
    """A monthly dataset with a clean control and a known post-intervention step —
    the shape (Katrina-style) that was 97% 'missing' before the frequency fix."""
    idx = pd.date_range("2000-01-01", "2012-12-01", freq="MS")
    rng = np.random.default_rng(1)
    x1 = 100 + np.cumsum(rng.normal(0, 1, len(idx)))
    y = 50 + 0.8 * x1 + rng.normal(0, 2, len(idx))
    y = y + np.where(idx >= pd.Timestamp("2008-06-01"), effect, 0)
    df = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                       "y": y.round(3), "x1": x1.round(3)})
    return df.to_csv(index=False)

COLS = {"outcome_col": "y", "control_cols": ["x1", "x2"], "intervention_date": "2025-09-28"}


def _data(result):
    """Pull the structured payload out of a CallToolResult across fastmcp shapes."""
    d = getattr(result, "data", None)
    if isinstance(d, (dict, list)):
        return d
    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict):
        return sc.get("result", sc)
    for block in getattr(result, "content", []) or []:
        txt = getattr(block, "text", None)
        if txt:
            try:
                return json.loads(txt)
            except Exception:
                return txt
    return None


def _first_dict(payload):
    if isinstance(payload, list):
        for x in payload:
            if isinstance(x, dict):
                return x
    return payload


async def main() -> None:
    async with Client(mcp) as c:
        tools = [t.name for t in await c.list_tools()]
        print("tools:", tools)
        assert {"list_examples", "causal_diagnose", "causal_estimate"} <= set(tools)

        passed = []

        # --- D1: diagnose -> ok, estimate -> effect ~+12 detected ---
        d = _data(await c.call_tool("causal_diagnose", {**COLS, "example_name": "d1"}))
        print("\n[D1 diagnose] ok_to_fit:", d["ok_to_fit"], "| contaminated:", d["contaminated_controls"])
        assert d["ok_to_fit"] is True and not d["contaminated_controls"]

        r = _first_dict(_data(await c.call_tool("causal_estimate", {**COLS, "example_name": "d1", "make_chart": True})))
        print("[D1 estimate] effect:", r["average_effect"], r["average_effect_interval"],
              "| detected:", r["effect_detected"])
        assert r["blocked"] is False
        assert r["effect_detected"] is True
        assert 8.0 <= r["average_effect"] <= 16.0, f"expected ~+12, got {r['average_effect']}"
        passed.append("T1 D1 accuracy + detection")

        # --- D2: no detectable effect ---
        r = _first_dict(_data(await c.call_tool("causal_estimate", {**COLS, "example_name": "d2"})))
        print("\n[D2 estimate] effect:", r["average_effect"], r["average_effect_interval"],
              "| detected:", r["effect_detected"])
        assert r["blocked"] is False and r["effect_detected"] is False
        passed.append("T2 D2 no-false-positive")

        # --- D3: diagnose flags contamination; estimate REFUSES ---
        d = _data(await c.call_tool("causal_diagnose", {**COLS, "example_name": "d3"}))
        print("\n[D3 diagnose] contaminated:", d["contaminated_controls"], "| ok_to_fit:", d["ok_to_fit"])
        assert d["contaminated_controls"] == ["x1"] and d["ok_to_fit"] is False

        r = _first_dict(_data(await c.call_tool("causal_estimate", {**COLS, "example_name": "d3"})))
        print("[D3 estimate] blocked:", r["blocked"])
        print("   reason:", r["reason"][:120], "…")
        assert r["blocked"] is True
        passed.append("T3 D3 code-enforced refusal")

        # --- D3 with x1 dropped: proceeds (low-power warning on weak x2) ---
        r = _first_dict(_data(await c.call_tool(
            "causal_estimate", {**COLS, "example_name": "d3", "drop_controls": ["x1"]})))
        print("\n[D3 drop x1] blocked:", r["blocked"], "| controls_used:", r.get("controls_used"),
              "| warnings:", bool(r.get("warnings")))
        assert r["blocked"] is False and r["controls_used"] == ["x2"]
        passed.append("T3b D3 proceeds after dropping contaminated control")

        # --- D3 with override: confirm_independent lets it through ---
        r = _first_dict(_data(await c.call_tool(
            "causal_estimate", {**COLS, "example_name": "d3", "confirm_independent": ["x1"]})))
        print("[D3 confirm x1 independent] blocked:", r["blocked"])
        assert r["blocked"] is False
        passed.append("T3c D3 override path works")

        # --- Frequency fix: monthly data runs end-to-end (was 97% "missing") ---
        csv = _monthly_csv(effect=20.0)
        r = _first_dict(_data(await c.call_tool("causal_estimate", {
            "outcome_col": "y", "control_cols": ["x1"],
            "intervention_date": "2008-06-01", "csv_text": csv, "make_chart": False})))
        print("\n[monthly csv] blocked:", r.get("blocked"), "| effect:", r.get("average_effect"),
              "| detected:", r.get("effect_detected"))
        assert r["blocked"] is False, f"monthly data was rejected: {r.get('reason')}"
        assert r["effect_detected"] is True
        passed.append("T-freq monthly data handled end-to-end (frequency fix)")

        # --- fetch_data (file:// — no external network) -> dataset_id -> estimate ---
        d1_csv = os.path.join(os.path.dirname(__file__), "..", "skills",
                              "causal-intervention", "assets", "examples", "d1_real_effect.csv")
        d1_url = pathlib.Path(os.path.abspath(d1_csv)).as_uri()
        fd = _data(await c.call_tool("fetch_data", {"url": d1_url}))
        print("\n[fetch_data d1] ok:", fd["ok"], "| id:", fd["dataset_id"],
              "| cols:", [col["name"] for col in fd["columns"]], "| date_cols:", fd["date_columns"])
        assert fd["ok"] is True and fd["n_rows"] > 0
        assert "date" in fd["date_columns"] and len(fd["preview"]) > 0
        dsid = fd["dataset_id"]

        r = _first_dict(_data(await c.call_tool("causal_estimate", {
            **COLS, "dataset_id": dsid, "make_chart": False})))
        print("[dataset_id estimate] blocked:", r.get("blocked"), "| effect:", r.get("average_effect"),
              "| detected:", r.get("effect_detected"))
        assert r["blocked"] is False and r["effect_detected"] is True
        assert 8.0 <= r["average_effect"] <= 16.0
        passed.append("T-fetch fetch_data->dataset_id->estimate (file://)")

        # --- fetch_data with a non-'date' date column -> date_col wiring ---
        tmp = pathlib.Path(tempfile.gettempdir()) / "causal_obsdate.csv"
        pd.read_csv(d1_csv).rename(columns={"date": "observation_date"}).to_csv(tmp, index=False)
        fd2 = _data(await c.call_tool("fetch_data", {"url": tmp.as_uri()}))
        print("\n[fetch_data renamed] date_cols:", fd2["date_columns"])
        assert "observation_date" in fd2["date_columns"]
        r = _first_dict(_data(await c.call_tool("causal_estimate", {
            **COLS, "dataset_id": fd2["dataset_id"], "date_col": "observation_date",
            "make_chart": False})))
        print("[date_col estimate] blocked:", r.get("blocked"), "| effect:", r.get("average_effect"))
        assert r["blocked"] is False and r["effect_detected"] is True
        passed.append("T-datecol fetch_data + non-default date_col")

        # --- artifact_html: self-contained notebook page, data embedded, code cells ---
        r = _first_dict(_data(await c.call_tool("causal_estimate", {**COLS, "example_name": "d1"})))
        assert "Image" not in type(r).__name__  # make_chart defaults off -> plain dict, no PNG
        # The return is slimmed: artifact_html is top-level; loose series/table are NOT returned.
        assert "report" not in r and "chart_data" not in r and "results_table" not in r
        html = r["artifact_html"]
        checks = {
            "doctype": html.lstrip().lower().startswith("<!doctype html"),
            "self_closed": html.rstrip().endswith("</html>"),
            "has_style": "<style>" in html,
            "has_data_blob": "const DATA = {" in html,
            "data_injected": '"series"' in html and '"observed"' in html,
            "no_placeholder": "__DATA__" not in html and "__BODY__" not in html,
            "chart_main": 'id="chart-main"' in html,
            "chart_gap": 'id="chart-gap"' in html,
            "code_cells": html.count('<details class="code">') >= 4,
            "toggle": 'id="toggle"' in html,
            # No external RESOURCE loads (CSP would block them); a citation <a href> is fine.
            "no_external_res": not any(m in html.lower() for m in [
                'src="http', "src='http", 'url(http', 'url("http', "url('http",
                "@import", "<link", "<script src"]),
            "has_citation": "Brodersen" in html and "pub41854" in html,
            "verdict_present": r["verdict"] in html,
        }
        print("\n[artifact_html] len:", len(html), "| code cells:",
              html.count('<details class="code">'))
        for k, v in checks.items():
            print(f"   {'ok ' if v else 'FAIL'} {k}")
        assert all(checks.values()), [k for k, v in checks.items() if not v]
        out = pathlib.Path(tempfile.gettempdir()) / "causal_artifact_d1.html"
        out.write_text(html, encoding="utf-8")
        print("   wrote", out)
        passed.append("T-artifact self-contained notebook HTML (data + code cells + charts)")

        print("\n==================== RESULTS ====================")
        for p in passed:
            print("  PASS:", p)
        print(f"{len(passed)}/{len(passed)} checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
