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

from fastmcp import Client

from server import mcp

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

        print("\n==================== RESULTS ====================")
        for p in passed:
            print("  PASS:", p)
        print(f"{len(passed)}/{len(passed)} checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
