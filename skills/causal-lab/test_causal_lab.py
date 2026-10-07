"""
In-sandbox test suite for the causal-lab skill — exercises every module against
known-truth cases, the way the skill's scripts run in the code-execution sandbox.

Run:  ./.venv-connector/bin/python skills/causal-lab/test_causal_lab.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

import did                      # noqa: E402
import experiment as exp        # noqa: E402
import fit_causal_impact as fci  # noqa: E402
import power                    # noqa: E402
import transforms               # noqa: E402

EX = os.path.join(HERE, "assets", "examples")
passed: list[str] = []


def ok(label: str) -> None:
    passed.append(label)
    print("  PASS:", label)


# --- Module A: power / design -------------------------------------------------
r = power.plan_continuous(mde=0.2, sd=1.0)
assert 390 <= r["n_per_arm"] <= 396, r["n_per_arm"]
r = power.plan_proportion(baseline_rate=0.10, mde_abs=0.02)
assert 3700 <= r["n_per_arm"] <= 3950, r["n_per_arm"]
# MDE inverts planning
m = power.mde_continuous(n_per_arm=394, sd=1.0)
assert abs(m["mde"] - 0.20) < 0.01, m["mde"]
m = power.mde_proportion(n_per_arm=3835, baseline_rate=0.10)
assert abs(m["mde_abs"] - 0.02) < 0.002, m["mde_abs"]
assert power.duration(n_per_arm=3835, daily_per_arm=500)["days"] == 8
ok("A power: N, MDE round-trip, duration")

# --- Module B: experiment analysis -------------------------------------------
rng = np.random.default_rng(0)
r = exp.analyze_continuous(rng.normal(10, 2, 600), rng.normal(10.5, 2, 600))
assert r["significant"] and r["ci"][0] > 0, r["summary"]
ok("B experiment: continuous detects known +0.5")

r = exp.analyze_proportion(400, 4000, 500, 4000)
assert r["significant"] and r["effect_abs"] > 0, r["summary"]
ok("B experiment: proportion detects +2.5pp")

r = exp.equivalence_tost(rng.normal(10, 2, 1000), rng.normal(10.03, 2, 1000), bound=0.5)
assert r["equivalent"], r["summary"]
ok("B experiment: TOST concludes equivalence")

r = exp.adjust_pvalues([0.001, 0.02, 0.04, 0.3, 0.6], method="holm")
assert r["n_significant"] == 1, r
ok("B experiment: Holm correction (3 raw -> 1)")

# --- Module C: observational CausalImpact ------------------------------------
def _run_ci(fname):
    df = pd.read_csv(os.path.join(EX, fname))
    prep, date, _ = transforms.prepare(df, "date", "y", ["x1", "x2"], "2025-09-28")
    inter = int((prep.index < pd.to_datetime(date)).sum())
    return prep, date, fci.estimate_impact(
        [d.date().isoformat() for d in prep.index], prep["y"].tolist(),
        {c: prep[c].tolist() for c in ["x1", "x2"]}, inter)

_, _, res = _run_ci("d1_real_effect.csv")
assert res["significant"] and 8 <= res["average_effect"] <= 16, res["average_effect"]
ok("C CausalImpact: d1 detects ~+12")

_, _, res = _run_ci("d2_null_effect.csv")
assert not res["significant"], res["average_effect"]
ok("C CausalImpact: d2 reports no detectable effect")

prep, date, _ = _run_ci("d3_contaminated_control.csv")
ok_flag, findings = transforms.precheck_controls(prep, "y", ["x1", "x2"], date)
assert ok_flag is False and any("x1" in f and "shift" in f.lower() for f in findings), findings
ok("C CausalImpact: d3 flags contaminated control x1 (refusal path)")

# --- Module C: difference-in-differences -------------------------------------
rng = np.random.default_rng(1)
rows = []
for g in (0, 1):
    for t in range(10):
        base = 20 + 0.5 * t + 2 * g
        eff = 3 if (g == 1 and t >= 5) else 0
        for _ in range(30):
            rows.append({"y": base + eff + rng.normal(0, 1),
                         "group": g, "t": t, "post": int(t >= 5)})
panel = pd.DataFrame(rows)
assert did.check_parallel_trends(panel, "y", "group", "t", 5)["parallel_trends_ok"]
r = did.estimate_did(panel, "y", "group", "post")
assert r["significant"] and 2.5 <= r["did_effect"] <= 3.5, r["did_effect"]
ok("C DiD: parallel-trends OK, recovers +3")

print(f"\n{len(passed)}/{len(passed)} checks passed.")
