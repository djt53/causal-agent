"""
Module C (part) — Difference-in-differences for a treated-vs-control panel.

For when a treatment hit one GROUP (not one series) at a known time, and you have both a
treated and a control group observed before and after. The DiD estimate is the treated
group's before→after change MINUS the control group's — netting out whatever would have
happened anyway.

  check_parallel_trends — the load-bearing assumption test (did the groups move together
                          BEFORE treatment?). If pre-trends diverge, DiD is not credible.
  estimate_did          — the effect (interaction term) with a robust CI.

Runtime: statsmodels + pandas (pre-installed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _as01(s: pd.Series) -> pd.Series:
    """Coerce a two-valued group/period column to 0/1 (so the interaction reads cleanly)."""
    if s.dtype == bool:
        return s.astype(int)
    vals = sorted(pd.unique(s.dropna()))
    if len(vals) != 2:
        raise ValueError(f"expected exactly 2 distinct values, got {len(vals)}: {vals}")
    return s.map({vals[0]: 0, vals[1]: 1}).astype(int)


def check_parallel_trends(df, outcome_col, group_col, time_col, intervention_time) -> dict:
    """Test whether treated and control groups had PARALLEL pre-treatment trends.

    Fits outcome ~ group * time on the PRE-period only; the group×time coefficient is the
    difference in pre-trend slopes. Near zero → trends were parallel (supportive). A clear
    non-zero slope difference → parallel-trends is violated and DiD is not trustworthy.

    `group_col` must be two-valued (treated vs control); `time_col` numeric/ordered.
    """
    d = pd.DataFrame(df).copy()
    d["_g"] = _as01(d[group_col])
    d["_t"] = pd.to_numeric(d[time_col], errors="coerce")
    inter = pd.to_numeric(pd.Series([intervention_time]))[0]
    pre = d[d["_t"] < inter].dropna(subset=[outcome_col, "_g", "_t"])
    n_pre_times = pre["_t"].nunique()
    if n_pre_times < 2:
        raise ValueError(f"need >=2 distinct pre-treatment time points to test a trend; "
                         f"got {n_pre_times}.")
    m = smf.ols(f"{outcome_col} ~ _g * _t", data=pre).fit(cov_type="HC1")
    coef = float(m.params["_g:_t"])
    pval = float(m.pvalues["_g:_t"])
    lo, hi = (float(x) for x in m.conf_int().loc["_g:_t"])
    parallel = pval > 0.10  # fail to reject a slope difference
    return {
        "pre_trend_slope_diff": round(coef, 6),
        "ci": [round(lo, 6), round(hi, 6)], "p_value": round(pval, 6),
        "n_pre_time_points": int(n_pre_times),
        "parallel_trends_ok": bool(parallel),
        "summary": (f"Pre-treatment trend difference between groups: {coef:+.4g} per period "
                    f"(95% CI [{lo:+.4g}, {hi:+.4g}], p={pval:.3g}). "
                    + ("No significant divergence before treatment — parallel-trends is "
                       "supported (necessary, not proof)."
                       if parallel else "The groups were already diverging BEFORE treatment — "
                       "parallel-trends is violated and a DiD estimate would be biased. Refuse "
                       "or caveat heavily.")),
        "notes": ["A non-significant pre-trend is SUPPORTIVE, not proof — also eyeball the "
                  "trends on a plot. A violated pre-trend is close to disqualifying for DiD."],
    }


def estimate_did(df, outcome_col, treated_col, post_col, cluster_col=None,
                 alpha: float = 0.05) -> dict:
    """Difference-in-differences estimate via the interaction in outcome ~ treated*post.

    `treated_col`: 1 for the treated group, 0 for control. `post_col`: 1 for the
    post-treatment period, 0 for pre. The treated×post coefficient is the causal effect
    under parallel trends. Standard errors are heteroskedasticity-robust (HC1), or
    cluster-robust if `cluster_col` is given (recommended when units repeat over time).
    """
    d = pd.DataFrame(df).copy()
    d["_tr"] = _as01(d[treated_col])
    d["_po"] = _as01(d[post_col])
    d = d.dropna(subset=[outcome_col, "_tr", "_po"])
    if cluster_col is not None:
        fit = smf.ols(f"{outcome_col} ~ _tr * _po", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d[cluster_col]})
    else:
        fit = smf.ols(f"{outcome_col} ~ _tr * _po", data=d).fit(cov_type="HC1")
    did = float(fit.params["_tr:_po"])
    pval = float(fit.pvalues["_tr:_po"])
    lo, hi = (float(x) for x in fit.conf_int(alpha=alpha).loc["_tr:_po"])
    sig = pval < alpha
    return {
        "did_effect": round(did, 6), "ci": [round(lo, 6), round(hi, 6)],
        "p_value": round(pval, 6), "coverage_pct": round(100 * (1 - alpha)),
        "significant": bool(sig),
        "se_type": "cluster-robust" if cluster_col is not None else "HC1 robust",
        "summary": (f"Difference-in-differences effect: {did:+.4g} "
                    f"({round(100*(1-alpha))}% CI [{lo:+.4g}, {hi:+.4g}], p={pval:.3g}). "
                    + ("Distinguishable from zero." if sig else "Not distinguishable from zero.")
                    + " Valid only if parallel-trends holds — check it first."),
        "notes": ["This rests on parallel trends (run check_parallel_trends) and on no other "
                  "shock hitting only one group at the treatment time.",
                  "Use cluster-robust SEs (cluster_col) when the same units are observed "
                  "repeatedly — plain SEs understate uncertainty with serial correlation."],
    }


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    # Build a panel: 2 groups x 10 periods, treatment at t=5, true effect +3 on treated post.
    rows = []
    for g in (0, 1):
        for t in range(10):
            base = 20 + 0.5 * t + 2 * g                      # parallel pre-trends (slope 0.5 both)
            eff = 3 if (g == 1 and t >= 5) else 0
            for _ in range(30):
                rows.append({"y": base + eff + rng.normal(0, 1),
                             "group": g, "t": t, "post": int(t >= 5)})
    panel = pd.DataFrame(rows)
    pt = check_parallel_trends(panel, "y", "group", "t", intervention_time=5)
    print("[parallel]", pt["summary"])
    r = estimate_did(panel, "y", treated_col="group", post_col="post")
    print("[did]", r["summary"], "  # true effect = +3")
