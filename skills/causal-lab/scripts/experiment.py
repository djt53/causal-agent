"""
Module B — Analyze a randomized experiment (A/B test results).

For a comparison that was actually randomized. Reports the effect WITH its confidence
interval (never a bare p-value), supports an honest "no meaningful difference" conclusion
via equivalence testing, and corrects for peeking / multiple comparisons.

  analyze_continuous   — continuous outcome (revenue, time-on-page): Welch's t-test.
  analyze_proportion   — binary outcome (converted?): two-proportion z-test.
  equivalence_tost     — conclude EQUIVALENCE (no meaningful difference), not just "n.s."
  adjust_pvalues       — Holm / Bonferroni / BH correction for many tests.

If assignment wasn't random (or arms are imbalanced/contaminated), this is NOT a clean A/B
— treat it as observational (Module C).

Runtime: statsmodels + scipy + numpy (pre-installed).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW, ttost_ind

_AB_NOTES = [
    "Confirm assignment was actually randomized and the arms are balanced on pre-treatment "
    "covariates — if not, this is observational, not a clean A/B.",
    "'Not significant' is NOT 'no effect.' To claim no meaningful difference, use "
    "equivalence_tost against the smallest effect that would matter.",
    "If you peeked repeatedly or are testing several metrics/variants, a naive 'winner' is "
    "often noise — correct with adjust_pvalues.",
]


def analyze_continuous(control, treatment, alpha: float = 0.05,
                       alternative: str = "two-sided") -> dict:
    """Welch's t-test for a continuous outcome. Reports treatment - control with a CI."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    if len(c) < 2 or len(t) < 2:
        raise ValueError("each arm needs at least 2 observations.")
    cm = CompareMeans(DescrStatsW(t), DescrStatsW(c))  # diff = treatment - control
    tstat, pval, df = cm.ttest_ind(alternative=alternative, usevar="unequal")
    lo, hi = cm.tconfint_diff(alpha=alpha, alternative="two-sided", usevar="unequal")
    mc, mt = float(c.mean()), float(t.mean())
    diff = mt - mc
    # pooled SD for Cohen's d
    sc, st = c.std(ddof=1), t.std(ddof=1)
    pooled = math.sqrt(((len(c) - 1) * sc**2 + (len(t) - 1) * st**2) / (len(c) + len(t) - 2))
    d = diff / pooled if pooled else float("nan")
    sig = pval < alpha
    return {
        "outcome_type": "continuous",
        "mean_control": round(mc, 6), "mean_treatment": round(mt, 6),
        "effect": round(diff, 6), "ci": [round(lo, 6), round(hi, 6)],
        "relative_effect": round(diff / mc, 6) if mc else None,
        "cohens_d": round(d, 4), "p_value": round(float(pval), 6),
        "coverage_pct": round(100 * (1 - alpha)),
        "significant": bool(sig),
        "n_control": int(len(c)), "n_treatment": int(len(t)),
        "summary": (f"Treatment {'−' if diff < 0 else '+'}{abs(diff):.4g} vs control "
                    f"(control mean {mc:.4g} → treatment {mt:.4g}); "
                    f"{round(100*(1-alpha))}% CI [{lo:.4g}, {hi:.4g}], p={pval:.4g}. "
                    + ("Statistically distinguishable from zero."
                       if sig else "Not distinguishable from zero — this is NOT proof of no "
                       "effect; use equivalence_tost if you need to conclude 'no difference'.")),
        "notes": list(_AB_NOTES),
    }


def analyze_proportion(control_successes, control_n, treatment_successes, treatment_n,
                       alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    """Two-proportion z-test for a binary outcome. Reports the rate difference with a CI."""
    cc, nc = int(control_successes), int(control_n)
    ct, nt = int(treatment_successes), int(treatment_n)
    if nc < 1 or nt < 1:
        raise ValueError("each arm needs at least 1 trial.")
    pc, pt = cc / nc, ct / nt
    diff = pt - pc
    # pooled z-test (tests p_treat - p_control)
    zstat, pval = proportions_ztest([ct, cc], [nt, nc], alternative=alternative)
    # Wald CI for the difference
    se = math.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
    z = stats.norm.ppf(1 - alpha / 2)
    lo, hi = diff - z * se, diff + z * se
    sig = pval < alpha
    return {
        "outcome_type": "proportion",
        "rate_control": round(pc, 6), "rate_treatment": round(pt, 6),
        "effect_abs": round(diff, 6), "ci": [round(lo, 6), round(hi, 6)],
        "relative_effect": round(diff / pc, 6) if pc else None,
        "p_value": round(float(pval), 6), "coverage_pct": round(100 * (1 - alpha)),
        "significant": bool(sig),
        "n_control": nc, "n_treatment": nt,
        "summary": (f"{pc:.2%} → {pt:.2%} ({diff:+.2%} absolute, "
                    f"{diff/pc:+.0%} relative); {round(100*(1-alpha))}% CI "
                    f"[{lo:+.2%}, {hi:+.2%}], p={pval:.4g}. "
                    + ("Statistically distinguishable from zero."
                       if sig else "Not distinguishable from zero — not proof of no effect.")),
        "notes": list(_AB_NOTES),
    }


def equivalence_tost(control, treatment, bound, alpha: float = 0.05) -> dict:
    """Two-one-sided-tests (TOST) for EQUIVALENCE: is the true difference within ±bound?

    Use when you need to conclude 'no meaningful difference' rather than merely failing to
    find one. `bound` is in the outcome's units (for a rate, in proportion points, e.g. 0.01
    for ±1pp); pass 0/1 arrays for a binary outcome. Equivalent if the TOST p-value < alpha.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    if bound <= 0:
        raise ValueError("bound must be positive (the half-width of the equivalence margin).")
    pval, _, _ = ttost_ind(t, c, low=-abs(bound), upp=abs(bound), usevar="unequal")
    equivalent = pval < alpha
    diff = float(t.mean() - c.mean())
    return {
        "difference": round(diff, 6), "bound": [-abs(bound), abs(bound)],
        "tost_p_value": round(float(pval), 6), "equivalent": bool(equivalent),
        "summary": (f"Observed difference {diff:+.4g}; equivalence margin ±{abs(bound):g}. "
                    f"TOST p={pval:.4g}: "
                    + ("the difference is statistically within the margin — you can conclude "
                       "no MEANINGFUL difference."
                       if equivalent else "cannot conclude equivalence — the data don't rule "
                       "out a difference as large as the margin (inconclusive, not 'no effect').")),
        "notes": ["Set `bound` to the smallest effect that would actually matter — not an "
                  "arbitrary small number. Equivalence depends entirely on that choice."],
    }


def adjust_pvalues(pvalues, method: str = "holm", alpha: float = 0.05) -> dict:
    """Correct a set of p-values for multiple comparisons.

    method: 'holm' (default, controls family-wise error, more powerful than Bonferroni),
    'bonferroni' (most conservative), or 'fdr_bh' (Benjamini-Hochberg, controls false
    discovery rate — better when you have many tests and can tolerate some false positives).
    """
    pvals = list(map(float, pvalues))
    reject, p_adj, _, _ = multipletests(pvals, alpha=alpha, method=method)
    results = [{"raw": round(r, 6), "adjusted": round(a, 6), "reject": bool(x)}
               for r, a, x in zip(pvals, p_adj, reject)]
    n_sig = int(sum(reject))
    return {
        "method": method, "alpha": alpha, "results": results, "n_significant": n_sig,
        "summary": (f"After {method} correction across {len(pvals)} tests, {n_sig} "
                    f"remain significant at alpha={alpha:g}. Uncorrected, "
                    f"{sum(p < alpha for p in pvals)} looked significant."),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Continuous: true +0.5 effect, sd 2
    ctrl = rng.normal(10, 2, 500)
    trt = rng.normal(10.5, 2, 500)
    r = analyze_continuous(ctrl, trt)
    print("[continuous]", r["summary"])
    # Proportion: 10% vs 12.5%, 4000/arm
    r = analyze_proportion(control_successes=400, control_n=4000,
                           treatment_successes=500, treatment_n=4000)
    print("[proportion]", r["summary"])
    # Equivalence: two nearly-identical arms, margin 0.5
    r = equivalence_tost(rng.normal(10, 2, 1000), rng.normal(10.05, 2, 1000), bound=0.5)
    print("[tost]", r["summary"])
    # Multiple comparisons
    r = adjust_pvalues([0.001, 0.02, 0.04, 0.3, 0.6], method="holm")
    print("[multi]", r["summary"])
