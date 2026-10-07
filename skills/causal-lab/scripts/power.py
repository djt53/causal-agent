"""
Module A — Experiment design: power, sample size, and minimum detectable effect.

Answers the "can I even run this?" questions BEFORE an experiment is run:
  - How many units per arm do I need?            -> plan_continuous / plan_proportion
  - Given the N I can get, what could I detect?  -> mde_continuous / mde_proportion
  - How long will that take?                      -> duration

Design discipline baked in:
  - Size for the MINIMUM effect worth acting on, not a hopeful guess.
  - Default to a two-sided test, alpha=0.05, power=0.80 (state these; let the user change them).
  - Flag clustering (effective N shrinks) and multiple comparisons (N grows).
  - Never compute post-hoc / "observed" power — report MDE at the achieved N instead.

Runtime: statsmodels + numpy (pre-installed in the sandbox). No network, no local install.
"""
from __future__ import annotations

import math

import numpy as np
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

_DISCIPLINE = [
    "Size for the SMALLEST effect that would change your decision — not an optimistic guess. "
    "A test 'powered' for a bigger effect than reality is underpowered in practice.",
    "Pre-specify ONE primary metric and test, and a stopping rule, before you collect data.",
    "If you assign treatment by cluster (store, region, day) rather than by user, the effective "
    "sample size is smaller than the raw count — the N below is optimistic; adjust for the design effect.",
    "Testing several variants or metrics multiplies false positives — the required N grows; "
    "plan the correction up front.",
]


def _ceil_int(x: float) -> int:
    return int(math.ceil(x))


def plan_continuous(mde, sd, alpha: float = 0.05, power: float = 0.80,
                    ratio: float = 1.0, alternative: str = "two-sided") -> dict:
    """Required sample size for a CONTINUOUS outcome (two-sample t-test).

    Args:
        mde: the minimum (absolute) difference in means you want to be able to detect.
        sd: the standard deviation of the outcome (from a pilot, history, or estimate).
        ratio: n_treatment / n_control (1.0 = equal arms).
        alternative: 'two-sided' (default), 'larger', or 'smaller'.
    """
    if sd <= 0 or mde <= 0:
        raise ValueError("mde and sd must be positive.")
    d = mde / sd
    n1 = TTestIndPower().solve_power(effect_size=d, alpha=alpha, power=power,
                                     ratio=ratio, alternative=alternative)
    n1 = _ceil_int(n1)
    n2 = _ceil_int(n1 * ratio)
    return {
        "outcome_type": "continuous",
        "n_per_arm": n1,
        "n_control": n1, "n_treatment": n2, "n_total": n1 + n2,
        "cohens_d": round(d, 4),
        "inputs": {"mde": mde, "sd": sd, "alpha": alpha, "power": power,
                   "ratio": ratio, "alternative": alternative},
        "summary": (f"To detect a difference in means of {mde:g} (SD {sd:g}, "
                    f"Cohen's d={d:.2f}) at {int(power*100)}% power and alpha={alpha:g} "
                    f"({alternative}), you need about {n1:,} per arm ({n1 + n2:,} total)."),
        "notes": list(_DISCIPLINE),
    }


def plan_proportion(baseline_rate, mde_abs=None, mde_rel=None, alpha: float = 0.05,
                    power: float = 0.80, ratio: float = 1.0,
                    alternative: str = "two-sided") -> dict:
    """Required sample size for a BINARY outcome (two-proportion test).

    Give the baseline (control) rate and the effect to detect, as either an absolute
    change (mde_abs, e.g. 0.02 for +2 percentage points) or a relative change
    (mde_rel, e.g. 0.10 for a 10% lift). Uses Cohen's h (arcsine) effect size.
    """
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be between 0 and 1.")
    if (mde_abs is None) == (mde_rel is None):
        raise ValueError("provide exactly one of mde_abs or mde_rel.")
    if mde_abs is None:
        mde_abs = baseline_rate * mde_rel
    treat_rate = baseline_rate + mde_abs
    if not 0 < treat_rate < 1:
        raise ValueError(f"implied treatment rate {treat_rate:.3f} is outside (0, 1).")
    h = abs(proportion_effectsize(treat_rate, baseline_rate))
    n1 = NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power,
                                      ratio=ratio, alternative=alternative)
    n1 = _ceil_int(n1)
    n2 = _ceil_int(n1 * ratio)
    return {
        "outcome_type": "proportion",
        "n_per_arm": n1,
        "n_control": n1, "n_treatment": n2, "n_total": n1 + n2,
        "baseline_rate": baseline_rate, "treatment_rate": round(treat_rate, 5),
        "mde_abs": round(mde_abs, 5),
        "mde_rel": round(mde_abs / baseline_rate, 5),
        "cohens_h": round(h, 4),
        "inputs": {"alpha": alpha, "power": power, "ratio": ratio, "alternative": alternative},
        "summary": (f"To detect a move from {baseline_rate:.1%} to {treat_rate:.1%} "
                    f"(+{mde_abs:.1%} abs / {mde_abs/baseline_rate:+.0%} rel) at "
                    f"{int(power*100)}% power and alpha={alpha:g} ({alternative}), you need "
                    f"about {n1:,} per arm ({n1 + n2:,} total)."),
        "notes": list(_DISCIPLINE),
    }


def mde_continuous(n_per_arm, sd, alpha: float = 0.05, power: float = 0.80,
                   ratio: float = 1.0, alternative: str = "two-sided") -> dict:
    """Minimum detectable effect (absolute difference in means) for a given N per arm.

    This is the honest answer to 'was my test well-powered?' — report the smallest effect
    the N could reliably detect, NEVER post-hoc/observed power.
    """
    if n_per_arm < 2 or sd <= 0:
        raise ValueError("n_per_arm must be >= 2 and sd must be positive.")
    d = TTestIndPower().solve_power(effect_size=None, nobs1=n_per_arm, alpha=alpha,
                                    power=power, ratio=ratio, alternative=alternative)
    mde = d * sd
    return {
        "outcome_type": "continuous",
        "mde": round(mde, 5), "cohens_d": round(d, 4),
        "inputs": {"n_per_arm": n_per_arm, "sd": sd, "alpha": alpha, "power": power,
                   "ratio": ratio, "alternative": alternative},
        "summary": (f"With {n_per_arm:,} per arm at {int(power*100)}% power "
                    f"(alpha={alpha:g}, {alternative}), the smallest difference in means you "
                    f"could reliably detect is about {mde:.4g} (Cohen's d={d:.2f}). A true "
                    f"effect smaller than this would usually be missed."),
        "notes": [_DISCIPLINE[0],
                  "This is the honest version of 'was it well-powered?' — do NOT use post-hoc "
                  "(observed) power; it's a deterministic function of the p-value and says nothing."],
    }


def mde_proportion(n_per_arm, baseline_rate, alpha: float = 0.05, power: float = 0.80,
                   ratio: float = 1.0, alternative: str = "two-sided") -> dict:
    """Minimum detectable effect (absolute change in rate) for a given N per arm, binary outcome."""
    if n_per_arm < 2 or not 0 < baseline_rate < 1:
        raise ValueError("n_per_arm must be >= 2 and baseline_rate in (0, 1).")
    h = NormalIndPower().solve_power(effect_size=None, nobs1=n_per_arm, alpha=alpha,
                                     power=power, ratio=ratio, alternative=alternative)
    # Invert Cohen's h back to a treatment rate: phi(p) = 2*arcsin(sqrt(p)).
    phi_base = 2 * math.asin(math.sqrt(baseline_rate))
    treat_rate = math.sin((phi_base + h) / 2) ** 2
    mde_abs = treat_rate - baseline_rate
    return {
        "outcome_type": "proportion",
        "mde_abs": round(mde_abs, 5), "mde_rel": round(mde_abs / baseline_rate, 5),
        "baseline_rate": baseline_rate, "detectable_rate": round(treat_rate, 5),
        "cohens_h": round(h, 4),
        "inputs": {"n_per_arm": n_per_arm, "alpha": alpha, "power": power,
                   "ratio": ratio, "alternative": alternative},
        "summary": (f"With {n_per_arm:,} per arm at {int(power*100)}% power "
                    f"(alpha={alpha:g}, {alternative}), the smallest lift you could reliably "
                    f"detect from a {baseline_rate:.1%} baseline is about +{mde_abs:.2%} "
                    f"(to {treat_rate:.1%}; {mde_abs/baseline_rate:+.0%} relative)."),
        "notes": [_DISCIPLINE[0],
                  "Honest alternative to post-hoc power — report this, not observed power."],
    }


def duration(n_per_arm, daily_per_arm, n_arms: int = 2) -> dict:
    """How long to collect the required sample, given per-arm daily throughput."""
    if daily_per_arm <= 0:
        raise ValueError("daily_per_arm must be positive.")
    days = _ceil_int(n_per_arm / daily_per_arm)
    return {
        "days": days, "weeks": round(days / 7, 1),
        "n_per_arm": n_per_arm, "daily_per_arm": daily_per_arm, "n_arms": n_arms,
        "summary": (f"At {daily_per_arm:,}/arm/day, reaching {n_per_arm:,} per arm takes "
                    f"about {days} days (~{days/7:.1f} weeks). Run full weeks to avoid "
                    f"day-of-week bias, and don't stop early just because it looks significant."),
    }


if __name__ == "__main__":
    # Smoke test against textbook values.
    print(plan_continuous(mde=0.2, sd=1.0)["summary"], "   # ~393/arm (d=0.2)")
    print(plan_continuous(mde=0.5, sd=1.0)["summary"], "   # ~64/arm (d=0.5)")
    print(plan_proportion(baseline_rate=0.10, mde_abs=0.02)["summary"], "   # ~few thousand/arm")
    print(plan_proportion(baseline_rate=0.10, mde_rel=0.10)["summary"])
    print(mde_continuous(n_per_arm=393, sd=1.0)["summary"], "   # ~0.20")
    print(mde_proportion(n_per_arm=3835, baseline_rate=0.10)["summary"], "   # ~+2pp")
    print(duration(n_per_arm=3835, daily_per_arm=500)["summary"])
