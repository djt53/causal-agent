"""
CausalImpact-style intervention-effect estimation via a Bayesian structural
time-series (BSTS) model, implemented on statsmodels UnobservedComponents.

This is the causal engine the agent runs *inside the code-execution sandbox*.
It mirrors Google's CausalImpact: fit a structural time-series model of the
outcome on the PRE-intervention period using control series as regressors,
forecast the counterfactual over the POST period, and read the causal effect
off the gap between observed and predicted.

Runtime dependency: statsmodels (pre-installed in the sandbox). No pip needed.

Contract:
    estimate_impact(dates, y, controls, intervention_index, alpha=0.05) -> dict

The returned dict is JSON-serializable and carries everything the interpretation
and plotting steps need — including whether the effect is statistically
distinguishable from zero (the honest yes/no the Skill must report).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import statsmodels.api as sm


def estimate_impact(
    dates: Sequence[str],
    y: Sequence[float],
    controls: dict[str, Sequence[float]],
    intervention_index: int,
    alpha: float = 0.05,
) -> dict:
    """Estimate the causal effect of an intervention on a time series.

    Args:
        dates: ISO date strings, length n (ordered).
        y: outcome series, length n.
        controls: {name: series}, each length n. Must be plausibly UNAFFECTED
            by the intervention (the caller is responsible for having validated
            this — see assumptions.md; a contaminated control silently biases
            the counterfactual toward the treated trajectory).
        intervention_index: first index of the post-intervention period.
        alpha: 1 - credible-interval coverage (0.05 -> 95% interval).

    Returns:
        dict with predicted counterfactual, credible interval, pointwise and
        cumulative effects, the average absolute + relative effect with
        intervals, and `significant` (interval on the cumulative effect
        excludes zero).
    """
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    if not 1 < intervention_index < n:
        raise ValueError(
            f"intervention_index={intervention_index} must be inside (1, {n})"
        )
    if not controls:
        raise ValueError(
            "no control series supplied; a valid counterfactual requires at "
            "least one control unaffected by the intervention"
        )

    names = list(controls)
    X = np.column_stack([np.asarray(controls[k], dtype=float) for k in names])

    pre = slice(0, intervention_index)
    post = slice(intervention_index, n)

    # Fit a local-level structural model with the controls as regressors on the
    # pre-period only, so the post-period is a genuine out-of-sample forecast.
    model = sm.tsa.UnobservedComponents(
        y_arr[pre],
        level="local level",
        exog=X[pre],
    )
    res = model.fit(disp=False)

    fc = res.get_forecast(steps=(n - intervention_index), exog=X[post])
    pred_post = fc.predicted_mean
    ci_post = fc.conf_int(alpha=alpha)          # shape (n_post, 2)
    lo_post, hi_post = ci_post[:, 0], ci_post[:, 1]

    # In-sample prediction for the pre-period — point estimate AND interval — so a
    # plot can show how well the model fits BEFORE the intervention. This is a core
    # CausalImpact diagnostic: pre-intervention, the observed series should track the
    # prediction and sit inside the band; if it doesn't, the model fits poorly and the
    # post-period counterfactual is not trustworthy.
    pre_pred = res.get_prediction()
    pred_pre = np.asarray(pre_pred.predicted_mean, dtype=float)
    ci_pre = np.asarray(pre_pred.conf_int(alpha=alpha), dtype=float)
    lo_pre, hi_pre = ci_pre[:, 0].copy(), ci_pre[:, 1].copy()

    # Blank out the diffuse-initialization warm-up: the Kalman filter's first
    # prediction(s) come from the diffuse prior and are not yet meaningful (they
    # otherwise spike the plot). nobs_diffuse says how many to drop (at least 1).
    burn = int(getattr(res, "nobs_diffuse", 0) or getattr(res, "loglikelihood_burn", 0) or 0)
    burn = max(burn, 1)
    pred_pre[:burn] = np.nan
    lo_pre[:burn] = np.nan
    hi_pre[:burn] = np.nan

    predicted = np.concatenate([pred_pre, pred_post])
    lower = np.concatenate([lo_pre, lo_post])
    upper = np.concatenate([hi_pre, hi_post])

    # Pointwise effect over the post period.
    pointwise = y_arr[post] - pred_post
    pointwise_lo = y_arr[post] - hi_post
    pointwise_hi = y_arr[post] - lo_post

    # Cumulative effect.
    cumulative = np.cumsum(pointwise)
    cumulative_lo = np.cumsum(pointwise_lo)
    cumulative_hi = np.cumsum(pointwise_hi)

    avg_effect = float(np.mean(pointwise))
    avg_lo = float(np.mean(pointwise_lo))
    avg_hi = float(np.mean(pointwise_hi))

    baseline = float(np.mean(pred_post))
    rel_effect = avg_effect / baseline if baseline else float("nan")

    # Honest significance call: does the cumulative-effect interval exclude 0?
    cum_final_lo = float(cumulative_lo[-1])
    cum_final_hi = float(cumulative_hi[-1])
    significant = not (cum_final_lo <= 0.0 <= cum_final_hi)

    return {
        "dates": list(dates),
        "observed": y_arr.tolist(),
        "predicted": predicted.tolist(),
        "predicted_lower": lower.tolist(),
        "predicted_upper": upper.tolist(),
        "intervention_index": intervention_index,
        "controls_used": names,
        "alpha": alpha,
        "coverage_pct": round(100 * (1 - alpha)),
        "pointwise_effect": pointwise.tolist(),
        "cumulative_effect": cumulative.tolist(),
        "cumulative_lower": cumulative_lo.tolist(),
        "cumulative_upper": cumulative_hi.tolist(),
        "average_effect": avg_effect,
        "average_effect_lower": avg_lo,
        "average_effect_upper": avg_hi,
        "relative_effect": rel_effect,
        "cumulative_effect_final": float(cumulative[-1]),
        "cumulative_effect_final_lower": cum_final_lo,
        "cumulative_effect_final_upper": cum_final_hi,
        "significant": significant,
        "model_summary": {
            "aic": float(res.aic),
            "params": {k: float(v) for k, v in res.params.items()}
            if hasattr(res.params, "items")
            else None,
        },
    }


def summarize(result: dict) -> str:
    """A plain-text one-paragraph readout — the honest bottom line."""
    cov = result["coverage_pct"]
    avg = result["average_effect"]
    lo, hi = result["average_effect_lower"], result["average_effect_upper"]
    rel = result["relative_effect"] * 100
    if result["significant"]:
        return (
            f"Estimated average effect: {avg:+.2f} per period "
            f"({rel:+.1f}%), {cov}% interval [{lo:+.2f}, {hi:+.2f}]. "
            f"The interval excludes zero, so the effect is statistically "
            f"distinguishable from no effect under the model's assumptions."
        )
    return (
        f"Estimated average effect: {avg:+.2f} per period "
        f"({rel:+.1f}%), {cov}% interval [{lo:+.2f}, {hi:+.2f}]. "
        f"The interval INCLUDES zero — the data do not support a claim of a "
        f"real effect. Report this as 'no detectable effect', not as an effect."
    )
