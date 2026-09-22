# Interpreting and reporting results honestly

How to turn `estimate_impact()` output into a report the user can trust and act on.

## Lead with the bottom line

Open with the one thing they asked: was there an effect, and how big?

- **Effect detected** (`significant == True`): "The intervention increased <metric> by about
  <average_effect> per <period> (<relative_effect>%), 95% interval [<lo>, <hi>]. The interval
  excludes zero, so under the model's assumptions this is a real effect, not noise."
- **No detectable effect** (`significant == False`): "We could not detect an effect. The
  estimated change is <average_effect>, but the 95% interval [<lo>, <hi>] includes zero — the
  data are consistent with no effect. Report this as 'no detectable effect', not as 'zero
  effect' and not as a small effect."

Never state the point estimate without the interval.

## Then the three numbers that matter

- **Average effect per period** — the typical per-day (or per-week) impact.
- **Cumulative effect** — the total over the post-period (`cumulative_effect_final` with its
  interval). Often the number a stakeholder cares about ("total incremental sales").
- **Relative effect** — the % change vs. the counterfactual, for context.

## Always attach the assumptions

State plainly what the estimate rests on: which controls built the counterfactual, that they
were assumed unaffected by the intervention, the pre-period length, and any co-events the
user flagged. A number is only as good as these.

## What the estimate does NOT mean

- It is **not** a guarantee — it's the most credible estimate given the model and controls.
- The interval is **model-based**, not a promise; if assumptions are shaky, true uncertainty
  is wider than the interval shows.
- "No detectable effect" is **not proof of no effect** — a real but small effect can hide
  below the noise, especially with a short post-period or few controls.

## Uncertainty honesty

If the pre-period fit was poor, controls were marginal, or interpolation filled a lot of
gaps, say so and widen your verbal confidence accordingly — even if the numeric interval
looks tight. The interval reflects sampling noise, not assumption risk.

## Visual

Show the 3-panel chart (`plot_causal_impact`). Walk the user through it: panel 1 is observed
vs. the counterfactual with its uncertainty band (the gap after the line is the effect);
panel 2 is the day-by-day effect; panel 3 is the running total. Offer to customize.
