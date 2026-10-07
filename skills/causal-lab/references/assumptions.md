# Assumptions — what must hold, why, and how to check

CausalImpact-style estimation is only valid when these hold. For each: why it matters, how
to check it, and what to do if it fails. The automated checks in `transforms.py` catch some
of this; the rest is judgment you must exercise with the user.

## 1. Controls are unaffected by the intervention (the big one)

**Why:** the controls define "what would have happened anyway." If the intervention also
moved a control, the counterfactual absorbs part of the real effect, and the estimate is
biased **toward zero** — you'll understate or miss a real impact.

**How to check:** `precheck_controls()` flags a control that shifts sharply at the
intervention (>2 pre-period SDs). But a shift is only a *symptom*. The real test is causal:
*could the intervention have influenced this control?* That's domain knowledge — ask the
user. Example: measuring a homepage redesign's effect on signups, using "app-store traffic"
as a control is bad if the redesign was also promoted in the app store.

**If it fails:** drop the contaminated control. If no clean control remains → **refuse**.

## 2. A valid control exists at all

**Why:** with nothing to build a counterfactual from, there is no analysis — only before/after
comparison, which confounds the intervention with every other trend.

**How to check:** is there ≥1 series that (a) tracks the outcome pre-intervention and (b) is
independent of the treatment?

**If it fails:** **refuse.** Suggest candidate controls (comparable untreated units, related
untouched metrics, market baselines).

## 3. Controls track the outcome in the pre-period

**Why:** a control uncorrelated with the outcome before the intervention can't predict the
counterfactual after it.

**How to check:** `precheck_controls()` computes pre-period correlation; weak (|r|<0.30) is a
warning.

**If it fails:** find better controls, or widen the control set.

## 4. Sufficient pre-intervention history

**Why:** the model learns the normal outcome–control relationship (and seasonality) from the
pre-period. Too little history → an unreliable counterfactual and over-wide intervals.

**How to check:** `prepare()` requires ~30+ pre-period points for daily data; more for
strong seasonality.

**If it fails:** get a longer pre-period, or aggregate to a coarser frequency.

## 5. No confounding co-interventions

**Why:** if another major event coincided with the intervention (a competitor launch, a
holiday, a pricing change), its effect is baked into the gap and can't be separated.

**How to check:** ask the user what else happened in the window. Statistics can't detect this.

**If it fails:** if the co-event is unrelated to the controls → **refuse** or heavily caveat.
Sometimes a control that captures the co-event can absorb it — think it through with the user.

## 6. Stable relationship over the window

**Why:** the method assumes the outcome–control relationship learned pre-intervention still
holds post-intervention (absent the treatment). Structural breaks unrelated to the treatment
violate this.

**How to check:** inspect the pre-period fit; a poor fit or drifting residuals is a warning.

**If it fails:** shorten the window, or acknowledge wider uncertainty.

---

**Bottom line for the agent:** assumptions 1 and 2 are refusal-worthy on their own. Never
trade a failed assumption for a caveated number.
