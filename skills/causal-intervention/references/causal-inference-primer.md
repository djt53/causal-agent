# Causal inference — a plain-language primer

For a user who's new to this. Keep explanations short and tied to their actual question.

## The core problem

You changed something (launched a feature, ran a campaign, changed a price) and a metric
moved. The hard question isn't "did the metric move?" — it's **"how much of that move was
caused by your change, versus everything else that was happening anyway?"**

Sales might have risen after your campaign because of the campaign — or because it was the
holidays, or a competitor stumbled, or the whole market was up. Causal inference is the
discipline of separating your change's effect from all of that.

## The counterfactual idea

The gold standard would be to see two parallel universes: one where you made the change and
one where you didn't, everything else identical. The difference between them is the causal
effect. You only get to live in one universe, so we **estimate the other one** — the
"counterfactual": what the metric *would have done* if you'd changed nothing.

## How this tool builds the counterfactual

It uses **control series** — other things measured over the same time that move with your
outcome for reasons unrelated to your intervention. Think: a comparable region where you
didn't launch, a related product you didn't touch, overall market traffic.

1. Before the intervention, the tool learns the normal relationship between your outcome and
   the controls.
2. After the intervention, it uses the controls to predict what your outcome *would have
   been* — the counterfactual.
3. The **gap** between what actually happened and that prediction is the estimated effect.

This is the method behind Google's "CausalImpact." It's well-suited to a single, dated
intervention with good control series.

## What it can and can't tell you

**Can:** estimate the size of the effect, with a range of uncertainty (a credible interval),
and say whether the effect is distinguishable from "nothing happened."

**Can't:** rescue an analysis with no valid controls; account for other big events that
happened at the same moment; prove causation from correlation if the setup is flawed. The
answer is only as trustworthy as the assumptions (see `assumptions.md`).

## The one thing to remember

A causal number without its assumptions is not knowledge — it's a guess with a decimal
point. This tool will tell you when it *can't* give you a trustworthy answer. That refusal
is a feature, not a failure.
