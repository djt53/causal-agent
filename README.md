# causal-agent

Exploratory PoC: **causal inference as a coached, no-local-runtime capability.**

A paired [Agent Skill](https://agentskills.io) that turns a foundation model into a careful,
honest causal-inference *coach* — it teaches newcomers, sources public data, transparently
prepares it, checks assumptions, and **refuses to report an effect the data can't support** —
while the actual model fits (CausalImpact-style Bayesian structural time series) run
server-side in the code-execution sandbox. No R or Python on the user's machine.

This is a market-pull / feasibility exploration, not a product. See the project docs (PM
vault) for the landscape scan, platform feasibility (Anthropic + OpenAI), and decisions.

## The thesis being tested

The riskiest, most differentiating claim: **can a Skill make the model behave like an honest
analyst — refusing bogus causal claims — not just a library wrapper?** The load-bearing test
is the *refusal* case (a contaminated control), not the happy path.

## What's here

```
skills/causal-intervention/     the product: a portable Agent Skill (open standard)
  SKILL.md                      coach behavior, workflow, refusal contract, transforms
  references/                   plain-language teaching notes (primer, assumptions, interpretation)
  scripts/                      runs in the sandbox:
    transforms.py               transparent ETL (what/why/how log) + control diagnostics
    fit_causal_impact.py        BSTS engine on statsmodels -> effect + intervals + significance
    plot_style.py               matplotlib house-style 3-panel chart (standardized, customizable)
    data_loaders.py             local CSV + curated public adapters (FRED, OWID)
  assets/examples/              baked-in demo fixtures (real / null / contaminated)
data/generate_synthetic.py      stdlib generator for the example fixtures
harness/
  egress_probe.py               settles sandbox network/pip/preinstalled-package questions
  run_analysis.py               end-to-end orchestrator (Skills + Files + Messages API)
```

## Quick start

```bash
# 1. (already committed) regenerate example fixtures if needed — pure stdlib
python3 data/generate_synthetic.py

# 2. install the client + set a key (needed for the API calls only)
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# 3. settle the open sandbox questions (pip DoWhy? network to FRED?)
python3 harness/egress_probe.py

# 4. run an analysis end-to-end (all compute server-side)
python3 harness/run_analysis.py \
  --csv skills/causal-intervention/assets/examples/d1_real_effect.csv \
  --question "Did the 2025-09-28 intervention affect y? Controls are x1 and x2."

# 5. the refusal test (should DECLINE a naive estimate):
python3 harness/run_analysis.py \
  --csv skills/causal-intervention/assets/examples/d3_contaminated_control.csv \
  --question "Estimate the effect of the 2025-09-28 intervention on y using x1, x2."
```

## Status

PoC v2 scope — trust/refusal core + coach mode, public-data sourcing, transparent
transforms, standardized visuals, and baked-in examples. The Skill is authored to the open
Agent Skills standard so it's portable to OpenAI's Skills with only harness changes
(platform = distribution decision, not architecture).

**Open items:** the sandbox egress/pip questions (run `egress_probe.py`); tuning the SKILL.md
refusal wording so it triggers reliably without over-refusing valid cases; the with/without-
Skill A/B that is the actual evidence for the coach/expertise thesis.

## Notes

- `pip install anthropic` and an API key are only needed for the harness/probe (the API
  calls). Fixture generation is pure standard library.
- `requirements.txt` also lists the scientific stack, but those run **in the sandbox**, not
  locally; install them locally only if you want to run the engine outside the API.
