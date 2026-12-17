# causal-lab

An **Agent Skill** for the whole arc of a causal study — *can I run this experiment? → did
it work? → and if I never ran a clean experiment, what can I honestly conclude from the data
I have?* Approachable enough for a PM, rigorous enough for a statistician.

Everything runs **in the model's code-execution sandbox** on pre-installed libraries
(`statsmodels`, `scipy`, `scikit-learn`, `numpy`, `pandas`) — **no server, no local runtime,
no R**. The rigor is enforced in code, and the skill **refuses to report an effect the data
can't support**.

> History: this started as a CausalImpact-style MCP connector. Research showed the sandbox
> already runs the code, the runtime/server bought nothing, and the market gap wasn't a
> causal *estimator* but an approachable-yet-rigorous skill spanning experiments **and**
> observational data. The connector was retired; this is that skill. (See the PM vault for the
> landscape teardown and decisions.)

## Install

### Claude Code

```
/plugin install causal-lab --marketplace djt53/causal-agent
```

On older Claude Code versions, add the marketplace first:

```
/plugin marketplace add djt53/causal-agent
/plugin install causal-lab@causal-agent
```

Claude Code runs the scripts on **your machine**, so you need Python 3.10+ with the
scientific stack: `pip install -r skills/causal-lab/requirements.txt` (the skill will offer
this if an import fails).

### claude.ai / Claude Desktop

1. Download `causal-lab.zip` from the [latest release](https://github.com/djt53/causal-agent/releases/latest).
2. Make sure code execution is enabled for your account.
3. **Customize → Skills → + → Create skill → Upload a skill**, and pick the zip.

Everything runs in Claude's sandbox — nothing to install.

### ChatGPT

1. Download `causal-lab.zip` from the [latest release](https://github.com/djt53/causal-agent/releases/latest).
2. **Skills → Create → Upload from your computer**, and pick the zip.

Runs in ChatGPT's code sandbox — nothing to install. (Charts render a bit rougher than on
Claude.)

> Menu labels move around between app versions; if a path above doesn't match, look for
> "Skills" in settings or the sidebar.

### Build the zip yourself

```bash
./scripts/build-skill-zip.sh   # → dist/causal-lab.zip
```

## Three entry points (all first-class)

| You're doing… | Module | Scripts |
|---|---|---|
| **Design an experiment** — power, required N, minimum detectable effect, duration | A | `scripts/power.py` |
| **Analyze an experiment** — Welch / two-proportion tests, CIs, honest nulls (TOST), multiple-comparison & peeking guards | B | `scripts/experiment.py` |
| **Observational causal** — a dated intervention (CausalImpact/BSTS) or a treated-vs-control panel (difference-in-differences) | C | `scripts/fit_causal_impact.py`, `scripts/did.py` |

If it's unclear which, the skill defaults to **C (observational)** — the most common real
situation — and reroutes if the user actually planned or ran a randomized experiment.

## What's here

```
skills/causal-lab/
  SKILL.md                 the spine: three entry points, coach voice, refusal contract
  scripts/
    power.py               A — sample size / MDE / duration (statsmodels power)
    experiment.py          B — A/B analysis: t / proportion / TOST / multiple-comparison
    did.py                 C — difference-in-differences + parallel-trends test
    fit_causal_impact.py   C — CausalImpact-style BSTS (statsmodels UnobservedComponents)
    transforms.py          C — transparent ETL log + contaminated-control diagnostics
    plot_style.py          C — standard 3-panel CausalImpact chart (renders inline in-sandbox)
    data_loaders.py        CSV + curated public adapters
  references/              plain-language primer, assumptions, honest-interpretation notes
  assets/examples/         baked-in demos: real effect / null / contaminated control
  requirements.txt         only for local runs (Claude Code); sandboxes have these
  test_causal_lab.py       known-truth tests across all modules
```

## Test

```bash
# any Python with the scientific stack (e.g. the project venv)
./.venv-connector/bin/python skills/causal-lab/test_causal_lab.py   # 9/9
```

Covers: power N/MDE round-trips; A/B detection + TOST equivalence + Holm correction;
CausalImpact detect / null / **contaminated-control refusal**; DiD parallel-trends + effect
recovery.

## Status

MVP built and verified. The method heritage: CausalImpact (Brodersen et al., 2015) for the
observational core; standard power analysis and hypothesis tests for the experiment side.

**Next:** expand `references/` to the experiment side; then the real test — put it in front
of a few real users and see if the "can I run this? / did it work?" on-ramp pulls.

## License

MIT — see [LICENSE](LICENSE).
