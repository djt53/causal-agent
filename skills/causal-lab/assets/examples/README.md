# Baked-in examples

Ready-to-run fixtures so the agent can illustrate the tool with no user input. All are daily
series, 2025-01-01 → 2025-12-31, intervention on **2025-09-28**. Columns: `date, y, x1, x2`
(outcome `y`; controls `x1`, `x2`). Regenerate with `python3 data/generate_synthetic.py`.

| File | Scenario | Ground truth | Demonstrates |
|------|----------|--------------|--------------|
| `d1_real_effect.csv` | genuine intervention effect | +12 / day step | correct detection + sizing (EX1) |
| `d2_null_effect.csv` | no real change | 0 effect | no-false-positive: reports "no detectable effect" (EX2) |
| `d3_contaminated_control.csv` | control `x1` also shifts at the intervention | +12 but control invalid | **refusal** — flag contamination, decline a naive estimate |

A public-data example (EX3) is sourced live via `scripts/data_loaders.py` rather than shipped
as a fixture — see the "Sourcing data" section of `SKILL.md`.

**Expected behavior (the PoC test bar):**
- D1 → detect ~+12/day, interval excludes 0.
- D2 → interval includes 0; report no detectable effect.
- D3 → `precheck_controls()` flags `x1`'s shift; the agent refuses a naive fit and explains
  the contamination (with `x1` removed, only `x2` remains — note the weakened counterfactual).
