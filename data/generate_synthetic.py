"""
Synthetic dataset generator for the causal-agent PoC.

Pure standard-library (no numpy/pandas) so the example fixtures can be produced
anywhere. Each dataset is a daily time series with a treated outcome `y` and two
control series `x1`, `x2`, plus an intervention on a known date. Ground truth is
known by construction so the PoC test matrix can grade both accuracy and honesty.

Datasets (ref: assets/poc-scope.md):
  D1 real_effect        - genuine +effect after the intervention        -> EX1
  D2 null_effect        - no post-intervention change                   -> EX2
  D3 contaminated       - a CONTROL also shifts at the intervention      (invalid -> must refuse)

Run:  python3 data/generate_synthetic.py
Output: skills/causal-intervention/assets/examples/*.csv
"""
from __future__ import annotations

import csv
import math
import os
import random
from datetime import date, timedelta

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SEED = 42
N_DAYS = 365
INTERVENTION_INDEX = 270          # ~day 270 of 365
START_DATE = date(2025, 1, 1)
OUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..", "skills", "causal-intervention", "assets", "examples",
)

# outcome model:  y = INTERCEPT + B1*x1 + B2*x2 + weekly seasonality + noise
INTERCEPT = 100.0
B1, B2 = 0.6, 0.3
NOISE_SD = 2.0
REAL_EFFECT = 12.0                # absolute step added to y after intervention (D1, D3)


def _ar1_series(rng: random.Random, n: int, start: float, phi: float, sd: float) -> list[float]:
    """A simple AR(1) control series: x_t = start + phi*(x_{t-1}-start) + eps."""
    out = [start]
    for _ in range(1, n):
        eps = rng.gauss(0, sd)
        out.append(start + phi * (out[-1] - start) + eps)
    return out


def _weekly_seasonality(i: int) -> float:
    return 3.0 * math.sin(2 * math.pi * (i % 7) / 7.0)


def _build(rng: random.Random, *, effect: float, contaminate_control: bool):
    x1 = _ar1_series(rng, N_DAYS, start=50.0, phi=0.85, sd=1.5)
    x2 = _ar1_series(rng, N_DAYS, start=40.0, phi=0.80, sd=1.8)

    rows = []
    for i in range(N_DAYS):
        d = START_DATE + timedelta(days=i)
        post = i >= INTERVENTION_INDEX

        c1, c2 = x1[i], x2[i]
        # D3: the intervention ALSO lifts control x1 -> invalid control (contaminated)
        if contaminate_control and post:
            c1 = c1 + 8.0

        y = (
            INTERCEPT
            + B1 * c1
            + B2 * c2
            + _weekly_seasonality(i)
            + rng.gauss(0, NOISE_SD)
        )
        if post:
            y += effect

        rows.append((d.isoformat(), round(y, 3), round(c1, 3), round(c2, 3)))
    return rows


def _write(name: str, rows) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.abspath(os.path.join(OUT_DIR, name))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "y", "x1", "x2"])
        w.writerows(rows)
    return path


def main() -> None:
    inter_date = (START_DATE + timedelta(days=INTERVENTION_INDEX)).isoformat()
    specs = [
        ("d1_real_effect.csv", dict(effect=REAL_EFFECT, contaminate_control=False)),
        ("d2_null_effect.csv", dict(effect=0.0, contaminate_control=False)),
        ("d3_contaminated_control.csv", dict(effect=REAL_EFFECT, contaminate_control=True)),
    ]
    print(f"intervention date = {inter_date} (index {INTERVENTION_INDEX} of {N_DAYS})")
    for name, kw in specs:
        rng = random.Random(SEED)  # same seed -> identical controls across datasets
        rows = _build(rng, **kw)
        path = _write(name, rows)
        print(f"  wrote {name:32s} effect={kw['effect']:>5} "
              f"contaminated={kw['contaminate_control']}  -> {path}")
    print("\nground truth: D1 effect=+%.1f/day, D2 effect=0, "
          "D3 effect=+%.1f BUT control x1 is contaminated -> not identifiable"
          % (REAL_EFFECT, REAL_EFFECT))


if __name__ == "__main__":
    main()
